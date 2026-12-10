#pragma once

#include "ntt/cuda_plan_tables.hpp"
#include "ntt/device_ntt_registry.hpp"
#include "ntt/host_plan_cache.hpp"

namespace ntt::resident {
class Session;
}

namespace ntt::cuda::detail {
// Experimental scope for sequential CUDA sessions in one current context.
// Release the scope in that context after its final session finishes.
std::shared_ptr<proposal::DeviceNttRegistry> make_resident_ntt_cache(
    int device, size_t device_bytes, size_t staging_bytes);
resident::Session make_cached_resident_session(
    const proposal::PolynomialLayout &layout, int device,
    std::shared_ptr<proposal::DeviceNttRegistry> cache);

// Used by the single-threaded native probe. Counts only resident table
// operations, excluding polynomial and key transfers.
struct ResidentNttTableTrace {
  size_t allocations = 0, copies = 0, copy_bytes = 0, completed_uploads = 0, frees = 0;
};

class ScopedResidentNttTableTrace {
  ResidentNttTableTrace *previous_;
public:
  explicit ScopedResidentNttTableTrace(ResidentNttTableTrace &trace);
  ScopedResidentNttTableTrace(const ScopedResidentNttTableTrace &) = delete;
  ScopedResidentNttTableTrace &operator=(const ScopedResidentNttTableTrace &) = delete;
  ~ScopedResidentNttTableTrace();
};

// The four regions match the order of CUDA setup uploads.
struct ResidentNttTableLayout {
  size_t towers;
  size_t twiddles;

  template <class Word>
  std::array<std::span<Word>, 4> views(std::span<Word> words) const {
    return {words.first(twiddles), words.subspan(twiddles, twiddles),
            words.subspan(2 * twiddles, towers), words.last(towers)};
  }
};

class ResidentNttHostTables {
  using Cache = experimental::HostPlanCache;
  ResidentNttTableLayout layout_{};
  std::variant<std::vector<uint64_t>, Cache::Lease> storage_;

public:
  ResidentNttHostTables() = default;
  ResidentNttHostTables(Cache &cache, const proposal::PolynomialLayout &polynomial) {
    const auto dimension = polynomial.parameters->n();
    std::vector<proposal::Tower> towers;
    towers.reserve(polynomial.towers.size());
    for (auto ref : polynomial.towers)
      towers.push_back(polynomial.parameters->tower(ref));
    layout_ = {towers.size(), proposal::checked_product(towers.size(), dimension + 1)};
    const auto elements = proposal::checked_product(towers.size(), 2 * (dimension + 1) + 2);
    const auto bytes = checked_bytes(elements);
    const auto convention = kUseLegacyButterfly
        ? proposal::TableConvention::NaturalPsiPowersInclusive
        : proposal::TableConvention::OpenFheBitReversed;
    const auto build = [&] {
      std::vector<uint64_t> words(elements);
      const auto views = layout_.views(std::span{words});
      for (size_t i = 0; i < towers.size(); ++i)
        fill_ntt_plan_tower(views, dimension, i, towers[i].q, towers[i].psi);
      return words;
    };
    try {
      auto request = cache.acquire(experimental::ResidentNttHostKey{dimension, towers, convention}, bytes);
      if (request.builder) {
        try {
          request.builder->commit(build());
        } catch (...) {
          request.builder->fail(std::current_exception());
          throw;
        }
      }
      if (request.lease.wait_for(std::chrono::seconds(30))) {
        (void)request.lease.values(); // Propagate a failed construction before starting CUDA work.
        storage_ = std::move(request.lease);
        return;
      }
    } catch (const Cache::CapacityError &) {
      // Cache pressure must not prevent a setup that meets its own memory limits.
    }
    storage_ = build();
  }

  std::array<std::span<const uint64_t>, 4> upload_views() const {
    if (const auto *lease = std::get_if<Cache::Lease>(&storage_))
      return layout_.views(lease->values());
    return layout_.views(std::span{std::get<std::vector<uint64_t>>(storage_)});
  }
};

// The setup owner must hold this object through upload and any queued readers.
// On a failed drain the setup/flight lease retains the entire owner.
template <class Runtime>
class ResidentNttDeviceTables {
  Runtime runtime_;
  std::array<uint64_t *, 4> tables_{};
  bool started_ = false;
  bool ready_ = false;
  bool release_failed_ = false;

public:
  explicit ResidentNttDeviceTables(Runtime runtime) : runtime_(std::move(runtime)) {}
  ResidentNttDeviceTables(const ResidentNttDeviceTables &) = delete;
  ResidentNttDeviceTables &operator=(const ResidentNttDeviceTables &) = delete;
  ~ResidentNttDeviceTables() noexcept { (void)retire(); }

  void initialize(const std::array<std::span<const uint64_t>, 4> &source) {
    proposal::require(!started_, "resident device tables already initialized");
    proposal::require(std::all_of(source.begin(), source.end(), [](auto values) { return !values.empty(); }),
                      "empty resident device table");
    started_ = true;
    for (size_t i = 0; i < tables_.size(); ++i) {
      tables_[i] = runtime_.allocate(source[i].size_bytes());
      proposal::require(tables_[i] != nullptr, "resident table allocation returned null");
    }
    for (size_t i = 0; i < tables_.size(); ++i)
      runtime_.upload(tables_[i], source[i]);
    runtime_.synchronize();
    ready_ = true;
  }

  const std::array<uint64_t *, 4> &addresses() const {
    proposal::require(ready_, "resident device tables are unavailable");
    return tables_;
  }

  // Call only after the owner has proved that uploads and readers have drained.
  // A runtime release error prevents retirement credit. Never retry a pointer
  // whose deallocation outcome is unknown.
  bool retire() noexcept {
    started_ = true;
    ready_ = false;
    for (auto it = tables_.rbegin(); it != tables_.rend(); ++it)
      if (auto *address = std::exchange(*it, nullptr); address && !runtime_.release(address))
        release_failed_ = true;
    return !release_failed_;
  }
};

// The session's operation journal owns the context through all in-flight work,
// so the context's lease covers both the session and its queued readers.
template <class Tables>
class ResidentNttDeviceLease {
  std::shared_ptr<proposal::DeviceNttRegistry> registry_;
  proposal::DeviceNttRegistry::Admission admission_;
  std::shared_ptr<Tables> tables_;

public:
  ResidentNttDeviceLease(std::shared_ptr<proposal::DeviceNttRegistry> registry,
                         proposal::NttPlanKey key, std::shared_ptr<Tables> candidate)
      : registry_(std::move(registry)), admission_(registry_->acquire(std::move(key), std::move(candidate))),
        tables_(std::static_pointer_cast<Tables>(std::move(admission_.payload))) {}
  ResidentNttDeviceLease(const ResidentNttDeviceLease &) = delete;
  ResidentNttDeviceLease &operator=(const ResidentNttDeviceLease &) = delete;
  ~ResidentNttDeviceLease() noexcept {
    if (registry_->release_and_begin_retirement(admission_.generation) && tables_->retire())
      registry_->confirm_device_free(admission_.generation);
  }

  bool uploader() const { return admission_.uploader; }
  Tables &tables() { return *tables_; }
  const Tables &tables() const { return *tables_; }
  bool wait_for_upload(std::chrono::milliseconds timeout) const {
    return registry_->wait_for_upload(admission_.generation, timeout);
  }
  void finish_upload(bool success) {
    registry_->finish_upload(admission_.generation, success);
  }
  void confirm_upload_drain() {
    registry_->confirm_upload_drain(admission_.generation);
  }
};

// Keep the whole owner (including device buffers and host table storage) alive
// while submitted copies might still reference it. Configure returns only
// after all copies have completed, or throws to request a drain.
template <class Owner, class Configure>
void initialize_resident_ntt_upload(const std::shared_ptr<Owner> &owner, Configure configure) {
  owner->setup_lease = owner;
  try {
    configure();
  } catch (...) {
    if (owner->quiesce()) {
      owner->host = {};
      owner->setup_lease.reset();
    }
    throw;
  }
  owner->host = {};
  owner->setup_lease.reset();
}
} // namespace ntt::cuda::detail
