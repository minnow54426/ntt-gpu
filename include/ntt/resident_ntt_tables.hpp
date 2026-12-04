#pragma once

#include "ntt/cuda_plan_tables.hpp"
#include "ntt/host_plan_cache.hpp"

namespace ntt::cuda::detail {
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
