#pragma once
// B07 preparation: immutable CPU tables only. This does not coordinate CUDA
// uploads, device events or failed-context retirement. Consumers retain a
// Lease for every use of its borrowed values, including deferred work.
#include "ntt/backend_contract.hpp"
#include <chrono>
#include <condition_variable>
#include <exception>
#include <list>
#include <mutex>
#include <optional>
#include <type_traits>
#include <variant>

namespace ntt::experimental {
// The resident host NTT payload consists entirely of canonical integers.
// CUDA devices and sessions own the separate, uploaded copies.
struct ResidentNttHostKey {
  uint64_t dimension;
  std::vector<proposal::Tower> ordered_towers;
  proposal::TableConvention convention;
  bool operator==(const ResidentNttHostKey &) const = default;
};
using HostPlanKey = std::variant<proposal::NttPlanKey, proposal::ConversionPlanKey,
                                 ResidentNttHostKey>;

inline bool valid_ntt_table_convention(proposal::TableConvention convention) {
  return convention == proposal::TableConvention::NaturalPsiPowersInclusive ||
         convention == proposal::TableConvention::OpenFheBitReversed;
}

inline void validate_host_plan_key(const HostPlanKey &key) {
  std::visit([](const auto &k) {
    using K = std::decay_t<decltype(k)>;
    if constexpr (std::is_same_v<K, proposal::NttPlanKey>) {
      proposal::validate(k.device);
      proposal::require(k.encoding == proposal::Encoding::CanonicalU64 &&
                            k.arithmetic_revision != 0 &&
                            valid_ntt_table_convention(k.tables),
                        "invalid host NTT table convention or revision");
      (void)proposal::Parameters::create(k.n, k.ordered_towers, {}, 1);
    } else if constexpr (std::is_same_v<K, ResidentNttHostKey>) {
      proposal::require(valid_ntt_table_convention(k.convention), "invalid resident NTT table convention");
      (void)proposal::Parameters::create(k.dimension, k.ordered_towers, {}, 1);
    } else {
      proposal::validate(k);
    }
  }, key);
}

class HostPlanCache {
public:
  enum class Status { Pending, Ready, Failed };
  struct CapacityError : proposal::ContractError {
    using proposal::ContractError::ContractError;
  };
  struct Stats {
    size_t budget_bytes, allocated_bytes, pinned_bytes, entries, pending;
  };

private:
  struct Entry {
    const HostPlanKey key;
    const size_t reservation;
    size_t charge, leases = 0;
    Status status = Status::Pending;
    std::unique_ptr<const std::vector<uint64_t>> table;
    std::exception_ptr error;
    std::condition_variable changed;
    Entry(HostPlanKey k, size_t bytes) : key(std::move(k)), reservation(bytes), charge(bytes) {}
  };
  struct State {
    std::mutex mutex;
    std::list<std::shared_ptr<Entry>> lru; // Most recently acquired first.
    size_t budget, allocated = 0, max_entries;
    bool closed = false;
    const std::exception_ptr abandoned = std::make_exception_ptr(
        std::runtime_error("host plan construction abandoned"));
    const std::exception_ptr closing = std::make_exception_ptr(
        std::runtime_error("host plan cache closed during construction"));
    State(size_t bytes, size_t limit) : budget(bytes), max_entries(limit) {}
    bool eligible(const Entry &entry) const {
      return entry.status == Status::Ready && entry.leases == 0;
    }
    void erase(const std::shared_ptr<Entry> &entry) noexcept {
      // Release actual table storage before returning its charged credits.
      entry->table.reset();
      allocated -= entry->charge;
      entry->charge = 0;
      lru.remove(entry);
    }
    void fail(const std::shared_ptr<Entry> &entry, std::exception_ptr reason) noexcept {
      if (entry->status != Status::Pending) return;
      entry->status = Status::Failed;
      entry->error = reason;
      erase(entry); // No asynchronous work or device resources exist here.
      entry->changed.notify_all();
    }
    void evict_until(size_t bytes, size_t entries) noexcept {
      while (allocated > bytes || lru.size() > entries) {
        auto candidate = std::find_if(lru.rbegin(), lru.rend(),
            [&](const auto &entry) { return eligible(*entry); });
        // Admission preflights both constraints under this same lock.
        const auto entry = *candidate;
        erase(entry);
      }
    }
  };
  std::shared_ptr<State> state_;

public:
  class Lease {
    std::shared_ptr<State> state_;
    std::shared_ptr<Entry> entry_;
    friend class HostPlanCache;
    // acquire() has already counted this pin while holding the state lock.
    Lease(std::shared_ptr<State> state, std::shared_ptr<Entry> entry)
        : state_(std::move(state)), entry_(std::move(entry)) {}
    void release() noexcept {
      auto state = std::move(state_);
      auto entry = std::move(entry_);
      if (!state) return;
      std::lock_guard lock(state->mutex);
      --entry->leases;
      if (state->closed && entry->status == Status::Ready && entry->leases == 0)
        state->erase(entry);
    }
  public:
    Lease() = default;
    Lease(const Lease &other) : state_(other.state_), entry_(other.entry_) {
      if (state_) {
        std::lock_guard lock(state_->mutex);
        ++entry_->leases;
      }
    }
    Lease(Lease &&) noexcept = default;
    Lease &operator=(Lease other) noexcept {
      state_.swap(other.state_); entry_.swap(other.entry_); return *this;
    }
    ~Lease() { release(); }
    Status status() const {
      proposal::require(bool(state_), "empty host plan lease");
      std::lock_guard lock(state_->mutex);
      return entry_->status;
    }
    // Explicit bounded waiting only. Cache admission never waits for a lease.
    bool wait_for(std::chrono::milliseconds timeout) const {
      proposal::require(bool(state_), "empty host plan lease");
      std::unique_lock lock(state_->mutex);
      return entry_->changed.wait_for(lock, timeout,
                                     [&] { return entry_->status != Status::Pending; });
    }
    std::span<const uint64_t> values() const {
      proposal::require(bool(state_), "empty host plan lease");
      std::lock_guard lock(state_->mutex);
      if (entry_->status == Status::Failed) std::rethrow_exception(entry_->error);
      proposal::require(entry_->status == Status::Ready, "host plan is still pending");
      return *entry_->table;
    }
  };

  class Builder {
    std::shared_ptr<State> state_;
    std::shared_ptr<Entry> entry_;
    friend class HostPlanCache;
    Builder(std::shared_ptr<State> state, std::shared_ptr<Entry> entry)
        : state_(std::move(state)), entry_(std::move(entry)) {}
  public:
    Builder(const Builder &) = delete;
    Builder &operator=(const Builder &) = delete;
    Builder(Builder &&) noexcept = default;
    Builder &operator=(Builder &&) = delete;
    ~Builder() { fail(); }
    // Build outside the mutex, then copy a private snapshot so mutable aliases
    // of the caller's vector cannot alter the cached table. Credits cover its
    // retained vector capacity, excluding metadata and construction scratch.
    void commit(const std::vector<uint64_t> &values) {
      proposal::require(bool(state_), "consumed host plan builder");
      {
        std::lock_guard lock(state_->mutex);
        proposal::require(!state_->closed && entry_->status == Status::Pending,
                          "host plan construction is no longer pending");
      }
      proposal::require(!values.empty() &&
                            proposal::checked_product(values.capacity(), sizeof(uint64_t)) <= entry_->reservation,
                        "host plan exceeds reserved capacity or is empty");
      auto table = std::make_unique<std::vector<uint64_t>>();
      table->reserve(values.capacity());
      table->assign(values.begin(), values.end());
      const auto bytes = proposal::checked_product(table->capacity(), sizeof(uint64_t));
      proposal::require(bytes <= entry_->reservation, "host snapshot exceeds reserved capacity");
      {
        std::lock_guard lock(state_->mutex);
        proposal::require(!state_->closed && entry_->status == Status::Pending,
                          "host plan construction is no longer pending");
        state_->allocated -= entry_->charge - bytes;
        entry_->charge = bytes;
        entry_->table = std::move(table);
        entry_->status = Status::Ready;
        entry_->changed.notify_all();
      }
      state_.reset(); entry_.reset();
    }
    void fail(std::exception_ptr reason = {}) noexcept {
      auto state = std::move(state_);
      auto entry = std::move(entry_);
      if (!state) return;
      std::lock_guard lock(state->mutex);
      state->fail(entry, reason ? reason : state->abandoned);
    }
  };
  struct Request { Lease lease; std::optional<Builder> builder; };

  explicit HostPlanCache(size_t budget_bytes = 256 * 1024 * 1024, size_t max_entries = 1024)
      : state_(std::make_shared<State>(budget_bytes, max_entries)) {
    proposal::require(max_entries > 0, "empty host plan entry budget");
  }
  HostPlanCache(const HostPlanCache &) = delete;
  HostPlanCache &operator=(const HostPlanCache &) = delete;
  HostPlanCache(HostPlanCache &&) noexcept = default;
  HostPlanCache &operator=(HostPlanCache &&) = delete;
  ~HostPlanCache() { close(); }

  Request acquire(HostPlanKey key, size_t reserved_bytes) {
    proposal::require(bool(state_), "moved host plan cache");
    validate_host_plan_key(key);
    proposal::require(reserved_bytes > 0 && reserved_bytes % sizeof(uint64_t) == 0,
                      "invalid host plan reservation");
    std::lock_guard lock(state_->mutex);
    proposal::require(!state_->closed, "host plan cache closed");
    auto found = std::find_if(state_->lru.begin(), state_->lru.end(),
                             [&](const auto &entry) { return entry->key == key; });
    if (found != state_->lru.end()) {
      auto entry = *found;
      proposal::require(entry->reservation == reserved_bytes, "inconsistent host plan reservation");
      state_->lru.splice(state_->lru.begin(), state_->lru, found);
      ++entry->leases;
      return {Lease(state_, entry), std::nullopt};
    }
    if (reserved_bytes > state_->budget)
      throw CapacityError("host plan cache budget exhausted");
    size_t eligible_bytes = 0, eligible_entries = 0;
    for (const auto &entry : state_->lru) if (state_->eligible(*entry)) {
      eligible_bytes += entry->charge; ++eligible_entries;
    }
    if (state_->allocated - eligible_bytes > state_->budget - reserved_bytes ||
        state_->lru.size() - eligible_entries >= state_->max_entries)
      throw CapacityError("host plan cache busy or budget exhausted");
    // Allocate metadata before eviction; splicing the prepared list node is
    // nonthrowing. Reserve table credits before returning the sole builder.
    std::list<std::shared_ptr<Entry>> node;
    auto entry = std::make_shared<Entry>(std::move(key), reserved_bytes);
    node.push_front(entry);
    state_->evict_until(state_->budget - reserved_bytes, state_->max_entries - 1);
    state_->lru.splice(state_->lru.begin(), node);
    state_->allocated += reserved_bytes;
    ++entry->leases;
    return {Lease(state_, entry), std::optional<Builder>(Builder(state_, entry))};
  }
  Stats stats() const {
    proposal::require(bool(state_), "moved host plan cache");
    std::lock_guard lock(state_->mutex);
    Stats result{state_->budget, state_->allocated, 0, state_->lru.size(), 0};
    for (const auto &entry : state_->lru) {
      const bool pending = entry->status == Status::Pending;
      result.pending += pending;
      if (pending || entry->leases > 0) result.pinned_bytes += entry->charge;
    }
    return result;
  }
  void set_budget(size_t bytes) {
    proposal::require(bool(state_), "moved host plan cache");
    std::lock_guard lock(state_->mutex);
    proposal::require(!state_->closed, "host plan cache closed");
    size_t eligible = 0;
    for (const auto &entry : state_->lru)
      if (state_->eligible(*entry)) eligible += entry->charge;
    proposal::require(state_->allocated - eligible <= bytes, "host plan budget pinned");
    state_->evict_until(bytes, state_->max_entries);
    state_->budget = bytes;
  }
  size_t trim() {
    proposal::require(bool(state_), "moved host plan cache");
    std::lock_guard lock(state_->mutex);
    const auto before = state_->allocated;
    for (auto it = state_->lru.begin(); it != state_->lru.end();) {
      auto entry = *it++;
      if (state_->eligible(*entry)) state_->erase(entry);
    }
    return before - state_->allocated;
  }
  void close() noexcept {
    if (!state_) return;
    std::lock_guard lock(state_->mutex);
    state_->closed = true;
    for (auto it = state_->lru.begin(); it != state_->lru.end();) {
      auto entry = *it++;
      if (entry->status == Status::Pending) state_->fail(entry, state_->closing);
      else if (state_->eligible(*entry)) state_->erase(entry);
    }
  }
};
} // namespace ntt::experimental
