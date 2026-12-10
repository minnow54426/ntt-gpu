#pragma once

#include "ntt/backend_contract.hpp"
#include <chrono>
#include <condition_variable>
#include <list>
#include <mutex>
#include <optional>

namespace ntt::proposal {
// CPU ownership model. The CUDA adapter must supply successful upload,
// completion, drain and free evidence before changing the corresponding state.
class DeviceNttRegistry {
public:
  struct Admission {
    uint64_t generation;
    bool uploader;
    std::shared_ptr<void> payload;
  };
  struct Credits {
    size_t device_bytes, staging_bytes;
  };
  // Providing a retirement callback keeps successfully uploaded tables warm.
  // The callback frees an idle payload outside the registry lock.
  using RetireIdle = bool (*)(const std::shared_ptr<void> &) noexcept;

  explicit DeviceNttRegistry(Device device, size_t device_budget = 256 * 1024 * 1024,
                             size_t staging_budget = 128 * 1024 * 1024,
                             RetireIdle retire_idle = nullptr)
      : device_(device), device_budget_(device_budget), staging_budget_(staging_budget),
        retire_idle_(retire_idle) {
    validate(device);
  }

  // Keys come from validated layouts. Device::session identifies the owning
  // CUDA context generation shared by participating execution sessions.
  Admission acquire(NttPlanKey key, std::shared_ptr<void> payload = {}) {
    require(key.device == device_ && key.n >= 2 && key.n <= 65536 &&
                (key.n & (key.n - 1)) == 0 && !key.ordered_towers.empty() &&
                key.encoding == Encoding::CanonicalU64 && key.arithmetic_revision != 0 &&
                (key.tables == TableConvention::OpenFheBitReversed ||
                 key.tables == TableConvention::NaturalPsiPowersInclusive),
            "invalid device NTT plan identity");
    const size_t bytes = checked_product(
        checked_product(key.ordered_towers.size(), 2 * (key.n + 1) + 2), sizeof(uint64_t));
    // Hold retired payloads until after releasing the registry lock.
    std::vector<Retirement> victims;
    std::unique_lock guard(mutex_);
    if (auto hit = acquire_existing(key))
      return std::move(*hit);
    require(!eviction_in_progress_, "device NTT eviction in progress");
    require(!retire_idle_ || payload, "cached device NTT plan requires an allocation owner");
    if (retire_idle_ && bytes > device_budget_ - device_used_ &&
        bytes <= device_budget_ && bytes <= staging_budget_ - staging_used_)
      evict_idle(bytes - (device_budget_ - device_used_), victims, guard);
    require(bytes <= device_budget_ - device_used_ && bytes <= staging_budget_ - staging_used_,
            "device NTT plan budget exhausted");
    require(next_generation_ != 0, "device NTT plan generation exhausted");
    const auto generation = next_generation_;
    entries_.push_back({std::move(key), generation, bytes, payload});
    ++next_generation_;
    device_used_ += bytes;
    staging_used_ += bytes;
    return {generation, true, std::move(payload)};
  }

  Outcome readiness(uint64_t generation) {
    std::lock_guard guard(mutex_);
    return find(generation).upload;
  }

  bool wait_for_upload(uint64_t generation, std::chrono::milliseconds timeout) {
    std::unique_lock guard(mutex_);
    return changed_.wait_for(guard, timeout, [&] {
      return find(generation).upload != Outcome::Pending;
    }) && find(generation).upload == Outcome::Succeeded;
  }

  void finish_upload(uint64_t generation, bool success) {
    std::lock_guard guard(mutex_);
    auto &entry = find(generation);
    require(entry.upload == Outcome::Pending, "device NTT upload already resolved");
    entry.upload = success ? Outcome::Succeeded : Outcome::Failed;
    if (success)
      release_staging(entry);
    changed_.notify_all();
  }

  void confirm_upload_drain(uint64_t generation) {
    std::lock_guard guard(mutex_);
    auto &entry = find(generation);
    require(entry.upload == Outcome::Failed && !entry.upload_drained,
            "no failed device NTT upload to drain");
    release_staging(entry);
  }

  void release_lease(uint64_t generation) {
    std::lock_guard guard(mutex_);
    release(find_entry(generation));
  }

  void pin_reader(uint64_t generation) {
    std::lock_guard guard(mutex_);
    auto &entry = find(generation);
    require(entry.upload == Outcome::Succeeded && entry.leases > 0 &&
                entry.retirement == RetirementState::None,
            "device NTT plan is unavailable for submission");
    ++entry.readers;
  }

  void finish_reader(uint64_t generation) {
    std::lock_guard guard(mutex_);
    const auto entry = find_entry(generation);
    require(entry->readers > 0, "no device NTT reader to finish");
    --entry->readers;
    touch_idle(entry);
  }

  bool begin_retirement(uint64_t generation) {
    std::lock_guard guard(mutex_);
    return mark_retirement(find(generation));
  }

  bool release_and_begin_retirement(uint64_t generation) {
    std::lock_guard guard(mutex_);
    const auto entry = find_entry(generation);
    release(entry);
    return (!retire_idle_ || entry->upload != Outcome::Succeeded) && mark_retirement(*entry);
  }

  void confirm_device_free(uint64_t generation) {
    // Drop the registry's payload reference outside the lock.
    std::shared_ptr<void> retired;
    std::lock_guard guard(mutex_);
    const auto entry = find_entry(generation);
    require(entry->retirement == RetirementState::Manual, "device NTT retirement was not started");
    retired = reclaim(entry);
  }

  Credits credits() {
    std::lock_guard guard(mutex_);
    return {device_used_, staging_used_};
  }

  size_t device_budget() {
    std::lock_guard guard(mutex_);
    return device_budget_;
  }

  // Live work may continue while idle allocations are freed. Commit the new
  // limit only when current device charges fit. Successful frees still count
  // if another victim's free fails and the limit stays at its previous value.
  void set_device_budget(size_t bytes) {
    std::vector<Retirement> victims;
    std::unique_lock guard(mutex_);
    require(!eviction_in_progress_, "device NTT eviction in progress");
    if (bytes < device_used_) {
      require(retire_idle_ != nullptr, "device NTT budget is below current usage");
      evict_idle(device_used_ - bytes, victims, guard);
      require(device_used_ <= bytes, "device NTT budget reduction could not free enough tables");
    }
    device_budget_ = bytes;
  }

private:
  enum class RetirementState { None, Manual, Eviction };

  struct Entry {
    NttPlanKey key;
    uint64_t generation;
    size_t bytes;
    std::shared_ptr<void> payload;
    size_t leases = 1, readers = 0;
    Outcome upload = Outcome::Pending;
    bool upload_drained = false;
    RetirementState retirement = RetirementState::None;
  };
  struct Retirement {
    std::list<Entry>::iterator entry;
    std::shared_ptr<void> payload;
    bool freed = false;
  };

  std::optional<Admission> acquire_existing(const NttPlanKey &key) {
    for (auto &entry : entries_) {
      if (entry.key != key)
        continue;
      require(entry.upload != Outcome::Failed && entry.retirement == RetirementState::None,
              "device NTT plan is awaiting cleanup");
      ++entry.leases;
      return Admission{entry.generation, false, entry.payload};
    }
    return std::nullopt;
  }

  static bool idle(const Entry &entry) {
    return entry.upload == Outcome::Succeeded && entry.retirement == RetirementState::None &&
           entry.leases == 0 && entry.readers == 0;
  }

  void touch_idle(std::list<Entry>::iterator entry) {
    if (retire_idle_ && idle(*entry))
      entries_.splice(entries_.end(), entries_, entry);
  }

  void release(std::list<Entry>::iterator entry) {
    require(entry->leases > 0, "no device NTT lease to release");
    --entry->leases;
    touch_idle(entry);
  }

  void evict_idle(size_t required, std::vector<Retirement> &victims,
                  std::unique_lock<std::mutex> &guard) {
    size_t reclaimable = 0;
    for (auto entry = entries_.begin(); entry != entries_.end() && reclaimable < required; ++entry) {
      if (idle(*entry)) {
        victims.push_back({entry, entry->payload});
        reclaimable += entry->bytes;
      }
    }
    require(reclaimable >= required, "device NTT plan budget exhausted");
    for (const auto &victim : victims)
      victim.entry->retirement = RetirementState::Eviction;
    eviction_in_progress_ = true;
    guard.unlock();
    for (auto &victim : victims)
      victim.freed = retire_idle_(victim.payload);
    guard.lock();
    for (auto &victim : victims)
      if (victim.freed)
        reclaim(victim.entry);
    eviction_in_progress_ = false;
  }

  std::shared_ptr<void> reclaim(std::list<Entry>::iterator entry) {
    device_used_ -= entry->bytes;
    auto payload = std::move(entry->payload);
    entries_.erase(entry);
    return payload;
  }

  static bool mark_retirement(Entry &entry) {
    if (entry.retirement != RetirementState::None || entry.upload == Outcome::Pending ||
        !can_retire(entry.leases, entry.readers, entry.upload, entry.upload_drained))
      return false;
    entry.retirement = RetirementState::Manual;
    return true;
  }

  std::list<Entry>::iterator find_entry(uint64_t generation) {
    const auto entry = std::find_if(entries_.begin(), entries_.end(),
        [generation](const auto &item) { return item.generation == generation; });
    require(entry != entries_.end(), "stale device NTT plan generation");
    return entry;
  }

  Entry &find(uint64_t generation) { return *find_entry(generation); }

  void release_staging(Entry &entry) {
    staging_used_ -= entry.bytes;
    entry.upload_drained = true;
  }

  const Device device_;
  size_t device_budget_;
  const size_t staging_budget_;
  const RetireIdle retire_idle_;
  std::mutex mutex_;
  std::condition_variable changed_;
  std::list<Entry> entries_;
  uint64_t next_generation_ = 1;
  size_t device_used_ = 0, staging_used_ = 0;
  bool eviction_in_progress_ = false;
};
} // namespace ntt::proposal
