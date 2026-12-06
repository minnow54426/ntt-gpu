#pragma once

#include "ntt/backend_contract.hpp"
#include <chrono>
#include <condition_variable>
#include <mutex>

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

  explicit DeviceNttRegistry(Device device, size_t device_budget = 256 * 1024 * 1024,
                             size_t staging_budget = 128 * 1024 * 1024)
      : device_(device), device_budget_(device_budget), staging_budget_(staging_budget) {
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
    std::lock_guard guard(mutex_);
    for (auto &entry : entries_) {
      if (entry.key != key)
        continue;
      require(entry.upload != Outcome::Failed && !entry.retiring,
              "device NTT plan is awaiting cleanup");
      ++entry.leases;
      return {entry.generation, false, entry.payload};
    }
    const size_t bytes = checked_product(
        checked_product(key.ordered_towers.size(), 2 * (key.n + 1) + 2), sizeof(uint64_t));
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
    auto &entry = find(generation);
    require(entry.leases > 0, "no device NTT lease to release");
    --entry.leases;
  }

  void pin_reader(uint64_t generation) {
    std::lock_guard guard(mutex_);
    auto &entry = find(generation);
    require(entry.upload == Outcome::Succeeded && entry.leases > 0 && !entry.retiring,
            "device NTT plan is unavailable for submission");
    ++entry.readers;
  }

  void finish_reader(uint64_t generation) {
    std::lock_guard guard(mutex_);
    auto &entry = find(generation);
    require(entry.readers > 0, "no device NTT reader to finish");
    --entry.readers;
  }

  bool begin_retirement(uint64_t generation) {
    std::lock_guard guard(mutex_);
    return mark_retirement(find(generation));
  }

  bool release_and_begin_retirement(uint64_t generation) {
    std::lock_guard guard(mutex_);
    auto &entry = find(generation);
    require(entry.leases > 0, "no device NTT lease to release");
    --entry.leases;
    return mark_retirement(entry);
  }

  void confirm_device_free(uint64_t generation) {
    // Drop the registry's payload reference outside the lock.
    std::shared_ptr<void> retired;
    std::lock_guard guard(mutex_);
    auto &entry = find(generation);
    require(entry.retiring, "device NTT retirement was not started");
    device_used_ -= entry.bytes;
    retired = std::move(entry.payload);
    std::erase_if(entries_, [generation](const auto &item) { return item.generation == generation; });
  }

  Credits credits() {
    std::lock_guard guard(mutex_);
    return {device_used_, staging_used_};
  }

private:
  struct Entry {
    NttPlanKey key;
    uint64_t generation;
    size_t bytes;
    std::shared_ptr<void> payload;
    size_t leases = 1, readers = 0;
    Outcome upload = Outcome::Pending;
    bool upload_drained = false, retiring = false;
  };

  static bool mark_retirement(Entry &entry) {
    if (entry.retiring || entry.upload == Outcome::Pending ||
        !can_retire(entry.leases, entry.readers, entry.upload, entry.upload_drained))
      return false;
    entry.retiring = true;
    return true;
  }

  Entry &find(uint64_t generation) {
    const auto entry = std::find_if(entries_.begin(), entries_.end(),
        [generation](const auto &item) { return item.generation == generation; });
    require(entry != entries_.end(), "stale device NTT plan generation");
    return *entry;
  }

  void release_staging(Entry &entry) {
    staging_used_ -= entry.bytes;
    entry.upload_drained = true;
  }

  const Device device_;
  const size_t device_budget_, staging_budget_;
  std::mutex mutex_;
  std::condition_variable changed_;
  std::vector<Entry> entries_;
  uint64_t next_generation_ = 1;
  size_t device_used_ = 0, staging_used_ = 0;
};
} // namespace ntt::proposal
