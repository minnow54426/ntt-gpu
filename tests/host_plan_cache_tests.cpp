#include "ntt/host_plan_cache.hpp"
#include "ntt/resident_conversion.hpp"
#include "ntt/resident_ntt_tables.hpp"
#include <atomic>
#include <functional>
#include <future>
#include <iostream>
#include <latch>
#include <thread>

using namespace ntt::proposal;
using ntt::experimental::HostPlanCache;
using ntt::experimental::HostPlanKey;
using namespace std::chrono_literals;
namespace {
std::atomic<size_t> checks{0};
void check(bool condition, const char *message) {
  ++checks;
  if (!condition) throw std::runtime_error(message);
}
template<class F> void rejects(F operation, const char *message) {
  ++checks;
  try { operation(); } catch (const std::exception &) { return; }
  throw std::runtime_error(message);
}
NttPlanKey key(uint32_t revision = 1) {
  return {{0, 1}, 8, {{17, 3}}, Encoding::CanonicalU64,
          TableConvention::NaturalPsiPowersInclusive, revision};
}
ParameterHandle parameters(size_t alpha = 2, uint64_t special = 193, bool change_inactive = false) {
  std::vector<Tower> q;
  for (auto prime : {17ULL, 97ULL, 113ULL}) q.push_back({prime, ntt::find_psi(prime, 8)});
  if (change_inactive) q.back().psi = ntt::pow_mod(q.back().psi, 3, q.back().q);
  return Parameters::create(8, q, {{special, ntt::find_psi(special, 8)}}, alpha);
}
ConversionPlanKey conversion(ParameterHandle p, size_t active = 2, size_t digit = 0) {
  ConversionPlanKey result{{0, 1}, p, active, digit, {}, {}, 1};
  const auto first = digit * p->alpha(), end = std::min(first + p->alpha(), active);
  for (auto ref : qp_basis(*p, active)) {
    if (ref.family == Family::Q && ref.index >= first && ref.index < end) result.from.push_back(ref);
    else result.to.push_back(ref);
  }
  return result;
}
HostPlanCache::Lease ready(HostPlanCache &cache, HostPlanKey k, uint64_t value) {
  auto request = cache.acquire(std::move(k), 8);
  check(bool(request.builder), "missing expected construction ticket");
  request.builder->commit({value});
  return std::move(request.lease);
}
void pending_and_leases() {
  HostPlanCache cache(16);
  auto first = cache.acquire(key(), 16), second = cache.acquire(key(), 16);
  check(first.builder && !second.builder, "same key must share one pending construction");
  rejects([&] { first.lease.values(); }, "pending values must not escape");
  check(!second.lease.wait_for(0ms), "pending wait is explicit and bounded");
  auto copy = second.lease;
  auto stats = cache.stats();
  check(stats.allocated_bytes == 16 && stats.pinned_bytes == 16 && stats.pending == 1,
        "shared leases count one payload and one pin charge");
  first.builder->commit({3, 7});
  check(copy.wait_for(1ms) && copy.values()[1] == 7 &&
            copy.values().data() == first.lease.values().data(), "readers share immutable storage");
  rejects([&] { first.builder->commit({9}); }, "consumed builder cannot publish again");
  rejects([&] { cache.acquire(key(), 8); }, "same semantic key requires consistent reservation");
  first.lease = {}; second.lease = {};
  check(cache.trim() == 0 && copy.values()[0] == 3, "copied lease pins the table");
  copy = {};
  check(cache.stats().pinned_bytes == 0 && cache.trim() == 16 && cache.stats().entries == 0,
        "trim returns actual freed payload bytes");
}
void concurrent_single_flight() {
  constexpr size_t workers = 32;
  HostPlanCache cache(64);
  std::latch start(1), acquired(workers);
  std::atomic<size_t> builders{0};
  std::vector<std::jthread> threads;
  std::mutex errors_mutex;
  std::exception_ptr error;
  for (size_t index = 0; index < workers; ++index) threads.emplace_back([&] {
    bool counted = false;
    start.wait();
    try {
      auto request = cache.acquire(key(), 64);
      acquired.count_down(); counted = true;
      if (request.builder) {
        ++builders;
        acquired.wait(); // Every thread has acquired its pending lease.
        request.builder->commit(std::vector<uint64_t>(8, 29));
      }
      check(request.lease.wait_for(5s), "shared construction did not finish");
      check(request.lease.values().size() == 8 && request.lease.values()[7] == 29,
            "concurrent reader received wrong data");
    } catch (...) {
      if (!counted) acquired.count_down();
      std::lock_guard lock(errors_mutex);
      if (!error) error = std::current_exception();
    }
  });
  start.count_down();
  threads.clear(); // Join before examining results.
  if (error) std::rethrow_exception(error);
  check(builders == 1 && cache.stats().entries == 1 && cache.trim() == 64,
        "concurrent lookup constructed more than once or retained leases");
}
void semantic_keys() {
  HostPlanCache cache(512);
  std::vector<NttPlanKey> keys{key()};
  auto changed = key(); changed.device.ordinal = 1; keys.push_back(changed);
  changed = key(); changed.device.session = 2; keys.push_back(changed);
  changed = key(); changed.ordered_towers[0].psi = 10; keys.push_back(changed);
  changed = key(2); keys.push_back(changed);
  changed = key(); changed.tables = TableConvention::OpenFheBitReversed; keys.push_back(changed);
  changed = key(); changed.n = 4; changed.ordered_towers[0].psi = 9; keys.push_back(changed);
  changed = key(); changed.ordered_towers.push_back({97, 8}); keys.push_back(changed);
  std::reverse(changed.ordered_towers.begin(), changed.ordered_towers.end()); keys.push_back(changed);
  for (size_t index = 0; index < keys.size(); ++index) (void)ready(cache, keys[index], index);
  for (size_t index = 0; index < keys.size(); ++index) {
    auto hit = cache.acquire(keys[index], 8);
    check(!hit.builder && hit.lease.values()[0] == index, "NTT semantic identity mixed tables");
  }
  changed = key(); changed.ordered_towers[0].psi = 1;
  rejects([&] { cache.acquire(changed, 8); }, "invalid root accepted");
  changed = key(0);
  rejects([&] { cache.acquire(changed, 8); }, "missing arithmetic revision accepted");
  auto bad_conversion = conversion(parameters()); bad_conversion.to.clear();
  rejects([&] { cache.acquire(bad_conversion, 8); }, "invalid complement accepted");

  std::vector<ConversionPlanKey> conversions{conversion(parameters()),
      conversion(parameters(1)), conversion(parameters(), 1),
      conversion(parameters(2, 241)), conversion(parameters(2, 193, true)),
      conversion(parameters(), 3, 1)};
  auto revision = conversions.front(); ++revision.rule_revision; conversions.push_back(revision);
  for (size_t index = 0; index < conversions.size(); ++index)
    (void)ready(cache, conversions[index], index + 100);
  auto deep_copy = cache.acquire(conversion(parameters()), 8);
  check(!deep_copy.builder && deep_copy.lease.values()[0] == 100,
        "equal parameter snapshots must reuse values independent of pointer address");
  for (size_t index = 0; index < conversions.size(); ++index) {
    auto hit = cache.acquire(conversions[index], 8);
    check(!hit.builder && hit.lease.values()[0] == index + 100, "conversion contexts aliased");
  }
}
void lru_and_atomic_admission() {
  HostPlanCache cache(24, 3);
  (void)ready(cache, key(1), 1); (void)ready(cache, key(2), 2); (void)ready(cache, key(3), 3);
  { auto touch = cache.acquire(key(1), 8); check(!touch.builder, "LRU touch missed"); }
  (void)ready(cache, key(4), 4);
  auto one = cache.acquire(key(1), 8), three = cache.acquire(key(3), 8);
  check(!one.builder && !three.builder, "LRU removed a newer entry");
  auto two = cache.acquire(key(2), 8);
  check(bool(two.builder), "LRU failed to evict oldest entry");
  two.builder->commit({2});
  rejects([&] { cache.acquire(key(5), 8); }, "pinned entries must reject without waiting");
  const auto before = cache.stats();
  rejects([&] { cache.set_budget(8); }, "lowering budget through live leases must fail");
  check(cache.stats().budget_bytes == before.budget_bytes &&
            cache.stats().allocated_bytes == before.allocated_bytes, "failed reduction mutated budget");
  one.lease = {}; three.lease = {}; two.lease = {};
  check(cache.trim() == 24, "trim released wrong byte count");

  auto pinned = ready(cache, key(1), 1);
  (void)ready(cache, key(2), 2);
  auto pending = cache.acquire(key(3), 8);
  rejects([&] { cache.set_budget(8); }, "pending table must pin its reservation");
  auto preserved = cache.acquire(key(2), 8);
  check(!preserved.builder && cache.stats().allocated_bytes == 24,
        "failed budget change evicted an eligible table");
  preserved.lease = {}; pending.builder->commit({3}); pending.lease = {};
  cache.set_budget(8);
  check(cache.stats().budget_bytes == 8 && cache.stats().allocated_bytes == 8 &&
            pinned.values()[0] == 1, "successful reduction must evict only eligible entries");
  pinned = {}; check(cache.trim() == 8, "retained result lost its budget credit");

  HostPlanCache entries(64, 1);
  auto active = entries.acquire(key(), 8);
  active.lease = {}; // The producer still owns a pending reservation.
  check(entries.stats().pinned_bytes == 8 && entries.trim() == 0, "pending builder was evicted");
  rejects([&] { entries.acquire(key(2), 8); }, "entry budget must reject a pending entry");
  active.builder->fail();
  (void)ready(entries, key(2), 2);
  (void)ready(entries, key(3), 3);
  check(entries.stats().entries == 1 && entries.trim() == 8, "entry limit did not evict ready data");
}
void capacity_failure_and_close() {
  HostPlanCache cache(256);
  std::vector<uint64_t> table; table.reserve(8); table.push_back(11);
  const auto capacity_bytes = table.capacity() * sizeof(uint64_t);
  auto request = cache.acquire(key(), capacity_bytes + 8);
  request.builder->commit(table);
  table[0] = 999;
  check(request.lease.values()[0] == 11, "caller mutation changed the private snapshot");
  check(cache.stats().allocated_bytes == capacity_bytes, "must charge capacity rather than size");
  request.lease = {};
  check(cache.trim() == capacity_bytes, "trim must return retained capacity, not reservation");
  auto failed = cache.acquire(key(), 8), reader = cache.acquire(key(), 8);
  failed.builder->fail(std::make_exception_ptr(std::runtime_error("packing failure")));
  check(reader.lease.wait_for(1ms) && reader.lease.status() == HostPlanCache::Status::Failed &&
            cache.stats().allocated_bytes == 0, "failure did not wake readers or return credit");
  try { reader.lease.values(); throw std::logic_error("missing failure"); }
  catch (const std::runtime_error &error) {
    check(std::string(error.what()) == "packing failure", "original construction error was lost");
  }
  auto retry = cache.acquire(key(), 8);
  rejects([&] { retry.builder->commit(std::vector<uint64_t>(2, 0)); }, "over-capacity table accepted");
  retry.builder->commit({31});
  rejects([&] { reader.lease.values(); }, "old failed lease observed a retry's table");
  auto abandoned = cache.acquire(key(2), 8);
  abandoned.builder.reset();
  rejects([&] { abandoned.lease.values(); }, "abandoned construction remained pending");
  auto closing = cache.acquire(key(3), 8);
  cache.close(); cache.close();
  check(closing.lease.wait_for(1ms), "close failed to wake pending readers");
  rejects([&] { closing.builder->commit({8}); }, "closed construction could publish");
  rejects([&] { cache.acquire(key(4), 8); }, "closed cache admitted new work");
  check(cache.stats().allocated_bytes == 8 && retry.lease.values()[0] == 31,
        "close must retain credits and data for ready readers");
  retry.lease = {};
  check(cache.stats().allocated_bytes == 0, "closed cache retained last result credit");
  HostPlanCache::Lease surviving;
  { HostPlanCache temporary(8); surviving = ready(temporary, key(), 49); }
  check(surviving.values()[0] == 49, "lease must survive cache owner destruction");
  rejects([] { HostPlanCache::Lease{}.values(); }, "empty lease must reject");
  HostPlanCache moved(std::move(cache));
  rejects([&] { cache.stats(); }, "moved cache must reject");
  HostPlanCache zero(0);
  rejects([&] { zero.acquire(key(), 8); }, "zero budget accepted payload");
  rejects([] { HostPlanCache invalid(8, 0); }, "zero entry limit accepted");
}
void close_publication_race() {
  for (size_t iteration = 0; iteration < 64; ++iteration) {
    HostPlanCache cache(8);
    auto request = cache.acquire(key(), 8);
    std::latch start(1);
    std::atomic<bool> committed{false};
    std::exception_ptr error;
    std::jthread publisher([&] {
      start.wait();
      try { request.builder->commit({73}); committed = true; }
      catch (const ContractError &) { /* close won the race */ }
      catch (...) { error = std::current_exception(); }
    });
    start.count_down(); cache.close(); publisher.join();
    if (error) std::rethrow_exception(error);
    check(request.lease.wait_for(1ms), "close/publication race left a pending result");
    if (committed) {
      check(request.lease.status() == HostPlanCache::Status::Ready &&
                request.lease.values()[0] == 73 && cache.stats().allocated_bytes == 8,
            "successful publication lost data or credits during close");
    } else {
      check(request.lease.status() == HostPlanCache::Status::Failed &&
                cache.stats().allocated_bytes == 0, "failed publication retained credits");
      rejects([&] { request.lease.values(); }, "failed publication exposed data");
    }
    request.lease = {};
    check(cache.stats().allocated_bytes == 0, "racing close retained the last lease credit");
  }
}
void concurrent_budget_pressure() {
  HostPlanCache cache(64, 8);
  std::latch start(1);
  std::mutex errors_mutex;
  std::exception_ptr error;
  auto capture = [&] {
    std::lock_guard lock(errors_mutex);
    if (!error) error = std::current_exception();
  };
  std::vector<std::jthread> workers;
  for (size_t worker = 0; worker < 8; ++worker) workers.emplace_back([&, worker] {
    start.wait();
    try {
      for (size_t iteration = 0; iteration < 128; ++iteration) {
        const uint32_t revision = (iteration + worker * 3) % 16 + 1;
        std::optional<HostPlanCache::Request> request;
        try { request.emplace(cache.acquire(key(revision), 8)); }
        catch (const ContractError &) { continue; } // Bounded admission refusal.
        if (request->builder) request->builder->commit({revision});
        check(request->lease.wait_for(5s), "budget pressure stalled a producer");
        check(request->lease.values()[0] == revision, "eviction changed a live reader's table");
        const auto snapshot = cache.stats();
        check(snapshot.allocated_bytes <= snapshot.budget_bytes &&
                  snapshot.pinned_bytes <= snapshot.allocated_bytes,
              "concurrent admission exceeded the ledger");
      }
    } catch (...) { capture(); }
  });
  std::jthread budgets([&] {
    start.wait();
    try {
      for (size_t iteration = 0; iteration < 512; ++iteration) {
        try { cache.set_budget(size_t(8) << (iteration % 4)); }
        catch (const ContractError &) { /* Live pins prevent this reduction. */ }
        if (iteration % 16 == 0) std::this_thread::yield();
      }
    } catch (...) { capture(); }
  });
  start.count_down(); workers.clear(); budgets.join();
  if (error) std::rethrow_exception(error);
  cache.trim();
  check(cache.stats().allocated_bytes == 0 && cache.stats().entries == 0,
        "completed concurrent work retained a table or pending reservation");
}
void real_conversion_table() {
  const auto p = parameters();
  const ntt::ApproximateBasisPlan plan({17, 97}, {193});
  const auto expected_table = ntt::resident::detail::pack_basis(plan);
  HostPlanCache cache(expected_table.capacity() * sizeof(uint64_t));
  auto request = cache.acquire(conversion(p), expected_table.capacity() * sizeof(uint64_t));
  request.builder->commit(ntt::resident::detail::pack_basis(plan));
  auto reuse = cache.acquire(conversion(parameters()), expected_table.capacity() * sizeof(uint64_t));
  check(!reuse.builder, "packed conversion table was not reused");
  std::vector<uint64_t> input(16);
  for (size_t i = 0; i < 8; ++i) { input[i] = (i * 7) % 17; input[i + 8] = (i * 43) % 97; }
  const auto expected = plan.convert(8, input);
  for (size_t i = 0; i < 8; ++i)
    check(ntt::resident::detail::resident_basis_value(input.data(), 8, i, 2, 1,
              reuse.lease.values().data()) == expected[i], "cached packed table changed conversion residues");
}

using ntt::cuda::detail::ResidentNttHostTables;
PolynomialLayout resident_coefficients(ParameterHandle context) {
  auto towers = q_prefix(*context, 2);
  return {std::move(context), 2, std::move(towers), Domain::Coefficient, Order::Natural};
}

void resident_ntt_cache_reuse() {
  const auto polynomial = resident_coefficients(parameters());
  constexpr size_t table_bytes = 2 * (2 * 9 + 2) * sizeof(uint64_t);
  HostPlanCache cache(table_bytes);
  constexpr size_t workers = 8;
  std::latch start(1);
  std::vector<std::future<ResidentNttHostTables>> readers;
  for (size_t i = 0; i < workers; ++i)
    readers.push_back(std::async(std::launch::async, [&] {
      start.wait();
      return ResidentNttHostTables(cache, resident_coefficients(parameters(1, 241)));
    }));
  start.count_down();
  const ResidentNttHostTables first(cache, polynomial);
  const auto views = first.upload_views();
  ntt::cuda::detail::NttPlanTables expected(8, 2);
  for (size_t i = 0; i < polynomial.towers.size(); ++i) {
    const auto tower = polynomial.parameters->tower(polynomial.towers[i]);
    expected.set_tower(i, tower.q, tower.psi);
  }
  const auto expected_views = expected.upload_views();
  for (size_t i = 0; i < views.size(); ++i)
    check(std::ranges::equal(views[i], expected_views[i]), "cached upload differs from direct tables");
  for (auto &reader : readers) {
    const auto borrowed = reader.get();
    check(borrowed.upload_views()[0].data() == views[0].data(), "equivalent sessions did not share host tables");
  }
  check(cache.stats().entries == 1 && cache.stats().pinned_bytes == table_bytes,
        "concurrent sessions did not retain exactly one cached payload");

  auto reordered = polynomial;
  std::reverse(reordered.towers.begin(), reordered.towers.end());
  const auto private_tables = ResidentNttHostTables(cache, reordered);
  check(private_tables.upload_views()[2].front() == views[2].back() &&
            cache.stats().entries == 1, "pinned cache did not fall back to correctly ordered private tables");
  auto different_towers = polynomial.parameters->q();
  different_towers[0].psi = ntt::inv_mod(different_towers[0].psi, different_towers[0].q);
  auto different_root = resident_coefficients(Parameters::create(8, different_towers, {}, 2));
  const auto root_tables = ResidentNttHostTables(cache, different_root);
  check(!std::ranges::equal(root_tables.upload_views()[0], views[0]),
        "cache aliased different roots for the same modulus");
  HostPlanCache disabled(0);
  const auto uncached = ResidentNttHostTables(disabled, polynomial);
  check(std::ranges::equal(uncached.upload_views()[0], views[0]) &&
            disabled.stats().entries == 0, "oversized table did not use private storage");
}

void resident_ntt_setup_lifetime() {
  struct MockSetup {
    ResidentNttHostTables host;
    std::shared_ptr<MockSetup> setup_lease;
    bool drain_succeeds;
    size_t drain_calls = 0;
    bool quiesce() noexcept { ++drain_calls; return drain_succeeds; }
  };
  const auto polynomial = resident_coefficients(parameters());
  HostPlanCache cache(1024);
  for (bool drain_succeeds : {true, false}) {
    auto owner = std::make_shared<MockSetup>(
        MockSetup{ResidentNttHostTables(cache, polynomial), {}, drain_succeeds});
    const auto original = owner->host.upload_views()[0];
    bool pinned_during_upload = false;
    rejects([&] {
      ntt::cuda::detail::initialize_resident_ntt_upload(owner, [&] {
        pinned_during_upload = cache.trim() == 0;
        throw std::runtime_error("simulated upload failure");
      });
    }, "setup failed to propagate an upload failure");
    check(pinned_during_upload && owner->drain_calls == 1,
          "failed setup did not pin the host data or attempt to drain");
    if (drain_succeeds) {
      check(!owner->setup_lease && cache.trim() > 0, "drained failure retained cached storage");
    } else {
      std::weak_ptr<MockSetup> retained = owner;
      owner.reset();
      check(!retained.expired() && cache.trim() == 0, "undrained failure released upload data");
      auto pending = retained.lock();
      const auto reused = ResidentNttHostTables(cache, polynomial);
      check(original.data() == reused.upload_views()[0].data(),
            "upload failure invalidated a CPU table shared by another session");
      // Clean up the mock only after simulating proof that DMA has ended.
      pending->host = {};
      pending->setup_lease.reset();
    }
  }
  auto owner = std::make_shared<MockSetup>(
      MockSetup{ResidentNttHostTables(cache, polynomial), {}, true});
  ntt::cuda::detail::initialize_resident_ntt_upload(owner, [&] {
    check(cache.trim() == 0, "successful setup released host data during upload");
  });
  check(!owner->setup_lease && !owner->drain_calls && cache.trim() > 0,
        "successful synchronization did not release its cache lease");
}

void resident_device_table_owner() {
  struct MockRuntime {
    struct State {
      std::array<uint64_t *, 4> allocated{}, released{};
      std::array<std::span<const uint64_t>, 4> pending{};
      size_t calls = 0, allocations = 0, uploads = 0, releases = 0;
      size_t fail_at = 0;
      bool fail_release = false;
    };
    State &state;
    void advance() {
      if (++state.calls == state.fail_at) throw std::runtime_error("mock setup failure");
    }
    uint64_t *allocate(size_t bytes) {
      advance();
      auto *address = new uint64_t[bytes / sizeof(uint64_t)];
      state.allocated[state.allocations++] = address;
      return address;
    }
    void upload(uint64_t *address, std::span<const uint64_t> source) {
      check(address == state.allocated[state.uploads], "table upload order changed");
      state.pending[state.uploads++] = source;
      advance(); // A failed runtime call may have enqueued the copy.
    }
    void synchronize() {
      advance();
      for (size_t i = 0; i < state.uploads; ++i)
        std::ranges::copy(state.pending[i], state.allocated[i]);
    }
    bool release(uint64_t *address) noexcept {
      state.released[state.releases++] = address;
      delete[] address;
      return !state.fail_release;
    }
  };
  using DeviceTables = ntt::cuda::detail::ResidentNttDeviceTables<MockRuntime>;
  const std::array<uint64_t, 2> forward{1, 2}, inverse{3, 4};
  const std::array<uint64_t, 1> moduli{17}, normalization{15};
  const std::array<std::span<const uint64_t>, 4> source{forward, inverse, moduli, normalization};

  for (size_t failure = 0; failure <= 9; ++failure) {
    MockRuntime::State state;
    state.fail_at = failure;
    DeviceTables tables({state});
    rejects([&] { (void)tables.addresses(); }, "uninitialized device tables are visible");
    if (failure) {
      rejects([&] { tables.initialize(source); }, "device table setup swallowed a failure");
      rejects([&] { (void)tables.addresses(); }, "failed upload exposed device tables");
      check(state.releases == 0, "failed setup released resources before its owner drained");
    } else {
      tables.initialize(source);
      for (size_t i = 0; i < source.size(); ++i)
        check(std::ranges::equal(source[i], std::span{tables.addresses()[i], source[i].size()}),
              "device owner uploaded different values");
    }
    rejects([&] { tables.initialize(source); }, "device owner allowed duplicate initialization");
    check(tables.retire() && state.allocations == state.releases, "device owner leaked an allocation");
    for (size_t i = 0; i < state.releases; ++i)
      check(state.released[i] == state.allocated[state.allocations - 1 - i],
            "device owner changed cleanup order");
  }

  MockRuntime::State state;
  state.fail_release = true;
  DeviceTables tables({state});
  tables.initialize(source);
  check(!tables.retire() && !tables.retire() && state.releases == 4,
        "ambiguous frees received retirement credit or were retried");
}

void resident_device_table_leases() {
  struct MockTables {
    unsigned retire_calls = 0;
    bool free_succeeds = true;
    bool retire() noexcept { ++retire_calls; return free_succeeds; }
  };
  using Lease = ntt::cuda::detail::ResidentNttDeviceLease<MockTables>;
  constexpr size_t bytes = 20 * sizeof(uint64_t);
  for (const auto device : {Device{0, 11}, Device{0, 12}}) {
    const NttPlanKey plan{device, 8, {{17, 3}}, Encoding::CanonicalU64,
                          TableConvention::OpenFheBitReversed, 1};
    auto registry = std::make_shared<DeviceNttRegistry>(device, bytes, bytes);
    auto payload = std::make_shared<MockTables>();
    auto uploader = std::make_unique<Lease>(registry, plan, payload);
    auto reader = std::make_unique<Lease>(registry, plan, std::make_shared<MockTables>());
    check(uploader->uploader() && !reader->uploader() && &reader->tables() == payload.get(),
          "pending resident sessions did not share the upload payload");
    check(!reader->wait_for_upload(0ms), "unresolved upload became visible");
    auto waiting = std::async(std::launch::async, [&] { return reader->wait_for_upload(5s); });
    uploader->finish_upload(true);
    check(waiting.get(), "pending reader did not observe upload completion");
    uploader.reset();
    check(payload->retire_calls == 0 && registry->credits().device_bytes == bytes,
          "uploader exit released a table held by a reader");
    reader.reset();
    check(payload->retire_calls == 1 && registry->credits().device_bytes == 0,
          "last lease did not release table and credits");

    uploader = std::make_unique<Lease>(registry, plan, payload);
    reader = std::make_unique<Lease>(registry, plan, std::make_shared<MockTables>());
    uploader->finish_upload(false);
    check(!reader->wait_for_upload(0ms), "failed upload became valid");
    uploader->confirm_upload_drain();
    uploader.reset();
    reader.reset();
    check(payload->retire_calls == 2 && registry->credits().staging_bytes == 0,
          "drained failure did not retire");

    uploader = std::make_unique<Lease>(registry, plan, payload);
    if (device.session == 11) {
      uploader->finish_upload(false);
      uploader.reset();
      check(payload->retire_calls == 2 && registry->credits().staging_bytes == bytes,
            "undrained failure released its upload storage");
    } else {
      payload->free_succeeds = false;
      uploader->finish_upload(true);
      uploader.reset();
      check(payload->retire_calls == 3 && registry->credits().staging_bytes == 0,
            "ambiguous free was skipped or retried");
    }
    check(registry->credits().device_bytes == bytes, "failed generation released device credits");
    rejects([&] { Lease retry(registry, plan, std::make_shared<MockTables>()); },
            "quarantined table was readmitted");
  }
}

struct IdleTablePayload {
  unsigned retire_calls = 0;
  bool succeeds = true;
  std::function<void()> on_retire;
  bool retire() noexcept {
    ++retire_calls;
    if (on_retire) on_retire();
    return succeeds;
  }
  static bool free(const std::shared_ptr<void> &payload) noexcept {
    return std::static_pointer_cast<IdleTablePayload>(payload)->retire();
  }
};

void resident_device_idle_cache() {
  using Payload = IdleTablePayload;
  using Lease = ntt::cuda::detail::ResidentNttDeviceLease<Payload>;
  constexpr Device device{0, 41};
  constexpr size_t bytes = 20 * sizeof(uint64_t);
  const NttPlanKey first{device, 8, {{17, 3}}, Encoding::CanonicalU64,
                         TableConvention::OpenFheBitReversed, 1};
  auto second = first;
  auto third = first;
  second.ordered_towers[0].psi = 5;
  third.ordered_towers[0].psi = 7;
  auto registry = std::make_shared<DeviceNttRegistry>(device, 2 * bytes, bytes, Payload::free);
  const auto first_payload = std::make_shared<Payload>();
  const auto second_payload = std::make_shared<Payload>();
  {
    Lease lease(registry, first, first_payload);
    lease.finish_upload(true);
  }
  {
    Lease lease(registry, second, second_payload);
    lease.finish_upload(true);
  }
  {
    Lease hit(registry, first, {});
    check(!hit.uploader() && &hit.tables() == first_payload.get(),
          "sequential session did not reuse the warm allocation");
  }
  check(registry->credits().device_bytes == 2 * bytes && registry->credits().staging_bytes == 0,
        "idle retention charged staging or lost device credits");
  auto wider = first;
  wider.ordered_towers.push_back({97, 8});
  rejects([&] { Lease miss(registry, wider, std::make_shared<Payload>()); },
          "admitted a plan that exceeds the staging budget");
  check(first_payload->retire_calls == 0 && second_payload->retire_calls == 0,
        "staging rejection evicted device tables");

  // Hold an eviction outside the registry lock to check racing admissions.
  std::promise<void> retiring, allow_free;
  auto free_allowed = allow_free.get_future().share();
  second_payload->on_retire = [&] {
    retiring.set_value();
    free_allowed.wait();
  };
  auto eviction = std::async(std::launch::async, [&] {
    Lease miss(registry, third, std::make_shared<Payload>());
    check(miss.uploader(), "new key unexpectedly hit the idle cache");
    miss.finish_upload(true);
  });
  if (retiring.get_future().wait_for(5s) != std::future_status::ready) {
    allow_free.set_value();
    eviction.get();
    check(false, "eviction never reached the oldest table");
  }
  try {
    check(registry->credits().device_bytes == 2 * bytes,
          "in-progress free returned device credits");
    rejects([&] { Lease racing(registry, second, second_payload); },
            "a racing client rejoined the evicting table");
    Lease hit(registry, first, {});
    check(&hit.tables() == first_payload.get(), "LRU eviction selected the recently used entry");
  } catch (...) {
    allow_free.set_value();
    throw;
  }
  allow_free.set_value();
  eviction.get();
  check(second_payload->retire_calls == 1 && first_payload->retire_calls == 0,
        "pressure did not retire exactly the least-recently-used table");

  // The live first plan and a queued reader of the third prevent eviction.
  const auto pinned = registry->acquire(third);
  registry->pin_reader(pinned.generation);
  registry->release_lease(pinned.generation);
  {
    Lease active(registry, first, {});
    rejects([&] { Lease miss(registry, second, std::make_shared<Payload>()); },
            "pressure evicted a table with a live session or reader");
  }
  check(first_payload->retire_calls == 0, "busy admission partially evicted the cache");
  registry->finish_reader(pinned.generation);

  // An ambiguous free keeps its device credit charged and cannot serve a hit.
  first_payload->succeeds = false;
  rejects([&] { Lease miss(registry, second, std::make_shared<Payload>()); },
          "admission counted an unsuccessful free");
  check(first_payload->retire_calls == 1 && registry->credits().device_bytes == 2 * bytes,
        "ambiguous free returned its device credit");
  rejects([&] { Lease hit(registry, first, first_payload); },
          "failed eviction reused an ambiguous allocation");
}

void device_budget_reduction_and_multiple_eviction() {
  using Payload = IdleTablePayload;
  using Lease = ntt::cuda::detail::ResidentNttDeviceLease<Payload>;
  constexpr size_t bytes = 20 * sizeof(uint64_t);
  const auto first = key();
  const auto registry = std::make_shared<DeviceNttRegistry>(first.device, 4 * bytes, 2 * bytes, Payload::free);
  const auto first_payload = std::make_shared<Payload>();
  auto live = std::make_unique<Lease>(registry, first, first_payload);
  live->finish_upload(true);
  const auto fill_idle = [&](uint32_t revision) {
    auto payload = std::make_shared<Payload>();
    Lease lease(registry, key(revision), payload);
    lease.finish_upload(true);
    return payload;
  };
  const auto second = fill_idle(2);
  const auto third = fill_idle(3);
  const auto fourth = fill_idle(4);

  rejects([&] { registry->set_device_budget(0); }, "shrank the limit below a live table");
  check(registry->device_budget() == 4 * bytes && registry->credits().device_bytes == 4 * bytes &&
            second->retire_calls == 0 && third->retire_calls == 0 && fourth->retire_calls == 0,
        "impossible budget reduction partially evicted idle tables");

  std::vector<unsigned> retirement_order;
  retirement_order.reserve(4);
  std::promise<void> retiring, allow_free;
  auto free_allowed = allow_free.get_future().share();
  second->on_retire = [&] {
    retirement_order.push_back(2);
    retiring.set_value();
    free_allowed.wait_for(5s);
  };
  third->on_retire = [&] { retirement_order.push_back(3); };
  fourth->on_retire = [&] { retirement_order.push_back(4); };
  first_payload->on_retire = [&] { retirement_order.push_back(1); };
  auto shrink = std::async(std::launch::async, [&] { registry->set_device_budget(2 * bytes); });
  if (retiring.get_future().wait_for(5s) != std::future_status::ready) {
    allow_free.set_value();
    shrink.get();
    check(false, "budget reduction never reached the oldest table");
  }
  try {
    check(registry->device_budget() == 4 * bytes && registry->credits().device_bytes == 4 * bytes,
          "budget reduction published early while the first free was pending");
    Lease hit(registry, key(4), {});
    check(&hit.tables() == fourth.get(), "budget reduction blocked an unaffected cache hit");
    rejects([&] { Lease hit(registry, key(3), {}); }, "reader joined a reserved eviction victim");
    rejects([&] { Lease miss(registry, key(5), std::make_shared<Payload>()); },
            "new allocation raced the budget reduction");
    rejects([&] { registry->set_device_budget(8 * bytes); }, "overlapping budget changes were admitted");
  } catch (...) {
    allow_free.set_value();
    throw;
  }
  allow_free.set_value();
  shrink.get();
  check(registry->device_budget() == 2 * bytes && registry->credits().device_bytes == 2 * bytes &&
            retirement_order == std::vector<unsigned>{2, 3},
        "budget reduction did not retire the two oldest idle tables");

  auto larger = key(5);
  larger.ordered_towers.push_back({97, 8});
  rejects([&] { Lease miss(registry, larger, std::make_shared<Payload>()); },
          "large allocation took credits from a live table");
  check(fourth->retire_calls == 0, "infeasible large allocation evicted its only idle candidate");
  live.reset();
  Lease larger_lease(registry, larger, std::make_shared<Payload>());
  check(larger_lease.uploader() && registry->credits().device_bytes == 2 * bytes &&
            registry->credits().staging_bytes == 2 * bytes &&
            retirement_order == std::vector<unsigned>{2, 3, 4, 1},
        "large allocation did not evict multiple idle tables in LRU order");
  larger_lease.finish_upload(true);
  registry->set_device_budget(3 * bytes);
  check(registry->device_budget() == 3 * bytes && registry->credits().staging_bytes == 0,
        "increasing the device budget disturbed a completed upload");
}

void device_budget_reduction_with_failed_free() {
  using Payload = IdleTablePayload;
  using Lease = ntt::cuda::detail::ResidentNttDeviceLease<Payload>;
  constexpr size_t bytes = 20 * sizeof(uint64_t);
  const auto registry = std::make_shared<DeviceNttRegistry>(key().device, 3 * bytes, bytes, Payload::free);
  Lease live(registry, key(), std::make_shared<Payload>());
  live.finish_upload(true);
  const auto freed = std::make_shared<Payload>();
  const auto failed = std::make_shared<Payload>();
  failed->succeeds = false;
  {
    Lease first(registry, key(2), freed);
    first.finish_upload(true);
  }
  {
    Lease second(registry, key(3), failed);
    second.finish_upload(true);
  }
  rejects([&] { registry->set_device_budget(bytes); }, "partial free committed the reduced budget");
  check(registry->device_budget() == 3 * bytes && registry->credits().device_bytes == 2 * bytes &&
            freed->retire_calls == 1 && failed->retire_calls == 1,
        "failed reduction lost the old limit or miscounted confirmed frees");
  rejects([&] { Lease hit(registry, key(3), {}); }, "ambiguous free was acquired after budget rollback");
  Lease retry(registry, key(4), std::make_shared<Payload>());
  check(retry.uploader(), "confirmed free did not return credit under the old budget");
  retry.finish_upload(true);
}
} // namespace
int main() {
  try {
    pending_and_leases(); concurrent_single_flight(); semantic_keys();
    lru_and_atomic_admission(); capacity_failure_and_close(); close_publication_race();
    concurrent_budget_pressure(); real_conversion_table();
    resident_ntt_cache_reuse(); resident_ntt_setup_lifetime();
    resident_device_table_owner();
    resident_device_table_leases();
    resident_device_idle_cache();
    device_budget_reduction_and_multiple_eviction();
    device_budget_reduction_with_failed_free();
    std::cout << "HOST PLAN CACHE PASS: " << checks.load()
              << " checks; CPU tables only, no CUDA upload or GPU execution\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "HOST PLAN CACHE FAILED: " << error.what() << '\n'; return 1;
  }
}
