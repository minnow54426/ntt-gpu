// Included in ntt_kernels.cu to reuse the exact existing kernels/launch schedule.
// All queued work uses the owned stream; intermediate arrays stay on device.
// Boundary uploads/downloads use owned host staging.
#include <array>
#include <cuda.h>
#include "ntt/resident_conversion.hpp"
#include "ntt/resident_ntt_tables.hpp"
namespace ntt::cuda {
namespace detail {
namespace {
thread_local ResidentNttTableTrace *table_trace = nullptr;
}
ScopedResidentNttTableTrace::ScopedResidentNttTableTrace(ResidentNttTableTrace &trace)
    : previous_(std::exchange(table_trace, &trace)) {}
ScopedResidentNttTableTrace::~ScopedResidentNttTableTrace() { table_trace = previous_; }
} // namespace detail

namespace resident_impl {
using namespace ::ntt::proposal;
namespace transport = ::ntt::resident::detail;
experimental::HostPlanCache &host_ntt_plan_cache() {
  static experimental::HostPlanCache cache;
  return cache;
}

std::optional<uint64_t> current_context_id() {
#if CUDART_VERSION >= 12080
  static const auto get_id = [] {
    void *address = nullptr;
    CHECK_CUDA(cudaGetDriverEntryPointByVersion("cuCtxGetId", &address, 12000,
                                               cudaEnableDefault, nullptr));
    return reinterpret_cast<decltype(&cuCtxGetId)>(address);
  }();
  if (get_id) {
    unsigned long long id = 0;
    if (get_id(nullptr, &id) != CUDA_SUCCESS)
      throw std::runtime_error("resident CUDA context identity unavailable");
    if (id != 0)
      return static_cast<uint64_t>(id);
  }
#endif
  return std::nullopt;
}

std::shared_ptr<DeviceNttRegistry> device_table_registry(Device context) {
  static std::mutex mutex;
  static std::vector<std::pair<Device, std::shared_ptr<DeviceNttRegistry>>> registries;
  std::lock_guard guard(mutex);
  for (const auto &[identity, registry] : registries)
    if (identity == context) return registry;
  std::erase_if(registries, [](const auto &item) {
    const auto &registry = item.second;
    return registry.use_count() == 1 && registry->credits().device_bytes == 0;
  });
  auto registry = std::make_shared<DeviceNttRegistry>(context);
  registries.emplace_back(context, registry);
  return registry;
}
struct Plan {
  uint64_t transform_length, limb_count, contiguous_tile_length, strided_group_length;
  uint32_t threads_per_block = kThreadsPerBlock;
  uint64_t *device_twiddle_powers, *device_inverse_twiddle_powers;
  uint64_t *device_moduli, *device_inverse_transform_lengths;
  uint32_t contiguous_tile_block_count, elementwise_block_count;
};
__global__ void resident_basis_kernel(uint64_t *out, const uint64_t *in, uint64_t n,
                                      uint64_t source_count, uint64_t target_count,
                                      const uint64_t *table) {
  const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n * target_count)
    out[i] = ::ntt::resident::detail::resident_basis_value(in, n, i, source_count, target_count, table);
}
__global__ void resident_correction_kernel(uint64_t *out, const uint64_t *left,
                                           const uint64_t *right, uint64_t n,
                                           uint64_t count, const uint64_t *table) {
  const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n * count)
    out[i] = ::ntt::resident::detail::resident_correction_value(left[i], right[i], i/n, count, table);
}
__global__ void resident_hybrid_mac_kernel(uint64_t *result_b, uint64_t *result_a,
                                          const uint64_t *digit, const uint64_t *key_b,
                                          const uint64_t *key_a, const uint64_t *moduli,
                                          uint64_t dimension, uint64_t tower_count,
                                          bool first_digit) {
  const uint64_t index = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= dimension * tower_count)
    return;
  const auto modulus = moduli[index / dimension];
  const auto value = digit[index];
  ::ntt::resident::detail::hybrid_mac_value(result_b[index], value, key_b[index], modulus, first_digit);
  ::ntt::resident::detail::hybrid_mac_value(result_a[index], value, key_a[index], modulus, first_digit);
}
__global__ void resident_hybrid_rotate_kernel(uint64_t *out_b, uint64_t *out_a,
                                             const uint64_t *extended_b, const uint64_t *extended_a,
                                             const uint64_t *c0, const uint64_t *scales,
                                             const uint64_t *moduli, uint64_t dimension,
                                             uint64_t log_dimension, uint64_t tower_count,
                                             uint64_t active_q, uint32_t automorphism) {
  const uint64_t index = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= dimension * tower_count)
    return;
  const auto tower = index / dimension;
  const auto source = tower * dimension + transport::automorphism_source_index(
      index % dimension, dimension, log_dimension, automorphism);
  out_b[index] = transport::rotated_b_value(extended_b[source], c0, source, tower,
                                           active_q, scales, moduli[tower]);
  out_a[index] = extended_a[source];
}
struct TableRuntime {
  int device;
  cudaStream_t stream;
  std::optional<uint64_t> context_id;

  uint64_t *allocate(size_t bytes) {
    uint64_t *address = nullptr;
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&address), bytes));
    if (detail::table_trace && address) ++detail::table_trace->allocations;
    return address;
  }
  void upload(uint64_t *address, std::span<const uint64_t> source) {
    CHECK_CUDA(cudaMemcpyAsync(address, source.data(), source.size_bytes(),
                               cudaMemcpyHostToDevice, stream));
    if (auto *trace = detail::table_trace) {
      ++trace->copies;
      trace->copy_bytes += source.size_bytes();
    }
  }
  void synchronize() {
    CHECK_CUDA(cudaStreamSynchronize(stream));
    if (detail::table_trace) ++detail::table_trace->completed_uploads;
  }
  bool release(uint64_t *address) noexcept {
    try {
      DeviceGuard guard(device);
      if (context_id && current_context_id() != context_id)
        return false;
      if (cudaFree(address) != cudaSuccess) return false;
      if (detail::table_trace) ++detail::table_trace->frees;
      return true;
    } catch (...) { return false; }
  }
};
using DeviceTables = detail::ResidentNttDeviceTables<TableRuntime>;
using DeviceTableLease = detail::ResidentNttDeviceLease<DeviceTables>;

struct Context : std::enable_shared_from_this<Context> {
  PolynomialLayout base;
  int device;
  cudaStream_t stream = nullptr;
  std::optional<uint64_t> context_id;
  std::optional<DeviceTableLease> shared_tables;
  std::unique_ptr<DeviceTables> private_tables;
  detail::ResidentNttHostTables host;
  std::shared_ptr<Context> setup_lease;
  bool cleanup_failed = false;
  explicit Context(PolynomialLayout p, int ordinal)
      : base(std::move(p)), device(ordinal) {}
  void require_current_context() const {
    require(!context_id || current_context_id() == context_id, "foreign resident CUDA context");
  }
  bool quiesce() noexcept {
    if (!stream) return true;
    try {
      DeviceGuard guard(device);
      require_current_context();
      return cudaStreamSynchronize(stream) == cudaSuccess;
    }
    catch (...) { return false; }
  }
  size_t table_bytes() const {
    return checked_product(checked_product(base.towers.size(),
           2 * (base.parameters->n() + 1) + 2), sizeof(uint64_t));
  }
  void initialize(std::shared_ptr<DeviceNttRegistry> scoped_cache, resident::Limits limits) {
    DeviceGuard guard(device);
    CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    context_id = current_context_id();
    require(!scoped_cache || context_id.has_value(), "cached resident tables require a CUDA context identity");
    const TableRuntime runtime{device, stream, context_id};
    if (context_id) {
      const Device identity{device, *context_id};
      auto key = ntt_plan_key(base, identity, 1);
      if constexpr (!kUseLegacyButterfly)
        key.tables = TableConvention::OpenFheBitReversed;
      auto registry = scoped_cache ? std::move(scoped_cache) : device_table_registry(identity);
      shared_tables.emplace(std::move(registry), std::move(key),
                            std::make_shared<DeviceTables>(runtime));
      if (!shared_tables->uploader()) {
        require(shared_tables->wait_for_upload(std::chrono::seconds(30)),
                "shared resident NTT upload failed or timed out");
        return;
      }
    } else {
      require(table_bytes() <= limits.device_bytes && table_bytes() <= limits.host_bytes,
              "private CUDA plan exceeds resident setup budget");
      private_tables = std::make_unique<DeviceTables>(runtime);
    }
    try {
      detail::initialize_resident_ntt_upload(shared_from_this(), [&] {
        host = detail::ResidentNttHostTables(host_ntt_plan_cache(), base);
        auto &tables = shared_tables ? shared_tables->tables() : *private_tables;
        tables.initialize(host.upload_views());
      });
    } catch (...) {
      if (shared_tables) {
        shared_tables->finish_upload(false);
        if (!setup_lease)
          shared_tables->confirm_upload_drain();
      }
      throw;
    }
    if (shared_tables)
      shared_tables->finish_upload(true);
  }
  void healthy() const {
    if (cleanup_failed) throw std::runtime_error("resident CUDA cleanup failed");
    require_current_context();
  }
  ~Context() noexcept {
    // Reachable only after proven setup/operation quiescence. Unproven contexts
    // retain setup_lease or the runtime's flight lease instead of destructing.
    shared_tables.reset();
    if (private_tables && !private_tables->retire()) cleanup_failed = true;
    try {
      DeviceGuard guard(device);
      require_current_context();
      if (stream && cudaStreamDestroy(stream) != cudaSuccess) cleanup_failed = true;
    } catch (...) {}
  }
  Plan plan(const PolynomialLayout &p) const {
    validate(p);
    require(*p.parameters == *base.parameters && p.active_q <= base.active_q,
            "foreign resident CUDA parameters");
    const auto it = std::find(base.towers.begin(), base.towers.end(), p.towers.front());
    const size_t first = static_cast<size_t>(it - base.towers.begin());
    require(first < base.towers.size() && p.towers.size() <= base.towers.size() - first &&
              std::equal(p.towers.begin(), p.towers.end(), it), "noncontiguous CUDA plan view");
    const uint64_t n = base.parameters->n(), k = p.towers.size(), tile = std::min<uint64_t>(256, n);
    const auto &tables = shared_tables ? shared_tables->tables().addresses() : private_tables->addresses();
    return {n, k, tile, n / 256, kThreadsPerBlock,
            tables[0] + first * (n + 1), tables[1] + first * (n + 1),
            tables[2] + first, tables[3] + first,
            static_cast<uint32_t>(n / tile), static_cast<uint32_t>((n * k + 255) / 256)};
  }
};
struct Buffer final : transport::Buffer {
  std::shared_ptr<Context> context;
  uint64_t *data = nullptr;
  size_t elements;
  Buffer(std::shared_ptr<Context> c, size_t n) : context(std::move(c)), elements(n) {
    DeviceGuard guard(context->device); context->healthy();
    CHECK_CUDA(cudaMalloc(reinterpret_cast<void **>(&data), n * sizeof(uint64_t)));
  }
  ~Buffer() noexcept override {
    try { DeviceGuard guard(context->device); context->require_current_context();
          if (cudaFree(data) != cudaSuccess) context->cleanup_failed = true; }
    catch (...) { context->cleanup_failed = true; }
  }
};
struct Event final : transport::Event {
  std::shared_ptr<Context> context;
  cudaEvent_t event = nullptr;
  bool recorded = false;
  explicit Event(std::shared_ptr<Context> c) : context(std::move(c)) {
    DeviceGuard guard(context->device); context->healthy();
    CHECK_CUDA(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
  }
  ~Event() noexcept override {
    try { DeviceGuard guard(context->device); context->require_current_context();
          if (cudaEventDestroy(event) != cudaSuccess) context->cleanup_failed = true; }
    catch (...) { context->cleanup_failed = true; }
  }
};
class Driver final : public transport::Driver {
  std::shared_ptr<Context> context_;
  const Buffer &buffer(const transport::Buffer &b) const {
    const auto &out = dynamic_cast<const Buffer &>(b);
    require(out.context == context_, "foreign CUDA buffer"); return out;
  }
  Event &event(transport::Event &e) const {
    auto &out = dynamic_cast<Event &>(e);
    require(out.context == context_, "foreign CUDA event"); return out;
  }
public:
  Driver(PolynomialLayout p, int ordinal, std::shared_ptr<DeviceNttRegistry> scoped_cache,
         resident::Limits limits)
      : context_(std::make_shared<Context>(std::move(p), ordinal)) {
    context_->initialize(std::move(scoped_cache), limits);
  }
  int ordinal() const override { return context_->device; }
  const PolynomialLayout &layout() const override { return context_->base; }
  size_t constant_bytes() const override {
    // The registry already reserves shared tables against its own budget.
    return context_->shared_tables ? 0 : context_->table_bytes();
  }
  void check_health() const override { DeviceGuard guard(ordinal()); context_->healthy(); }
  std::unique_ptr<transport::Buffer> allocate(size_t n) override { return std::make_unique<Buffer>(context_, n); }
  std::unique_ptr<transport::Event> make_event() override { return std::make_unique<Event>(context_); }
  void upload(transport::Buffer &out, std::span<const uint64_t> source) override {
    const auto &a = buffer(out); require(a.elements == source.size(), "CUDA upload extent");
    DeviceGuard guard(ordinal()); context_->healthy();
    CHECK_CUDA(cudaMemcpyAsync(a.data, source.data(), source.size_bytes(), cudaMemcpyHostToDevice, context_->stream));
  }
  void copy(transport::Buffer &out, const transport::Buffer &input, size_t offset, size_t n) override {
    const auto &a = buffer(out), &b = buffer(input);
    require(a.elements == n && offset <= b.elements && n <= b.elements - offset, "CUDA copy extent");
    DeviceGuard guard(ordinal()); context_->healthy();
    CHECK_CUDA(cudaMemcpyAsync(a.data, b.data + offset, n * sizeof(uint64_t), cudaMemcpyDeviceToDevice, context_->stream));
  }
  void copy_range(transport::Buffer &out, size_t destination, const transport::Buffer &input,
                   size_t source, size_t n) override {
    const auto &a = buffer(out), &b = buffer(input);
    require(destination <= a.elements && n <= a.elements-destination
              && source <= b.elements && n <= b.elements-source, "CUDA range copy extent");
    DeviceGuard guard(ordinal()); context_->healthy();
    CHECK_CUDA(cudaMemcpyAsync(a.data+destination, b.data+source, n*sizeof(uint64_t),
                               cudaMemcpyDeviceToDevice, context_->stream));
  }
  void transform(transport::Buffer &out, const PolynomialLayout &p, bool inverse) override {
    const auto &a = buffer(out); require(a.elements == bytes(p) / sizeof(uint64_t), "CUDA transform extent");
    auto plan = context_->plan(p); DeviceGuard guard(ordinal()); context_->healthy();
    if (inverse) launch_inverse_transform(plan, a.data, context_->stream);
    else launch_forward_transform(plan, a.data, context_->stream);
  }
  void pointwise(transport::Buffer &out, const transport::Buffer &right, size_t offset,
                 const PolynomialLayout &p) override {
    const auto &a = buffer(out), &b = buffer(right); auto plan = context_->plan(p);
    require(a.elements == bytes(p) / sizeof(uint64_t) && offset <= b.elements &&
              a.elements <= b.elements - offset, "CUDA pointwise extent");
    DeviceGuard guard(ordinal()); context_->healthy();
    pointwise_multiply_kernel<<<plan.elementwise_block_count, kThreadsPerBlock, 0, context_->stream>>>(
        a.data, b.data + offset, plan.device_moduli, plan.transform_length, plan.limb_count);
    CHECK_CUDA(cudaGetLastError());
  }
  void hybrid_mac(transport::Buffer &result_b, transport::Buffer &result_a,
                  const transport::Buffer &digit, const transport::Buffer &key_b,
                  const transport::Buffer &key_a, const PolynomialLayout &layout,
                  bool first_digit) override {
    const auto &b = buffer(result_b), &a = buffer(result_a), &input = buffer(digit);
    const auto &b_key = buffer(key_b), &a_key = buffer(key_a);
    const auto count = bytes(layout) / sizeof(uint64_t);
    require(b.elements == count && a.elements == count && input.elements == count
                && b_key.elements == count && a_key.elements == count,
            "CUDA Hybrid MAC extent");
    const auto plan = context_->plan(layout);
    DeviceGuard guard(ordinal());
    context_->healthy();
    resident_hybrid_mac_kernel<<<plan.elementwise_block_count, kThreadsPerBlock, 0, context_->stream>>>(
        b.data, a.data, input.data, b_key.data, a_key.data, plan.device_moduli,
        plan.transform_length, plan.limb_count, first_digit);
    CHECK_CUDA(cudaGetLastError());
  }
  void hybrid_rotate(transport::Buffer &out_b, transport::Buffer &out_a,
                     const transport::Buffer &extended_b, const transport::Buffer &extended_a,
                     const transport::Buffer &c0, size_t c0_offset, const transport::Buffer &scales,
                     const PolynomialLayout &layout, uint32_t automorphism) override {
    const auto &b = buffer(out_b), &a = buffer(out_a);
    const auto &input_b = buffer(extended_b), &input_a = buffer(extended_a);
    const auto &first = buffer(c0), &table = buffer(scales);
    const auto plan = context_->plan(layout);
    const auto elements = plan.transform_length * plan.limb_count;
    require(b.elements == elements && a.elements == elements &&
                input_b.elements == elements && input_a.elements == elements &&
                c0_offset <= first.elements &&
                layout.active_q * plan.transform_length <= first.elements - c0_offset &&
                table.elements == layout.active_q, "CUDA Hybrid rotation extent");
    DeviceGuard guard(ordinal());
    context_->healthy();
    resident_hybrid_rotate_kernel<<<plan.elementwise_block_count, kThreadsPerBlock, 0, context_->stream>>>(
        b.data, a.data, input_b.data, input_a.data, first.data + c0_offset, table.data, plan.device_moduli,
        plan.transform_length, log2_of_pow2(plan.transform_length), plan.limb_count, layout.active_q,
        automorphism);
    CHECK_CUDA(cudaGetLastError());
  }
  void switch_basis(transport::Buffer &out, const transport::Buffer &input, size_t offset,
                     const transport::Buffer &constants, const PolynomialLayout &source,
                     const PolynomialLayout &target) override {
    const auto &a = buffer(out), &b = buffer(input), &table = buffer(constants);
    (void)context_->plan(source); (void)context_->plan(target);
    const auto n = target.parameters->n(), s = source.towers.size(), t = target.towers.size();
    require(a.elements == n*t && offset <= b.elements && n*s <= b.elements-offset
              && table.elements == 3*s+t+s*t, "CUDA basis extent");
    DeviceGuard guard(ordinal()); context_->healthy();
    resident_basis_kernel<<<static_cast<uint32_t>((a.elements+255)/256), 256, 0, context_->stream>>>(
        a.data, b.data+offset, n, s, t, table.data);
    CHECK_CUDA(cudaGetLastError());
  }
  void correct(transport::Buffer &out, const transport::Buffer &left, size_t left_offset,
                 const transport::Buffer &right, size_t right_offset, const transport::Buffer &constants,
                 const PolynomialLayout &p) override {
    const auto &a = buffer(out), &b = buffer(left), &c = buffer(right), &table = buffer(constants);
    auto plan = context_->plan(p);
    require(a.elements == p.parameters->n()*p.towers.size()
              && left_offset <= b.elements && a.elements <= b.elements-left_offset
              && right_offset <= c.elements && a.elements <= c.elements-right_offset
              && table.elements == 2*p.towers.size(), "CUDA correction extent");
    DeviceGuard guard(ordinal()); context_->healthy();
    resident_correction_kernel<<<plan.elementwise_block_count, 256, 0, context_->stream>>>(
        a.data, b.data+left_offset, c.data+right_offset, plan.transform_length, plan.limb_count, table.data);
    CHECK_CUDA(cudaGetLastError());
  }
  void download(std::span<uint64_t> target, const transport::Buffer &input, size_t offset) override {
    const auto &a = buffer(input);
    require(offset <= a.elements && target.size() <= a.elements - offset, "CUDA download extent");
    DeviceGuard guard(ordinal()); context_->healthy();
    CHECK_CUDA(cudaMemcpyAsync(target.data(), a.data + offset, target.size_bytes(), cudaMemcpyDeviceToHost, context_->stream));
  }
  void record(transport::Event &e) override {
    auto &out = event(e); DeviceGuard guard(ordinal()); context_->healthy();
    CHECK_CUDA(cudaEventRecord(out.event, context_->stream)); out.recorded = true;
  }
  bool ready(transport::Event &e) override {
    auto &out = event(e); require(out.recorded, "unrecorded CUDA event");
    DeviceGuard guard(ordinal()); context_->healthy(); const auto status = cudaEventQuery(out.event);
    if (status == cudaErrorNotReady) return false;
    CHECK_CUDA(status); return true;
  }
  void wait(transport::Event &e) override {
    auto &out = event(e); require(out.recorded, "unrecorded CUDA event");
    DeviceGuard guard(ordinal()); context_->healthy(); CHECK_CUDA(cudaEventSynchronize(out.event));
  }
  bool quiesce() noexcept override { return context_->quiesce(); }
};
} // namespace resident_impl
} // namespace ntt::cuda

namespace ntt::cuda::resident_impl {
resident::Session make_session(const PolynomialLayout &p, int device, resident::Limits limits,
                               std::shared_ptr<DeviceNttRegistry> cache = {}) {
  proposal::validate(p);
  proposal::require(p.domain == proposal::Domain::Coefficient && p.order == proposal::Order::Natural &&
                    p.parameters->n() <= 65536 && p.towers.size() <= 65535 && device >= 0 && limits.operations,
                    "unsupported resident CUDA session");
  proposal::require(limits.device_bytes && limits.host_bytes, "empty CUDA workspace budget");
  return resident::Session(std::make_shared<Driver>(p, device, std::move(cache), limits), limits);
}
} // namespace ntt::cuda::resident_impl

namespace ntt::cuda::detail {
std::shared_ptr<proposal::DeviceNttRegistry> make_resident_ntt_cache(
    int device, size_t device_bytes, size_t staging_bytes) {
  proposal::require(device >= 0, "invalid resident NTT cache device");
  DeviceGuard guard(device);
  CHECK_CUDA(cudaFree(nullptr));
  const auto context_id = resident_impl::current_context_id();
  proposal::require(context_id.has_value(), "cached resident tables require a CUDA context identity");
  return std::make_shared<proposal::DeviceNttRegistry>(proposal::Device{device, *context_id},
      device_bytes, staging_bytes, [](const std::shared_ptr<void> &payload) noexcept {
        return std::static_pointer_cast<resident_impl::DeviceTables>(payload)->retire();
      });
}

resident::Session make_cached_resident_session(const proposal::PolynomialLayout &layout, int device,
                                               std::shared_ptr<proposal::DeviceNttRegistry> cache) {
  proposal::require(bool(cache), "missing resident NTT cache");
  return resident_impl::make_session(layout, device, {}, std::move(cache));
}
} // namespace ntt::cuda::detail

namespace ntt::resident {
Session make_cuda_session(const PolynomialLayout &p, int device, Limits limits) {
  return cuda::resident_impl::make_session(p, device, limits);
}
} // namespace ntt::resident
