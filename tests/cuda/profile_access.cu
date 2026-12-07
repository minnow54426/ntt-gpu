#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
// Keep the same checked workload for the direct run and both profilers.
static void checked(cudaError_t result) {
  if (result != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
    std::exit(1);
  }
}
__global__ void profile_probe(uint32_t* result, uint32_t count) {
  const auto index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < count) result[index] = index ^ 0x55aa1122U;
}
int main() {
  constexpr uint32_t count = 1U << 22;
  uint32_t* buffer = nullptr;
  checked(cudaMalloc(&buffer, count * sizeof(uint32_t)));
  nvtxRangePushA("ntt-p2-profile-access");
  profile_probe<<<count / 256, 256>>>(buffer, count);
  checked(cudaGetLastError());
  checked(cudaDeviceSynchronize());
  nvtxRangePop();
  std::vector<uint32_t> values(count);
  checked(cudaMemcpy(values.data(), buffer, count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  checked(cudaFree(buffer));
  for (uint32_t index = 0; index < count; ++index)
    if (values[index] != (index ^ 0x55aa1122U)) return 2;
  std::puts("PROFILE_PROBE_EXACT");
}
