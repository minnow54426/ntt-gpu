#pragma once

#include "ntt/cuda_validation.hpp"
#include "ntt/transform_stage.hpp"
#include <array>

namespace ntt::cuda::detail {
inline void fill_ntt_plan_tower(std::array<std::span<uint64_t>, 4> views,
                                size_t dimension, size_t index,
                                uint64_t modulus, uint64_t root) {
  ::ntt::detail::validate_dimension(dimension);
  const auto stride = dimension + 1;
  auto [forward, inverse, moduli, inverse_lengths] = views;
  if (index >= moduli.size() || index >= inverse_lengths.size() ||
      index >= forward.size() / stride || index >= inverse.size() / stride)
    throw std::invalid_argument("CUDA tower index exceeds table storage");
  fill_transform_twiddles(forward.subspan(index * stride, stride), root, modulus);
  fill_transform_twiddles(inverse.subspan(index * stride, stride),
                          inv_mod(root, modulus), modulus);
  moduli[index] = modulus;
  inverse_lengths[index] = inv_mod(dimension, modulus);
}

// Host payload for CUDA setup. Callers validate N and (q, psi) before packing.
class NttPlanTables {
  size_t stride_ = 0;

public:
  std::vector<uint64_t> forward_twiddles, inverse_twiddles;
  std::vector<uint64_t> moduli, inverse_lengths;

  NttPlanTables() = default;
  NttPlanTables(size_t dimension, size_t tower_count)
      : stride_(dimension + 1),
        forward_twiddles(table_size(tower_count)), inverse_twiddles(forward_twiddles.size()),
        moduli(tower_count), inverse_lengths(tower_count) {}

  void set_tower(size_t index, uint64_t modulus, uint64_t root) {
    fill_ntt_plan_tower({forward_twiddles, inverse_twiddles, moduli, inverse_lengths},
                        stride_ - 1, index, modulus, root);
  }

  std::array<std::span<const uint64_t>, 4> upload_views() const {
    return {forward_twiddles, inverse_twiddles, moduli, inverse_lengths};
  }

private:
  size_t table_size(size_t tower_count) const {
    ::ntt::detail::validate_dimension(stride_ - 1);
    if (tower_count > std::numeric_limits<size_t>::max() / stride_)
      throw std::length_error("CUDA table element count overflow");
    const auto elements = tower_count * stride_;
    checked_bytes(elements);
    return elements;
  }
};
} // namespace ntt::cuda::detail
