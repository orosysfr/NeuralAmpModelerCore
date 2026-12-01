#pragma once

// Fixed-shape fast path for the "classic" (A1-era) NAM WaveNet: the standard / lite / feather / nano
// trainer presets, which is also the shape of every GENOME virtual amplifier capture.
//
// Shape handled (anything else falls back to the generic nam::wavenet::WaveNet):
//   - exactly two layer arrays, mono in / mono out, no condition DSP, no post-stack head
//   - every layer: kernel_size 3, Tanh, not gated, bottleneck == channels, groups 1,
//     layer1x1 active, no head1x1, no FiLM, not slimmable
//   - array 0: input_size 1, condition_size 1, channels C0, head_size C1
//   - array 1: input_size C0, condition_size 1, channels C1, head_size 1
//   - (C0, C1) in {(16, 8), (12, 6), (8, 4), (4, 2)}; dilations are free
//   - fast tanh must be enabled (GENOME always enables it), since that is what the generic path would run
//
// The output matches the generic WaveNet to float rounding: the per-layer convolutions, mixin, activation,
// residual and head are fused into one pass per layer, SIMD runs across time instead of across channels,
// the two head rechannels and head_scale are folded into one per-layer projection, and the dead 1x1 of the
// last layer is skipped. History lives in small power-of-two rings sized from the dilations, so memory use
// no longer scales with the host's maximum buffer size.

#include <memory>

#include "../model_config.h"
#include "json.hpp"

namespace nam
{
namespace wavenet
{
namespace classic_fast
{

/// \brief Instruction set used by models created after the call (testing / benchmarking aid).
enum class Isa
{
  Auto, ///< Best available: AVX2+FMA (x64 MSVC, runtime-checked), else SSE / NEON, else scalar
  Scalar,
  Simd4, ///< SSE on x86, NEON on AArch64 (scalar elsewhere)
  Avx2 ///< Falls back to Simd4 when the CPU or compiler can't run it
};

/// \brief Returns true iff `config` (the "config" object of a WaveNet .nam) is a shape this fast path implements.
bool is_classic_shape(const nlohmann::json& config);

/// \brief Builds a ModelConfig that instantiates the fast path.
/// \pre is_classic_shape(config)
std::unique_ptr<ModelConfig> create_classic_fast_config(const nlohmann::json& config, double sampleRate);

/// \brief Enables/disables the fast path for models created after the call (default: enabled).
void set_enabled(bool enabled);
bool is_enabled();

/// \brief Forces an instruction set for models created after the call (default: Isa::Auto).
void set_isa(Isa isa);

} // namespace classic_fast
} // namespace wavenet
} // namespace nam
