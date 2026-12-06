#pragma once

// Fixed-shape fast path for the NAM "A2" WaveNet: the A2 standard (8 channels) and A2 nano (3 channels) models that
// a SlimmableContainer .nam packs as its submodels (what CodexNeuralLoader loads for NAM A2 files).
//
// Shape handled (anything else falls back to the upstream A2 path when built, else the generic WaveNet):
//   - exactly one layer array, mono in / mono out, no condition DSP, no post-stack head
//   - array: input_size 1, condition_size 1, channels C, bottleneck C, C in {3, 8}
//   - every layer: LeakyReLU (0 <= negative_slope <= 1), not gated, no secondary activation, groups 1,
//     layer1x1 active, no head1x1, no FiLM, not slimmable
//   - layer-array head: one output channel, any kernel size up to 64, with or without bias
//   - kernel sizes (up to 32) and dilations are free: the A2 trainer's 23-layer pattern is one instance
//
// The output matches the generic WaveNet to float rounding: each layer's dilated convolution, mixin, activation,
// head accumulation and residual 1x1 run in one pass, SIMD runs across time instead of across channels, head_scale
// is folded into the head convolution, and the dead 1x1 of the last layer is skipped. History lives in small rings
// sized from the dilations, so memory use no longer scales with the host's maximum buffer size.

#include <memory>

#include "../model_config.h"
#include "classic_fast.h" // Isa
#include "json.hpp"

namespace nam
{
namespace wavenet
{
namespace a2_fused
{

using Isa = classic_fast::Isa;

/// \brief Returns true iff `config` (the "config" object of a WaveNet .nam) is a shape this fast path implements.
bool is_a2_shape(const nlohmann::json& config);

/// \brief Builds a ModelConfig that instantiates the fast path.
/// \pre is_a2_shape(config)
std::unique_ptr<ModelConfig> create_a2_fused_config(const nlohmann::json& config, double sampleRate);

/// \brief Enables/disables the fast path for models created after the call (default: enabled).
void set_enabled(bool enabled);
bool is_enabled();

/// \brief Forces an instruction set for models created after the call (default: Isa::Auto).
void set_isa(Isa isa);

} // namespace a2_fused
} // namespace wavenet
} // namespace nam
