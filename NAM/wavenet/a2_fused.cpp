#include "a2_fused.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "../dsp.h"

#include "fast_simd.h"

namespace nam
{
namespace wavenet
{
namespace a2_fused
{
namespace
{

using namespace fast_simd;

std::atomic<bool> g_enabled{true};
std::atomic<int> g_isa{static_cast<int>(Isa::Auto)};

// Frames per internal pass. Every per-layer buffer is sized from this (not from the host's max buffer size), so
// the working set stays in L1/L2 whatever block size the host uses.
constexpr int kChunk = 128;
// Minimum ring length in frames. Rings shorter than this wrap almost every chunk, and each wrap costs a copy of the
// chunk per channel row.
constexpr int kMinRing = 4 * kChunk;
// Largest layer / head kernel the detector admits (sizes the per-layer tap offset tables on the stack).
constexpr int kMaxKernel = 32;
constexpr int kMaxHeadKernel = 64;
constexpr int kMaxDilation = 1 << 16;

// -----------------------------------------------------------------------------------------------------------------
// Packed per-layer weights, in units of one weight (R floats each, R = replication of the instruction set).
// The kernel-size dependent convolution goes last so every other offset is a compile-time constant.
// -----------------------------------------------------------------------------------------------------------------
template <int C>
struct LayerOffsets
{
  static constexpr int bias = 0; // [o]
  static constexpr int mixin = bias + C; // [o]
  static constexpr int slope = mixin + C; // LeakyReLU negative slope
  static constexpr int l1x1 = slope + 1; // [input j][output o]
  static constexpr int l1x1_bias = l1x1 + C * C; // [o]
  static constexpr int conv = l1x1_bias + C; // [tap k][input j][output o]
  static constexpr int total(const int kernel_size) { return conv + kernel_size * C * C; }
};

// Output channels per pass (G) and SIMD tiles per pass (NT). The (tap, input) reduction issues NT input loads and G
// weight broadcasts for NT * G FMAs, so wider tiles cut the load traffic as long as accumulators + operands still
// fit the 16 vector registers of SSE / AVX:
//   - 8 channels: two passes of 4 outputs over 2 tiles (6 loads per 8 FMAs instead of 9 for one 8-output pass).
//   - 3 channels: one pass of 3 outputs over 3 tiles (9 independent FMA chains, enough to hide the FMA latency).
template <int C>
struct Grouping
{
  static constexpr int G = C == 8 ? 4 : C;
  static constexpr int NT = C == 8 ? 2 : 3;
};
// NEON (32 vector registers, 4 FMA pipes of latency 4 on Apple M1) wants ~16 independent accumulators or more:
//   - 8 channels: one pass of all 8 outputs over 2 tiles (16 chains; M1: 49x -> 74x real time at 128 frames).
//   - 3 channels: one pass over 8 tiles (24 chains; M1: 336x -> 386x).
template <int C>
struct NeonGrouping
{
  static constexpr int G = C;
  static constexpr int NT = C == 8 ? 2 : 8;
};
template <class V, int C>
using GroupingFor = std::conditional_t<use_neon_lanes<V>, NeonGrouping<C>, Grouping<C>>;

// z[t * C + o] = leaky(a[t, o]); the group's head rows (head + o * hs, at the tile's frames) get z (first layer) or
// accumulate it (every other layer). z and head are already offset to the group's first channel.
template <class V, int G, int C, bool First, int... I>
NAM_CF_INLINE void k_act_head(typename V::T* z, const typename V::T* a, const typename V::T slope, float* head,
                              const int hs, std::integer_sequence<int, I...>)
{
  ((z[(I / G) * C + I % G] = V::leaky(a[I], slope)), ...);
  if constexpr (First)
    (V::storeu(head + (I % G) * hs + (I / G) * V::W, z[(I / G) * C + I % G]), ...);
  else
    (V::storeu(head + (I % G) * hs + (I / G) * V::W,
               V::add(V::loadu(head + (I % G) * hs + (I / G) * V::W), z[(I / G) * C + I % G])),
     ...);
}

// NT SIMD tiles (NT * V::W consecutive frames starting at f) of one layer:
//   z     = leaky(bias + mixin * cond + sum_{k,j} W[k][j] * x_j[t - (K - 1 - k) * dilation])
//   head += z                               (head = z for the first layer)
//   out   = x[t] + l1x1_bias + L1x1 * z      (skipped for the last layer, whose residual output is dead)
// History rows are channel-major (row j of the input at hist + j * hs), so SIMD lanes run across time.
// taps[k * C + j] is the offset of input row j at tap k for frame 0.
//
// As in classic_fast, the (tap, input) reduction stays a runtime loop whose body gives every output accumulator one
// independent FMA: unrolling it too lets MSVC serialize each output's reduction into one long dependency chain.
template <class V, int R, int C, int NT, bool First, bool HasOut>
NAM_CF_INLINE void layer_tile(const float* w, const int num_taps, const float* hist, const int* taps, const int hs,
                              const float* cond, float* head, const int hds, float* out, const int os, const int f)
{
  using T = typename V::T;
  using O = LayerOffsets<C>;
  constexpr int G = GroupingFor<V, C>::G;

  T cn[NT];
  k_load<V>(cn, cond + f, Seq<NT>{});
  const T slope = V::bcast(w + O::slope * R);
  T z[NT * C];
  for (int o0 = 0; o0 < C; o0 += G)
  {
    T a[NT * G];
    k_init<V, R, G>(a, w + (O::mixin + o0) * R, w + (O::bias + o0) * R, cn, Seq<NT * G>{});
    const float* wi = w + (O::conv + o0) * R;
    for (int i = 0; i < num_taps; i++, wi += C * R)
    {
      T x[NT];
      k_load<V>(x, hist + taps[i] + f, Seq<NT>{});
      k_fma<V, R, G>(a, wi, x, Seq<NT * G>{});
    }
    k_act_head<V, G, C, First>(z + o0, a, slope, head + o0 * hds + f, hds, Seq<NT * G>{});
  }

  if constexpr (HasOut)
  {
    const float* x0 = hist + taps[num_taps - C] + f; // newest tap: the residual input
    for (int o0 = 0; o0 < C; o0 += G)
    {
      T r[NT * G];
      k_resid<V, R, G>(r, x0 + o0 * hs, hs, w + (O::l1x1_bias + o0) * R, Seq<NT * G>{});
      const float* wj = w + (O::l1x1 + o0) * R;
      for (int j = 0; j < C; j++, wj += C * R)
        k_fma_z<V, R, G, C>(r, wj, z + j, Seq<NT * G>{});
      k_store_rows<V, G>(out + o0 * os + f, os, r, Seq<NT * G>{});
    }
  }
}

template <class V, int R, int C, int NT, bool First, bool HasOut>
int layer_tiles(const float* w, const int num_taps, const float* hist, const int* taps, const int hs, const float* cond,
                float* head, const int hds, float* out, const int os, int f, const int n)
{
  if constexpr (NT > 1)
  {
    for (; f + NT * V::W <= n; f += NT * V::W)
      layer_tile<V, R, C, NT, First, HasOut>(w, num_taps, hist, taps, hs, cond, head, hds, out, os, f);
  }
  for (; f + V::W <= n; f += V::W)
    layer_tile<V, R, C, 1, First, HasOut>(w, num_taps, hist, taps, hs, cond, head, hds, out, os, f);
  return f;
}

// y[t] = bias + sum_i w[i] * hist[taps[i] + t] over NT tiles (head_scale already folded into w and bias).
template <class V, int R, int NT>
NAM_CF_INLINE void head_tile(const float* w, const float* bias, const int num_taps, const float* hist, const int* taps,
                             float* y, const int f)
{
  using T = typename V::T;
  T acc[NT];
  for (int t = 0; t < NT; t++)
    acc[t] = V::bcast(bias);
  for (int i = 0; i < num_taps; i++)
  {
    T x[NT];
    k_load<V>(x, hist + taps[i] + f, Seq<NT>{});
    const T wi = V::bcast(w + i * R);
    for (int t = 0; t < NT; t++)
      acc[t] = V::fma(wi, x[t], acc[t]);
  }
  k_store<V>(y + f, acc, Seq<NT>{});
}

template <class V, int R>
int head_tiles(const float* w, const float* bias, const int num_taps, const float* hist, const int* taps, float* y,
               int f, const int n)
{
  // Four independent accumulation chains hide the FMA latency of the long (tap, channel) reduction.
  constexpr int NT = V::W > 1 ? 4 : 1;
  if constexpr (NT > 1)
  {
    for (; f + NT * V::W <= n; f += NT * V::W)
      head_tile<V, R, NT>(w, bias, num_taps, hist, taps, y, f);
  }
  for (; f + V::W <= n; f += V::W)
    head_tile<V, R, 1>(w, bias, num_taps, hist, taps, y, f);
  return f;
}

// row c of dst (stride ds) = m[c] * src, for C rows.
template <class V, int R, int C>
int rechannel_tiles(const float* m, const float* src, float* dst, const int ds, int f, const int n)
{
  using T = typename V::T;
  for (; f + V::W <= n; f += V::W)
  {
    const T x = V::loadu(src + f);
    for (int c = 0; c < C; c++)
      V::storeu(dst + c * ds + f, V::mul(V::bcast(m + c * R), x));
  }
  return f;
}

class WeightReader
{
public:
  explicit WeightReader(const std::vector<float>& w)
  : _it(w.begin())
  , _end(w.end())
  {
  }
  float take()
  {
    if (_it == _end)
      throw std::runtime_error("WaveNet (A2 fast path): weight stream exhausted");
    return *_it++;
  }
  bool done() const { return _it == _end; }
  long remaining() const { return static_cast<long>(_end - _it); }

private:
  std::vector<float>::const_iterator _it, _end;
};

// -----------------------------------------------------------------------------------------------------------------
// Shape
// -----------------------------------------------------------------------------------------------------------------
struct A2Shape
{
  int channels = 0;
  std::vector<int> kernel_sizes;
  std::vector<int> dilations;
  std::vector<float> slopes;
  int head_kernel_size = 1;
  bool head_bias = false;
};

// -----------------------------------------------------------------------------------------------------------------
// The model
// -----------------------------------------------------------------------------------------------------------------
template <int C>
class A2FusedModel final : public DSP
{
public:
  A2FusedModel(const A2Shape& shape, const std::vector<float>& weights, const double expected_sample_rate,
               const Isa isa)
  : DSP(1, 1, expected_sample_rate)
  , _isa(isa)
  , _rep(weight_replication(isa))
  {
    using O = LayerOffsets<C>;
    const size_t num_layers = shape.dilations.size();

    // Raw weights, in the generic loaders' order: LayerArray::set_weights_ -> rechannel (Conv1x1 1 -> C, no bias),
    // then per layer Conv1D (C -> C, K taps, bias) / input mixin (Conv1x1 1 -> C, no bias) / layer1x1 (Conv1x1
    // C -> C, bias), then the head Conv1D (C -> 1, Kh taps, optional bias), then WaveNet::set_weights_'s head_scale.
    WeightReader r(weights);
    std::vector<float> rechannel(C);
    for (auto& v : rechannel)
      v = r.take();
    struct RawLayer
    {
      std::vector<float> conv; // [k][j][o]
      std::vector<float> bias, mixin, l1x1 /* [j][o] */, l1x1_bias;
    };
    std::vector<RawLayer> raw(num_layers);
    for (size_t l = 0; l < num_layers; l++)
    {
      RawLayer& L = raw[l];
      const int K = shape.kernel_sizes[l];
      L.conv.resize(static_cast<size_t>(K) * C * C);
      for (int o = 0; o < C; o++)
        for (int j = 0; j < C; j++)
          for (int k = 0; k < K; k++)
            L.conv[static_cast<size_t>((k * C + j) * C + o)] = r.take();
      L.bias.resize(C);
      for (auto& v : L.bias)
        v = r.take();
      L.mixin.resize(C); // condition_size == 1
      for (auto& v : L.mixin)
        v = r.take();
      L.l1x1.resize(static_cast<size_t>(C) * C);
      for (int o = 0; o < C; o++)
        for (int j = 0; j < C; j++)
          L.l1x1[static_cast<size_t>(j * C + o)] = r.take();
      L.l1x1_bias.resize(C);
      for (auto& v : L.l1x1_bias)
        v = r.take();
    }
    const int Kh = shape.head_kernel_size;
    std::vector<float> head(static_cast<size_t>(Kh) * C); // [k][c]
    for (int c = 0; c < C; c++)
      for (int k = 0; k < Kh; k++)
        head[static_cast<size_t>(k * C + c)] = r.take();
    const float head_bias = shape.head_bias ? r.take() : 0.0f;
    const float head_scale = r.take(); // WaveNet::set_weights_ overrides the JSON head_scale with this
    if (!r.done())
      throw std::runtime_error("WaveNet (A2 fast path): " + std::to_string(r.remaining())
                               + " unused weights in the stream");

    // Pack: [rechannel C][head bias 1][head Kh*C][layers...], each weight _rep times.
    size_t total = static_cast<size_t>(C) + 1 + head.size();
    for (size_t l = 0; l < num_layers; l++)
      total += static_cast<size_t>(O::total(shape.kernel_sizes[l]));
    _weights.assign(total * static_cast<size_t>(_rep));
    float* wp = _weights.data();
    auto put = [&](const double v) {
      for (int k = 0; k < _rep; k++)
        *wp++ = static_cast<float>(v);
    };
    for (const float v : rechannel)
      put(v);
    _head_bias_w = static_cast<size_t>(wp - _weights.data());
    put(static_cast<double>(head_scale) * head_bias);
    _head_w = static_cast<size_t>(wp - _weights.data());
    for (const float v : head)
      put(static_cast<double>(head_scale) * v);
    _layers.resize(num_layers);
    for (size_t l = 0; l < num_layers; l++)
    {
      Ring& L = _layers[l];
      L.weights = static_cast<size_t>(wp - _weights.data());
      L.kernel_size = shape.kernel_sizes[l];
      L.dilation = shape.dilations[l];
      const RawLayer& R = raw[l];
      for (const float v : R.bias)
        put(v);
      for (const float v : R.mixin)
        put(v);
      put(shape.slopes[l]);
      for (const float v : R.l1x1)
        put(v);
      for (const float v : R.l1x1_bias)
        put(v);
      for (const float v : R.conv)
        put(v);
    }
    _head.kernel_size = Kh;
    _head.dilation = 1;

    // History rings: each keeps (kernel-1)*dilation past frames plus one chunk, plus a one-chunk mirror of the
    // ring's start past its end so every tap window [start, start + n) is contiguous.
    size_t hist_total = 0;
    auto size_ring = [&](Ring& L) {
      L.size = std::max((L.kernel_size - 1) * L.dilation + kChunk, kMinRing);
      L.stride = round_up(L.size + kChunk, kAlignFloats);
      L.hist = hist_total;
      hist_total += static_cast<size_t>(L.stride) * C;
    };
    for (auto& L : _layers)
      size_ring(L);
    size_ring(_head);
    _history.assign(hist_total);

    _cond.assign(kChunk);
    _y.assign(kChunk);

    // Same as WaveNet::_PrewarmSamples: 1 + the layer array's receptive field.
    int prewarm = 1 + (Kh - 1);
    for (const auto& L : _layers)
      prewarm += (L.kernel_size - 1) * L.dilation;
    _prewarm_samples = prewarm;
  }

  void process(NAM_SAMPLE** input, NAM_SAMPLE** output, const int num_frames) override
  {
    const NAM_SAMPLE* in = input[0];
    NAM_SAMPLE* out = output[0];
    for (int pos = 0; pos < num_frames;)
    {
      const int n = std::min(kChunk, num_frames - pos);
      float* cond = _cond.data();
      for (int f = 0; f < n; f++)
        cond[f] = static_cast<float>(in[pos + f]);
      switch (_isa)
      {
#if defined(NAM_CF_AVX2)
        case Isa::Avx2: process_chunk<VAvx2, 1>(n); break;
#endif
#if defined(NAM_CF_SIMD4)
        case Isa::Simd4: process_chunk<VSimd4, kSimd4Rep>(n); break;
#endif
        default: process_chunk<VScalar, 1>(n); break;
      }
      const float* y = _y.data();
      for (int f = 0; f < n; f++)
        out[pos + f] = static_cast<NAM_SAMPLE>(y[f]);
      pos += n;
    }
  }

  int GetPrewarmSamples() override { return _prewarm_samples; }

protected:
  void SetMaxBufferSize(const int maxBufferSize) override
  {
    // Nothing here depends on the host block size: just restart from silence like the generic WaveNet does.
    DSP::SetMaxBufferSize(maxBufferSize);
    std::fill(_history.data(), _history.data() + _history.size(), 0.0f);
    for (auto& L : _layers)
      L.wp = 0;
    _head.wp = 0;
  }

private:
  struct Ring
  {
    int kernel_size = 1;
    int dilation = 1;
    int size = 0; // ring length in frames
    int stride = 0; // row stride in floats (>= size + kChunk)
    int wp = 0; // write position of the next chunk, in [0, size)
    size_t hist = 0; // offset of row 0 in _history
    size_t weights = 0; // offset of the packed layer weights in _weights (layers only)
  };

  float* rows(const Ring& L) { return _history.data() + L.hist; }

  // Makes the n frames just written at [wp, wp + n) (possibly running into the mirror area) consistent:
  // the canonical ring [0, size) and the mirror [size, size + kChunk) of its first kChunk frames.
  void commit(const Ring& L, const int n)
  {
    const int end = L.wp + n;
    float* base = rows(L);
    for (int c = 0; c < C; c++)
    {
      float* row = base + static_cast<size_t>(c) * L.stride;
      if (end > L.size)
        std::memcpy(row, row + L.size, static_cast<size_t>(end - L.size) * sizeof(float));
      if (L.wp < kChunk)
      {
        const int stop = std::min(std::min(end, L.size), kChunk);
        if (stop > L.wp)
          std::memcpy(row + L.size + L.wp, row + L.wp, static_cast<size_t>(stop - L.wp) * sizeof(float));
      }
    }
  }

  static void advance(Ring& L, const int n)
  {
    L.wp += n;
    if (L.wp >= L.size)
      L.wp -= L.size;
  }

  // Offset of row j at tap k (lookback (K - 1 - k) * dilation) for this chunk's first frame. Returns K * C.
  static int tap_offsets(const Ring& L, int* taps)
  {
    const int K = L.kernel_size;
    for (int k = 0; k < K; k++)
    {
      int s = L.wp - (K - 1 - k) * L.dilation;
      if (s < 0)
        s += L.size;
      for (int j = 0; j < C; j++)
        taps[k * C + j] = s + j * L.stride;
    }
    return K * C;
  }

  template <class V, int R, bool First, bool HasOut>
  void run_layer(const Ring& L, float* out, const int os, const int n)
  {
    constexpr int NT = GroupingFor<V, C>::NT;
    int taps[kMaxKernel * C];
    const int num_taps = tap_offsets(L, taps);
    const float* hist = rows(L);
    const float* w = _weights.data() + L.weights;
    float* head = rows(_head) + _head.wp;
    const int hds = _head.stride;
    const int f = layer_tiles<V, R, C, NT, First, HasOut>(w, num_taps, hist, taps, L.stride, _cond.data(), head, hds,
                                                          out, os, 0, n);
    V::finish();
    if (f < n)
      layer_tiles<typename Tail<V>::type, R, C, 1, First, HasOut>(w, num_taps, hist, taps, L.stride, _cond.data(), head, hds, out,
                                                   os, f, n);
  }

  template <class V, int R>
  void process_chunk(const int n)
  {
    const float* w = _weights.data();

    // Input: 1 -> C rechannel of the input, written straight into layer 0's ring.
    {
      Ring& L = _layers.front();
      float* dst = rows(L) + L.wp;
      const int f = rechannel_tiles<V, R, C>(w, _cond.data(), dst, L.stride, 0, n);
      V::finish();
      if (f < n)
        rechannel_tiles<typename Tail<V>::type, R, C>(w, _cond.data(), dst, L.stride, f, n);
    }

    const size_t num_layers = _layers.size();
    for (size_t l = 0; l < num_layers; l++)
    {
      Ring& L = _layers[l];
      commit(L, n);
      if (l + 1 < num_layers)
      {
        Ring& next = _layers[l + 1];
        float* out = rows(next) + next.wp;
        if (l == 0)
          run_layer<V, R, true, true>(L, out, next.stride, n);
        else
          run_layer<V, R, false, true>(L, out, next.stride, n);
      }
      else if (l == 0)
        run_layer<V, R, true, false>(L, nullptr, 0, n);
      else
        run_layer<V, R, false, false>(L, nullptr, 0, n); // its residual output feeds nothing
      advance(L, n);
    }

    // Head: Kh-tap convolution of the summed activations.
    commit(_head, n);
    {
      int taps[kMaxHeadKernel * C];
      const int num_taps = tap_offsets(_head, taps);
      const float* hist = rows(_head);
      const int f = head_tiles<V, R>(w + _head_w, w + _head_bias_w, num_taps, hist, taps, _y.data(), 0, n);
      V::finish();
      if (f < n)
        head_tiles<typename Tail<V>::type, R>(w + _head_w, w + _head_bias_w, num_taps, hist, taps, _y.data(), f, n);
    }
    advance(_head, n);
  }

  const Isa _isa;
  const int _rep;
  std::vector<Ring> _layers;
  Ring _head;
  size_t _head_w = 0; // offset of the packed head weights [k][c] (head_scale folded in)
  size_t _head_bias_w = 0; // offset of the packed head bias (head_scale folded in)
  AlignedFloats _weights;
  AlignedFloats _history;
  AlignedFloats _cond, _y;
  int _prewarm_samples = 0;
};

// -----------------------------------------------------------------------------------------------------------------
// Shape detection
// -----------------------------------------------------------------------------------------------------------------
bool is_int(const nlohmann::json& j, const int v)
{
  return j.is_number_integer() && j.get<long long>() == v;
}

bool int_in(const nlohmann::json& j, const int lo, const int hi, int* out)
{
  if (!j.is_number_integer())
    return false;
  const long long v = j.get<long long>();
  if (v < lo || v > hi)
    return false;
  *out = static_cast<int>(v);
  return true;
}

// LeakyReLU as a string or {"type": "LeakyReLU", "negative_slope": s}, with the generic default slope of 0.01.
// Only 0 <= s <= 1, where max(x, s * x) is the same select as the generic activation.
bool parse_leaky(const nlohmann::json& a, float* slope)
{
  if (a.is_string())
  {
    if (a.get<std::string>() != "LeakyReLU")
      return false;
    *slope = 0.01f;
    return true;
  }
  if (!a.is_object() || !a.contains("type") || !a["type"].is_string() || a["type"].get<std::string>() != "LeakyReLU")
    return false;
  for (auto it = a.begin(); it != a.end(); ++it)
  {
    if (it.key() != "type" && it.key() != "negative_slope")
      return false;
  }
  float s = 0.01f;
  if (a.contains("negative_slope"))
  {
    if (!a["negative_slope"].is_number())
      return false;
    s = a["negative_slope"].get<float>();
  }
  if (!(s >= 0.0f && s <= 1.0f))
    return false;
  *slope = s;
  return true;
}

// An optional feature block that must be off: absent, null, false, or an object whose "active" is false.
bool inactive(const nlohmann::json& l, const char* key)
{
  if (!l.contains(key))
    return true;
  const auto& v = l[key];
  if (v.is_null())
    return true;
  if (v.is_boolean())
    return !v.get<bool>();
  if (v.is_object())
    return v.contains("active") && v["active"].is_boolean() && !v["active"].get<bool>();
  return false;
}

bool all_of_json(const nlohmann::json& j, const size_t n, bool (*pred)(const nlohmann::json&))
{
  if (!j.is_array())
    return pred(j);
  return j.size() == n && std::all_of(j.begin(), j.end(), pred);
}

bool parse_array(const nlohmann::json& l, A2Shape* s)
{
  static const char* const kAllowed[] = {"input_size", "condition_size", "head", "head_size", "head_bias", "channels",
                                         "bottleneck", "kernel_size", "kernel_sizes", "dilations", "activation",
                                         "gated", "gating_mode", "secondary_activation", "groups_input",
                                         "groups_input_mixin", "layer1x1", "head1x1", "slimmable", "conv_pre_film",
                                         "conv_post_film", "input_mixin_pre_film", "input_mixin_post_film",
                                         "activation_pre_film", "activation_post_film", "layer1x1_post_film",
                                         "head1x1_post_film"};
  if (!l.is_object())
    return false;
  for (auto it = l.begin(); it != l.end(); ++it)
  {
    if (std::none_of(std::begin(kAllowed), std::end(kAllowed), [&](const char* k) { return it.key() == k; }))
      return false; // anything newer: generic path
  }
  if (!is_int(l.value("input_size", nlohmann::json()), 1) || !is_int(l.value("condition_size", nlohmann::json()), 1))
    return false;
  if (!l.contains("channels") || !l["channels"].is_number_integer())
    return false;
  s->channels = l["channels"].get<int>();
  if (s->channels != 3 && s->channels != 8)
    return false;
  if (l.contains("bottleneck") && !is_int(l["bottleneck"], s->channels))
    return false;

  if (!l.contains("dilations") || !l["dilations"].is_array() || l["dilations"].empty())
    return false;
  for (const auto& d : l["dilations"])
  {
    int v = 0;
    if (!int_in(d, 1, kMaxDilation, &v))
      return false;
    s->dilations.push_back(v);
  }
  const size_t num_layers = s->dilations.size();

  if (l.contains("kernel_size") == l.contains("kernel_sizes"))
    return false;
  if (l.contains("kernel_size"))
  {
    int k = 0;
    if (!int_in(l["kernel_size"], 1, kMaxKernel, &k))
      return false;
    s->kernel_sizes.assign(num_layers, k);
  }
  else
  {
    const auto& ks = l["kernel_sizes"];
    if (!ks.is_array() || ks.size() != num_layers)
      return false;
    for (const auto& k : ks)
    {
      int v = 0;
      if (!int_in(k, 1, kMaxKernel, &v))
        return false;
      s->kernel_sizes.push_back(v);
    }
  }

  if (!l.contains("activation"))
    return false;
  const auto& act = l["activation"];
  if (act.is_array())
  {
    if (act.size() != num_layers)
      return false;
    for (const auto& a : act)
    {
      float slope = 0.0f;
      if (!parse_leaky(a, &slope))
        return false;
      s->slopes.push_back(slope);
    }
  }
  else
  {
    float slope = 0.0f;
    if (!parse_leaky(act, &slope))
      return false;
    s->slopes.assign(num_layers, slope);
  }

  if (l.contains("gating_mode"))
  {
    auto none = [](const nlohmann::json& m) { return m.is_string() && m.get<std::string>() == "none"; };
    if (!all_of_json(l["gating_mode"], num_layers, none))
      return false;
  }
  else if (l.contains("gated") && !(l["gated"].is_boolean() && !l["gated"].get<bool>()))
    return false;
  if (l.contains("secondary_activation"))
  {
    auto null = [](const nlohmann::json& m) { return m.is_null(); };
    if (!all_of_json(l["secondary_activation"], num_layers, null))
      return false;
  }
  if ((l.contains("groups_input") && !is_int(l["groups_input"], 1))
      || (l.contains("groups_input_mixin") && !is_int(l["groups_input_mixin"], 1)))
    return false;
  if (!l.contains("layer1x1"))
    return false;
  {
    const auto& c = l["layer1x1"];
    if (!c.is_object() || !c.contains("active") || !c["active"].is_boolean() || !c["active"].get<bool>()
        || (c.contains("groups") && !is_int(c["groups"], 1)))
      return false;
  }
  for (const char* key : {"head1x1", "slimmable", "conv_pre_film", "conv_post_film", "input_mixin_pre_film",
                          "input_mixin_post_film", "activation_pre_film", "activation_post_film", "layer1x1_post_film",
                          "head1x1_post_film"})
  {
    if (!inactive(l, key))
      return false;
  }

  if (l.contains("head") && !l["head"].is_null())
  {
    const auto& h = l["head"];
    if (!h.is_object() || !is_int(h.value("out_channels", nlohmann::json()), 1) || !h.contains("bias")
        || !h["bias"].is_boolean() || !int_in(h.value("kernel_size", nlohmann::json()), 1, kMaxHeadKernel,
                                              &s->head_kernel_size))
      return false;
    s->head_bias = h["bias"].get<bool>();
  }
  else
  {
    // Legacy head_size / head_bias: kernel size 1.
    if (!is_int(l.value("head_size", nlohmann::json()), 1) || !l.contains("head_bias") || !l["head_bias"].is_boolean())
      return false;
    s->head_kernel_size = 1;
    s->head_bias = l["head_bias"].get<bool>();
  }
  return true;
}

bool parse_shape(const nlohmann::json& config, A2Shape* s)
{
  if (!config.is_object())
    return false;
  for (auto it = config.begin(); it != config.end(); ++it)
  {
    const std::string& k = it.key();
    if (k == "layers" || k == "head_scale")
      continue;
    if ((k == "head" || k == "condition_dsp") && it->is_null())
      continue;
    if (k == "in_channels" && is_int(*it, 1))
      continue;
    return false;
  }
  if (!config.contains("head_scale") || !config["head_scale"].is_number())
    return false;
  if (!config.contains("layers") || !config["layers"].is_array() || config["layers"].size() != 1)
    return false;
  return parse_array(config["layers"][0], s);
}

struct A2FusedConfig : public ModelConfig
{
  A2Shape shape;
  Isa isa = Isa::Auto;

  std::unique_ptr<DSP> create(std::vector<float> weights, double sampleRate) override
  {
    const Isa resolved = resolve_isa(isa);
    switch (shape.channels)
    {
      case 8: return std::make_unique<A2FusedModel<8>>(shape, weights, sampleRate, resolved);
      case 3: return std::make_unique<A2FusedModel<3>>(shape, weights, sampleRate, resolved);
      default: throw std::runtime_error("WaveNet (A2 fast path): unsupported channel count");
    }
  }
};

} // namespace

bool is_a2_shape(const nlohmann::json& config)
{
  A2Shape s;
  return parse_shape(config, &s);
}

std::unique_ptr<ModelConfig> create_a2_fused_config(const nlohmann::json& config, double /*sampleRate*/)
{
  auto c = std::make_unique<A2FusedConfig>();
  if (!parse_shape(config, &c->shape))
    throw std::runtime_error("WaveNet (A2 fast path): config is not an A2 WaveNet");
  c->isa = static_cast<Isa>(g_isa.load(std::memory_order_relaxed));
  return c;
}

void set_enabled(const bool enabled)
{
  g_enabled.store(enabled, std::memory_order_relaxed);
}

bool is_enabled()
{
  return g_enabled.load(std::memory_order_relaxed);
}

void set_isa(const Isa isa)
{
  g_isa.store(static_cast<int>(isa), std::memory_order_relaxed);
}

} // namespace a2_fused
} // namespace wavenet
} // namespace nam
