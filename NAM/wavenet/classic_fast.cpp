#include "classic_fast.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "../activations.h"
#include "../dsp.h"

// -----------------------------------------------------------------------------------------------------------------
// Instruction sets
//   - Simd4: SSE on x86 (part of the x64 baseline), NEON on AArch64.
//   - Avx2:  AVX2 + FMA, compiled where the compiler accepts AVX intrinsics without a global /arch flag (MSVC x64)
//            and selected at runtime from CPUID, so the binary still runs on CPUs without AVX2.
// -----------------------------------------------------------------------------------------------------------------
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
  #define NAM_CF_X86 1
  #include <immintrin.h>
  #if defined(_MSC_VER)
    #include <intrin.h>
  #endif
#elif defined(__aarch64__) || defined(_M_ARM64)
  #define NAM_CF_NEON 1
  #include <arm_neon.h>
#endif

#if defined(NAM_CF_X86) && defined(_MSC_VER) && !defined(__clang__) && defined(_M_X64)
  #define NAM_CF_AVX2 1
#endif

#if defined(_MSC_VER) && !defined(__clang__)
  #define NAM_CF_INLINE __forceinline
#else
  #define NAM_CF_INLINE inline __attribute__((always_inline))
#endif


namespace nam
{
namespace wavenet
{
namespace classic_fast
{
namespace
{

std::atomic<bool> g_enabled{true};
std::atomic<int> g_isa{static_cast<int>(Isa::Auto)};

constexpr int kKernelSize = 3;
// Frames per internal pass. Every per-layer buffer is sized from this (not from the host's max buffer size), so
// the working set stays in L1/L2 whatever block size the host uses.
constexpr int kChunk = 128;
// Minimum ring length in frames. Rings shorter than this wrap almost every chunk, and each wrap costs a copy of the
// chunk per channel row; 512 keeps that overhead small while a whole model stays around 300 KB.
constexpr int kMinRing = 4 * kChunk;
// Floats per row alignment unit (64 bytes).
constexpr int kAlignFloats = 16;

// -----------------------------------------------------------------------------------------------------------------
// SIMD lanes. Each type exposes the same tiny interface so the layer kernel is written once.
// W = lanes (consecutive frames processed together). bcast() reads a weight that was packed with R copies.
// -----------------------------------------------------------------------------------------------------------------
struct VScalar
{
  using T = float;
  static constexpr int W = 1;
  static NAM_CF_INLINE T loadu(const float* p) { return *p; }
  static NAM_CF_INLINE void storeu(float* p, T v) { *p = v; }
  static NAM_CF_INLINE T bcast(const float* p) { return *p; }
  static NAM_CF_INLINE T set1(float v) { return v; }
  static NAM_CF_INLINE T add(T a, T b) { return a + b; }
  static NAM_CF_INLINE T mul(T a, T b) { return a * b; }
  static NAM_CF_INLINE T fma(T a, T b, T c) { return a * b + c; }
  static NAM_CF_INLINE T abs(T a) { return std::fabs(a); }
  static NAM_CF_INLINE T div(T a, T b) { return a / b; }
  static NAM_CF_INLINE void finish() {}
};

#if defined(NAM_CF_X86)
// Weights are stored with 4 copies so a broadcast is one aligned load instead of load + shuffle.
constexpr int kSimd4Rep = 4;
struct VSimd4
{
  using T = __m128;
  static constexpr int W = 4;
  static NAM_CF_INLINE T loadu(const float* p) { return _mm_loadu_ps(p); }
  static NAM_CF_INLINE void storeu(float* p, T v) { _mm_storeu_ps(p, v); }
  static NAM_CF_INLINE T bcast(const float* p) { return _mm_load_ps(p); }
  static NAM_CF_INLINE T set1(float v) { return _mm_set1_ps(v); }
  static NAM_CF_INLINE T add(T a, T b) { return _mm_add_ps(a, b); }
  static NAM_CF_INLINE T mul(T a, T b) { return _mm_mul_ps(a, b); }
  static NAM_CF_INLINE T fma(T a, T b, T c) { return _mm_add_ps(_mm_mul_ps(a, b), c); }
  static NAM_CF_INLINE T abs(T a) { return _mm_andnot_ps(_mm_set1_ps(-0.0f), a); }
  static NAM_CF_INLINE T div(T a, T b) { return _mm_div_ps(a, b); }
  static NAM_CF_INLINE void finish() {}
};
  #define NAM_CF_SIMD4 1
#elif defined(NAM_CF_NEON)
constexpr int kSimd4Rep = 1;
struct VSimd4
{
  using T = float32x4_t;
  static constexpr int W = 4;
  static NAM_CF_INLINE T loadu(const float* p) { return vld1q_f32(p); }
  static NAM_CF_INLINE void storeu(float* p, T v) { vst1q_f32(p, v); }
  static NAM_CF_INLINE T bcast(const float* p) { return vld1q_dup_f32(p); }
  static NAM_CF_INLINE T set1(float v) { return vdupq_n_f32(v); }
  static NAM_CF_INLINE T add(T a, T b) { return vaddq_f32(a, b); }
  static NAM_CF_INLINE T mul(T a, T b) { return vmulq_f32(a, b); }
  static NAM_CF_INLINE T fma(T a, T b, T c) { return vfmaq_f32(c, a, b); }
  static NAM_CF_INLINE T abs(T a) { return vabsq_f32(a); }
  static NAM_CF_INLINE T div(T a, T b) { return vdivq_f32(a, b); }
  static NAM_CF_INLINE void finish() {}
};
  #define NAM_CF_SIMD4 1
#else
constexpr int kSimd4Rep = 1;
#endif

#if defined(NAM_CF_AVX2)
struct VAvx2
{
  using T = __m256;
  static constexpr int W = 8;
  static NAM_CF_INLINE T loadu(const float* p) { return _mm256_loadu_ps(p); }
  static NAM_CF_INLINE void storeu(float* p, T v) { _mm256_storeu_ps(p, v); }
  static NAM_CF_INLINE T bcast(const float* p) { return _mm256_broadcast_ss(p); }
  static NAM_CF_INLINE T set1(float v) { return _mm256_set1_ps(v); }
  static NAM_CF_INLINE T add(T a, T b) { return _mm256_add_ps(a, b); }
  static NAM_CF_INLINE T mul(T a, T b) { return _mm256_mul_ps(a, b); }
  static NAM_CF_INLINE T fma(T a, T b, T c) { return _mm256_fmadd_ps(a, b, c); }
  static NAM_CF_INLINE T abs(T a) { return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), a); }
  static NAM_CF_INLINE T div(T a, T b) { return _mm256_div_ps(a, b); }
  // Leave the upper YMM state clean before any non-VEX code runs (scalar tails, the rest of the host).
  static NAM_CF_INLINE void finish() { _mm256_zeroupper(); }
};

bool cpu_has_avx2_fma()
{
  int r[4];
  __cpuid(r, 0);
  if (r[0] < 7)
    return false;
  __cpuid(r, 1);
  const bool fma = (r[2] & (1 << 12)) != 0;
  const bool osxsave = (r[2] & (1 << 27)) != 0;
  const bool avx = (r[2] & (1 << 28)) != 0;
  if (!(fma && osxsave && avx))
    return false;
  if ((_xgetbv(0) & 0x6) != 0x6) // OS saves XMM and YMM state
    return false;
  __cpuidex(r, 7, 0);
  return (r[1] & (1 << 5)) != 0; // AVX2
}
#endif

// Same rational approximation as nam::activations::fast_tanh, evaluated on a whole vector.
template <class V>
NAM_CF_INLINE typename V::T tanh_fast(const typename V::T x)
{
  const typename V::T ax = V::abs(x);
  const typename V::T x2 = V::mul(x, x);
  const typename V::T a = V::set1(2.45550750702956f);
  const typename V::T b = V::set1(0.893229853513558f);
  const typename V::T c = V::set1(0.821226666969744f);
  const typename V::T d = V::set1(2.44506634652299f);
  const typename V::T e = V::set1(0.814642734961073f);
  // x * (a + a*|x| + (b + c*|x|) * x^2) / (d + (d + x^2) * |x + e*x*|x||)
  const typename V::T num = V::mul(x, V::fma(V::fma(c, ax, b), x2, V::fma(a, ax, a)));
  const typename V::T den = V::fma(V::add(d, x2), V::abs(V::fma(V::mul(e, x), ax, x)), d);
  return V::div(num, den);
}

// -----------------------------------------------------------------------------------------------------------------
// Packed per-layer weights, in units of one weight (R floats each, R = replication of the instruction set).
// -----------------------------------------------------------------------------------------------------------------
template <int C>
struct LayerOffsets
{
  static constexpr int conv = 0; // [tap k][input j][output o]
  static constexpr int bias = conv + kKernelSize * C * C; // [o]
  static constexpr int mixin = bias + C; // [o]
  static constexpr int head = mixin + C; // [o] folded head projection (both head rechannels and head_scale)
  static constexpr int l1x1 = head + C; // [input j][output o]
  static constexpr int l1x1_bias = l1x1 + C * C; // [o]
  static constexpr int total = l1x1_bias + C;
};

// Output channels per pass (G) and SIMD tiles per pass (NT), chosen so that (a) accumulators + operands fit the 16
// vector registers of SSE / AVX, and (b) there are enough independent FMA chains in flight (FMA latency 4, 2 ports):
// layers of 4 channels or fewer process two tiles at once. (6 channels x 2 tiles = 15 live vectors makes MSVC spill.)
template <int C>
struct Grouping
{
  static constexpr int G = C <= 12 ? C : 8;
  static constexpr int NT = C <= 4 ? 2 : 1;
};

// Unrolled building blocks. Plain __forceinline functions over a fold expression, on purpose: MSVC fully unrolls
// these and keeps the accumulators in registers, whereas loops get partially unrolled (accumulators bounce through
// the stack) and nested generic lambdas stop being inlined under /GL + LTCG.
// Arrays of NT * G vectors are indexed [t * G + o]: tile t (V::W frames each), output channel o of the group.
template <int N>
using Seq = std::make_integer_sequence<int, N>;

// x[t] = src[t * W .. t * W + W)
template <class V, int... I>
NAM_CF_INLINE void k_load(typename V::T* x, const float* src, std::integer_sequence<int, I...>)
{
  ((x[I] = V::loadu(src + I * V::W)), ...);
}
// dst[t * W ..] = x[t]
template <class V, int... I>
NAM_CF_INLINE void k_store(float* dst, const typename V::T* x, std::integer_sequence<int, I...>)
{
  (V::storeu(dst + I * V::W, x[I]), ...);
}
// a[t, o] = mixin[o] * cond[t] + bias[o]
template <class V, int R, int G, int... I>
NAM_CF_INLINE void k_init(typename V::T* a, const float* mixin, const float* bias, const typename V::T* cn,
                          std::integer_sequence<int, I...>)
{
  ((a[I] = V::fma(V::bcast(mixin + (I % G) * R), cn[I / G], V::bcast(bias + (I % G) * R))), ...);
}
// a[t, o] += w[o] * x[t]
template <class V, int R, int G, int... I>
NAM_CF_INLINE void k_fma(typename V::T* a, const float* w, const typename V::T* x, std::integer_sequence<int, I...>)
{
  ((a[I] = V::fma(V::bcast(w + (I % G) * R), x[I / G], a[I])), ...);
}
// z[t * C + o] = tanh(a[t, o])        (z already offset to the group's first channel)
template <class V, int G, int C, int... I>
NAM_CF_INLINE void k_tanh(typename V::T* z, const typename V::T* a, std::integer_sequence<int, I...>)
{
  ((z[(I / G) * C + I % G] = tanh_fast<V>(a[I])), ...);
}
// r[t, o] = x0[o * hs + t * W ..] + bias[o]
template <class V, int R, int G, int... I>
NAM_CF_INLINE void k_resid(typename V::T* r, const float* x0, const int hs, const float* bias,
                           std::integer_sequence<int, I...>)
{
  ((r[I] = V::add(V::loadu(x0 + (I % G) * hs + (I / G) * V::W), V::bcast(bias + (I % G) * R))), ...);
}
// r[t, o] += w[o] * z[t * C + j]
template <class V, int R, int G, int C, int... I>
NAM_CF_INLINE void k_fma_z(typename V::T* r, const float* w, const typename V::T* zj, std::integer_sequence<int, I...>)
{
  ((r[I] = V::fma(V::bcast(w + (I % G) * R), zj[(I / G) * C], r[I])), ...);
}
// out[o * os + t * W ..] = r[t, o]
template <class V, int G, int... I>
NAM_CF_INLINE void k_store_rows(float* out, const int os, const typename V::T* r, std::integer_sequence<int, I...>)
{
  (V::storeu(out + (I % G) * os + (I / G) * V::W, r[I]), ...);
}
// acc[t] += u * z[t * C + j]
template <class V, int C, int... I>
NAM_CF_INLINE void k_head(typename V::T* acc, const typename V::T u, const typename V::T* zj,
                          std::integer_sequence<int, I...>)
{
  ((acc[I] = V::fma(u, zj[I * C], acc[I])), ...);
}

// NT SIMD tiles (NT * V::W consecutive frames starting at f) of one layer:
//   z   = tanh(bias + mixin * cond + sum_{k,j} W[k][j] * x_j[t - (2 - k) * dilation])
//   y  += head . z
//   out = x[t] + l1x1_bias + L1x1 * z      (skipped for the last layer, whose residual output is dead)
// History rows are channel-major (row j of the input at hist + j * hs), so SIMD lanes run across time and every
// channel count uses full vectors. taps[k * C + j] is the offset of input row j at tap k for frame 0.
//
// Loop shape matters: the (tap, input) reduction stays a runtime loop whose body gives every output accumulator one
// independent FMA. Unrolling that loop too lets MSVC serialize each output's reduction into one long dependency
// chain (~1.5x slower).
template <class V, int R, int C, int NT, bool HasOut>
NAM_CF_INLINE void layer_tile(const float* w, const float* hist, const int* taps, const int hs, const float* cond,
                              float* y, float* out, const int os, const int f)
{
  using T = typename V::T;
  using O = LayerOffsets<C>;
  constexpr int G = Grouping<C>::G;

  T cn[NT];
  k_load<V>(cn, cond + f, Seq<NT>{});
  T z[NT * C];
  for (int o0 = 0; o0 < C; o0 += G)
  {
    T a[NT * G];
    k_init<V, R, G>(a, w + (O::mixin + o0) * R, w + (O::bias + o0) * R, cn, Seq<NT * G>{});
    const float* wi = w + (O::conv + o0) * R;
    for (int i = 0; i < kKernelSize * C; i++, wi += C * R)
    {
      T x[NT];
      k_load<V>(x, hist + taps[i] + f, Seq<NT>{});
      k_fma<V, R, G>(a, wi, x, Seq<NT * G>{});
    }
    k_tanh<V, G, C>(z + o0, a, Seq<NT * G>{});
  }

  // Head projection and 1x1 share one pass over z: for each input j, every output accumulator gets one FMA.
  T acc[NT];
  k_load<V>(acc, y + f, Seq<NT>{});
  if constexpr (HasOut)
  {
    const float* x0 = hist + taps[(kKernelSize - 1) * C] + f; // newest tap: the residual input
    for (int o0 = 0; o0 < C; o0 += G)
    {
      T r[NT * G];
      k_resid<V, R, G>(r, x0 + o0 * hs, hs, w + (O::l1x1_bias + o0) * R, Seq<NT * G>{});
      const float* wj = w + (O::l1x1 + o0) * R;
      for (int j = 0; j < C; j++, wj += C * R)
      {
        if (o0 == 0)
          k_head<V, C>(acc, V::bcast(w + (O::head + j) * R), z + j, Seq<NT>{});
        k_fma_z<V, R, G, C>(r, wj, z + j, Seq<NT * G>{});
      }
      k_store_rows<V, G>(out + o0 * os + f, os, r, Seq<NT * G>{});
    }
  }
  else
  {
    for (int j = 0; j < C; j++)
      k_head<V, C>(acc, V::bcast(w + (O::head + j) * R), z + j, Seq<NT>{});
  }
  k_store<V>(y + f, acc, Seq<NT>{});
}

template <class V, int R, int C, bool HasOut>
int layer_tiles(const float* w, const float* hist, const int* taps, const int hs, const float* cond, float* y,
                float* out, const int os, int f, const int n)
{
  constexpr int NT = Grouping<C>::NT;
  if constexpr (NT > 1)
  {
    for (; f + NT * V::W <= n; f += NT * V::W)
      layer_tile<V, R, C, NT, HasOut>(w, hist, taps, hs, cond, y, out, os, f);
  }
  for (; f + V::W <= n; f += V::W)
    layer_tile<V, R, C, 1, HasOut>(w, hist, taps, hs, cond, y, out, os, f);
  return f;
}

// dst[o] = sum_i M[o][i] * src[i], for Cin source rows (stride ss) into Cout destination rows (stride ds).
template <class V, int R, int Cin, int Cout>
int rechannel_tiles(const float* m, const float* src, const int ss, float* dst, const int ds, int f, const int n)
{
  using T = typename V::T;
  for (; f + V::W <= n; f += V::W)
  {
    T x[Cin];
    for (int i = 0; i < Cin; i++)
      x[i] = V::loadu(src + i * ss + f);
    for (int o = 0; o < Cout; o++)
    {
      T r = V::mul(V::bcast(m + (o * Cin) * R), x[0]);
      for (int i = 1; i < Cin; i++)
        r = V::fma(V::bcast(m + (o * Cin + i) * R), x[i], r);
      V::storeu(dst + o * ds + f, r);
    }
  }
  return f;
}

// Raw (unpacked) weights as read from the .nam stream.
struct RawLayer
{
  std::vector<float> conv; // [k][j][o]
  std::vector<float> bias, mixin, l1x1 /* [j][o] */, l1x1_bias;
};

struct RawArray
{
  std::vector<float> rechannel; // [o][i]
  std::vector<RawLayer> layers;
  std::vector<float> head; // [o][i]
  std::vector<float> head_bias;
};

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
      throw std::runtime_error("WaveNet (classic fast path): weight stream exhausted");
    return *_it++;
  }
  bool done() const { return _it == _end; }
  long remaining() const { return static_cast<long>(_end - _it); }

private:
  std::vector<float>::const_iterator _it, _end;
};

// Mirrors the generic loaders: LayerArray::set_weights_ -> Conv1x1 / Conv1D / Conv1x1 / Conv1x1 per layer -> head.
RawArray read_array(WeightReader& r, const int in_size, const int channels, const int head_size, const size_t num_layers,
                    const bool head_bias)
{
  RawArray a;
  a.rechannel.resize(static_cast<size_t>(channels) * in_size);
  for (int o = 0; o < channels; o++)
    for (int i = 0; i < in_size; i++)
      a.rechannel[static_cast<size_t>(o) * in_size + i] = r.take();
  const size_t C = static_cast<size_t>(channels);
  a.layers.resize(num_layers);
  for (auto& L : a.layers)
  {
    constexpr size_t K = kKernelSize;
    L.conv.resize(K * C * C);
    for (size_t o = 0; o < C; o++)
      for (size_t j = 0; j < C; j++)
        for (size_t k = 0; k < K; k++)
          L.conv[(k * C + j) * C + o] = r.take();
    L.bias.resize(C);
    for (auto& v : L.bias)
      v = r.take();
    L.mixin.resize(C); // condition_size == 1
    for (auto& v : L.mixin)
      v = r.take();
    L.l1x1.resize(C * C);
    for (size_t o = 0; o < C; o++)
      for (size_t j = 0; j < C; j++)
        L.l1x1[j * C + o] = r.take();
    L.l1x1_bias.resize(C);
    for (auto& v : L.l1x1_bias)
      v = r.take();
  }
  a.head.resize(static_cast<size_t>(head_size) * C); // kernel_size 1
  for (int o = 0; o < head_size; o++)
    for (size_t i = 0; i < C; i++)
      a.head[static_cast<size_t>(o) * C + i] = r.take();
  if (head_bias)
  {
    a.head_bias.resize(static_cast<size_t>(head_size));
    for (auto& v : a.head_bias)
      v = r.take();
  }
  return a;
}

// Float storage whose data() is 64-byte aligned.
class AlignedFloats
{
public:
  void assign(const size_t count)
  {
    _storage.assign(count + kAlignFloats, 0.0f);
    const auto addr = reinterpret_cast<std::uintptr_t>(_storage.data());
    const size_t misalign = (addr % (kAlignFloats * sizeof(float))) / sizeof(float);
    _offset = misalign == 0 ? 0 : kAlignFloats - misalign;
    _size = count;
  }
  float* data() { return _storage.data() + _offset; }
  const float* data() const { return _storage.data() + _offset; }
  size_t size() const { return _size; }

private:
  std::vector<float> _storage;
  size_t _offset = 0;
  size_t _size = 0;
};

constexpr int round_up(const int v, const int m)
{
  return (v + m - 1) / m * m;
}

// -----------------------------------------------------------------------------------------------------------------
// The model
// -----------------------------------------------------------------------------------------------------------------
template <int C0, int C1>
class ClassicFastModel final : public DSP
{
public:
  ClassicFastModel(const std::vector<int>& dilations0, const std::vector<int>& dilations1, const bool head_bias0,
                   const bool head_bias1, const std::vector<float>& weights, const double expected_sample_rate,
                   const Isa isa)
  : DSP(1, 1, expected_sample_rate)
  , _isa(isa)
  , _rep(isa == Isa::Simd4 ? kSimd4Rep : 1)
  {
    WeightReader r(weights);
    const RawArray a0 = read_array(r, 1, C0, C1, dilations0.size(), head_bias0);
    const RawArray a1 = read_array(r, C0, C1, 1, dilations1.size(), head_bias1);
    const float head_scale = r.take(); // WaveNet::set_weights_ overrides the JSON head_scale with this
    if (!r.done())
      throw std::runtime_error("WaveNet (classic fast path): " + std::to_string(r.remaining())
                               + " unused weights in the stream");

    // Head: y = scale * (b1 + H1 * (b0 + H0 * sum(z0) + sum(z1))) is linear, so each layer adds u . z directly.
    std::vector<double> u0(C0, 0.0), u1(C1, 0.0);
    double head_const = a1.head_bias.empty() ? 0.0 : a1.head_bias[0];
    for (int i = 0; i < C1; i++)
    {
      const double h1 = a1.head[static_cast<size_t>(i)];
      u1[static_cast<size_t>(i)] = head_scale * h1;
      for (int c = 0; c < C0; c++)
        u0[static_cast<size_t>(c)] += head_scale * h1 * a0.head[static_cast<size_t>(i) * C0 + c];
      if (!a0.head_bias.empty())
        head_const += h1 * a0.head_bias[static_cast<size_t>(i)];
    }
    _head_const = static_cast<float>(head_scale * head_const);

    // Pack weights: [rechannel0 C0][rechannel1 C1*C0][array 0 layers][array 1 layers], each weight _rep times.
    const size_t total = static_cast<size_t>(C0 + C1 * C0) + dilations0.size() * LayerOffsets<C0>::total
                         + dilations1.size() * LayerOffsets<C1>::total;
    _weights.assign(total * static_cast<size_t>(_rep));
    float* wp = _weights.data();
    auto put = [&](const double v) {
      for (int k = 0; k < _rep; k++)
        *wp++ = static_cast<float>(v);
    };
    for (const float v : a0.rechannel)
      put(v);
    for (const float v : a1.rechannel)
      put(v);
    auto pack_layers = [&](const RawArray& a, const std::vector<double>& u, std::vector<Layer>& layers,
                           const std::vector<int>& dilations, const int channels) {
      layers.resize(a.layers.size());
      for (size_t l = 0; l < a.layers.size(); l++)
      {
        layers[l].weights = static_cast<size_t>(wp - _weights.data());
        layers[l].dilation = dilations[l];
        const RawLayer& L = a.layers[l];
        for (const float v : L.conv)
          put(v);
        for (const float v : L.bias)
          put(v);
        for (const float v : L.mixin)
          put(v);
        for (int c = 0; c < channels; c++)
          put(u[static_cast<size_t>(c)]);
        for (const float v : L.l1x1)
          put(v);
        for (const float v : L.l1x1_bias)
          put(v);
      }
    };
    pack_layers(a0, u0, _layers0, dilations0, C0);
    pack_layers(a1, u1, _layers1, dilations1, C1);

    // History rings: each layer keeps (kernel-1)*dilation past frames plus one chunk, plus a one-chunk mirror of
    // the ring's start past its end so every tap window [start, start + n) is contiguous.
    size_t hist_total = 0;
    auto size_rings = [&](std::vector<Layer>& layers, const int channels) {
      for (auto& L : layers)
      {
        L.size = std::max((kKernelSize - 1) * L.dilation + kChunk, kMinRing);
        L.stride = round_up(L.size + kChunk, kAlignFloats);
        L.hist = hist_total;
        hist_total += static_cast<size_t>(L.stride) * channels;
      }
    };
    size_rings(_layers0, C0);
    size_rings(_layers1, C1);
    _history.assign(hist_total);

    _cond.assign(kChunk);
    _y.assign(kChunk);
    _tmp.assign(static_cast<size_t>(kChunk) * C0);

    int prewarm = 1;
    for (const auto& L : _layers0)
      prewarm += (kKernelSize - 1) * L.dilation;
    for (const auto& L : _layers1)
      prewarm += (kKernelSize - 1) * L.dilation;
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
    for (auto& L : _layers0)
      L.wp = 0;
    for (auto& L : _layers1)
      L.wp = 0;
  }

private:
  struct Layer
  {
    int dilation = 1;
    int size = 0; // ring length in frames
    int stride = 0; // row stride in floats (>= size + kChunk)
    int wp = 0; // write position of the next chunk, in [0, size)
    size_t hist = 0; // offset of row 0 in _history
    size_t weights = 0; // offset of the packed weights in _weights
  };

  float* rows(const Layer& L) { return _history.data() + L.hist; }

  // Makes the n frames just written at [wp, wp + n) (possibly running into the mirror area) consistent:
  // the canonical ring [0, size) and the mirror [size, size + kChunk) of its first kChunk frames.
  template <int C>
  void commit(const Layer& L, const int n)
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

  static void advance(Layer& L, const int n)
  {
    L.wp += n;
    if (L.wp >= L.size)
      L.wp -= L.size;
  }

  template <class V, int R, int C, bool HasOut>
  void run_layer(const Layer& L, float* out, const int os, const int n)
  {
    // Offset of input row j at tap k (lookback (2 - k) * dilation) for this chunk's first frame.
    int taps[kKernelSize * C];
    for (int k = 0; k < kKernelSize; k++)
    {
      int s = L.wp - (kKernelSize - 1 - k) * L.dilation;
      if (s < 0)
        s += L.size;
      for (int j = 0; j < C; j++)
        taps[k * C + j] = s + j * L.stride;
    }
    const float* hist = rows(L);
    const float* w = _weights.data() + L.weights;
    const int f = layer_tiles<V, R, C, HasOut>(w, hist, taps, L.stride, _cond.data(), _y.data(), out, os, 0, n);
    V::finish();
    if (f < n)
      layer_tiles<VScalar, R, C, HasOut>(w, hist, taps, L.stride, _cond.data(), _y.data(), out, os, f, n);
  }

  template <class V, int R, int Cin, int Cout>
  void rechannel(const float* m, const float* src, const int ss, float* dst, const int ds, const int n)
  {
    const int f = rechannel_tiles<V, R, Cin, Cout>(m, src, ss, dst, ds, 0, n);
    V::finish();
    if (f < n)
      rechannel_tiles<VScalar, R, Cin, Cout>(m, src, ss, dst, ds, f, n);
  }

  template <class V, int R>
  void process_chunk(const int n)
  {
    std::fill(_y.data(), _y.data() + n, _head_const);
    const float* w = _weights.data();

    // Array 0 input: 1 -> C0 rechannel of the input, written straight into layer 0's ring.
    {
      Layer& L = _layers0.front();
      rechannel<V, R, 1, C0>(w, _cond.data(), 0, rows(L) + L.wp, L.stride, n);
    }
    for (size_t l = 0; l < _layers0.size(); l++)
    {
      Layer& L = _layers0[l];
      commit<C0>(L, n);
      if (l + 1 < _layers0.size())
      {
        Layer& next = _layers0[l + 1];
        run_layer<V, R, C0, true>(L, rows(next) + next.wp, next.stride, n);
      }
      else
        run_layer<V, R, C0, true>(L, _tmp.data(), kChunk, n);
      advance(L, n);
    }

    // Array 1 input: C0 -> C1 rechannel of array 0's last layer output.
    {
      Layer& L = _layers1.front();
      rechannel<V, R, C0, C1>(w + static_cast<size_t>(C0) * R, _tmp.data(), kChunk, rows(L) + L.wp, L.stride, n);
    }
    for (size_t l = 0; l < _layers1.size(); l++)
    {
      Layer& L = _layers1[l];
      commit<C1>(L, n);
      if (l + 1 < _layers1.size())
      {
        Layer& next = _layers1[l + 1];
        run_layer<V, R, C1, true>(L, rows(next) + next.wp, next.stride, n);
      }
      else
        run_layer<V, R, C1, false>(L, nullptr, 0, n); // its residual output feeds nothing
      advance(L, n);
    }
  }

  const Isa _isa;
  const int _rep;
  std::vector<Layer> _layers0, _layers1;
  AlignedFloats _weights;
  AlignedFloats _history;
  AlignedFloats _cond, _y, _tmp;
  float _head_const = 0.0f;
  int _prewarm_samples = 0;
};

// -----------------------------------------------------------------------------------------------------------------
// Shape detection
// -----------------------------------------------------------------------------------------------------------------
bool is_int(const nlohmann::json& j, const int v)
{
  return j.is_number_integer() && j.get<long long>() == v;
}

bool is_tanh(const nlohmann::json& a)
{
  if (a.is_string())
    return a.get<std::string>() == "Tanh";
  if (a.is_object())
    return a.size() == 1 && a.contains("type") && a["type"].is_string() && a["type"].get<std::string>() == "Tanh";
  return false;
}

struct ArrayShape
{
  int input_size = 0;
  int channels = 0;
  int head_size = 0;
  bool head_bias = false;
  std::vector<int> dilations;
};

bool parse_array(const nlohmann::json& l, ArrayShape* s)
{
  static const char* const kAllowed[] = {"input_size", "condition_size", "head_size", "head_bias", "head",
                                         "channels", "bottleneck", "kernel_size", "kernel_sizes", "dilations",
                                         "activation", "gated", "gating_mode", "groups_input", "groups_input_mixin",
                                         "layer1x1", "head1x1"};
  if (!l.is_object())
    return false;
  for (auto it = l.begin(); it != l.end(); ++it)
  {
    if (std::none_of(std::begin(kAllowed), std::end(kAllowed), [&](const char* k) { return it.key() == k; }))
      return false; // FiLM, slimmable, secondary activations, anything newer: generic path
  }
  if (!l.contains("input_size") || !l["input_size"].is_number_integer() || !is_int(l.value("condition_size", nlohmann::json()), 1))
    return false;
  s->input_size = l["input_size"].get<int>();
  if (!l.contains("channels") || !l["channels"].is_number_integer())
    return false;
  s->channels = l["channels"].get<int>();
  if (l.contains("bottleneck") && !is_int(l["bottleneck"], s->channels))
    return false;
  if (!l.contains("dilations") || !l["dilations"].is_array() || l["dilations"].empty())
    return false;
  for (const auto& d : l["dilations"])
  {
    if (!d.is_number_integer() || d.get<long long>() < 1 || d.get<long long>() > (1 << 20))
      return false;
    s->dilations.push_back(d.get<int>());
  }
  const size_t num_layers = s->dilations.size();
  if (l.contains("kernel_size") == l.contains("kernel_sizes"))
    return false;
  if (l.contains("kernel_size") && !is_int(l["kernel_size"], kKernelSize))
    return false;
  if (l.contains("kernel_sizes"))
  {
    const auto& ks = l["kernel_sizes"];
    if (!ks.is_array() || ks.size() != num_layers
        || !std::all_of(ks.begin(), ks.end(), [](const nlohmann::json& k) { return is_int(k, kKernelSize); }))
      return false;
  }
  if (!l.contains("activation"))
    return false;
  const auto& act = l["activation"];
  if (act.is_array())
  {
    if (act.size() != num_layers || !std::all_of(act.begin(), act.end(), is_tanh))
      return false;
  }
  else if (!is_tanh(act))
    return false;
  if (l.contains("gating_mode"))
  {
    const auto& g = l["gating_mode"];
    auto none = [](const nlohmann::json& m) { return m.is_string() && m.get<std::string>() == "none"; };
    if (g.is_array() ? !std::all_of(g.begin(), g.end(), none) : !none(g))
      return false;
  }
  else if (l.contains("gated") && !(l["gated"].is_boolean() && !l["gated"].get<bool>()))
    return false;
  if ((l.contains("groups_input") && !is_int(l["groups_input"], 1))
      || (l.contains("groups_input_mixin") && !is_int(l["groups_input_mixin"], 1)))
    return false;
  if (l.contains("layer1x1"))
  {
    const auto& c = l["layer1x1"];
    if (!c.is_object() || !c.contains("active") || !c["active"].is_boolean() || !c["active"].get<bool>()
        || !is_int(c.value("groups", nlohmann::json()), 1))
      return false;
  }
  if (l.contains("head1x1"))
  {
    const auto& c = l["head1x1"];
    if (!c.is_object() || !c.contains("active") || !c["active"].is_boolean() || c["active"].get<bool>())
      return false;
  }
  if (l.contains("head") && !l["head"].is_null())
  {
    const auto& h = l["head"];
    if (!h.is_object() || !h.contains("out_channels") || !h["out_channels"].is_number_integer()
        || !is_int(h.value("kernel_size", nlohmann::json()), 1) || !h.contains("bias") || !h["bias"].is_boolean())
      return false;
    s->head_size = h["out_channels"].get<int>();
    s->head_bias = h["bias"].get<bool>();
  }
  else
  {
    if (!l.contains("head_size") || !l["head_size"].is_number_integer() || !l.contains("head_bias")
        || !l["head_bias"].is_boolean())
      return false;
    s->head_size = l["head_size"].get<int>();
    s->head_bias = l["head_bias"].get<bool>();
  }
  return true;
}

bool parse_shape(const nlohmann::json& config, ArrayShape* a0, ArrayShape* a1)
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
  if (!config.contains("layers") || !config["layers"].is_array() || config["layers"].size() != 2)
    return false;
  if (!parse_array(config["layers"][0], a0) || !parse_array(config["layers"][1], a1))
    return false;
  if (a0->input_size != 1 || a1->input_size != a0->channels || a1->channels != a0->head_size || a1->head_size != 1)
    return false;
  const int c0 = a0->channels, c1 = a1->channels;
  return (c0 == 16 && c1 == 8) || (c0 == 12 && c1 == 6) || (c0 == 8 && c1 == 4) || (c0 == 4 && c1 == 2);
}

// The generic path runs whatever "Tanh" resolves to when the model is built; only take over when that's fast tanh.
bool tanh_is_fast_tanh()
{
  return activations::Activation::get_activation(std::string("Tanh"))
         == activations::Activation::get_activation(std::string("Fasttanh"));
}

Isa resolve_isa(const Isa requested)
{
#if defined(NAM_CF_AVX2)
  static const bool avx2 = cpu_has_avx2_fma();
#else
  const bool avx2 = false;
#endif
#if defined(NAM_CF_SIMD4)
  const bool simd4 = true;
#else
  const bool simd4 = false;
#endif
  const Isa fallback = simd4 ? Isa::Simd4 : Isa::Scalar;
  switch (requested)
  {
    case Isa::Scalar: return Isa::Scalar;
    case Isa::Simd4: return fallback;
    case Isa::Avx2:
    case Isa::Auto:
    default: return avx2 ? Isa::Avx2 : fallback;
  }
}

struct ClassicFastConfig : public ModelConfig
{
  ArrayShape a0, a1;
  Isa isa = Isa::Auto;

  std::unique_ptr<DSP> create(std::vector<float> weights, double sampleRate) override
  {
    const Isa resolved = resolve_isa(isa);
    switch (a0.channels)
    {
      case 16:
        return std::make_unique<ClassicFastModel<16, 8>>(a0.dilations, a1.dilations, a0.head_bias, a1.head_bias,
                                                         weights, sampleRate, resolved);
      case 12:
        return std::make_unique<ClassicFastModel<12, 6>>(a0.dilations, a1.dilations, a0.head_bias, a1.head_bias,
                                                         weights, sampleRate, resolved);
      case 8:
        return std::make_unique<ClassicFastModel<8, 4>>(a0.dilations, a1.dilations, a0.head_bias, a1.head_bias,
                                                        weights, sampleRate, resolved);
      case 4:
        return std::make_unique<ClassicFastModel<4, 2>>(a0.dilations, a1.dilations, a0.head_bias, a1.head_bias,
                                                        weights, sampleRate, resolved);
      default: throw std::runtime_error("WaveNet (classic fast path): unsupported channel count");
    }
  }
};

} // namespace

bool is_classic_shape(const nlohmann::json& config)
{
  ArrayShape a0, a1;
  return parse_shape(config, &a0, &a1) && tanh_is_fast_tanh();
}

std::unique_ptr<ModelConfig> create_classic_fast_config(const nlohmann::json& config, double /*sampleRate*/)
{
  auto c = std::make_unique<ClassicFastConfig>();
  if (!parse_shape(config, &c->a0, &c->a1))
    throw std::runtime_error("WaveNet (classic fast path): config is not a classic two-array WaveNet");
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

} // namespace classic_fast
} // namespace wavenet
} // namespace nam
