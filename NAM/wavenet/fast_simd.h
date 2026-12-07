#pragma once

// SIMD building blocks shared by the fixed-shape WaveNet fast paths (classic_fast, a2_fused).
// Internal header: include it from those .cpp files only, it pulls in the intrinsics headers.
//
// Instruction sets
//   - Simd4: SSE on x86 (part of the x64 baseline), NEON on AArch64.
//   - Avx2:  AVX2 + FMA, compiled where the compiler accepts AVX intrinsics without a global /arch flag (MSVC x64)
//            and selected at runtime from CPUID, so the binary still runs on CPUs without AVX2.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include "classic_fast.h" // Isa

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
namespace fast_simd
{

// Floats per row alignment unit (64 bytes).
constexpr int kAlignFloats = 16;

// -----------------------------------------------------------------------------------------------------------------
// SIMD lanes. Each type exposes the same tiny interface so the kernels are written once.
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
  // Same select as nam::activations::leaky_relu for 0 <= slope <= 1.
  static NAM_CF_INLINE T leaky(T a, T slope) { return a > 0.0f ? a : slope * a; }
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
  // max(a, slope * a) == (a > 0 ? a : slope * a) for 0 <= slope <= 1.
  static NAM_CF_INLINE T leaky(T a, T slope) { return _mm_max_ps(a, _mm_mul_ps(a, slope)); }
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
  static NAM_CF_INLINE T leaky(T a, T slope) { return vmaxq_f32(a, vmulq_f32(a, slope)); }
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
  static NAM_CF_INLINE T leaky(T a, T slope) { return _mm256_max_ps(a, _mm256_mul_ps(a, slope)); }
  // Leave the upper YMM state clean before any non-VEX code runs (scalar tails, the rest of the host).
  static NAM_CF_INLINE void finish() { _mm256_zeroupper(); }
};

inline bool cpu_has_avx2_fma()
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

// Scalar tail of the AVX2 path: one lane computed with the same fused multiply-add and max as VAvx2.
struct VScalarFma
{
  using T = float;
  static constexpr int W = 1;
  static NAM_CF_INLINE T loadu(const float* p) { return *p; }
  static NAM_CF_INLINE void storeu(float* p, T v) { *p = v; }
  static NAM_CF_INLINE T bcast(const float* p) { return *p; }
  static NAM_CF_INLINE T set1(float v) { return v; }
  static NAM_CF_INLINE T add(T a, T b) { return a + b; }
  static NAM_CF_INLINE T mul(T a, T b) { return a * b; }
  static NAM_CF_INLINE T fma(T a, T b, T c)
  {
    return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c)));
  }
  static NAM_CF_INLINE T abs(T a) { return std::fabs(a); }
  static NAM_CF_INLINE T div(T a, T b) { return a / b; }
  static NAM_CF_INLINE T leaky(T a, T slope) { return _mm_cvtss_f32(_mm_max_ss(_mm_set_ss(a), _mm_set_ss(a * slope))); }
  static NAM_CF_INLINE void finish() {}
};
#endif

// Lane type for the frames left over after the last whole vector of a pass. It must round exactly like V's lanes:
// otherwise the same input gives slightly different bits depending on where the host's block boundaries fall, and
// high-gain models amplify that pattern far beyond float rounding (measured ~1e-4 on A2 captures with AVX2).
template <class V>
struct Tail
{
  using type = VScalar; // SSE lanes and the scalar path both use separate multiply and add
};
#if defined(NAM_CF_AVX2)
template <>
struct Tail<VAvx2>
{
  using type = VScalarFma;
};
#endif
#if defined(NAM_CF_NEON)
// NEON lanes use vfmaq; std::fma is a single fmadd on AArch64.
struct VScalarNeonFma : VScalar
{
  static NAM_CF_INLINE T fma(T a, T b, T c) { return std::fma(a, b, c); }
  static NAM_CF_INLINE T leaky(T a, T slope) { return std::fmax(a, a * slope); }
};
template <>
struct Tail<VSimd4>
{
  using type = VScalarNeonFma;
};
#endif

/// \brief Maps a requested instruction set to the best one this build and CPU can run.
inline classic_fast::Isa resolve_isa(const classic_fast::Isa requested)
{
  using Isa = classic_fast::Isa;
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

/// \brief Number of copies of each packed weight for an instruction set (see VSimd4::bcast).
inline int weight_replication(const classic_fast::Isa resolved)
{
  return resolved == classic_fast::Isa::Simd4 ? kSimd4Rep : 1;
}

// -----------------------------------------------------------------------------------------------------------------
// Unrolling helpers. Plain __forceinline functions over a fold expression, on purpose: MSVC fully unrolls these and
// keeps the accumulators in registers, whereas loops get partially unrolled (accumulators bounce through the stack)
// and nested generic lambdas stop being inlined under /GL + LTCG.
// -----------------------------------------------------------------------------------------------------------------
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

#if defined(NAM_CF_NEON)
// NEON lane forms. A group's G weights are contiguous (kSimd4Rep == 1), so one 128-bit load brings 4 of them and
// vfmaq_laneq_f32 / vdupq_laneq_f32 pick each one from a register: a quarter of the loads of one ld1r per weight,
// and the very same fused multiply-add, so the output is bit-identical to the broadcast form.
// The last vector of a group whose size isn't a multiple of 4 reads up to 3 floats past it; AlignedFloats keeps
// that much padding past the end of every buffer.
template <class V>
constexpr bool use_neon_lanes = std::is_same_v<V, VSimd4>;

// clang's lane intrinsics (and vld1q_f32) are statement-expression macros, which a pack expansion can't contain:
// these wrappers make them plain calls, with the lane as a template argument.
NAM_CF_INLINE float32x4_t n_ld(const float* p)
{
  return vld1q_f32(p);
}
template <int L>
NAM_CF_INLINE float32x4_t n_fma_lane(const float32x4_t acc, const float32x4_t x, const float32x4_t w)
{
  return vfmaq_laneq_f32(acc, x, w, L);
}
template <int L>
NAM_CF_INLINE float32x4_t n_dup_lane(const float32x4_t w)
{
  return vdupq_laneq_f32(w, L);
}
template <int... Q>
NAM_CF_INLINE void n_wload(float32x4_t* wv, const float* w, std::integer_sequence<int, Q...>)
{
  ((wv[Q] = n_ld(w + 4 * Q)), ...);
}
  #define NAM_CF_NEON_WLOAD(wv, w, G)                                                                                \
    float32x4_t wv[((G) + 3) / 4];                                                                                     \
    n_wload(wv, w, Seq<((G) + 3) / 4>{})
#else
template <class V>
constexpr bool use_neon_lanes = false;
#endif

// Arrays of NT * G vectors below are indexed [t * G + o]: tile t (V::W frames each), output channel o of the group.
// a[t, o] = mixin[o] * cond[t] + bias[o]
template <class V, int R, int G, int... I>
NAM_CF_INLINE void k_init(typename V::T* a, const float* mixin, const float* bias, const typename V::T* cn,
                          std::integer_sequence<int, I...>)
{
#if defined(NAM_CF_NEON)
  if constexpr (use_neon_lanes<V>)
  {
    NAM_CF_NEON_WLOAD(mv, mixin, G);
    NAM_CF_NEON_WLOAD(bv, bias, G);
    ((a[I] = n_fma_lane<(I % G) % 4>(n_dup_lane<(I % G) % 4>(bv[(I % G) / 4]), cn[I / G], mv[(I % G) / 4])), ...);
    return;
  }
#endif
  ((a[I] = V::fma(V::bcast(mixin + (I % G) * R), cn[I / G], V::bcast(bias + (I % G) * R))), ...);
}
// a[t, o] += w[o] * x[t]
template <class V, int R, int G, int... I>
NAM_CF_INLINE void k_fma(typename V::T* a, const float* w, const typename V::T* x, std::integer_sequence<int, I...>)
{
#if defined(NAM_CF_NEON)
  if constexpr (use_neon_lanes<V>)
  {
    NAM_CF_NEON_WLOAD(wv, w, G);
    ((a[I] = n_fma_lane<(I % G) % 4>(a[I], x[I / G], wv[(I % G) / 4])), ...);
    return;
  }
#endif
  ((a[I] = V::fma(V::bcast(w + (I % G) * R), x[I / G], a[I])), ...);
}
// r[t, o] = x0[o * hs + t * W ..] + bias[o]
template <class V, int R, int G, int... I>
NAM_CF_INLINE void k_resid(typename V::T* r, const float* x0, const int hs, const float* bias,
                           std::integer_sequence<int, I...>)
{
#if defined(NAM_CF_NEON)
  if constexpr (use_neon_lanes<V>)
  {
    NAM_CF_NEON_WLOAD(bv, bias, G);
    ((r[I] = vaddq_f32(n_ld(x0 + (I % G) * hs + (I / G) * V::W), n_dup_lane<(I % G) % 4>(bv[(I % G) / 4]))), ...);
    return;
  }
#endif
  ((r[I] = V::add(V::loadu(x0 + (I % G) * hs + (I / G) * V::W), V::bcast(bias + (I % G) * R))), ...);
}
// r[t, o] += w[o] * z[t * C + j]
template <class V, int R, int G, int C, int... I>
NAM_CF_INLINE void k_fma_z(typename V::T* r, const float* w, const typename V::T* zj, std::integer_sequence<int, I...>)
{
#if defined(NAM_CF_NEON)
  if constexpr (use_neon_lanes<V>)
  {
    NAM_CF_NEON_WLOAD(wv, w, G);
    ((r[I] = n_fma_lane<(I % G) % 4>(r[I], zj[(I / G) * C], wv[(I % G) / 4])), ...);
    return;
  }
#endif
  ((r[I] = V::fma(V::bcast(w + (I % G) * R), zj[(I / G) * C], r[I])), ...);
}
// out[o * os + t * W ..] = r[t, o]
template <class V, int G, int... I>
NAM_CF_INLINE void k_store_rows(float* out, const int os, const typename V::T* r, std::integer_sequence<int, I...>)
{
  (V::storeu(out + (I % G) * os + (I / G) * V::W, r[I]), ...);
}

// Float storage whose data() is 64-byte aligned, followed by at least kAlignFloats zeros of padding (the NEON lane
// loads of a group's last weights may read a few floats past the end).
class AlignedFloats
{
public:
  void assign(const size_t count)
  {
    _storage.assign(count + 2 * kAlignFloats, 0.0f);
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

} // namespace fast_simd
} // namespace wavenet
} // namespace nam
