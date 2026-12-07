// Checks the fixed-shape WaveNet fast paths (classic_fast for A1 captures, a2_fused for A2 submodels) against the
// generic WaveNet, per instruction set, and times them.
//
//   verify_fast_paths [--seconds S] [--bench-iters N] [--bench-blocks 64,128] [--no-bench] [--quick-bench]
//                     [--save-golden DIR] [--check-golden DIR] model.nam...
//
// For every WaveNet a fast path accepts (SlimmableContainer files are checked submodel by submodel):
//   - error of each instruction set's output against the generic WaveNet (the reference the fast paths replace);
//   - whether each instruction set gives bit-identical output for every host block size (1 .. 4096 and a random
//     sequence), so the sound never depends on where the host's block boundaries fall;
//   - whether the SIMD output is bit-identical to the scalar fast path;
//   - with --check-golden, whether each output is bit-identical to an earlier --save-golden run (guards
//     optimizations that must not change a single sample);
//   - processing speed, generic vs scalar vs SIMD.
// Exit code 1 if any fast path output depends on the block size or strays from the generic WaveNet by more than
// float rounding.
//
// Build it from the same single translation unit as the plugin, e.g. on macOS:
//   clang++ -std=c++20 -O3 -I Dependencies/eigen -I Dependencies/nlohmann tools/verify_fast_paths.cpp nam_core_aio.cpp

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "NAM/activations.h"
#include "NAM/dsp.h"
#include "NAM/wavenet/a2_fused.h"
#include "NAM/wavenet/classic_fast.h"
#include "NAM/wavenet/model.h"
#include "json.hpp"

namespace
{
using Isa = nam::wavenet::classic_fast::Isa;
using Clock = std::chrono::steady_clock;

struct Options
{
  double seconds = 10.0;
  int bench_iters = 3;
  bool bench = true;
  bool quick_bench = false; // time only the default (Auto) instruction set
  std::vector<int> bench_blocks = {128};
  std::string save_golden; // directory: write each instruction set's output
  std::string check_golden; // directory: require bit-identical output to a previous --save-golden run
};

std::string file_key(std::string s)
{
  for (auto& c : s)
    if (!std::isalnum(static_cast<unsigned char>(c)))
      c = '_';
  return s;
}

// Returns false if the golden file exists and differs; prints the outcome.
bool golden(const Options& o, const std::string& label, const char* isa, const std::vector<double>& out)
{
  const std::string key = file_key(label) + "." + isa + ".f64";
  if (!o.save_golden.empty())
    std::ofstream(o.save_golden + "/" + key, std::ios::binary)
      .write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(double)));
  if (o.check_golden.empty())
    return true;
  std::ifstream f(o.check_golden + "/" + key, std::ios::binary);
  std::vector<double> g(out.size());
  if (!f.read(reinterpret_cast<char*>(g.data()), static_cast<std::streamsize>(g.size() * sizeof(double))))
  {
    std::printf(" | golden: MISSING");
    return false;
  }
  size_t diff = 0;
  for (size_t i = 0; i < out.size(); i++)
    diff += std::memcmp(&out[i], &g[i], sizeof(double)) != 0;
  if (diff == 0)
    std::printf(" | golden: identical");
  else
    std::printf(" | golden: %zu samples DIFFER", diff);
  return diff == 0;
}

enum class Path
{
  None,
  Classic,
  A2
};

Path fast_path_for(const nlohmann::json& config)
{
  if (nam::wavenet::classic_fast::is_classic_shape(config))
    return Path::Classic;
  if (nam::wavenet::a2_fused::is_a2_shape(config))
    return Path::A2;
  return Path::None;
}

std::unique_ptr<nam::DSP> make_generic(const nlohmann::json& model, const double sr)
{
  auto cfg = nam::wavenet::parse_config_json(model["config"], sr);
  return cfg.create(model["weights"].get<std::vector<float>>(), sr);
}

std::unique_ptr<nam::DSP> make_fast(const Path path, const nlohmann::json& model, const double sr, const Isa isa)
{
  const auto weights = model["weights"].get<std::vector<float>>();
  if (path == Path::Classic)
  {
    nam::wavenet::classic_fast::set_isa(isa);
    return nam::wavenet::classic_fast::create_classic_fast_config(model["config"], sr)->create(weights, sr);
  }
  nam::wavenet::a2_fused::set_isa(isa);
  return nam::wavenet::a2_fused::create_a2_fused_config(model["config"], sr)->create(weights, sr);
}

// Guitar-like test signal: plucked notes with harmonics and decays, a few levels from soft to hot, silences,
// and a little noise, so every layer sees both tiny and large values.
std::vector<double> make_input(const double sr, const double seconds)
{
  const int n = static_cast<int>(sr * seconds);
  std::vector<double> x(n, 0.0);
  std::mt19937 rng(1234);
  std::uniform_real_distribution<double> uni(-1.0, 1.0);
  const double notes[] = {82.41, 110.0, 146.83, 196.0, 246.94, 329.63, 98.0, 164.81, 220.0, 293.66};
  const double levels[] = {0.05, 0.2, 0.5, 0.9};
  const int note_len = static_cast<int>(0.4 * sr);
  int k = 0;
  for (int start = 0; start < n; start += note_len, k++)
  {
    if (k % 7 == 6)
      continue; // silence
    const double f0 = notes[k % 10];
    const double amp = levels[k % 4];
    for (int i = 0; i < note_len && start + i < n; i++)
    {
      const double t = i / sr;
      double s = 0.0;
      for (int h = 1; h <= 8; h++)
        s += std::sin(2.0 * M_PI * f0 * h * t + h) * std::exp(-t * (2.0 + h)) / h;
      x[start + i] += amp * s;
    }
  }
  for (auto& v : x)
    v += 1e-4 * uni(rng);
  return x;
}

std::vector<double> render(nam::DSP& dsp, const std::vector<double>& in, const std::vector<int>& blocks,
                           const double sr)
{
  int max_block = 1;
  for (int b : blocks)
    max_block = std::max(max_block, b);
  dsp.Reset(sr, max_block);
  std::vector<double> out(in.size(), 0.0);
  size_t pos = 0;
  for (size_t bi = 0; pos < in.size(); bi++)
  {
    const int n = static_cast<int>(std::min<size_t>(blocks[bi % blocks.size()], in.size() - pos));
    double* ip = const_cast<double*>(in.data() + pos);
    double* op = out.data() + pos;
    dsp.process(&ip, &op, n);
    pos += n;
  }
  return out;
}

struct Diff
{
  double max_abs = 0.0;
  double rms = 0.0;
  double ref_rms = 0.0;
  size_t mismatches = 0;
  double db() const { return rms == 0.0 ? -INFINITY : 20.0 * std::log10(rms / ref_rms); }
};

Diff compare(const std::vector<double>& a, const std::vector<double>& ref)
{
  Diff d;
  double se = 0.0, sr = 0.0;
  for (size_t i = 0; i < a.size(); i++)
  {
    const double e = a[i] - ref[i];
    if (std::memcmp(&a[i], &ref[i], sizeof(double)) != 0)
      d.mismatches++;
    d.max_abs = std::max(d.max_abs, std::fabs(e));
    se += e * e;
    sr += ref[i] * ref[i];
  }
  d.rms = std::sqrt(se / a.size());
  d.ref_rms = std::sqrt(sr / a.size());
  return d;
}

double bench(nam::DSP& dsp, const std::vector<double>& in, const int block, const double sr, const int iters)
{
  std::vector<double> out(in.size());
  dsp.Reset(sr, block);
  double best = 1e30;
  for (int it = 0; it < iters + 1; it++) // first pass warms caches
  {
    const auto t0 = Clock::now();
    for (size_t pos = 0; pos < in.size(); pos += block)
    {
      const int n = static_cast<int>(std::min<size_t>(block, in.size() - pos));
      double* ip = const_cast<double*>(in.data() + pos);
      double* op = out.data() + pos;
      dsp.process(&ip, &op, n);
    }
    const double s = std::chrono::duration<double>(Clock::now() - t0).count();
    if (it > 0)
      best = std::min(best, s);
  }
  return best;
}

const char* isa_name(const Isa isa)
{
  switch (isa)
  {
    case Isa::Scalar: return "scalar";
    case Isa::Simd4:
#if defined(__aarch64__) || defined(_M_ARM64)
      return "neon";
#else
      return "sse";
#endif
    case Isa::Avx2: return "avx2";
    default: return "auto";
  }
}

bool check_model(const std::string& label, const nlohmann::json& model, const Options& o)
{
  const Path path = fast_path_for(model["config"]);
  if (path == Path::None)
  {
    std::printf("%-60s  [skip: no fast path for this shape]\n", label.c_str());
    return true;
  }
  const double sr = model.value("sample_rate", 48000.0);
  const auto input = make_input(sr, o.seconds);

  auto generic = make_generic(model, sr);
  const auto ref = render(*generic, input, {512}, sr);

  // Block size sequences every instruction set must render bit-identically.
  std::vector<std::vector<int>> schedules = {{1}, {3}, {4}, {5}, {17}, {64}, {127}, {128}, {129}, {256}, {4096}};
  {
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> d(1, 1024);
    std::vector<int> r(997);
    for (auto& v : r)
      v = d(rng);
    schedules.push_back(r);
  }

  std::printf("%s  (%s, %.0f Hz, ref rms %.3g)\n", label.c_str(), path == Path::Classic ? "A1 classic_fast" : "A2 a2_fused",
              sr, compare(ref, ref).ref_rms);
  bool ok = true;
  std::vector<std::vector<double>> isa_out;
  std::vector<Isa> isas = {Isa::Scalar, Isa::Simd4};
#if defined(_M_X64) && defined(_MSC_VER) && !defined(__clang__)
  isas.push_back(Isa::Avx2);
#endif
  for (const Isa isa : isas)
  {
    auto dsp = make_fast(path, model, sr, isa);
    const auto base = render(*dsp, input, {512}, sr);
    const Diff vs_ref = compare(base, ref);
    size_t worst_mismatch = 0;
    double worst_abs = 0.0;
    for (const auto& s : schedules)
    {
      const Diff d = compare(render(*dsp, input, s, sr), base);
      worst_mismatch = std::max(worst_mismatch, d.mismatches);
      worst_abs = std::max(worst_abs, d.max_abs);
    }
    // Float rounding relative to the signal, with headroom for high-gain models that amplify it.
    const bool close = vs_ref.max_abs <= 1e-3 * std::max(1.0, vs_ref.ref_rms) && vs_ref.db() < -80.0;
    const bool block_exact = worst_mismatch == 0;
    ok = ok && close && block_exact;
    std::printf("  %-7s vs generic: max |err| %.3g, err rms %.1f dB  | block-size independent: %s", isa_name(isa),
                vs_ref.max_abs, vs_ref.db(), block_exact ? "bit-exact" : "NO");
    if (!block_exact)
      std::printf(" (%zu samples differ, max %.3g)", worst_mismatch, worst_abs);
    ok = golden(o, label, isa_name(isa), base) && ok;
    std::printf("%s\n", close ? "" : "  <-- TOO FAR FROM GENERIC");
    isa_out.push_back(base);
  }
  const Diff cross = compare(isa_out.back(), isa_out.front());
  std::printf("  %s vs scalar: %s\n", isa_name(isas.back()),
              cross.mismatches == 0 ? "bit-identical" : ("max |diff| " + std::to_string(cross.max_abs)).c_str());

  for (const int block : o.bench ? o.bench_blocks : std::vector<int>{})
  {
    const double audio_s = input.size() / sr;
    if (o.quick_bench)
    {
      auto fv = make_fast(path, model, sr, Isa::Auto);
      std::printf("  speed @%d: auto %.1fx RT\n", block, audio_s / bench(*fv, input, block, sr, o.bench_iters));
      continue;
    }
    const double tg = bench(*generic, input, block, sr, o.bench_iters);
    auto fs = make_fast(path, model, sr, Isa::Scalar);
    const double ts = bench(*fs, input, block, sr, o.bench_iters);
    auto fv = make_fast(path, model, sr, Isa::Auto);
    const double tv = bench(*fv, input, block, sr, o.bench_iters);
    std::printf("  speed @%d: generic %.0fx RT | scalar %.0fx RT (%.2fx) | auto %.0fx RT (%.2fx vs generic)\n", block,
                audio_s / tg, audio_s / ts, tg / ts, audio_s / tv, tg / tv);
  }
  return ok;
}

} // namespace

int main(int argc, char** argv)
{
  Options o;
  std::vector<std::string> files;
  for (int i = 1; i < argc; i++)
  {
    const std::string a = argv[i];
    if (a == "--seconds" && i + 1 < argc)
      o.seconds = std::atof(argv[++i]);
    else if (a == "--bench-iters" && i + 1 < argc)
      o.bench_iters = std::atoi(argv[++i]);
    else if (a == "--no-bench")
      o.bench = false;
    else if (a == "--quick-bench")
      o.quick_bench = true;
    else if (a == "--bench-blocks" && i + 1 < argc)
    {
      o.bench_blocks.clear();
      for (const char* p = argv[++i]; *p;)
      {
        o.bench_blocks.push_back(std::atoi(p));
        while (*p && *p != ',')
          p++;
        if (*p == ',')
          p++;
      }
    }
    else if (a == "--save-golden" && i + 1 < argc)
      o.save_golden = argv[++i];
    else if (a == "--check-golden" && i + 1 < argc)
      o.check_golden = argv[++i];
    else
      files.push_back(a);
  }
  if (files.empty())
  {
    std::fprintf(stderr, "usage: %s [--seconds S] [--bench-iters N] [--bench-blocks 64,128] [--no-bench] [--quick-bench] [--save-golden DIR] "
                 "[--check-golden DIR] model.nam...\n", argv[0]);
    return 2;
  }

  nam::activations::Activation::enable_fast_tanh(); // as GENOME's NamModel does

  bool ok = true;
  for (const auto& f : files)
  {
    nlohmann::json j;
    try
    {
      std::ifstream(f) >> j;
    }
    catch (const std::exception& e)
    {
      std::printf("%s: cannot parse (%s)\n", f.c_str(), e.what());
      ok = false;
      continue;
    }
    const std::string name = f.substr(f.find_last_of("/\\") + 1);
    if (j.value("architecture", "") == "SlimmableContainer")
    {
      int i = 0;
      for (const auto& sub : j["config"]["submodels"])
      {
        nlohmann::json m = sub["model"];
        if (!m.contains("sample_rate") && j.contains("sample_rate"))
          m["sample_rate"] = j["sample_rate"];
        ok = check_model(name + " [sub " + std::to_string(i++) + "]", m, o) && ok;
      }
    }
    else if (j.value("architecture", "") == "WaveNet")
      ok = check_model(name, j, o) && ok;
    else
      std::printf("%-60s  [skip: %s]\n", name.c_str(), j.value("architecture", "?").c_str());
  }
  std::printf("\n%s\n", ok ? "ALL OK" : "FAILURES");
  return ok ? 0 : 1;
}
