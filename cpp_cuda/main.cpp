#include "config.hpp"
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <utility>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
double peak() {
  PROCESS_MEMORY_COUNTERS c{};
  GetProcessMemoryInfo(GetCurrentProcess(), &c, sizeof c);
  return c.PeakWorkingSetSize / 1048576.;
}
#else
#include <sys/resource.h>
double peak() {
  rusage r{};
  getrusage(RUSAGE_SELF, &r);
#ifdef __APPLE__
  return r.ru_maxrss / 1048576.;
#else
  return r.ru_maxrss / 1024.;
#endif
}
#endif
using namespace std;

#ifndef WITH_CUDA
Result gpu(const Model &, int) {
  throw runtime_error("This executable was built with Q6_CUDA=OFF");
}
#endif

struct Stat {
  double flux, se, rse, hits;
};
Stat statFor(const Model &m, const Result &r, int g) {
  auto x = r.scores.data() + 3 * g;
  double n = m.n, mean = x[0] / n;
  double se = sqrt(max(0., (x[1] - x[0] * mean) / (n * (n - 1))));
  require(isfinite(x[0]) && isfinite(x[1]) && x[2] >= 0 && x[2] <= n,
          "Invalid tally");
  return {m.scale * mean, m.scale * se, mean ? se / mean : NAN, x[2]};
}
// Independent six-dimensional Gauss rule for a transparent source and pure absorber.
constexpr double absorberRate = 0.04;
double integral(const Model &m) {
  const double nodes[] = {-.932469514203152, -.661209386466265,
                          -.238619186083197, .238619186083197,
                          .661209386466265,  .932469514203152};
  const double weights[] = {.171324492379170, .360761573048139,
                            .467913934572691, .467913934572691,
                            .360761573048139, .171324492379170};
  auto b = m.boxes;
  double sum = 0;
  for (int i = 0; i < 46656; i++) {
    double p[6], w = 1;
    int t = i;
    for (int j = 0; j < 6; j++) {
      int k = t % 6;
      t /= 6;
      int a = j < 3 ? 2 * j : 12 + 2 * j;
      p[j] = .5 * (b[a] + b[a + 1] + nodes[k] * (b[a + 1] - b[a]));
      w *= weights[k] * .5;
    }
    double x = p[3] - p[0], y = p[4] - p[1], z = p[5] - p[2],
           rr = x * x + y * y + z * z;
    sum += w * exp(-absorberRate * (b[13] - b[12]) * sqrt(rr) / x) / rr;
  }
  return m.scale * (b[19] - b[18]) * (b[21] - b[20]) * (b[23] - b[22]) * sum /
         12.566370614359172;
}

template <class Solve>
void verifySolver(const Model &m, const Solve &solve, bool useGPU) {
  Model absorber = m;
  fill_n(absorber.rates, 12, 0.);
  absorber.rates[6] = absorber.rates[7] = absorber.rates[8] = absorberRate;
  auto test = solve(absorber);
  auto fast = statFor(absorber, test, 0);
  double exact = integral(absorber);
  cout << "Absorber MC " << fast.flux << " integral " << exact << " SE "
       << fast.se << '\n';
  require(fast.hits > 0 && test.scores[5] == 0 &&
              abs(fast.flux - exact) <= 4 * fast.se,
          "Absorber verification failed or N too small");
  if (!useGPU) {
    auto reference = cpu(m, true, 1);
    auto optimized = cpu(m, false, 1);
    require(reference.scores == optimized.scores, "CPU method mismatch");
    cout << "CPU reference and optimized tallies agree\n";
  }
}

int main(int argc, char **argv) try {
  string backend = "cpu", which = "base",
         path = "input/Two-Layer-Shield-3D.toml", output;
  int threads = 128, jobs = 1, reps = 0;
  bool ref = false, verify = false;
  map<string, string> overrides;
  for (int i = 1; i < argc; i++) {
    string k = argv[i];
    if (k == "--help") {
      cout << "q6 --backend cpu|gpu|compare --case base|thick --config FILE "
              "--method reference|optimized --histories N --seed S --jobs N "
              "--threads 64|128|256|512 --repeat N --target-rse R --verify "
              "--output FILE\n";
      return 0;
    }
    if (k == "--verify") {
      verify = true;
      continue;
    }
    if (k == "--optimized") {
      ref = false;
      continue;
    }
    require(i + 1 < argc, "Missing value " + k);
    string v = argv[++i];
    if (k == "--backend")
      backend = v;
    else if (k == "--case")
      which = v;
    else if (k == "--config")
      path = v;
    else if (k == "--output")
      output = v;
    else if (k == "--threads")
      threads = integer(v, 512);
    else if (k == "--jobs")
      jobs = integer(v, 1024);
    else if (k == "--repeat") {
      reps = integer(v, 10000);
      require(reps > 0, "Invalid repeat");
    } else if (k == "--method") {
      require(v == "reference" || v == "optimized", "Invalid method");
      ref = v == "reference";
    } else if (k == "--histories" || k == "--seed")
      overrides[k.substr(2)] = v;
    else if (k == "--target-rse")
      overrides["target_rse"] = v;
    else
      throw runtime_error("Unknown flag " + k);
  }
  bool both = backend == "compare";
  require(both || backend == "cpu" || backend == "gpu", "Invalid backend");
  require(which == "base" || which == "thick", "Invalid case");
  require(jobs > 0 && (threads == 64 || threads == 128 || threads == 256 ||
                       threads == 512),
          "Invalid thread count");
  require(!(backend == "gpu" && ref), "reference is CPU only");
  reps = both ? max(3, reps) : max(1, reps);
  Config cfg(path);
  for (auto &[k, v] : overrides)
    cfg.values[k == "target_rse" ? k : which + "." + k] = v;
  Model m = cfg.build(which);
  if (output.empty())
    output = "results/" + which + "_" + backend + (ref ? "_ref" : "") + "_n" +
             to_string(m.n) + "_s" + to_string(m.seed) + "_j" +
             to_string(jobs) + "_t" + to_string(threads) + ".csv";
  ostringstream csv;
  csv << setprecision(16)
      << "case,backend,device,N,seed,cpu_jobs,gpu_threads,group,flux,se,rse,"
         "hits,target,met,median_s,estimated_target_s,process_peak_MiB,device_"
         "buffers_bytes,trial_s\n";
  cout << setprecision(10);
  auto run = [&](bool useGPU) {
    auto solve = [&](const Model &v) {
      return useGPU ? gpu(v, threads) : cpu(v, ref, jobs);
    };
    Model small = m;
    small.n = 4096;
    solve(small);
    if (verify)
      verifySolver(m, solve, useGPU);

    vector<double> times;
    times.reserve(reps);
    Result r;
    Stat g[2];
    for (int j = 0; j < reps; j++) {
      auto start = chrono::steady_clock::now();
      auto model = cfg.build(which);
      r = solve(model);
      for (int i = 0; i < 2; i++)
        g[i] = statFor(model, r, i);
      times.push_back(
          chrono::duration<double>(chrono::steady_clock::now() - start)
              .count());
    }
    auto sorted = times;
    sort(sorted.begin(), sorted.end());
    double med = .5 * (sorted[reps / 2] + sorted[(reps - 1) / 2]);
    double ratio =
        g[0].hits && g[1].hits ? max(g[0].rse, g[1].rse) / m.target : NAN;
    cout << r.name << " median_s=" << med << " target_met=" << (ratio <= 1)
         << " device_buffers_bytes=" << r.device_bytes << '\n';
    for (int i = 0; i < 2; i++) {
      auto s = g[i];
      string group = i ? "slow" : "fast";
      cout << group << " flux=" << s.flux << " RSE=" << s.rse * 100
           << "% hits=" << s.hits << '\n';
      csv << which << ',' << (useGPU ? "gpu" : "cpu") << ',' << quoted(r.name)
          << ',' << m.n << ',' << m.seed << ',' << jobs << ',' << threads << ','
          << group << ',' << s.flux << ',' << s.se << ',' << s.rse << ','
          << s.hits << ',' << m.target << ',' << (ratio <= 1) << ',' << med
          << ',' << med * ratio * ratio << ',' << peak() << ','
          << r.device_bytes << ',';
      for (double t : times)
        csv << t << ' ';
      csv << '\n';
    }
    return make_pair(med, r);
  };
  if (both) {
    auto a = run(false), b = run(true);
    cout << "CPU/GPU speedup=" << a.first / b.first << "x\n";
    for (int i = 0; i < 2; i++) {
      auto x = statFor(m, a.second, i), y = statFor(m, b.second, i);
      cout << (i ? "slow" : "fast") << " relative difference="
           << (x.flux ? abs(y.flux / x.flux - 1) : NAN)
           << " hit delta=" << y.hits - x.hits << '\n';
    }
  } else
    run(backend == "gpu");
  auto dir = filesystem::path(output).parent_path();
  if (!dir.empty())
    filesystem::create_directories(dir);
  ofstream f(output);
  f << csv.str();
  f.close();
  require(bool(f), "Cannot write " + output);
  cout << output << '\n';
  return 0;
} catch (const exception &e) {
  cerr << "Error: " << e.what() << '\n';
  return 1;
}
