#include "model.hpp"
#include "walk.hpp"
#include <stdexcept>
template <bool ref> Result run(const Model &m, int jobs) {
  double a = 0, b = 0, c = 0, d = 0, e = 0, f = 0;
#ifdef _OPENMP
#pragma omp parallel for num_threads(jobs) schedule(static)                    \
    reduction(+ : a, b, c, d, e, f) if (jobs > 1)
#else
  if (jobs != 1)
    throw std::runtime_error("Rebuild with OpenMP for --jobs > 1");
#endif
  for (long long i = 0; i < (long long)m.n; ++i) {
    double s = walk<ref>(m.boxes, m.rates, i, m.seed);
    if (s > 0) {
      a += s;
      b += s * s;
      c++;
    }
    if (s < 0) {
      d -= s;
      e += s * s;
      f++;
    }
  }
  return {{a, b, c, d, e, f}, ref ? "cpu-reference" : "cpu-optimized", 0};
}
Result cpu(const Model &m, bool ref, int jobs) {
  return ref ? run<true>(m, jobs) : run<false>(m, jobs);
}
