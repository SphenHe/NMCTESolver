#pragma once
#include <array>
#include <cstddef>
#include <string>

struct Model {
  // Source, two slabs, detector: (xmin, xmax, ymin, ymax, zmin, zmax).
  double boxes[24]{}, rates[12]{}, scale = 0, target = 0;
  unsigned long long n = 0;
  unsigned seed = 0;
};
// (sum of chords, sum of squared chords, hit count) for fast then slow.
using Scores = std::array<double, 6>;
struct Result {
  Scores scores{};
  std::string name;
  std::size_t device_bytes = 0;
};
Result cpu(const Model &, bool reference, int jobs);
Result gpu(const Model &, int threads);
