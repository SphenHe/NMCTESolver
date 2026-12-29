#pragma once
#ifndef __CUDACC__
#include <cmath>
using std::cos;
using std::fmax;
using std::fmin;
using std::log;
using std::sin;
using std::sqrt;
#define DEV inline
#else
#define DEV __device__ __forceinline__
#endif
using U = unsigned int;
using L = unsigned long long;
struct Stream {
  U a, b, c, d, index, seed, lo, hi, block;
  DEV void refill() {
    U x = block++, y = 0, z = lo, w = hi, k = seed, j = 0;
#ifdef __CUDACC__
#pragma unroll
#endif
    for (int i = 0; i < 10; i++) {
      L p = 0xD2511F53ULL * x, q = 0xCD9E8D57ULL * z;
      x = U(q >> 32) ^ y ^ k;
      y = U(q);
      z = U(p >> 32) ^ w ^ j;
      w = U(p);
      k += 0x9E3779B9U;
      j += 0xBB67AE85U;
    }
    a = x;
    b = y;
    c = z;
    d = w;
    index = 0;
  }
  DEV double next() {
    if (index == 4)
      refill();
    U v = index == 0 ? a : index == 1 ? b : index == 2 ? c : d;
    ++index;
    return (double(v) + 0.5) * 2.3283064365386962890625e-10;
  }
};
// Reuse one FP64 reciprocal per direction on CUDA. Keep the CPU's direct
// divisions as an independent numerical baseline, including parallel rays.
struct RayAxis {
  double p, u;
#ifdef __CUDACC__
  double inv = u == 0 ? 0 : 1.0 / u;
#endif
  DEV double distance(double face) const {
#ifdef __CUDACC__
    return (face - p) * inv;
#else
    return (face - p) / u;
#endif
  }
  DEV double exit1(double a, double b) const {
    return u == 0 ? 1.e300 : distance(u > 0 ? b : a);
  }
  DEV void clip(double a, double b, double &l, double &h) const {
    if (u == 0) {
      if (p < a || p > b)
        h = 0;
      return;
    }
    double s = distance(a), t = distance(b);
    l = fmax(l, fmin(s, t));
    h = fmin(h, fmax(s, t));
  }
};
struct Particle {
  Stream rng;
  double x, y, z;
  int region, g;

  DEV void birth(const double *B, L id, U seed) {
    rng = {0, 0, 0, 0, 4, seed, U(id), U(id >> 32), 0};
    x = B[0] + (B[1] - B[0]) * rng.next();
    y = B[2] + (B[3] - B[2]) * rng.next();
    z = B[4] + (B[5] - B[4]) * rng.next();
    region = g = 0;
  }

  // Advance one flight. Only a scatter keeps this history alive.
  template <bool reference = false>
  DEV bool advance(const double *B, const double *R, double &score) {
    score = 0;
    double u = 2 * rng.next() - 1, angle = 6.283185307179586 * rng.next();
    double r = sqrt(fmax(0., 1 - u * u)), v = r * cos(angle),
           w = r * sin(angle);
    double tau = -log(rng.next());
    RayAxis X{x, u}, Y{y, v}, Z{z, w};
    double side = fmin(Y.exit1(B[8], B[9]), Z.exit1(B[10], B[11]));
    int step = u > 0 ? 1 : -1;
    double lo[4] = {}, hi[4] = {};
    if constexpr (reference) {
      for (int k = 0; k < 4; k++) {
        const double *q = B + 6 * k;
        hi[k] = 1e300;
        X.clip(q[0], q[1], lo[k], hi[k]);
        Y.clip(q[2], q[3], lo[k], hi[k]);
        Z.clip(q[4], q[5], lo[k], hi[k]);
      }
    }
    for (int k = reference ? (u > 0 ? 0 : 2) : region; k >= 0 && k < 3;
         k += step) {
      double l = 0, h = side;
      if constexpr (reference) {
        l = lo[k];
        h = hi[k];
      } else {
#ifdef __CUDACC__
        // Fixed offsets let CUDA broadcast kernel parameters across a warp.
        X.clip(k == 0 ? B[0] : (k == 1 ? B[6] : B[12]),
               k == 0 ? B[1] : (k == 1 ? B[7] : B[13]), l, h);
#else
        X.clip(B[6 * k], B[6 * k + 1], l, h);
#endif
        if (k == 0) {
          Y.clip(B[2], B[3], l, h);
          Z.clip(B[4], B[5], l, h);
        }
      }
      if (h <= l)
        continue;
      const double *rate = R + (k == 2 ? 6 : 0) + 3 * g;
      double depth = rate[0] * (h - l);
      if (tau >= depth) {
        tau -= depth;
        continue;
      }
      double p = rng.next() * rate[0];
      if (p < rate[1])
        return false;
      if (p >= rate[2])
        g = 1;
      double t = l + tau / rate[0];
      x += t * u;
      y += t * v;
      z += t * w;
      region = k;
      return true;
    }
    if constexpr (reference) {
      score = (g ? -1. : 1.) * fmax(0., hi[3] - lo[3]);
    } else if (u > 0 && x + side * u > B[18]) {
      double l = X.distance(B[18]), h = X.distance(B[19]);
      Y.clip(B[20], B[21], l, h);
      Z.clip(B[22], B[23], l, h);
      score = (g ? -1. : 1.) * fmax(0., h - l);
    }
    return false;
  }
};

// Positive chord = fast, negative chord = slow. A miss contributes zero.
template <bool reference = false>
DEV double walk(const double *B, const double *R, L id, U seed) {
  Particle p;
  p.birth(B, id, seed);
  double score;
  while (p.advance<reference>(B, R, score)) {}
  return score;
}

#undef DEV
