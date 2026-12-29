#include "model.hpp"
#include "walk.hpp"
#include <cuda_runtime.h>
#include <stdexcept>
// Older toolkits/targets still support passing the model by value.
#if CUDART_VERSION >= 12000 && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
#define Q6_GRID_CONSTANT __grid_constant__
#else
#define Q6_GRID_CONSTANT
#endif
extern "C" __global__ void histories(const Q6_GRID_CONSTANT Model m, double *out) {
  L tid = L(blockIdx.x) * blockDim.x + threadIdx.x;
  double a = 0, b = 0, c = 0, d = 0, e = 0, f = 0;
  // Flatten the history/flight loops: a finished lane can start its next
  // grid-stride history while other lanes continue scattering.
  Particle p;
  bool alive = false;
  for (L i = tid; i < m.n;) {
    if (!alive)
      p.birth(m.boxes, i, m.seed);
    double s;
    alive = p.advance(m.boxes, m.rates, s);
    if (alive)
      continue;
    i += L(gridDim.x) * blockDim.x;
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
  // All lanes participate, including lanes with no histories.
  for (int offset = 16; offset; offset >>= 1) {
    a += __shfl_down_sync(0xffffffff, a, offset);
    b += __shfl_down_sync(0xffffffff, b, offset);
    c += __shfl_down_sync(0xffffffff, c, offset);
    d += __shfl_down_sync(0xffffffff, d, offset);
    e += __shfl_down_sync(0xffffffff, e, offset);
    f += __shfl_down_sync(0xffffffff, f, offset);
  }
  if ((threadIdx.x & 31) == 0) {
    double *p = out + 6 * (tid >> 5);
    p[0] = a;
    p[1] = b;
    p[2] = c;
    p[3] = d;
    p[4] = e;
    p[5] = f;
  }
}
// One block per statistic. Transfer only six doubles to the host.
__global__ void reduce6(const double *part, int count, double *out) {
  __shared__ double scratch[256];
  int t = threadIdx.x;
  double sum = 0;
  for (int i = t; i < count; i += 256)
    sum += part[6 * i + blockIdx.x];
  scratch[t] = sum;
  __syncthreads();
  for (int s = 128; s; s >>= 1) {
    if (t < s)
      scratch[t] += scratch[t + s];
    __syncthreads();
  }
  if (t == 0)
    out[blockIdx.x] = scratch[0];
}
static void check(cudaError_t err) {
  if (err != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(err));
}
struct Allocation {
  double *p = nullptr;
  ~Allocation() {
    if (p)
      cudaFree(p);
  }
};
Result gpu(const Model &m, int threads) {
  int id;
  check(cudaGetDevice(&id));
  cudaDeviceProp props{};
  check(cudaGetDeviceProperties(&props, id));
  // A shorter grid gives each lane more histories to absorb flight-count
  // variation. SM 12.0 benefited in the sweep; retain the prior cap elsewhere.
  int lanesPerSM = (props.major == 12 && props.minor == 0) ? 1024 : 4096;
  L limit = L(props.multiProcessorCount) * lanesPerSM / threads;
  L need = (m.n + threads - 1) / threads;
  int blocks = int(need < limit ? need : limit), warps = blocks * threads / 32;
  Result result{{}, props.name, (6 + 6 * size_t(warps)) * sizeof(double)};
  Allocation mem;
  check(cudaMalloc(&mem.p, result.device_bytes));
  double *out = mem.p, *part = out + 6;
  histories<<<blocks, threads>>>(m, part);
  check(cudaGetLastError());
  reduce6<<<6, 256>>>(part, warps, out);
  check(cudaGetLastError());
  check(cudaMemcpy(result.scores.data(), out, 6 * sizeof(double),
                   cudaMemcpyDeviceToHost));
  return result;
}
