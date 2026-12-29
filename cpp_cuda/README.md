# Part B: C++17, OpenMP and CUDA

Run all commands from the [NMCTESolver repository root](../README.md). Part B does not require Python. Both parts use the same [input file](../input/Two-Layer-Shield-3D.toml). The `base` case runs 2 million histories by default; `thick` runs 10 million.

The C++ parser supports only the TOML subset used in the example. Keep arrays on one line. The parser ignores the Python-specific `title` and `method` settings. Tracking defaults to `optimized`; use `--method reference` on the CPU to compute all intersections.

## Single-core and multicore CPU runs

Build directly with GCC on Linux:

```bash
mkdir -p cpp_cuda/build-cpu
g++ -std=c++17 -O3 -fopenmp cpp_cuda/main.cpp cpp_cuda/cpu.cpp -o cpp_cuda/build-cpu/q6
./cpp_cuda/build-cpu/q6 --case base --verify
./cpp_cuda/build-cpu/q6 --case thick --jobs 1 --repeat 5 --verify
```

Alternatively, with CMake 3.20 or later, run `cmake -S cpp_cuda -B cpp_cuda/build-cpu -DQ6_CUDA=OFF` followed by `cmake --build cpp_cuda/build-cpu --parallel`. Multithreaded runs require OpenMP.

Check the CPU topology with `lscpu -e=CPU,CORE,SOCKET,NODE` and the allowed CPUs with `taskset -pc $$`. The Bash example assumes that logical CPUs 0, 2, 4 and 6 map to four distinct physical cores on one socket. Replace these IDs as needed and pin the single-threaded baseline to one of the same cores.

```bash
taskset -c 0 ./cpp_cuda/build-cpu/q6 --case thick --jobs 1 --repeat 5
OMP_DYNAMIC=false OMP_PROC_BIND=close OMP_DISPLAY_AFFINITY=true OMP_PLACES='{0},{2},{4},{6}' \
  taskset -c 0,2,4,6 ./cpp_cuda/build-cpu/q6 --case thick --jobs 4 --repeat 5
```

## Single-GPU runs

Install a compatible NVIDIA driver, the CUDA Toolkit and CMake. The example uses CMake 3.24 or later with a locally visible GPU. For cross-compilation, replace `native` with the target architecture, such as `80` for A100 or `90` for H100 and H200.

```bash
cmake -S cpp_cuda -B cpp_cuda/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build cpp_cuda/build --parallel
ctest --test-dir cpp_cuda/build --output-on-failure
./cpp_cuda/build/q6 --backend gpu --case thick --threads 128 --repeat 11 --verify
./cpp_cuda/build/q6 --backend compare --case thick --jobs 1 --repeat 5
```

CTest covers the CPU backend and invalid input. The last two commands verify the GPU backend and compare it with the CPU. `--verify` checks a pure absorber against a six-dimensional integral. On the CPU it also checks that both tracking methods produce identical tallies. Both backends use FP64 and the same Philox stream per history. Different reduction orders can cause small rounding differences.

## Results and timing

CSV files go to `results/` by default. Use `--output` to choose another path. Reported times are medians after warm-up and include model construction, transport, reduction and statistics. GPU timings also include device allocation and transfers. Initial CUDA context creation, verification and file I/O are excluded. `device_buffers_bytes` counts explicit device buffers, not peak GPU memory usage.

Repeating a fixed seed measures timing variability, not additional independent samples. For speedup comparisons, keep the case, history count, seed, precision and tracking method identical.

## Reducing warp divergence

`Particle::advance` advances a particle by one flight. After scattering, the thread keeps the particle's position, energy group, region and random number state. After absorption or leakage, it scores the completed history and can start another on the next iteration, even while other lanes in the warp are still tracking longer histories. The CPU processes one complete history at a time.

Thread `tid` processes histories `tid + j × gridDim.x × blockDim.x` without a global queue or atomic work allocation. Philox uses the history ID, so changing the block or grid size changes work assignment and reduction order, not the random stream. Even lanes with no histories participate in the final reduction.

The grid size is capped at 1,024 threads per SM on compute capability 12.0 and 4,096 elsewhere. This limits the total grid size, not the number of resident threads. The strategy reduces waiting caused by uneven history lengths but does not eliminate branches such as material selection.

## Benchmarking longer runs

On fast GPUs such as the H200, use 200 million histories per run to reduce the relative cost of fixed overhead. This changes the sample count without changing the physical model or the default input file. In the Linux example, replace CPU 0 with an available core:

```bash
taskset -c 0 ./cpp_cuda/build/q6 --backend cpu --jobs 1 --method optimized --case thick --histories 200000000 --seed 317 --repeat 3
./cpp_cuda/build/q6 --backend gpu --case thick --histories 200000000 --seed 317 --threads 128 --repeat 11
```

The default warm-up runs only 4,096 histories. The CSV does not include clock frequencies. Record warm-up duration, background load, each worker core's busy frequency, and the selected GPU's SM and memory clocks separately. A requested frequency is not a measurement. For parallel efficiency `T₁ / (p × Tₚ)`, use the single-threaded baseline on the same CPU. Report dynamic frequency scaling, fixed frequency targets and simultaneous multithreading (SMT) separately.

The CUDA kernel takes the read-only model by value, avoiding two separate uploads. Each flight reuses FP64 reciprocals of the three direction components and handles rays parallel to coordinate planes separately. The CPU uses direct division. Since reciprocal multiplication can differ from division in the last bits, compare hit counts, fluxes and standard errors. Fast math is disabled. To vary the block size, pass one of `64`, `128`, `256` or `512` to `--threads`.
