# NMCTESolver

NMCTESolver simulates three-dimensional, two-group neutron transport through a two-layer shield using Monte Carlo methods (Problem 6). Both implementations read the same [input file](input/Two-Layer-Shield-3D.toml). You can set up either one independently. Run all commands from the repository root.

| Part | Implementation | Use it for |
|---|---|---|
| [A](#part-a-python-and-numba) | Python / Numba | Single-threaded simulation, verification, precision studies and plotting |
| [B](cpp_cuda/README.md) | C++17 / OpenMP / CUDA | Single-core benchmarks, multicore scaling and single-GPU acceleration |

Parts A and B use different random streams. Compare their flux estimates using statistical uncertainties, not exact equality. For GPU speedups, use the optimized single-threaded CPU backend in Part B as the baseline. Part A plots require HDF5 data, not the CSV files from Part B.

## Part A: Python and Numba

Use Python 3.11 or later. Activate a virtual environment, then install the dependencies and run the examples below. HDF5 files are generated locally and are not tracked in Git. Before using `--skip-calc`, run the case once with the same settings.

```bash
python -m pip install -r requirements.txt
python main.py --config input/Two-Layer-Shield-3D.toml --case base
python main.py --case thick --method optimized --target-rse 0.05
python main.py --case thick --optimized --skip-calc
python -m pytest -q
python verify.py
python verify.py --downscatter
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python benchmark.py  # Linux
```

### Model and tracking

Use `--input` as an alias for `--config`. Coordinates are in cm, macroscopic cross sections in cm⁻¹. The uniform fast source box and first slab use material one. The second slab uses material two. All other space is vacuum. Isotropic source and scattering directions use uniform direction cosine and azimuth. Each flight consumes exponential optical depth in ordered box intersections; absorption ends the history and downscatter is irreversible. `--optimized` skips boxes behind the ray and delays intersections until needed, without changing random draws.

`--method reference|optimized` overrides TOML `method`. The optimized tracker starts in the current material, shares the side-wall distance between slabs and rejects side leakage before detector scoring. This assumes ordered full-width slabs and a downstream vacuum detector. It changes neither history weights nor random draws. `--histories` and `--seed` override each case's TOML values (base: 2000000/127, thick: 10000000/317).

### Outputs and statistical uncertainty

`postprocess.run_case` writes `output/<title>_<case>_<method>_<histories>_<seed>/data/`. `plot_transport.py` plots ±1 standard error under `figures/` unless `--skip-plot` is used. `--output PATH.h5` places the PNG beside that file. `--skip-calc --output PATH.h5` plots an existing result without reading TOML.

Each history contributes its detector chord (zero for misses) times source rate divided by detector volume. JSON stdout and HDF5 groups `fast` and `slow` contain `flux` and sample standard error `se` in n cm⁻² s⁻¹, fractional `rse` (null/NaN without hits), and `hits`. Zero hits alone cannot establish zero physical flux.

`target_met` requires both RSEs to be defined and ≤ `target_rse` (default 0.05). This is a fixed-size check, not early stopping. `estimated_histories` extrapolates N × (max RSE / target)², rounded up; the benchmark scales elapsed time accordingly. No estimate is available without hits in both groups.

### Verification and benchmarks

`python verify.py --downscatter` checks both detector groups against independent Gauss–Legendre integrals. It retains the configured geometry and source strength, makes material one vacuum and sets material two to `[0.015, 0, 0.040, 0.060, 0]` cm⁻¹. Fast particles arrive uncollided (6-D integral); slow particles scatter exactly once (9-D integral). Each leg uses `exp(-Σt ℓ)/(4πR²)`. Average over the source and detector, but integrate the collision point over the actual slab volume with factor Σs,1→2. This tests downscatter and both track-length tallies, not repeated scattering in the full model.

The default is 20 million histories per case (seeds 8217/8291); use `--histories 100000` for a quick check. `results/downscatter.json` reports three quadrature levels (source/detector order k, slab orders m/2, m, m), their last relative change, signed relative bias, RSE and `z = (MC − reference)/SE`. Check that quadrature changes are negligible relative to RSE before interpreting z. No hits means undefined RSE and z. This output is separate from the pure-absorption check.

| Example | Histories | Fast flux (RSE) | Slow flux (RSE) |
|---|---:|---:|---:|
| base | 2,000,000 | 3.6921e-6 (3.08%) | 2.9157e-6 (3.55%) |
| thick | 10,000,000 | 5.5707e-7 (3.55%) | 3.6705e-7 (4.50%) |

`verify.py` compares a pure absorbing second slab with independent six-dimensional Gauss integration of the attenuated point-source kernel; this checks geometry, attenuation and normalization, not general scattering. `benchmark.py` records three paired runs per case in `results/benchmark.json`, including initialization but excluding JIT, file I/O and process launch. Runs reuse seeds for timing, not additional precision. Peak RSS includes the warmed Python runtime. `results/validation.json` contains the simplified-case checks.

### Precision versus runtime for the thick shield

```bash
python benchmark.py --budgets 2000000 4000000 6000000 8000000 9000000 10000000
```

On Linux, the benchmark runs each tracking method three times per history count, in ascending order. Each run restarts from the same seed, so the samples overlap and must not be pooled.

In `results/precision.json`, `first_tested_budget_meeting_target` identifies the smallest **tested** history count at which both groups meet the configured relative standard error (RSE) target. It is `null` if none qualify. `median_s` is the median runtime for one complete run at that count, not the cumulative cost of the sweep. `estimated_seconds` is an extrapolation.

### Independent reference calculation

The optional C++17 reference solver uses null collisions and a next-event estimator. It uses the original problem parameters and does not read the TOML file.

```bash
mkdir -p output
g++ -O3 -std=c++17 reference/check_mc.cpp -o output/check_mc
./output/check_mc
```

Each row reports the shield's downstream boundary, group index, history count, flux and standard error. Unlike a deterministic integral, this reference has sampling uncertainty. To compare two independent simulations, divide the flux difference by `sqrt(SE₁² + SE₂²)`.
