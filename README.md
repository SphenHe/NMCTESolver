# NMCTESolver

HDF5 files are local outputs, not included in Git. Run the case once before using `--skip-calc` with the same settings.

Python 3.11+ / Numba single-thread analog Monte Carlo solver for Q6. From this directory, with a virtual environment active:

```bash
python -m pip install -r requirements.txt
python main.py --config input/Two-Layer-Shield-3D.toml --case base
python main.py --case thick --method optimized --target-rse 0.05
python main.py --case thick --optimized --skip-calc
python -m pytest -q
python verify.py
OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python benchmark.py  # Linux
```

Use `--input` as an alias for `--config`. Coordinates are in cm, macroscopic cross sections in cm⁻¹. The uniform fast source box and first slab use material one. The second slab uses material two. All other space is vacuum. Isotropic source and scattering directions use uniform direction cosine and azimuth. Each flight consumes exponential optical depth in ordered box intersections; absorption ends the history and downscatter is irreversible. `--optimized` skips boxes behind the ray and delays intersections until needed, without changing random draws.

`--method reference|optimized` overrides TOML `method`. The optimized tracker starts in the current material, shares the side-wall distance between slabs and rejects side leakage before detector scoring. This assumes ordered full-width slabs and a downstream vacuum detector. It changes neither history weights nor random draws. `--histories` and `--seed` override each case's TOML values (base: 2000000/127, thick: 10000000/317).

`postprocess.run_case` writes `output/<title>_<case>_<method>_<histories>_<seed>/data/`. `plot_transport.py` plots ±1 standard error under `figures/` unless `--skip-plot` is used. `--output PATH.h5` places the PNG beside that file. `--skip-calc --output PATH.h5` plots an existing result without reading TOML.

Each history contributes its detector chord (zero for misses) times source rate divided by detector volume. JSON stdout and HDF5 groups `fast` and `slow` contain `flux` and sample standard error `se` in n cm⁻² s⁻¹, fractional `rse` (null/NaN without hits), and `hits`. Zero hits alone cannot establish zero physical flux.

`target_met` requires both RSEs to be defined and ≤ `target_rse` (default 0.05). This is a fixed-size check, not early stopping. `estimated_histories` extrapolates N × (max RSE / target)², rounded up; the benchmark scales elapsed time accordingly. No estimate is available without hits in both groups.

| Example | Histories | Fast flux (RSE) | Slow flux (RSE) |
|---|---:|---:|---:|
| base | 2,000,000 | 3.6921e-6 (3.08%) | 2.9157e-6 (3.55%) |
| thick | 10,000,000 | 5.5707e-7 (3.55%) | 3.6705e-7 (4.50%) |

`verify.py` compares a pure absorbing second slab with independent six-dimensional Gauss integration of the attenuated point-source kernel; this checks geometry, attenuation and normalization, not general scattering. `benchmark.py` records three paired runs per case in `results/benchmark.json`, including initialization but excluding JIT, file I/O and process launch. Runs reuse seeds for timing, not additional precision. Peak RSS includes the warmed Python runtime. `results/validation.json` contains the simplified-case checks.
