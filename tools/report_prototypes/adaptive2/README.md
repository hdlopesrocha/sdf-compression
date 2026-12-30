# Adaptive Compression 2.0 experiments

Reproducible controlled study for the production `adaptive` codec evolution (FLDD type 13 v2).

- Script: `adaptive2_experiment.py`
- Raw outputs: `assets/prototypes/adaptive2_results.json`,
  `assets/prototypes/adaptive2_pareto_records.json` (complete retained per-region
  10-objective Pareto records from the production builder), and
  `assets/calibration/current.json` (+ `portable_fallback.json`).
- Figures: `docs/report/figures/prototypes/adaptive2_{ablation,calibration,pareto,search_strategies}.png`
- Report: `docs/report/adaptive_compression_2.tex` / `.pdf`

The script runs the real compiled `build/sdfc` binary on the shared rabbit experiment
(`rabbit.obj`, balanced preset, `128^3` reference grid, 12,000 validation samples) for
ablation modes A–G, profiles GPU rendering with timestamp instrumentation, dumps the
builder's regional Pareto records, and evaluates twelve search strategies on those records
(reusing Pareto/MOEA-D/NSGA-III utilities from `tools/neural_sdf_trainer/advanced/`).
Run from the repository root after `make`:

```bash
python3 tools/report_prototypes/adaptive2/adaptive2_experiment.py
```

The production calibration microbenchmark is separate:

```bash
./build/sdfc calibrate-gpu --out assets/calibration/current.json \\
  --portable-fallback assets/calibration/portable_fallback.json
```
