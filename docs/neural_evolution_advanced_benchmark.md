# Neural Evolution Advanced Optimization Benchmark

Generated: 2026-12-19 19:56:39

This report aggregates measured trainer runs from the advanced hybrid optimization system. All runs use identical normalized inputs, deterministic budgets/seeds per suite and export quantization-aware analytical FLDD type-14/NEVS models. Topology and LOD metrics are empirical trainer diagnostics; GPU evaluation cost is a structural estimate unless a C++/Vulkan timing is explicitly reported separately.

- Main comparison suite (torus, seeds [11, 23]): 52 runs across 26 configurations.
- Controlled-shape suite (all synthetic shapes, baseline vs hybrid advanced): 60 runs.
- Repository asset suite (rabbit.obj + symmetric_blob.obj): 20 runs.
- C++/Vulkan runtime import verification requested: True; successful import checks: 132/132.

## 1. Main comparative suite — torus (medians across seeds; std shown in variability section)

| Category | Experiment | Runs | SDF RMS | Volume RMS | Sign err | Surface max | Normal deg | Primitives | Instructions | Serialized B | FLDD B | LOD weighted | Topology | Wall s | Archive | HV | Candidate evals |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| evolution | NSGA-II baseline | 2 | 0.01129 | 0.01389 | 0.0000 | 0.03199 | 24.12 | 2 | 34 | 5724 | 2904 | — | — | 1.460 | 6 | 24707072.000 | 16 |
| evolution | NSGA-III | 2 | 0.01467 | 0.01764 | 0.0060 | 0.04527 | 28.09 | 2 | 35 | 5764 | 2944 | — | — | 2.154 | 6 | 24969216.000 | 16 |
| evolution | MOEA/D (Tchebycheff) | 2 | 0.01548 | 0.01761 | 0.0181 | 0.04188 | 31.64 | 1 | 33 | 5684 | 2864 | — | — | 1.525 | 4 | 26673152.000 | 16 |
| evolution | NSGA-II + MAP-Elites | 2 | 0.01129 | 0.01389 | 0.0000 | 0.03199 | 24.12 | 2 | 34 | 5724 | 2904 | — | — | 1.763 | 6 | 24707072.000 | 16 |
| evolution | Hybrid advanced | 2 | 0.01708 | 0.02457 | 0.0336 | 0.03766 | 27.00 | 1 | 33 | 5684 | 2864 | 0.04854 | 0.203 | 1.905 | 4 | 221511680.000 | 20 |
| parameter_optimizer | None (random mutation only) | 2 | 0.01129 | 0.01389 | 0.0000 | 0.03199 | 24.12 | 2 | 34 | 5724 | 2904 | — | — | 2.007 | 6 | 24707072.000 | 16 |
| parameter_optimizer | CMA-ES | 2 | 0.01855 | 0.02445 | 0.0564 | 0.03970 | 29.96 | 2 | 35 | 5764 | 2944 | — | — | 2.850 | 6 | 41189376.000 | 16 |
| parameter_optimizer | Differential Evolution | 2 | 0.02198 | 0.03218 | 0.0756 | 0.03574 | 30.82 | 2 | 35 | 5764 | 2944 | — | — | 3.525 | 5 | 47710208.000 | 16 |
| parameter_optimizer | L-BFGS | 2 | 0.01861 | 0.02454 | 0.0440 | 0.04001 | 31.59 | 1 | 33 | 5684 | 2864 | — | — | 3.317 | 4 | 30605312.000 | 16 |
| parameter_optimizer | CMA-ES + L-BFGS | 2 | 0.02072 | 0.02934 | 0.0443 | 0.04281 | 30.84 | 1 | 34 | 5724 | 2904 | — | — | 1.626 | 4 | 39845888.000 | 16 |
| mutation | Fixed probabilities | 2 | 0.01129 | 0.01389 | 0.0000 | 0.03199 | 24.12 | 2 | 34 | 5724 | 2904 | — | — | 1.552 | 6 | 24707072.000 | 16 |
| mutation | UCB1 bandit | 2 | 0.01563 | 0.01965 | 0.0120 | 0.03881 | 29.74 | 2 | 35 | 5764 | 2944 | — | — | 1.533 | 5 | 23756800.000 | 16 |
| mutation | Thompson Sampling | 2 | 0.01563 | 0.01965 | 0.0120 | 0.03881 | 29.74 | 2 | 35 | 5764 | 2944 | — | — | 1.393 | 5 | 23756800.000 | 16 |
| mutation | Contextual LinUCB | 2 | 0.01563 | 0.01965 | 0.0120 | 0.03881 | 29.74 | 2 | 35 | 5764 | 2944 | — | — | 1.479 | 5 | 23756800.000 | 16 |
| neural | MLP baseline | 2 | 0.01129 | 0.01389 | 0.0000 | 0.03199 | 24.12 | 2 | 34 | 5724 | 2904 | — | — | 1.504 | 6 | 24707072.000 | 16 |
| neural | SIREN | 2 | 0.01541 | 0.02002 | 0.0063 | 0.03768 | 28.56 | 2 | 34 | 5764 | 2944 | — | — | 1.457 | 4 | 27262976.000 | 16 |
| neural | Hash encoding MLP | 2 | 0.02075 | 0.02928 | 0.0633 | 0.04921 | 30.34 | 2 | 36 | 5804 | 2984 | — | — | 1.506 | 4 | 35356672.000 | 16 |
| neural | Neural ensemble | 2 | 0.01571 | 0.01861 | 0.0187 | 0.04765 | 29.24 | 1 | 33 | 5684 | 2864 | — | — | 1.235 | 4 | 30867456.000 | 16 |
| evaluation | Single-fidelity | 2 | 0.01129 | 0.01389 | 0.0000 | 0.03199 | 24.12 | 2 | 34 | 5724 | 2904 | — | — | 1.299 | 6 | 24707072.000 | 16 |
| evaluation | Multi-fidelity | 2 | 0.01850 | 0.02478 | 0.0364 | 0.03409 | 30.13 | 1 | 33 | 5684 | 2864 | — | — | 1.243 | 6 | 27557888.000 | 18 |
| evaluation | Active learning off | 2 | 0.01129 | 0.01389 | 0.0000 | 0.03199 | 24.12 | 2 | 34 | 5724 | 2904 | — | — | 1.255 | 6 | 24707072.000 | 16 |
| evaluation | Active learning on | 2 | 0.01324 | 0.01711 | 0.0161 | 0.04839 | 25.38 | 2 | 34 | 5724 | 2904 | — | — | 1.509 | 8 | 24281088.000 | 20 |
| diversity | Standard NSGA-II | 2 | 0.01129 | 0.01389 | 0.0000 | 0.03199 | 24.12 | 2 | 34 | 5724 | 2904 | — | — | 1.303 | 6 | 24707072.000 | 16 |
| diversity | Novelty search | 2 | 0.01543 | 0.01877 | 0.0241 | 0.04019 | 30.76 | 1 | 33 | 5684 | 2864 | — | — | 1.409 | 6 | 25788416.000 | 16 |
| diversity | MAP-Elites | 2 | 0.01129 | 0.01389 | 0.0000 | 0.03199 | 24.12 | 2 | 34 | 5724 | 2904 | — | — | 1.377 | 6 | 24707072.000 | 16 |
| diversity | Island model | 2 | 0.01892 | 0.02524 | 0.0301 | 0.04041 | 30.28 | 1 | 33 | 5684 | 2864 | — | — | 1.338 | 4 | 25559040.000 | 16 |

### Main suite variability across seeds (sample standard deviation)

| Experiment | SDF RMS std | Surface max std | Normal std | Serialized B std | Wall s std |
|---|---:|---:|---:|---:|---:|
| NSGA-II baseline | 0.00214 | 0.00124 | 3.10 | 56.6 | 0.057 |
| NSGA-III | 0.00264 | 0.01753 | 2.51 | 0.0 | 0.242 |
| MOEA/D (Tchebycheff) | 0.00404 | 0.01596 | 9.71 | 0.0 | 0.068 |
| NSGA-II + MAP-Elites | 0.00214 | 0.00124 | 3.10 | 56.6 | 0.030 |
| Hybrid advanced | 0.00241 | 0.00275 | 1.13 | 0.0 | 0.081 |
| None (random mutation only) | 0.00214 | 0.00124 | 3.10 | 56.6 | 0.683 |
| CMA-ES | 0.00410 | 0.00558 | 6.83 | 0.0 | 0.454 |
| Differential Evolution | 0.00728 | 0.00003 | 12.64 | 0.0 | 0.537 |
| L-BFGS | 0.00115 | 0.00574 | 1.58 | 0.0 | 0.918 |
| CMA-ES + L-BFGS | 0.00511 | 0.00300 | 5.01 | 56.6 | 0.026 |
| Fixed probabilities | 0.00214 | 0.00124 | 3.10 | 56.6 | 0.077 |
| UCB1 bandit | 0.00263 | 0.00615 | 5.74 | 113.1 | 0.207 |
| Thompson Sampling | 0.00263 | 0.00615 | 5.74 | 113.1 | 0.054 |
| Contextual LinUCB | 0.00263 | 0.00615 | 5.74 | 113.1 | 0.096 |
| MLP baseline | 0.00214 | 0.00124 | 3.10 | 56.6 | 0.098 |
| SIREN | 0.00012 | 0.00447 | 3.22 | 0.0 | 0.040 |
| Hash encoding MLP | 0.00966 | 0.02846 | 10.83 | 169.7 | 0.184 |
| Neural ensemble | 0.00004 | 0.00557 | 2.14 | 0.0 | 0.074 |
| Single-fidelity | 0.00214 | 0.00124 | 3.10 | 56.6 | 0.105 |
| Multi-fidelity | 0.00866 | 0.00918 | 8.57 | 0.0 | 0.078 |
| Active learning off | 0.00214 | 0.00124 | 3.10 | 56.6 | 0.118 |
| Active learning on | 0.00032 | 0.00485 | 0.86 | 56.6 | 0.013 |
| Standard NSGA-II | 0.00214 | 0.00124 | 3.10 | 56.6 | 0.217 |
| Novelty search | 0.00394 | 0.01033 | 8.14 | 0.0 | 0.036 |
| MAP-Elites | 0.00214 | 0.00124 | 3.10 | 56.6 | 0.239 |
| Island model | 0.00806 | 0.00024 | 8.36 | 0.0 | 0.054 |

Hypervolume values are computed with a fixed reference box and history is monotone with archive improvement; because optional LOD/topology objectives can change objective dimensionality (e.g. 10D hybrid advanced vs 9D baseline), hypervolume magnitudes are not directly comparable across different objective dimensions. Coverage, archive size, transfer metrics and per-run objective vectors are reported alongside the full JSON.

### Note on short-budget results

The main suite deliberately uses a small deterministic budget (population/generation/sample limits) to compare algorithms under identical conditions. Some variants do not outperform the NSGA-II baseline on every metric or seed at this budget; the table reports the measured outcomes without selecting favourable runs. Differences are compared per metric, and the variability table quantifies seed sensitivity. Longer training runs are expected to change absolute values; the framework's continuous optimizers, multi-fidelity stages, archives and active learning loops are all budget-controlled.

## 2. Controlled synthetic-shape suite (baseline vs hybrid advanced)

| Experiment | Shape | Seed | SDF RMS | Volume RMS | Sign err | Surface max | Normal deg | Primitives | Instructions | Serialized B | LOD weighted | Topology | Wall s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NSGA-II baseline | sphere.obj | 11 | 0.01237 | 0.01561 | 0.0000 | 0.02521 | 18.34 | 1 | 33 | 5684 | — | — | 1.236 |
| NSGA-II baseline | sphere.obj | 23 | 0.00890 | 0.01007 | 0.0000 | 0.02631 | 17.50 | 1 | 33 | 5684 | — | — | 1.027 |
| Hybrid advanced | sphere.obj | 11 | 0.00938 | 0.01134 | 0.0000 | 0.02883 | 16.60 | 1 | 33 | 5684 | 0.04334 | 0.158 | 1.668 |
| Hybrid advanced | sphere.obj | 23 | 0.00726 | 0.00770 | 0.0000 | 0.03299 | 14.03 | 1 | 33 | 5684 | 0.02752 | 0.169 | 1.775 |
| NSGA-II baseline | ellipsoid.obj | 11 | 0.01743 | 0.02761 | 0.0000 | 0.01755 | 17.20 | 1 | 33 | 5684 | — | — | 1.065 |
| NSGA-II baseline | ellipsoid.obj | 23 | 0.01263 | 0.01481 | 0.0143 | 0.04777 | 21.40 | 1 | 33 | 5684 | — | — | 1.156 |
| Hybrid advanced | ellipsoid.obj | 11 | 0.00566 | 0.00675 | 0.0000 | 0.02137 | 16.76 | 1 | 33 | 5684 | 0.03799 | 0.155 | 1.677 |
| Hybrid advanced | ellipsoid.obj | 23 | 0.01089 | 0.01636 | 0.0000 | 0.02428 | 22.91 | 1 | 33 | 5684 | 0.03652 | 0.150 | 1.667 |
| NSGA-II baseline | box.obj | 11 | 0.01950 | 0.02885 | 0.0133 | 0.03745 | 30.61 | 1 | 33 | 5684 | — | — | 0.997 |
| NSGA-II baseline | box.obj | 23 | 0.01945 | 0.02543 | 0.0125 | 0.06407 | 33.46 | 1 | 33 | 5684 | — | — | 0.833 |
| Hybrid advanced | box.obj | 11 | 0.01769 | 0.02574 | 0.0233 | 0.03406 | 30.49 | 1 | 33 | 5684 | 0.04344 | 0.120 | 1.490 |
| Hybrid advanced | box.obj | 23 | 0.02042 | 0.02920 | 0.0000 | 0.04482 | 30.91 | 2 | 35 | 5764 | 0.04203 | 0.101 | 1.654 |
| NSGA-II baseline | rounded_box.obj | 11 | 0.00967 | 0.01062 | 0.0000 | 0.02889 | 14.19 | 1 | 33 | 5684 | — | — | 1.028 |
| NSGA-II baseline | rounded_box.obj | 23 | 0.01554 | 0.01758 | 0.0000 | 0.05171 | 23.33 | 1 | 33 | 5684 | — | — | 1.000 |
| Hybrid advanced | rounded_box.obj | 11 | 0.00960 | 0.01213 | 0.0000 | 0.03050 | 12.64 | 1 | 33 | 5684 | 0.03856 | 0.119 | 1.670 |
| Hybrid advanced | rounded_box.obj | 23 | 0.00819 | 0.00936 | 0.0000 | 0.03170 | 11.86 | 1 | 33 | 5684 | 0.03026 | 0.143 | 1.714 |
| NSGA-II baseline | capsule.obj | 11 | 0.01265 | 0.01592 | 0.0127 | 0.02969 | 17.27 | 1 | 33 | 5684 | — | — | 1.087 |
| NSGA-II baseline | capsule.obj | 23 | 0.02400 | 0.03338 | 0.0000 | 0.05210 | 34.43 | 2 | 35 | 5764 | — | — | 1.011 |
| Hybrid advanced | capsule.obj | 11 | 0.00965 | 0.01109 | 0.0000 | 0.02543 | 17.83 | 1 | 33 | 5684 | 0.04714 | 0.093 | 1.621 |
| Hybrid advanced | capsule.obj | 23 | 0.00965 | 0.01369 | 0.0000 | 0.02466 | 17.74 | 1 | 33 | 5684 | 0.04046 | 0.122 | 1.653 |
| NSGA-II baseline | cylinder.obj | 11 | 0.01695 | 0.02096 | 0.0235 | 0.03695 | 24.96 | 2 | 35 | 5764 | — | — | 1.010 |
| NSGA-II baseline | cylinder.obj | 23 | 0.01193 | 0.01610 | 0.0000 | 0.03602 | 18.18 | 1 | 33 | 5684 | — | — | 1.009 |
| Hybrid advanced | cylinder.obj | 11 | 0.01504 | 0.02107 | 0.0000 | 0.02720 | 24.33 | 1 | 33 | 5684 | 0.04532 | 0.116 | 1.499 |
| Hybrid advanced | cylinder.obj | 23 | 0.01618 | 0.02269 | 0.0000 | 0.05429 | 21.07 | 1 | 33 | 5684 | 0.04415 | 0.096 | 1.632 |
| NSGA-II baseline | torus.obj | 11 | 0.01280 | 0.01657 | 0.0000 | 0.03287 | 26.31 | 2 | 35 | 5764 | — | — | 1.395 |
| NSGA-II baseline | torus.obj | 23 | 0.00977 | 0.01121 | 0.0000 | 0.03111 | 21.93 | 1 | 33 | 5684 | — | — | 1.170 |
| Hybrid advanced | torus.obj | 11 | 0.01879 | 0.02911 | 0.0568 | 0.03961 | 27.80 | 1 | 33 | 5684 | 0.05292 | 0.259 | 1.772 |
| Hybrid advanced | torus.obj | 23 | 0.01538 | 0.02002 | 0.0103 | 0.03572 | 26.20 | 1 | 33 | 5684 | 0.04416 | 0.147 | 1.674 |
| NSGA-II baseline | intersecting_primitives.obj | 11 | 0.01539 | 0.02025 | 0.0000 | 0.03483 | 44.39 | 1 | 33 | 5684 | — | — | 1.293 |
| NSGA-II baseline | intersecting_primitives.obj | 23 | 0.02105 | 0.02999 | 0.0484 | 0.04180 | 42.84 | 1 | 33 | 5684 | — | — | 1.352 |
| Hybrid advanced | intersecting_primitives.obj | 11 | 0.02385 | 0.03778 | 0.0405 | 0.05081 | 44.08 | 1 | 33 | 5684 | 0.04610 | 0.293 | 1.962 |
| Hybrid advanced | intersecting_primitives.obj | 23 | 0.03355 | 0.05537 | 0.0580 | 0.07763 | 43.37 | 1 | 33 | 5684 | 0.05432 | 0.273 | 2.116 |
| NSGA-II baseline | repeated_structures.obj | 11 | 0.01653 | 0.02027 | 0.0435 | 0.05813 | 50.15 | 1 | 33 | 5684 | — | — | 1.201 |
| NSGA-II baseline | repeated_structures.obj | 23 | 0.01669 | 0.02130 | 0.0380 | 0.03529 | 41.81 | 2 | 35 | 5764 | — | — | 1.311 |
| Hybrid advanced | repeated_structures.obj | 11 | 0.01934 | 0.02732 | 0.0390 | 0.04744 | 43.27 | 1 | 33 | 5684 | 0.05734 | 0.230 | 1.750 |
| Hybrid advanced | repeated_structures.obj | 23 | 0.01845 | 0.02624 | 0.0455 | 0.04886 | 47.54 | 1 | 33 | 5684 | 0.04776 | 0.249 | 1.887 |
| NSGA-II baseline | symmetric_geometry.obj | 11 | 0.00918 | 0.00997 | 0.0000 | 0.02672 | 21.85 | 1 | 33 | 5684 | — | — | 1.219 |
| NSGA-II baseline | symmetric_geometry.obj | 23 | 0.00673 | 0.00822 | 0.0000 | 0.01847 | 15.95 | 1 | 33 | 5684 | — | — | 1.237 |
| Hybrid advanced | symmetric_geometry.obj | 11 | 0.00935 | 0.01428 | 0.0000 | 0.01729 | 14.68 | 1 | 33 | 5684 | 0.04480 | 0.088 | 1.952 |
| Hybrid advanced | symmetric_geometry.obj | 23 | 0.02567 | 0.04159 | 0.0123 | 0.04893 | 26.29 | 2 | 35 | 5764 | 0.05383 | 0.175 | 1.960 |
| NSGA-II baseline | thin_shell.obj | 11 | 0.01480 | 0.01849 | 0.0328 | 0.04628 | 38.96 | 1 | 33 | 5684 | — | — | 1.724 |
| NSGA-II baseline | thin_shell.obj | 23 | 0.02147 | 0.03673 | 0.0968 | 0.08028 | 43.73 | 1 | 33 | 5684 | — | — | 1.737 |
| Hybrid advanced | thin_shell.obj | 11 | 0.02849 | 0.06634 | 0.1268 | 0.09594 | 38.68 | 1 | 33 | 5684 | 0.05649 | 0.275 | 2.113 |
| Hybrid advanced | thin_shell.obj | 23 | 0.02399 | 0.02878 | 0.1216 | 0.08168 | 46.85 | 2 | 35 | 5764 | 0.05556 | 0.300 | 2.438 |
| NSGA-II baseline | narrow_passage.obj | 11 | 0.02042 | 0.02499 | 0.0267 | 0.09534 | 18.52 | 1 | 33 | 5684 | — | — | 1.182 |
| NSGA-II baseline | narrow_passage.obj | 23 | 0.01352 | 0.01812 | 0.0000 | 0.02262 | 23.94 | 1 | 33 | 5684 | — | — | 1.196 |
| Hybrid advanced | narrow_passage.obj | 11 | 0.00409 | 0.00548 | 0.0000 | 0.01073 | 11.60 | 2 | 35 | 5764 | 0.03565 | 0.141 | 1.843 |
| Hybrid advanced | narrow_passage.obj | 23 | 0.00678 | 0.00884 | 0.0123 | 0.02200 | 13.68 | 1 | 33 | 5684 | 0.03157 | 0.116 | 1.868 |
| NSGA-II baseline | cavity.obj | 11 | 0.01460 | 0.01887 | 0.0139 | 0.02546 | 30.19 | 1 | 33 | 5684 | — | — | 1.226 |
| NSGA-II baseline | cavity.obj | 23 | 0.01760 | 0.02086 | 0.0441 | 0.05994 | 38.69 | 1 | 33 | 5684 | — | — | 1.172 |
| Hybrid advanced | cavity.obj | 11 | 0.02544 | 0.03535 | 0.0723 | 0.06208 | 35.36 | 1 | 33 | 5684 | 0.05625 | 0.158 | 2.241 |
| Hybrid advanced | cavity.obj | 23 | 0.01891 | 0.02232 | 0.0370 | 0.06609 | 38.06 | 2 | 35 | 5764 | 0.05566 | 0.158 | 3.050 |
| NSGA-II baseline | disconnected_components.obj | 11 | 0.00794 | 0.00862 | 0.0000 | 0.02250 | 17.29 | 1 | 33 | 5684 | — | — | 2.132 |
| NSGA-II baseline | disconnected_components.obj | 23 | 0.01055 | 0.01490 | 0.0000 | 0.01889 | 25.71 | 1 | 33 | 5684 | — | — | 1.553 |
| Hybrid advanced | disconnected_components.obj | 11 | 0.00649 | 0.00919 | 0.0000 | 0.02431 | 15.66 | 2 | 35 | 5764 | 0.03394 | 0.136 | 3.457 |
| Hybrid advanced | disconnected_components.obj | 23 | 0.01356 | 0.01843 | 0.0000 | 0.02492 | 26.37 | 1 | 33 | 5684 | 0.04484 | 0.144 | 2.467 |
| NSGA-II baseline | high_curvature.obj | 11 | 0.01389 | 0.01650 | 0.0000 | 0.04212 | 45.33 | 2 | 35 | 5764 | — | — | 1.595 |
| NSGA-II baseline | high_curvature.obj | 23 | 0.02256 | 0.02186 | 0.0435 | 0.06001 | 43.71 | 1 | 33 | 5684 | — | — | 2.048 |
| Hybrid advanced | high_curvature.obj | 11 | 0.01672 | 0.02282 | 0.0238 | 0.05139 | 42.72 | 2 | 35 | 5764 | 0.03879 | 0.236 | 2.989 |
| Hybrid advanced | high_curvature.obj | 23 | 0.02009 | 0.02649 | 0.0253 | 0.05042 | 41.96 | 1 | 33 | 5684 | 0.04207 | 0.181 | 2.505 |

### Synthetic shapes aggregated (median across seeds and shapes)

| Experiment | Runs | SDF RMS | Volume RMS | Sign err | Surface max | Normal deg | Serialized B | LOD weighted | Topology | Wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NSGA-II baseline | 30 | 0.01470 | 0.01830 | 0.0000 | 0.03565 | 25.33 | 5684 | — | — | 1.198 |
| Hybrid advanced | 30 | 0.01578 | 0.02169 | 0.0052 | 0.03489 | 26.24 | 5684 | 0.04415 | 0.153 | 1.809 |

## 3. Repository asset suite (rabbit.obj and assets/symmetric_blob.obj)

| Experiment | Shape | Seed | SDF RMS | Volume RMS | Sign err | Surface max | Normal deg | Primitives | Instructions | Serialized B | LOD weighted | Topology | Wall s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NSGA-II baseline | rabbit.obj | 11 | 0.02012 | 0.02404 | 0.0519 | 0.05968 | 41.06 | 1 | 33 | 5684 | — | — | 10.501 |
| NSGA-II baseline | rabbit.obj | 23 | 0.01635 | 0.02120 | 0.0533 | 0.04275 | 40.42 | 1 | 33 | 5684 | — | — | 13.161 |
| Hybrid advanced | rabbit.obj | 11 | 0.01882 | 0.03041 | 0.0227 | 0.04019 | 42.27 | 1 | 33 | 5684 | 0.05122 | 0.154 | 13.084 |
| Hybrid advanced | rabbit.obj | 23 | 0.01776 | 0.02326 | 0.0795 | 0.03914 | 43.25 | 1 | 33 | 5684 | 0.04515 | 0.206 | 10.365 |
| CMA-ES | rabbit.obj | 11 | 0.02339 | 0.03687 | 0.0260 | 0.05130 | 38.08 | 1 | 33 | 5684 | — | — | 9.264 |
| CMA-ES | rabbit.obj | 23 | 0.02019 | 0.02770 | 0.0400 | 0.04577 | 43.88 | 1 | 33 | 5684 | — | — | 7.679 |
| UCB1 bandit | rabbit.obj | 11 | 0.01553 | 0.01932 | 0.0260 | 0.04346 | 37.11 | 1 | 33 | 5684 | — | — | 7.378 |
| UCB1 bandit | rabbit.obj | 23 | 0.01733 | 0.02246 | 0.0667 | 0.03469 | 44.05 | 1 | 33 | 5684 | — | — | 7.494 |
| Multi-fidelity | rabbit.obj | 11 | 0.01163 | 0.01316 | 0.0130 | 0.03236 | 35.21 | 1 | 33 | 5684 | — | — | 7.969 |
| Multi-fidelity | rabbit.obj | 23 | 0.01413 | 0.01799 | 0.0267 | 0.03687 | 36.31 | 1 | 33 | 5684 | — | — | 10.397 |
| NSGA-II baseline | symmetric_blob.obj | 11 | 0.01092 | 0.01158 | 0.0000 | 0.04471 | 19.37 | 1 | 33 | 5684 | — | — | 2.572 |
| NSGA-II baseline | symmetric_blob.obj | 23 | 0.01053 | 0.00940 | 0.0135 | 0.03625 | 23.85 | 2 | 35 | 5764 | — | — | 2.337 |
| Hybrid advanced | symmetric_blob.obj | 11 | 0.00554 | 0.00746 | 0.0000 | 0.01106 | 10.41 | 1 | 33 | 5684 | 0.03033 | 0.195 | 2.908 |
| Hybrid advanced | symmetric_blob.obj | 23 | 0.00571 | 0.00585 | 0.0000 | 0.01927 | 13.11 | 2 | 35 | 5764 | 0.02980 | 0.101 | 2.765 |
| CMA-ES | symmetric_blob.obj | 11 | 0.00766 | 0.00900 | 0.0000 | 0.02709 | 10.26 | 3 | 37 | 5844 | — | — | 2.524 |
| CMA-ES | symmetric_blob.obj | 23 | 0.00888 | 0.00926 | 0.0000 | 0.02855 | 19.53 | 1 | 34 | 5764 | — | — | 2.447 |
| UCB1 bandit | symmetric_blob.obj | 11 | 0.01011 | 0.01056 | 0.0000 | 0.02799 | 14.29 | 1 | 33 | 5684 | — | — | 2.760 |
| UCB1 bandit | symmetric_blob.obj | 23 | 0.01125 | 0.00897 | 0.0135 | 0.03239 | 29.09 | 2 | 35 | 5764 | — | — | 2.276 |
| Multi-fidelity | symmetric_blob.obj | 11 | 0.01092 | 0.01158 | 0.0000 | 0.04471 | 19.37 | 1 | 33 | 5684 | — | — | 2.785 |
| Multi-fidelity | symmetric_blob.obj | 23 | 0.01053 | 0.00940 | 0.0135 | 0.03625 | 23.85 | 2 | 35 | 5764 | — | — | 3.292 |

### Repository assets aggregated by experiment

| Experiment | Runs | SDF RMS | Surface max | Normal deg | Serialized B | Wall s |
|---|---:|---:|---:|---:|---:|---:|
| NSGA-II baseline | 4 | 0.01364 | 0.04373 | 32.13 | 5684 | 6.536 |
| Hybrid advanced | 4 | 0.01173 | 0.02920 | 27.69 | 5684 | 6.637 |
| CMA-ES | 4 | 0.01453 | 0.03716 | 28.81 | 5724 | 5.101 |
| UCB1 bandit | 4 | 0.01339 | 0.03354 | 33.10 | 5684 | 5.069 |
| Multi-fidelity | 4 | 0.01128 | 0.03656 | 29.53 | 5684 | 5.630 |

## 4. Methodology and limitations

- Evolution, parameter-optimizer, mutation, neural, evaluation/active-learning and diversity comparisons use the same base budget and seeds; each experiment changes only its documented flags.
- Every exported artifact is FLDD type-14/NEVS checked for structural validity and, when available, imported through the existing C++/Vulkan `sdfc inspect-neural` command.
- Metrics are computed on the quantized model matching export precision; serialized bytes are exact compiled FLDD + minimal NEVS/node-record sizes.
- Wall-clock times are CPU trainer times on a shared machine; GPU ray-march timings are not claimed by this Python suite.
- Volume RMS, interior/exterior RMS and sign/occupancy mismatch metrics are computed from exact-reference signed-distance samples. They verify solid interior/exterior fitting in addition to zero-level surface accuracy.
- Topology diagnostics are voxelized empirical descriptors, not formal topological certifications; Lipschitz/gradient values are empirical sampled estimates.
- Controlled synthetic shapes use exact triangle-BVH signed distance references and deterministic sampling; they are research proxies, not a replacement for diverse production meshes.

