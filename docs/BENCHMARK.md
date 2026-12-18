# Benchmark Report — LOD-Aware Hierarchical SDF Compression

Generated automatically from `rabbit.obj` (preset `balanced`). All numbers are measured on this GPU.

## Asset summary

- GPU: `AMD Radeon Graphics (RADV REMBRANDT)`
- Primitives: 10 (10 shared dictionary definitions), expression ops: 19
- Octree: 60641 nodes, 53061 leaves, max depth 6, residual records: 60631 (FP32)
- LOD depth thresholds: 0 3 4 5 6
- Original OBJ: 2352.0 KB | Uncompressed sampled SDF grid (128^3 FP32): 8192.0 KB | Compressed core payload: 6753.2 KB (optional embedded reference data: 8692.0 KB)
- Compression ratio: 1.21x vs sampled grid, 0.35x vs OBJ mesh | Compression time: 1.09s (reference BVH+grid 0.44s)
- Symmetry/repetition: reflection=0 foldApplied=0 err=0.6972 | rotational=0 (N=1) | translation=0 | repeated components=3
- Spectral analysis (N=64): centroid 0.005, low band 0.994, high band 0.001, anisotropy 2.09, dominant freq (0.000, 0.000, 0.000), wavelet energy levels (24.1, 11.7, 5.56, 0)
- Half-precision residuals: enabled=0 validated=0 | LOD transitions safe=1 | Measured thresholds satisfied=1

## 1. Representation and per-LOD comparison (640x480, camera distance 2.2, primary rays only)

| Representation | Memory (KB) | Primitives | Residuals (active) | Surface mean | Surface RMS | Surface max | Normal mean (deg) | Grad dev | IoU | Components ref/comp | Thin recall | Avg steps | Ray time (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original mesh OBJ (reference) | 2352.0 | 69674 tris | 0 | 0 (ref) | 0 (ref) | 0 (ref) | 0 (ref) | 0 | 1 | — | 1 | — | — |
| Uncompressed sampled SDF (128^3 FP32) | 8192.0 | 0 | 0 | — | — | — | — | — | — | — | — | — | — |
| LOD 0 — Analytical base only | 1.7 | 10 | 0 | 0.022748 | 0.028693 | 0.123166 | 42.83 | 0.036 | 0.6900 | 2/5 | 0.705 | 4.1 | 2.79 |
| LOD 1 — progressive residuals (depth<=3) | 49.0 | 10 | 576 | 0.016260 | 0.022332 | 0.092747 | 36.11 | 0.125 | 0.8026 | 2/3 | 0.724 | 4.0 | 2.92 |
| LOD 2 — progressive residuals (depth<=4) | 280.6 | 10 | 3400 | 0.008421 | 0.012121 | 0.062120 | 25.32 | 0.147 | 0.8990 | 2/2 | 0.850 | 3.8 | 2.54 |
| LOD 3 — progressive residuals (depth<=5) | 1257.1 | 10 | 15303 | 0.003120 | 0.004812 | 0.028934 | 15.59 | 0.111 | 0.9654 | 2/1 | 0.957 | 3.8 | 2.31 |
| LOD 4 — highest compressed (depth<=6) | 4975.8 | 10 | 60631 | 0.000908 | 0.001513 | 0.013071 | 9.17 | 0.062 | 0.9898 | 2/2 | 0.989 | 3.8 | 2.86 |
| Auto-selected LOD (target 1.0 px) | 6753.2 | 10 | 60631 | 0.000908 | 0.001513 | 0.013071 | 9.17 | 0.062 | 0.9898 | 2/2 | 0.989 | 3.8 | 2.50 |

**Progressive improvement test:** PASS — Surface RMS by LOD: 0.028693 0.022332 0.012121 0.004812 0.001513

## 2. Threshold and feasibility report

- Validation report: geometry: surface max=0.01307 (limit 0.02500), rms=0.00151, sdf rms=0.01471 | normal: mean=9.17 deg (limit 35.00), max=166.15 deg | topology: components ref=2 comp=2, IoU=0.9898, thinRecall=0.9886 | conservative leaf bounds: near-surface max=0.02327 (14646 leaves, target 0.00400 -> NOT met), far-field max=0.14553 (38415 leaves) | measured thresholds SATISFIED | conservative refinement target NOT MET
- Measured geometry/normal thresholds: **SATISFIED**
- Conservative leaf bound near-surface max: 0.02327 vs refinement target 0.00400
- Invalid/zero-LOD/max tests: LOD0 RMS exceeds LODmax? **PASS**

## 3. Screen-space LOD selection across viewport resolutions and camera distances

| Resolution | Camera distance | Target px | Avg selected LOD | LOD leaf distribution | Hit rate | Avg steps | Ray time (ms) | GPU pass total (ms) |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| 480x360 | 1.8 | 1.0 | 3.24 | L0:339 L1:1700 L2:6968 L3:19862 L4:24192  | 21.9% | 5.8 | 2.41 | 2.71 |
| 480x360 | 1.8 | 2.5 | 2.41 | L0:3767 L1:7936 L2:13980 L3:17597 L4:9781  | 21.9% | 5.7 | 2.22 | 2.52 |
| 480x360 | 3.2 | 1.0 | 2.77 | L0:1699 L1:4902 L2:12234 L3:19317 L4:14909  | 6.8% | 1.7 | 1.57 | 1.90 |
| 480x360 | 3.2 | 2.5 | 1.75 | L0:9843 L1:12924 L2:14057 L3:13290 L4:2947  | 6.7% | 1.7 | 1.79 | 2.10 |
| 800x600 | 1.8 | 1.0 | 3.56 | L0:41 L1:572 L2:3114 L3:15300 L4:34034  | 21.9% | 5.8 | 4.28 | 4.52 |
| 800x600 | 1.8 | 2.5 | 2.91 | L0:1151 L1:3724 L2:11077 L3:19840 L4:17269  | 21.9% | 5.8 | 4.23 | 4.52 |
| 800x600 | 3.2 | 1.0 | 3.20 | L0:379 L1:1937 L2:7487 L3:19925 L4:23333  | 6.8% | 1.7 | 2.45 | 2.77 |
| 800x600 | 3.2 | 2.5 | 2.36 | L0:4086 L1:8464 L2:13957 L3:17395 L4:9159  | 6.8% | 1.7 | 2.34 | 2.65 |
| 1280x720 | 1.8 | 1.0 | 3.64 | L0:14 L1:380 L2:2386 L3:13089 L4:37192  | 16.5% | 4.4 | 6.00 | 6.32 |
| 1280x720 | 1.8 | 2.5 | 3.07 | L0:675 L1:2699 L2:9284 L3:20157 L4:20246  | 16.5% | 4.3 | 5.55 | 5.79 |
| 1280x720 | 3.2 | 1.0 | 3.33 | L0:193 L1:1325 L2:5761 L3:19101 L4:26681  | 5.1% | 1.3 | 2.97 | 3.30 |
| 1280x720 | 3.2 | 2.5 | 2.55 | L0:2846 L1:6702 L2:13420 L3:18386 L4:11707  | 5.1% | 1.3 | 2.77 | 3.06 |

## 4. Per-region adaptivity and error-region analysis

- Leaf depth histogram: d2:1 d3:151 d4:1336 d5:6237 d6:45336
- Explanations: unresolved=0 analytical-sufficient=0 residual=14646 subdivided=7580 far-field=38415 mirror-skipped=0 budget-limited=0
- Near-surface leaves: 14646 (avg curvature 22.11), of which 63 (0.4%) stopped before max depth because their region met the error target | far-field leaves: 38415 (avg curvature 18.56)
- Curvature-split near-surface leaves (median curvature 16.64): high-curvature avg depth 6.00 (7320 leaves) | low-curvature avg depth 5.99 (7326 leaves); refinement is automatic and region-dependent (see per-region LOD distribution in section 3)

## 5. Evaluation LOD independence (same geometric LOD, different evaluation budgets)

| Geometric LOD | Eval residual terms | Steps | Step scale | Hit rate | Avg steps | Max steps | Reflect/Ray time (ms) | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 4 | 0 | 192 | 0.85 | 14.0% | 6.9 | 192 | 4.02 | near-surface full-terms fallback enabled |
| 4 | 1 | 192 | 0.85 | 14.4% | 6.7 | 192 | 4.18 | near-surface full-terms fallback enabled |
| 4 | 2 | 192 | 0.85 | 14.5% | 3.8 | 192 | 2.09 | near-surface full-terms fallback enabled |

## 6. Operation-specific configurations

Configured independently: primary, secondary, reflection, refraction, shadow, collision, physics. Defaults:

| Operation | Terms | Reduced precision | Step scale | Max steps | Epsilon | Sampling effort |
|---|---:|---|---:|---:|---:|---:|
| Primary | 2 | 0 | 0.85 | 192 | 0.00015 | 2 |
| Secondary | 2 | 0 | 0.72 | 128 | 0.00015 | 1 |
| Reflection | 1 | 0 | 0.70 | 96 | 0.00015 | 1 |
| Refraction | 1 | 0 | 0.70 | 96 | 0.00015 | 1 |
| Shadow | 1 | 0 | 0.50 | 48 | 0.00025 | 1 |
| Collision | 2 | 0 | 0.80 | 256 | 0.00005 | 2 |
| Physics | 1 | 0 | 0.65 | 128 | 0.00010 | 1 |

## 6b. Synthetic symmetry / repetition test (mirror-symmetric blob)

| Variant | Symmetry detected | Folded | Nodes | Residual records | Surface RMS | Surface max | Normal mean | IoU | Core payload (KB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Symmetry enabled | reflection=1 foldApplied=1 err=0.0002 | 969 | 964 | 0.000401 | 0.001852 | 1.56 | 0.9982 | 103.2 |
| Symmetry disabled | reflection=0 foldApplied=0 err=0.0000 | 1961 | 1960 | 0.000399 | 0.001846 | 1.56 | 0.9982 | 207.9 |


## 7. Notes

- Surface mean/RMS/max are measured from compressed SDF values at area-weighted sampled mesh surface points; normal error from finite-difference gradients vs mesh face normals; topology from connected-component labelling and signed occupancy on a 48^3 grid.
- Conservative bounds are sampled maxima with a 1.40 safety margin; RMS and maximum errors are never conflated.
- Runtime times are measured GPU timestamps (averaged over 5-frame batches after warm-up; primary rays only in this table). Shared-machine load can cause run-to-run variation.
