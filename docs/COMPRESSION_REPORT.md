# SDF Compression Report

- Source: `rabbit.obj`
- Preset: `balanced`
- Primitives: 10 (10 defs), expr ops 19
- Octree: 60641 nodes, 53061 leaves, depth 6, 60631 residuals
- Memory: total 6753.17 KB, residuals 1894.72 KB, octree 4856.02 KB
- Compression ratio: 1.21306x vs grid, 0.348277x vs mesh
- Symmetry: none (error 0.69721)
- Spectral: centroid 0.00478875, high-freq ratio 0.00119158, anisotropy 2.09212

## LOD validation
```
LOD 0: sdf_rms=0.034996 surface_rms=0.028693 surface_max=0.123166 normal_mean_deg=42.83 grad_dev=0.036 topology(IoU=0.6900 comps=2/5 thin=0.705)
LOD 1: sdf_rms=0.020982 surface_rms=0.022332 surface_max=0.092747 normal_mean_deg=36.11 grad_dev=0.125 topology(IoU=0.8026 comps=2/3 thin=0.724)
LOD 2: sdf_rms=0.015986 surface_rms=0.012121 surface_max=0.062120 normal_mean_deg=25.32 grad_dev=0.147 topology(IoU=0.8990 comps=2/2 thin=0.850)
LOD 3: sdf_rms=0.014803 surface_rms=0.004812 surface_max=0.028934 normal_mean_deg=15.59 grad_dev=0.111 topology(IoU=0.9654 comps=2/1 thin=0.957)
LOD 4: sdf_rms=0.014711 surface_rms=0.001513 surface_max=0.013071 normal_mean_deg=9.17 grad_dev=0.062 topology(IoU=0.9898 comps=2/2 thin=0.989) [satisfied]
Transition blend validation: transition blend LOD 3<->4 at alpha=0.5: surface mean=0.00194 rms=0.00305 max=0.01994 | grad dev mean=0.083 max=0.989 | normal mean=11.71 deg | sign flips=0.0000% -> SAFE (blending enabled)
```

## Threshold report
geometry: surface max=0.01307 (limit 0.02500), rms=0.00151, sdf rms=0.01471 | normal: mean=9.17 deg (limit 35.00), max=166.15 deg | topology: components ref=2 comp=2, IoU=0.9898, thinRecall=0.9886 | conservative leaf bounds: near-surface max=0.02327 (14646 leaves, target 0.00400 -> NOT met), far-field max=0.14553 (38415 leaves) | measured thresholds SATISFIED | conservative refinement target NOT MET

## Stage log
- Reference GPU BVH (69674 tris) + 128^3 SDF grid built in 0.438s
- Spectral analysis (N=64): centroid 0.005, high-freq ratio 0.001, anisotropy 2.09, wavelet detail 0.0006316 (0.004s)
- Symmetry/repetition detection in 0.009s: reflection=0 axis=(1,0,0) err=0.6972 foldApplied=0 rotational=0(N=1) translation=0
- Primitive discovery started (balanced)
- Initial primitive: ellipsoid type=1 loss=0.000577
- Added primitive 2 (rounded_box, op=smooth_union): loss=0.000449
- Added primitive 3 (cylinder, op=smooth_union): loss=0.000385
- Added primitive 4 (rounded_box, op=smooth_subtract): loss=0.000324
- Added primitive 5 (cylinder, op=smooth_union): loss=0.000299
- Added primitive 6 (cylinder, op=smooth_subtract): loss=0.000277
- Added primitive 7 (cylinder, op=smooth_union): loss=0.000255
- Added primitive 8 (rounded_box, op=smooth_subtract): loss=0.000235
- Added primitive 9 (cylinder, op=smooth_subtract): loss=0.000225
- Added primitive 10 (cylinder, op=smooth_subtract): loss=0.000223
- Joint refinement complete (24 iters): loss=0.000220
- Primitive discovery done: 10 primitives, 10 defs, 19 ops, loss 0.000577 -> 0.000220, 35 GPU batches, 0.15s
- Analytical base: 10 primitives, 10 shared defs, 19 graph ops, LOD0 fit loss 0.000577 -> 0.000220 in 0.146s
- depth 0: split 1 nodes -> depth 1 has 8 nodes
- depth 1: nodes=8 vertices=27 residuals=8 accepted=8 totalResiduals=8
- depth 1: split 8 nodes -> depth 2 has 64 nodes
- depth 2: nodes=64 vertices=125 residuals=64 accepted=64 totalResiduals=72
- depth 2: split 63 nodes -> depth 3 has 504 nodes
- depth 3: nodes=504 vertices=721 residuals=504 accepted=504 totalResiduals=576
- depth 3: split 353 nodes -> depth 4 has 2824 nodes
- depth 4: nodes=2824 vertices=3565 residuals=2824 accepted=2824 totalResiduals=3400
- depth 4: split 1488 nodes -> depth 5 has 11904 nodes
- depth 5: nodes=11904 vertices=14396 residuals=11903 accepted=11903 totalResiduals=15303
- depth 5: split 5667 nodes -> depth 6 has 45336 nodes
- depth 6: nodes=45336 vertices=54726 residuals=45328 accepted=45328 totalResiduals=60631
- depth 6: no splits (error target met or far-field)
- Octree built: 60641 nodes, 53061 leaves, 60631 residuals, depth 6, 0.14s (analyze 0.00s fit 0.04s bounds 0.01s)
- Repeated component analysis: 0 exact shared instances, 3 similar primitive pairs detected
- Validation finished in 0.050s
- Transition blend validation: transition blend LOD 3<->4 at alpha=0.5: surface mean=0.00194 rms=0.00305 max=0.01994 | grad dev mean=0.083 max=0.989 | normal mean=11.71 deg | sign flips=0.0000% -> SAFE (blending enabled)
- Compression complete in 1.09s [hybrid]: 10 primitives, 60641 octree nodes, 60631 residual records, 1.21x vs sampled grid, 0.35x vs mesh (core 6753.2 KB); finest validation: geometry: surface max=0.01307 (limit 0.02500), rms=0.00151, sdf rms=0.01471 | normal: mean=9.17 deg (limit 35.00), max=166.15 deg | topology: components ref=2 comp=2, IoU=0.9898, thinRecall=0.9886 | conservative leaf bounds: near-surface max=0.02327 (14646 leaves, target 0.00400 -> NOT met), far-field max=0.14553 (38415 leaves) | measured thresholds SATISFIED | conservative refinement target NOT MET
