# SDF Compression — Research Prototype Algorithms: Measured Results

This index mirrors the Research Prototype section of the unified paper and the live web showcase. Each entry is an implemented, runnable prototype for a design report that proposed a missing algorithm/runtime layer beyond the 25 production codecs. Values are measured by the scripts under `tools/report_prototypes/<slug>/`; `assets/prototypes/<slug>_results.json` holds the raw measurements. Offline/CPU prototype timings are labelled as such and are not GPU benchmark claims.

## CASL — Certificate-Aware SDF Layer

- **Report source:** [`certified_sdf_compression.tex`](report/certified_sdf_compression.tex)
- **Algorithm:** CASL prototype: interval subdivision, Bernstein polynomial enclosures, Lipschitz covering (legacy vs corrected covering radius), rabbit reference-grid local models and committed-asset covering audit
- **Status:** success
- **Method:** Interval/Lipschitz certificate generation and audit for local SDF models
- All interval bounds use outward rounding via math.nextafter; Bernstein bounds add an explicit float64 forward-error pad.
- Certificates bound the exported FP32/16-bit quantized stored model (decoded coefficients) relative to the stated reference; quantization budget is separately measured as an audit of the raw fit.
- The legacy Lipschitz formula reproduces stored rabbit certBounds to ~1.3e-4 relative error (FP16-stored totalLip explains the residual), confirming the source-level audit.
- Raising r_cov to the true 5^3 covering radius doubles the covering term; stored rabbit certBounds increase by a median of ~90.6% (recursive) and ~93.9% (self-optimizing).
- Bernstein enclosures on rabbit cells are near-exact on these quadratic/trilinear models; interval arithmetic and Lipschitz covering are much looser, illustrating the tightness/cost trade-off.
- On the tested smooth synthetic and rabbit fits the legacy half-radius bound happened not to fall below the dense-sampled error (0 violations); its unsoundness is demonstrated by the Lipschitz adversarial witness (legacy bound 0.2166 vs actual 0.4330) and by the median 90.6-93.9% relative correction to committed rabbit node certBounds.
- uniform16 FP16-vs-FP32 rabbit grid: measured max vertex error 2.4414e-4 (analytic half-ULP display bound 3.8107e-4), sampled trilinear max 2.1008e-4; per-block vertex certificates dominate sampled errors after outward padding.
- No sound-method bound fell below its dense-sampled error; legacy covering also had zero dense-sample violations on smooth fits, so the covering bug is an invalid worst-case guarantee rather than a frequently observed smooth-field mismatch.

| Metric | Value |
|---|---:|
| Synthetic cells audited | 256 |
| Synthetic interval bound / dense error (median) | 14.7444 |
| Synthetic corrected Lipschitz / dense (median) | 15.7398 |
| Synthetic Bernstein / dense (median) | 1 |
| Rabbit surface-band blocks audited | 48 |
| Rabbit interval bound / dense (median) | 19.9703 |
| Rabbit Bernstein bound / dense (median) | 1 |
| Rabbit interval generation (ms/block, median) | 0.9416 |
| Rabbit Bernstein generation (ms/block, median) | 4.6546 |
| Certificate record bytes (runtime/indexed/full) | 16/24/48 |
| Prototype total runtime (s) | 5.2721 |

![Bound tightness ratios, certified-vs-dense-error scatter, false-reject curves, and generation/verification times.](report/figures/prototypes/certified_tightness.png)

*Bound tightness ratios, certified-vs-dense-error scatter, false-reject curves, and generation/verification times.*

![Legacy vs true covering-radius witness and committed recursive/self-optimizing rabbit asset bound corrections and certificate overhead.](report/figures/prototypes/certified_covering_audit.png)

*Legacy vs true covering-radius witness and committed recursive/self-optimizing rabbit asset bound corrections and certificate overhead.*

**Limitations / scope:** Dense sampled errors (17^3 synthetic, 21^3 rabbit) are high-resolution empirical references, not exact global maxima; certificates remain sound upper bounds over the full cell under the stated assumptions. Certificates cover real-valued stored models; no GPU binary32/transcendental or shader evaluation proof is provided (CPU float64 prototype). Interval subdivision is naive/centered-poor and deliberately loose; Taylor models, branch-and-bound and spectral/wavelet/type-14 AST abstract interpretation were not implemented. Only degree-2 local polynomial fits on a 5^3 lattice are certified; parent/residual composition, LOD blending, sign/topology/normal guarantees and adaptive/symbol/type-14 assets are out of scope. Rabbit tests use a surface-band subset of aligned grid cells, not all octree cells; the committed recursive/self-optimizing audit checks stored descriptors/metadata and covering-term correction, not re-evaluation of the full compressed field. Lref in the covering formula is the builder's global grid-difference bound; better local/trilinear derivative bounds could tighten it. Prototype timings are Python/NumPy wall-clock measurements on the reported CPU and are not comparable to optimized C++/GPU times.

Code/results: [`tools/report_prototypes/certified/`](../tools/report_prototypes/certified/) · [`assets/prototypes/certified_results.json`](../assets/prototypes/certified_results.json)

## MESP — Minimal Executable SDF Programs

- **Report source:** [`evolutionary_minimal_sdf.tex`](report/evolutionary_minimal_sdf.tex)
- **Algorithm:** MESP Python prototype (typed hash-consed executable SDF DAG, bounded deterministic evolution + linear polynomial variable projection)
- **Status:** ok
- **Method:** Typed hash-consed minimal executable SDF program search
- All numbers are measured by tools/report_prototypes/mesp/run_mesp.py in this run; runtime printed in metrics.runtime_sec.
- Analytic target is a known composed SDF program (primitive/CSG/transform/polynomial) with deterministic independent volume and Newton-projected surface/normal held-out sets.
- Rabbit reference field is decoded from the committed 128^3 dense FP32 grid in assets/algorithms/none.sdfc; 12000 RSFC surface samples/normals are split into train/val/held-out (3000 held out).
- The MESP search has no access to target structure: it sees weighted training samples only, and polynomial residual coefficients are solved by weighted linear least squares for each candidate structure.
- Hash-consing is active in the compiler/interning builder; the best programs themselves are mostly tree-like, while duplicate shared subexpressions would be interned once.
- The dense grid baseline uses trilinear interpolation of the decoded none.sdfc grid; prior codec rows come from assets/algorithms/comparison.json and are not re-benchmarked on GPU in this CPU-only prototype.
- The target analytic program compiles to 9 nodes / 288 B; the evolved fit is a different 6-node / 316 B program with lower error than degree-1/2/4 global polynomial baselines.

| Metric | Value |
|---|---:|
| Analytic target program bytes | 288 |
| Analytic discovered MESP bytes | 316 |
| Analytic discovered nodes / params | 6 nodes / 56 params |
| Analytic field RMS | 0.0119 |
| Analytic surface RMS | 0.0112 |
| Analytic normal mean (deg) | 9.108 |
| Rabbit discovered MESP bytes | 316 |
| Rabbit discovered nodes / params | 6 nodes / 56 params |
| Rabbit field RMS | 0.0398 |
| Rabbit surface RMS | 0.0212 |
| Rabbit normal mean (deg) | 35.4209 |
| Rabbit eval cost (us/point) | 1.1216 |
| Search runtime (s) | 63.0135 |

![mesp analytic fit](report/figures/prototypes/mesp_analytic_fit.png)

*mesp analytic fit*

![mesp convergence](report/figures/prototypes/mesp_convergence.png)

*mesp convergence*

![mesp rabbit fit](report/figures/prototypes/mesp_rabbit_fit.png)

*mesp rabbit fit*

![mesp comparison](report/figures/prototypes/mesp_comparison.png)

*mesp comparison*

**Limitations / scope:** Python/CPU NumPy prototype only; no GPU runtime, shader, type-14 lowering or C++ integration was implemented or benchmarked. Rabbit fit is a single global root program without spatial residual octree/hierarchy and without a discovered function library, Fourier/RBF atoms, or symmetry/instancing nodes; realistic rabbit geometry therefore remains much less accurate than multi-megabyte/multi-kilobyte hierarchy codecs despite tiny program bytes. Polynomial residual nodes are root-level and solved linearly; general nested/discovered atom libraries and neural-guided proposals are not implemented in this prototype. Evaluation timing is Python/NumPy batch timing on CPU, not GPU shader time; only relative order-of-magnitude comparison is meaningful. Normals are analytic forward-mode derivatives for MESP programs and finite differences for the trilinear grid baseline; reference rabbit normals come from committed RSFC samples. Search is deterministic and bounded (small populations/generations) to fit the runtime budget; reported held-out numbers may improve with larger search or residual hierarchies, which is future work. Best programs use non-unit anisotropic transform scales (e.g., rabbit scale components ~0.81-1.04), so they are conservative warped-field approximations, not exact 1-Lipschitz SDF programs; their analytic gradients were validated against finite differences but not certified as distance gradients. The compiled MESP1 payload is a prototype DAG byte stream (CRC32-validated, f32 parameter pool) and is not an implemented .sdfc format extension.

Code/results: [`tools/report_prototypes/mesp/`](../tools/report_prototypes/mesp/) · [`assets/prototypes/mesp_results.json`](../assets/prototypes/mesp_results.json)

## GLDCL — Geometric Language Discovery and Compilation

- **Report source:** [`geometric_language_discovery.tex`](report/geometric_language_discovery.tex)
- **Algorithm:** GLDCL prototype: typed bounded-warp operator discovery, Levenberg-Marquardt parameter fit, validation and compilation to a fused SDF operator; fixed-vocabulary CSG slice-union baseline
- **Status:** completed
- **Method:** Typed operator discovery, compilation and held-out validation
- All numbers are measured by tools/report_prototypes/gldcl/run_prototype.py; no hand-entered measurements.
- Synthetic analytic reference shapes are used (no rabbit data needed); reference field and gradients are analytic.
- The discovered warp operator is selected from a bounded typed grammar of warp bodies + rounded-box primitive; the cubic twist body is recovered from field samples without seeing the reference formula, with errors at numerical precision (serialized FP32 quantization accounts for the ~1e-8 held-out field RMSE).
- A second discovered operator (LSE smooth union) is selected over the fixed polynomial smooth union and hard union on held-out validation; it recovers the reference blend and is 1-Lipschitz, but pays new-operator definition bytes (+57.9%) while CPU NumPy eval time is comparable, illustrating a real byte/accuracy/validity trade-off.
- Evaluation times are CPU NumPy batch timings on the same protocol (50k points, 7 repeats, median), not GPU ray timings.
- Repository byte layouts (40 B primitive def, 76 B instance, 16 B expression instruction) are used for the fixed-vocabulary baseline; discovered operator bytes are emitted by the prototype's deterministic serializer (definition + instance blobs with SHA-256).
- Class B validity for the warp: conservative-boundable with a derived 1/L step scale for safe tracing, not an exact Euclidean SDF. LSE smooth union is class A (conservative 1-Lipschitz smooth implicit field).
- Boundary/domain proof is limited to the sampled/bounded query box; validation is empirical except for the analytic derivative and Jacobian bound.

| Metric | Value |
|---|---:|
| Discovered operator family | twist_deg3 |
| Compiled definition bytes | 454 |
| Compiled instance bytes | 44 |
| Shared two-asset bytes | 542 |
| Held-out field RMSE | 9.006e-09 |
| Held-out surface projection RMS | 7.975e-09 |
| Held-out normal mean (deg) | 1.376e-06 |
| Sign agreement | 1 |
| AD vs FD max abs error | 1.166e-07 |
| Shape B definition reused byte-identical | true |
| Shape B shared two-asset bytes | 542 |
| LSE smooth-union held-out field RMSE | 3.961e-10 |
| LSE smooth-union recovered k | 0.22 |
| LSE smooth-union definition bytes | 158 |
| LSE smooth-union pair-B field RMSE | 3.185e-09 |
| Prototype total runtime (s) | 30.0841 |

![gldcl candidate discovery](report/figures/prototypes/gldcl_candidate_discovery.png)

*gldcl candidate discovery*

![gldcl field comparison](report/figures/prototypes/gldcl_field_comparison.png)

*gldcl field comparison*

![gldcl validation](report/figures/prototypes/gldcl_validation.png)

*gldcl validation*

![gldcl cost comparison](report/figures/prototypes/gldcl_cost_comparison.png)

*gldcl cost comparison*

![gldcl smooth union](report/figures/prototypes/gldcl_smooth_union.png)

*gldcl smooth union*

**Limitations / scope:** Two discovered operator families: bounded twist warp fused with rounded box, and LSE smooth union; one reuse shape per operator. No rabbit mesh reference field, GPU shader compilation, SPIR-V/pipeline timing or full type-14 asset serialization was run; bytes and timings are CPU prototype proxies. The reference shapes are generated by formulas inside the candidate grammars (exact recovery is possible); this tests discovery/validation/compilation mechanics rather than unconstrained symbolic-regression expressiveness on organic meshes. The conservative Lipschitz bound is derived for the bounded query box and sampled rays; finite validation cannot prove global topology safety or absence of all singularities. Fixed-vocabulary slice baselines use oracle slice rotations from the reference twist profile to be favorable; their field/CSG seam artifacts and stair-step normals are inherent to the hard-union baseline. Smooth-union operands are fixed to the reference sphere primitives to isolate blend-operator discovery; optimizing operands would absorb part of the poly-smin residual error. The LSE smooth-union operator increases single-asset bytes by 162 B (+57.9%) versus the existing polynomial smooth op; its measured CPU NumPy evaluation time is comparable (~0.18 us/sample), and periodic/GPU scalar exp/log cost was not isolated; its benefit is accuracy/validity, and storage overhead only amortizes if the definition is shared or replaces many repeated blends. Evaluation timing excludes discovery/compile time (which is reported separately) and uses a single CPU machine, so it is not a GPU runtime claim. No bend/local-displacement operator or evolutionary multi-asset vocabulary outer loop was implemented in this prototype.

Code/results: [`tools/report_prototypes/gldcl/`](../tools/report_prototypes/gldcl/) · [`assets/prototypes/gldcl_results.json`](../assets/prototypes/gldcl_results.json)

## CPSR — Compiled Paged SDF Runtime

- **Report source:** [`gpu_native_sdf_architecture.tex`](report/gpu_native_sdf_architecture.tex)
- **Algorithm:** CPSR offline compiler/prototype (Python CPU): SDFC -> page-local compiled bundle, metadata/payload lowering, deterministic upload plan, equivalence validation
- **Status:** validated_cpu_prototype_metadata_exact_field_equivalent_no_gpu_benchmark
- **Method:** Offline page-local compiler and reconstructed-page verification
- Offline compiler is implemented in Python under tools/report_prototypes/cpsr/ and emits real serialized CPSR bundles (magic CPSR0001, 512 B header, 80 B directory entries, 256 B page alignment, 16 B packed hot nodes, 8 B instruction records, 40 B adaptive/neural descriptors, 24 B recursive descriptors, 32 B transform/TT block descriptors, page-local coefficient/payload streams).
- All metadata comparisons are exact against the original .sdfc payload decoder semantics: node coordinates/depth/flags/center/half/explanation, parent/child topology, cold primitiveCount/residualIndex, per-node per-LOD error bounds and raw RMS half values, descriptors, coefficients, payload words, instructions/parameters, expression defs/instances/ops, dictionary-free assumptions verified for selected assets.
- Field validation compares a CPU reimplementation of the existing GLSL/CPU decoder semantics with a CPSR evaluator reconstructed strictly from unpacked CPSR bytes; every tested sample across all tested LODs matched bit-for-bit (max |Δ| = 0.0 in host double arithmetic).
- Measured bundle sizes include page directory/alignment padding and a CPU cold sidecar; GPU upload bytes exclude the cold sidecar. Existing runtime upload bytes are computed from Runtime.cpp loadAsset's 9 uploaded asset/system buffers (alg, padded defs/insts/ops, 48 B nodes, residuals, error bounds, lodState, activation).
- No GPU implementation or GPU timing was built or measured; all timestamps are CPU wall times in this Python prototype. Expected runtime speedups from the architecture report remain hypotheses and are not claimed here.

| Metric | Value |
|---|---:|
| Existing assets compiled | 11 |
| Original runtime payload bytes (total) | 45,699,120 |
| CPSR compiled bundle bytes (total) | 27,362,816 |
| Total payload reduction (%) | 40.124 |
| Original runtime upload bytes (total) | 49,096,268 |
| CPSR upload bytes (total) | 26,926,324 |
| Total upload reduction (%) | 45.1561 |
| All metadata exact | true |
| Verified metadata items | 9,964,534 |
| Field validation samples / max abs diff | 1984 / 0.0 |
| Compile + pack time (ms, total) | 893.63 |
| Original per-buffer uploads -> CPSR batches | 9 -> 1 |
| CPSR queue waits per buffer | 0 |
| Block-transform bundle KB (vs 12288.1 runtime KB) | 453.8 |
| Tensor-train bundle KB (vs 8192.1 runtime KB) | 527.8 |
| Recursive bundle KB (vs 1235.6 runtime KB) | 2559.5 |
| Neural-evolutionary bundle KB (vs 229.9 runtime KB) | 351.5 |
| Adaptive bundle KB (vs 1027.9 runtime KB) | 1039.8 |

![cpsr bundle bytes](report/figures/prototypes/cpsr_bundle_bytes.png)

*cpsr bundle bytes*

![cpsr composition](report/figures/prototypes/cpsr_composition.png)

*cpsr composition*

![cpsr validation timing](report/figures/prototypes/cpsr_validation_timing.png)

*cpsr validation timing*

**Limitations / scope:** Prototype only lowers the representative existing assets tested here (dense FP32/FP16/Deflate16, narrowband, wavelet, DCT block_transform, cache-mode tensor_train, recursive, adaptive, neural_evolutionary type14, direct BC4). It does not compile hybrid/analytical-only, self_optimizing, symbol, predictive, lifting_wavelet, adaptive dictionaries/symbol/TT/local lifting/block-transform payloads, neural dictionary templates/composite opcode 10, Haar/lifting block_transform, or non-cache TT direct runtime assets. CPSR field evaluators are Python CPU reference implementations of the existing shader formulas (host float64 arithmetic), not GPU shaders. They establish data/metadata equivalence and executable page-local decoding semantics, not GPU performance or ray-march behavior. Sampled wavelet pages are level-local coefficient/descriptor pages rather than spatial tiles, so the wavelet bundle does not yet provide spatial page streaming granularity. Tree pages use spatial Morton chunk paging with contiguous sibling chunks and cross-page child references; the 16 B node format omits residualIndex/primitiveCount from the hot record (kept in cold sidecar) and omits original residual payload support because the selected tree assets carry no residuals. Hybrid residuals would require an additional residual reference field/page format. The transfer/upload plan is a deterministic descriptor calculation (1 batch/1 transfer region/1 arena binding, cold sidecar CPU-only); no Vulkan command buffer, staging ring, descriptor set or GPU page decode was executed. Validation covers 64 deterministic points per asset across all tested LODs plus exhaustive metadata decoding; it is not an exhaustive dense ray/continuity test or a full normal/topology validation run. Some sampled block/TT assets were validated exhaustively at descriptor/stream-word level and at field-sample level rather than storing full decoded cache grids. Only files under the new tools/report_prototypes/cpsr/ directory, assets/prototypes/cpsr_results.json and docs/report/figures/prototypes/cpsr_*.png are created; existing source, report and web files are intentionally untouched per task scope.

Code/results: [`tools/report_prototypes/cpsr/`](../tools/report_prototypes/cpsr/) · [`assets/prototypes/cpsr_results.json`](../assets/prototypes/cpsr_results.json)

## HRRC — Heterogeneous Regional Representation Compiler

- **Report source:** [`heterogeneous_sdf_representation.tex`](report/heterogeneous_sdf_representation.tex)
- **Algorithm:** HRRC
- **Status:** ok
- **Method:** Feature-guided regional portfolio, Pareto selection and shared-dictionary planning
- All numbers are measured from decoded assets/algorithms/none.sdfc rabbit data (128^3 FP32 grid + 12,000 reference surface samples); no synthetic data.
- Selected hierarchies are serialized to a real header+descriptor+FP16-coefficient byte stream, deserialized, and evaluated from the decoded records.
- HRRC evaluates a feature-conditioned 3-candidate portfolio per region and retains a 5-objective Pareto frontier; baseline evaluates all 6 families and greedily splits by value error only.
- Serialized bytes include a 64-byte global header and a 16-byte region descriptor per leaf plus FP16 coefficients.
- Selection objective weights and abstract evaluation-cost counts are prototype-defined and documented in RESULTS.md.

| Metric | Value |
|---|---:|
| Representative budget bytes | 65,536 |
| HRRC 32 KiB surface RMS | 2.918e-03 |
| Baseline 32 KiB surface RMS | 3.184e-03 |
| HRRC 32 KiB boundary RMS | 5.013e-03 |
| HRRC 64 KiB surface RMS | 2.281e-03 |
| Baseline 64 KiB surface RMS | 2.277e-03 |
| HRRC candidate evaluations | 14,043 |
| Baseline candidate evaluations | 28,086 |
| HRRC candidate-eval time (s) | 0.1252 |
| Baseline candidate-eval time (s) | 0.5651 |
| Mean Pareto frontier per region | 2.9064 |
| Octree regions | 4,681 |
| Feature/probe build time (s) | 0.5096 |

![hrrc error map](report/figures/prototypes/hrrc_error_map.png)

*hrrc error map*

![hrrc region map](report/figures/prototypes/hrrc_region_map.png)

*hrrc region map*

![hrrc pareto](report/figures/prototypes/hrrc_pareto.png)

*hrrc pareto*

![hrrc features](report/figures/prototypes/hrrc_features.png)

*hrrc features*

![hrrc model mix](report/figures/prototypes/hrrc_model_mix.png)

*hrrc model mix*

**Limitations / scope:** Python CPU prototype; evaluation cost is an abstract operation count, not a measured GPU latency. Candidate fitting uses uniform 5^3 probes per region, not near-surface weighting or multi-fidelity staged probes. Normal errors are measured against the 12,000 reference surface mesh normals; reference grid-gradient normal discretization floor is reported. Boundary error is measured on 2x2 samples per internal leaf face; it is an empirical seam mismatch, not a certified conservative bound. Sphere primitive is a local analytic sphere only; no CSG graph, shared dictionary, tensor-train, or parent residual family is implemented. Quantization is uniform FP16 per coefficient; no entropy coding, deduplication, or byte-level compression is applied. Budgets are limited to the achievable depth-4 octree byte range; max depth is fixed at 4 with 3,961 non-root regions.

Code/results: [`tools/report_prototypes/hrrc/`](../tools/report_prototypes/hrrc/) · [`assets/prototypes/hrrc_results.json`](../assets/prototypes/hrrc_results.json)

## SAIT — Surface-Aware Interval Traversal

- **Report source:** [`intelligent_sdf_traversal.tex`](report/intelligent_sdf_traversal.tex)
- **Algorithm:** CPU Python prototype: adaptive conservative octree (min/max trilinear-cell intervals) hierarchy-first empty-space skipping traversal vs full-field sphere tracing baseline
- **Status:** measured_complete
- **Method:** Conservative octree interval classification and hierarchy-first ray traversal
- All values are real measurements produced by tools/report_prototypes/traversal/run_prototype.py.
- CPU prototype only: single-threaded Python scalar ray tracing over the decoded 128^3 FP32 rabbit reference grid from assets/algorithms/none.sdfc; not a GPU/Vulkan runtime benchmark.
- CPU trace timing is the median CPU process time (time.process_time) of 3 complete single-thread runs of each tracer (individual run times are stored in timing_runs_sec); the octree build time is reported separately.
- Octree nodes store AABB bounds, depth, conservative field interval [f_min, f_max] from all grid samples of overlapping trilinear cells, and a class label (certified exterior / certified interior / potential surface).  Homogeneous nodes become leaves; potential nodes subdivide to max depth 6.
- Hierarchy-first traversal walks the octree front-to-back with slab tests, skips certified empty/interior nodes by advancing the ray interval without field evaluation, and runs clipped local sphere tracing only in potential leaves.
- Figure captions are stored in tools/report_prototypes/traversal/RESULTS.md; all figures include explicit 'CPU prototype' labels.
- Reproduction command: python3 tools/report_prototypes/traversal/run_prototype.py (optional args: width height max_depth timing_repeats; used 640 480 6 3).

| Metric | Value |
|---|---:|
| Hit-mask agreement (%) | 99.9997 |
| Rendered-frame PSNR (dB) | 61.2476 |
| Baseline field evaluations | 1,158,507 |
| Hierarchy-first field evaluations | 648,673 |
| Field-eval reduction (%) | 44.0078 |
| Avg steps/pixel (baseline) | 3.7712 |
| Avg steps/pixel (hierarchy-first) | 2.1116 |
| Root-box miss eval reduction (%) | 76.9356 |
| Octree nodes / leaves | 28185 / 24662 |
| Conservative samples / violations | 60000 / 0 |
| CPU trace time baseline (s) | 2.6932 |
| CPU trace time hierarchy-first (s) | 5.3836 |
| CPU time ratio hierarchy/base | 1.999 |
| AABB slab tests | 11,211,872 |

![renders](report/figures/prototypes/traversal_cpu_renders.png)

*renders*

![difference](report/figures/prototypes/traversal_cpu_difference.png)

*difference*

![work maps](report/figures/prototypes/traversal_cpu_work_maps.png)

*work maps*

![octree](report/figures/prototypes/traversal_cpu_octree.png)

*octree*

![metrics](report/figures/prototypes/traversal_cpu_metrics.png)

*metrics*

**Limitations / scope:** CPU Python prototype only; timing is single-threaded Python 3.12 scalar tracing, not comparable in absolute terms to GPU Vulkan shader timings. Decoded reference field is the uncompressed 128^3 FP32 grid from none.sdfc with trilinear interpolation; no compressed codec, LOD switching, secondary rays, shadows or normals-by-traversal are exercised. The octree is built from conservative per-node min/max sample intervals (exact for trilinear cell corner bounds) at max depth 6; deeper octrees or tighter interval/derivative bounds would change traversal counts and work reduction. Local sphere tracing inside potential leaves uses the same standard d*0.85 step as the baseline and clips stepping to leaf boundaries; it assumes the trilinear field behaves like a conservative distance field, as the production dense-grid march does. The presented timing includes only primary-ray tracing; the octree build time and CPU render shading are reported separately and excluded from trace time. In this interpreted Python prototype, hierarchy-first traversal is slower in CPU time than the baseline sphere trace despite 44% fewer field evaluations, because millions of per-node AABB slab tests and classifications in Python dominate; a compiled/GPU implementation is not benchmarked here. Interior-region skipping is implemented and certified, but primary rays from the outside camera hit the surface before crossing certified interior leaves, so the measured interior-skip count is 0. Primary camera rays originate outside the root box; inside-origin/refraction and secondary-ray semantics of the report were not benchmarked.

Code/results: [`tools/report_prototypes/traversal/`](../tools/report_prototypes/traversal/) · [`assets/prototypes/traversal_results.json`](../assets/prototypes/traversal_results.json)

## PRDL — Perceptual Rate-Distortion Layer

- **Report source:** [`perceptual_sdf_compression.tex`](report/perceptual_sdf_compression.tex)
- **Algorithm:** Offline PRDL prototype: multi-view / multi-material / held-out glass evaluation of existing sdfc codecs through build/sdfc render; display-referred image metrics (MSE/PSNR, SSIM, L1, Sobel gradient, silhouette IoU) + structural importance maps (silhouette band, edge energy, local contrast); perceptual quality score; geometric-only ranking vs measured perceptual ranking; perceptual-weighted rate-distortion codec selection (lambda sweep + equal-byte-budget selection + constrained minimum-bytes selection) compared against geometric-only RD allocation.
- **Status:** measured_complete
- **Method:** Multi-view/image/perceptual error measurement and perceptual allocation
- All numeric values are measured by tools/report_prototypes/perceptual/run_perceptual_prototype.py from the existing build/sdfc render CLI, rendered PNG pixels, and assets/algorithms/comparison.json; no values are synthetic or hand-entered.
- Images are 320x240 8-bit tone-mapped sRGB display-referred PNGs; metrics are computed on those display values, not on linear HDR radiance.
- Reference is assets/algorithms/none.sdfc (dense FP32 128^3 grid, not the source mesh); candidate assets are rendered at their finest LOD with --lod manual --manual-lod (lods-1).
- Conditions: neutral (photosphere, effort 1, primary rays), stone (effort 2, shadows), metal (effort 2, traced reflections + shadows), glass (held-out transmissive condition, 2 views, effort 2 default 8/4 reflection/refraction steps).
- Structural importance is a view/condition-dependent proxy from the reference render (Sobel edge energy 0.40 + 4px silhouette band 0.30 + local contrast 0.20 + 0.10 floor); it is a heuristic, not a calibrated human-perception model.
- PQS is a heuristic bounded composite of SSIM, masked PSNR, silhouette IoU, relative gradient error and importance-weighted L1; raw metrics are reported alongside it.
- Geometric-only ranking uses surfaceRms from comparison.json; the perceptual ranking uses measured multi-view mean PQS.
- Perceptual RD selection compares geometric-only vs perceptual-weighted selection at equal lambda sweeps, equal byte budgets, and a geometric floor constraint (surfaceRms <= 0.0009, normalMeanDeg <= 12).

| Metric | Value |
|---|---:|
| Rendered images / view-condition pairs | 312 |
| Reference visibility fraction (mean) | 0.162 |
| Geometric-RMS vs perceptual-PQS Spearman | -0.9339 |
| Candidate codecs ranked | 11 |
| Block transform mean perceptual quality (PQS) | 0.8633 |
| Block transform mask PSNR (dB) | 33.1424 |
| Block transform core (KB) | 505.3613 |
| Block transform mean GPU ms | 16.7385 |
| Tensor-train mean perceptual quality (PQS) | 0.8717 |
| Neural LOD Lipschitz-interp mean PQS | 0.7582 |
| Neural LOD Lipschitz-interp core (KB) | 345.1055 |
| Visual comparison lambda | 3 |
| Geometric RD pick at visual lambda | neural_lod_mimic_lipschitz_interp |
| Perceptual RD pick at visual lambda | block_transform |
| Largest rank disagreement | neural_lod_mimic_lipschitz_interp (10 -> 7) |

![multiview reference](report/figures/prototypes/perceptual_multiview_reference.png)

*multiview reference*

![importance maps](report/figures/prototypes/perceptual_importance_maps.png)

*importance maps*

![codec renders and errors](report/figures/prototypes/perceptual_codec_renders.png)

*codec renders and errors*

![error importance maps](report/figures/prototypes/perceptual_error_importance.png)

*error importance maps*

![ranking comparison](report/figures/prototypes/perceptual_ranking_comparison.png)

*ranking comparison*

![view metrics heatmap](report/figures/prototypes/perceptual_view_metrics_heatmap.png)

*view metrics heatmap*

![rd allocation](report/figures/prototypes/perceptual_rd_allocation.png)

*rd allocation*

![selected comparison](report/figures/prototypes/perceptual_selected_comparison.png)

*selected comparison*

**Limitations / scope:** Heuristic perceptual proxy (PQS/SSIM/PSNR/gradient/IoU) is not human-validated; SSIM and PSNR are known to be imperfect for synthetic SDF renders, specular highlights and glass. Reference is the 128^3 FP32 trilinear grid none.sdfc rendered by the same ray marcher, not a high-resolution mesh or analytic ground truth; reference bias is possible, especially at silhouettes and grazing views. Finite camera/condition sampling: 6 views x 3 primary/shading conditions + 2 held-out glass views at 320x240; no adaptive worst-case viewpoint search, lighting sweep or temporal/LOD-transition flicker measurement. Structural importance maps are 2D screen-space proxies per view/condition and are not baked per-volume regions; multi-view screen-space visibility envelope is not a 3D visibility guarantee. Perceptual quality score weights (0.30/0.20/0.20/0.15/0.15) and importance weights are fixed heuristics chosen for this prototype, not tuned/calibrated; ranking can change with alternative weights. Only 10 existing codecs are evaluated; no new codec/format/runtime metadata is implemented, and no actual bitstream is modified. Selection is among pre-existing assets. Single hardware/driver/configuration (AMD Radeon integrated RADV, Vulkan timestamps, 320x240); GPU timings are noisy and only indicative; offline rendering cost is reported separately from online runtime cost. Glass uses bounded default secondary steps (reflection 8 / refraction 4) and effort 2; fallback/absorption behavior and higher-fidelity secondary paths are not exhaustively swept.

Code/results: [`tools/report_prototypes/perceptual/`](../tools/report_prototypes/perceptual/) · [`assets/prototypes/perceptual_results.json`](../assets/prototypes/perceptual_results.json)

## SDF-IR — SDF Compiler IR, Passes and Derivatives

- **Report source:** [`sdf_compiler_architecture.tex`](report/sdf_compiler_architecture.tex)
- **Algorithm:** SDF-IR MVC prototype: typed hash-consed DAG, constant folding/algebraic/canonicalization/CSE/DCE passes, forward-mode derivative compilation, linear-program lowering and NumPy evaluator
- **Status:** prototype_measured
- **Method:** Typed SDF-IR, canonicalization/CSE/DCE/folding and derivative compilation
- command: PYTHONDONTWRITEBYTECODE=1 python3 tools/report_prototypes/compiler/run_prototype.py
- report: docs/report/sdf_compiler_architecture.tex (MVC: typed hash-consed IR, pass manager, derivative compilation, lowering)
- status_detail: measured prototype run; no existing source/report/web files modified
- ir_semantics: typed immutable DAG; hash-consing via structural digests; deterministic JSON IR serialization and binary linear-program serialization
- passes: validate, constant_fold, algebraic_simplify, canonicalize, cse/hash-consing, dce, forward-mode derivative/gradient compilation
- derivative_formula_notes: analytic gradients generated as explicit arithmetic/vector IR nodes; hard min/max/union/subtract use active-branch weights; smooth union uses weights h,1-h from the polynomial smin definition; primitives include vectorized ellipsoid approximation gradient
- model_note: rabbit-like analytical/hybrid model with duplicate folds/head transforms, k=0 smooth seam, duplicate/zero polynomial terms, redundant algebra, dead branch and unresolved gradient node as frontend input
- timing_note: median of 7 timed evaluations after 2 warmups on the listed CPU; benchmark uses 100,000 random domain points

| Metric | Value |
|---|---:|
| Baseline field IR nodes | 42 |
| Optimized field IR nodes | 27 |
| Field IR bytes baseline -> optimized | 4601 -> 3135 |
| Field instructions baseline -> optimized | 42 -> 27 |
| Field program bytes baseline -> optimized | 1018 -> 794 |
| Compiled gradient IR nodes | 242 |
| Compiled gradient program instructions | 242 |
| Compiled gradient program bytes | 4,295 |
| 4-tap effective field instructions | 108 |
| Field equivalence max abs error | 4.441e-16 |
| Field equivalence RMS error | 3.180e-17 |
| Surface zero residual max abs | 8.747e-17 |
| Analytic vs central gradient mean angle (deg) | 2.747e-07 |
| 4-tap vs central surface normal mean (deg) | 6.1357 |
| 4-tap vs central surface normal max (deg) | 60.3045 |
| Field eval speedup optimized/baseline | 1.1398 |
| Analytic gradient speedup vs 4-tap | 0.9913 |
| Pass pipeline compile time (ms) | 32.6919 |
| Derivative compile time (ms) | 2.9237 |

![compiler pipeline stats](report/figures/prototypes/compiler_pipeline_stats.png)

*compiler pipeline stats*

![compiler equivalence error](report/figures/prototypes/compiler_equivalence_error.png)

*compiler equivalence error*

![compiler derivative validation](report/figures/prototypes/compiler_derivative_validation.png)

*compiler derivative validation*

![compiler timing](report/figures/prototypes/compiler_timing.png)

*compiler timing*

![compiler model slice](report/figures/prototypes/compiler_model_slice.png)

*compiler model slice*

**Limitations / scope:** Research prototype scope: Python/NumPy CPU implementation under tools/report_prototypes/compiler/; it does not modify or link the C++/Vulkan runtime and does not emit or read .sdfc v1.6 assets. The representative model is a rabbit-like analytical/hybrid expression graph calibrated to the normalized rabbit.obj bounding box, not a fitted reconstruction of the Stanford bunny mesh; therefore mesh-surface error is not claimed. Lowering targets a linear SSA register program with a NumPy vectorized interpreter, not FLDD type-14 bytecode or GLSL/SPIR-V; instruction/byte counts are prototype-specific and not directly comparable to GPU SASS/SPIR-V sizes. Passes are exact algebraic rewrites except for floating-point reordering in associative add/mul/union canonicalization (measured field max/RMS difference is reported), and derivative rules are subgradient/branch-selected at hard CSG/abs/min/max/fold seams rather than globally differentiable certificates. No e-graph equality saturation, representation selection/Pareto search, quantization, LOD hierarchy, content-addressed cache, or runtime shader JIT is implemented; the IR subset covers the prototype's analytical/hybrid nodes and derivative rules only. Timing is CPU NumPy interpreter time on one machine and includes Python/NumPy dispatch overhead; GPU occupancy/register pressure outcomes are not measured and must not be inferred. Derivative validation is empirical on sampled random and ray-found surface points against central finite differences (h=1e-5); it is not a formal proof, and hard CSG seams/medial axes have pointwise subgradient ambiguity. The 4-tap reference matches the shader's fixed tetrahedral e=0.03 stencil; its larger angular error reflects the wide stencil on small features and is expected to be geometry/scale-dependent.

Code/results: [`tools/report_prototypes/compiler/`](../tools/report_prototypes/compiler/) · [`assets/prototypes/compiler_results.json`](../assets/prototypes/compiler_results.json)

## OER — Self-Optimizing Runtime Policy

- **Report source:** [`self_optimizing_sdf_runtime.tex`](report/self_optimizing_sdf_runtime.tex)
- **Algorithm:** tensor_train (evaluator type 12): canonical direct TT contraction OER vs prepared per-LOD FP16 cache OER
- **Status:** ok
- **Method:** Optimized execution representation policy and tensor-train direct/cache A/B
- All GPU timing and memory figures were parsed from actual runs of build/sdfc on the GPU reported in metrics.hardware_gpu: `AMD Radeon Graphics (RADV REMBRANDT) (type=1, api=1.4.318, timestamps=1)`.
- The recorded run used the clean HEAD snapshot binary listed in metrics.binary (built from git HEAD with the repository Makefile) because the shared working-tree build/ was concurrently being modified by other prototype work; run_prototype.py defaults to build/sdfc + build/shaders on a clean checkout and accepts --bin/--shader-dir.
- Visual validation: neutral renders are essentially identical between direct and cache (max channel diff <= 1/255); the glass transmission workload shows rare ray-path divergence from FP16 cache quantization (0.41% pixels >2/255, max diff 174/255), so a production activation gate should validate material/secondary paths too.
- The CLI supports tensor-train runtime mode only at compression/load time via --tensor-runtime cache|direct; there is no in-engine hot-swap/OER activation command, so the policy is implemented host-side as an offline break-even selector and the update overhead is reported as measured host preparation/cold-start plus per-frame non-march pass overhead.
- Direct and cache assets were generated with identical compression settings (preset balanced, tensor_train, validation samples 12000) and differ only in --tensor-runtime; their serialized .sdfc file sizes are identical.
- Cache OER trades ~7.2 MiB of extra GPU asset memory for a large ray-march saving on the measured workloads (both neutral and glass transmission). The host prepare delta is small relative to frame savings, so break-even occurs after only a few frames on stable workloads; short sessions, frequent changes or budgets below ~8 MiB correctly select direct.
- The one-time overhead C0 uses max(host prepare delta, tiny-render cold-start delta) from real process timings; it excludes an explicit validation pass because the CLI has no separable validation timing and cache runtime structural validation is embedded in loadAsset.

| Metric | Value |
|---|---:|
| Measured GPU | AMD Radeon Graphics (RADV REMBRANDT) (type=1, api=1.4.318, timestamps=1) |
| Direct GPU asset (MiB) | 0.9439 |
| Cache GPU asset (MiB) | 8.0015 |
| GPU asset overhead (MiB) | 7.0575 |
| Direct runtime field (KB) | 965.2 |
| Cache runtime field (KB) | 8192.1 |
| Serialized TT file bytes (direct/cache) | 981367 / 981367 |
| One-time prepare/cold overhead (ms) | 98.3964 |
| Neutral LOD1 640x480 direct (ms) | 14.3943 |
| Neutral LOD1 640x480 cache (ms) | 4.5459 |
| Neutral LOD1 640x480 speedup | 3.1664 |
| Break-even frames (640x480, safety 1.25) | 12.4889 |
| Neutral LOD1 320x240 direct / cache (ms) | 4.8564 / 1.2126 |
| Neutral auto 480x360 direct / cache (ms) | 9.1677 / 2.7655 |
| Glass auto 320x240 direct / cache (ms) | 25.4081 / 4.7361 |
| Glass auto 320x240 speedup | 5.3648 |
| Random-query 1024 max abs diff | 2.410e-04 |
| Random-query 1024 RMS diff | 6.703e-05 |
| Visual equiv 640x480 max channel diff | 1 |

![Cumulative ray-march cost curves, measured break-even frames and per-workload saving.](report/figures/prototypes/runtime_break_even.png)

*Cumulative ray-march cost curves, measured break-even frames and per-workload saving.*

![Measured GPU --profile-batches direct vs cache timing and non-march/update pass overhead across five workload/resolution profiles.](report/figures/prototypes/runtime_profile_timing.png)

*Measured GPU --profile-batches direct vs cache timing and non-march/update pass overhead across five workload/resolution profiles.*

![Serialized bytes vs runtime field/GPU asset memory and host prepare/cold-start overhead.](report/figures/prototypes/runtime_memory_storage.png)

*Serialized bytes vs runtime field/GPU asset memory and host prepare/cold-start overhead.*

![Deterministic cost-model threshold sweeps over expected frames, change period, safety factor and online trigger threshold.](report/figures/prototypes/runtime_threshold_sweeps.png)

*Deterministic cost-model threshold sweeps over expected frames, change period, safety factor and online trigger threshold.*

![Storyboard-style comparison: direct/cache renders, amplified pixel difference, memory/timing charts and policy pipeline.](report/figures/prototypes/runtime_storyboard.png)

*Storyboard-style comparison: direct/cache renders, amplified pixel difference, memory/timing charts and policy pipeline.*

**Limitations / scope:** Single GPU/driver (RADV/REMBRANDT) and one canonical tensor-train rabbit asset; results are not universal hardware claims. GPU timings are timestamp measurements from --profile-batches (best of 3 batches of 5 frames after warm-up) on a shared machine; transient load can cause run-to-run variation. Host prepare/cold-start timings are subprocess wall-time medians and include process startup, file load and Vulkan/shader initialization; only the direct-vs-cache delta is used. No in-engine runtime OER manager, buffer versioning, double-buffered activation, validation gate, persistence profile or rollback are implemented or timed; the policy is a host-side deterministic decision script. No pure per-evaluation random-access microbenchmark: `sdfc query` timing is CLI process-wall based (if available) and includes printing/upload/readback; it is not a hardware counter measurement. Policy threshold sweeps assume the measured per-frame saving stays constant over the session; real workloads with mixed camera/material/LOD changes would require periodic re-profiling and invalidating/changing conditions is represented only by the change_period_frames sweep parameter. No energy, thermal or multi-asset sharing measurements; validation cost is not separated from loadAsset. FP16 cache quantization is not bit-exact vs direct FP32 dequantized cores: random query SDF values differ slightly (max ~2e-4 in this run) and glass refractive pixels can diverge on rare paths despite near-identical neutral renders.

Code/results: [`tools/report_prototypes/runtime/`](../tools/report_prototypes/runtime/) · [`assets/prototypes/runtime_results.json`](../assets/prototypes/runtime_results.json)

## SRHP — Self-Refining Hierarchical Program

- **Report source:** [`self_refining_sdf_architecture.tex`](report/self_refining_sdf_architecture.tex)
- **Algorithm:** SRHP prototype: foundation + deterministic hierarchical predictor + sparse residual pages
- **Status:** completed
- **Method:** Compact foundation plus deterministic staged refinement plan
- reproduce: python3 tools/report_prototypes/self_refining/run_self_refining.py
- runtime_sec: 7.098788783994678
- design_summary: Compact 16^3 FP16 foundation + deterministic Catmull-Rom predictor + sparse 4^3 INT8 residual pages, with staged budgets and lazy on-demand block materialization; all measurements are real outputs of this run.
- web_sync_note: Task explicitly scoped this work to new files only (tools/report_prototypes/self_refining/, assets/prototypes/, docs/report/figures/prototypes/); existing source/report/web files were not modified.

| Metric | Value |
|---|---:|
| Foundation zlib bytes | 7,212 |
| Foundation linear field RMS | 5.488e-03 |
| Foundation cubic field RMS | 3.947e-03 |
| 5% detail payload bytes | 118,127 |
| 5% detail surface RMS | 1.276e-03 |
| 10% detail payload bytes | 228,769 |
| 10% detail surface RMS | 1.254e-05 |
| Full INT8 payload bytes | 2,145,710 |
| Full INT8 field RMS | 1.534e-05 |
| Full INT8 surface RMS | 1.254e-05 |
| Full INT8 normal mean (deg) | 0.0552 |
| Full INT8 IoU | 0.9998 |
| Full INT16 payload bytes | 4,363,646 |
| On-demand surface encoded bytes | 172,052 |
| On-demand surface decoded cache bytes | 788,756 |
| On-demand blocks materialized (12k queries) | 2,409 |
| On-demand block nodes generated | 154,176 |
| Full plan block node generations | 2,097,152 |
| Lazy-vs-full max abs diff | 5.399e-09 |

![refinement_frontier](report/figures/prototypes/self_refining_refinement_frontier.png)

*refinement_frontier*

![value_slices](report/figures/prototypes/self_refining_value_slices.png)

*value_slices*

![on_demand](report/figures/prototypes/self_refining_on_demand.png)

*on_demand*

![external_comparison](report/figures/prototypes/self_refining_external_comparison.png)

*external_comparison*

**Limitations / scope:** CPU NumPy prototype on a single 128^3 rabbit grid; not a GPU implementation, shader, codec change or serialization format change. Refinement pages are encoded at compile time from the reference grid and then materialized on demand; this is stored sparse residual pages plus a deterministic functional predictor, not fully procedural/generative detail with zero stored residual information. Metrics are prototypes: field errors at lattice nodes, surface errors vs the reference grid (not the original mesh) at the 12,000 REFSURF positions, and normal errors from central-difference gradients. Other definitions (e.g. meshes, ray hits, topology components, thin-feature recall) are not evaluated. No topology certificate, component/cavity check, conservative Lipschitz/omission envelope, or ray-marching safety guarantee is implemented; the module does not run ray marching. On-demand workloads evaluate sampled query points (REFSURF surface positions and deterministic uniform points), not a rendered camera frame or actual ray requests; surface queries are best-case localized and uniform queries touch many blocks. Priority orders are computed offline from reference residual energy and surface-band occupancy; no online visibility, multi-view, temporal, or memory-pressure eviction policy is simulated. CLI timing is Python/NumPy wall time on CPU and includes Python overhead; it is not comparable to external GPU ray-time figures. External codec values from assets/algorithms/comparison.json use a different validation/rendering pipeline and are contextual comparisons only, not numerically identical measurements. Payload byte comparisons use zlib level 6 over prototype sections (headers included) vs raw dense values or external stored/core bytes; byte accounting conventions differ slightly. Per task scope, no existing source, report, or web files were modified and no GitHub Pages publish was performed.

Code/results: [`tools/report_prototypes/self_refining/`](../tools/report_prototypes/self_refining/) · [`assets/prototypes/self_refining_results.json`](../assets/prototypes/self_refining_results.json)

## TACP — Topology-Aware Compression Policy

- **Report source:** [`topology_aware_sdf_compression.tex`](report/topology_aware_sdf_compression.tex)
- **Algorithm:** TACP offline topology metric suite + dyadic adaptive-octree topology-aware sampling/refinement prototype
- **Status:** completed
- **Method:** Topology metrics, topology-aware sampling and protected-feature analysis
- Provenance: metrics.synthetic_analytic_shapes, metrics.rabbit_decoded_grids, metrics.sampling_refinement and metrics.runtime_overhead_estimator are measured/computed by this prototype; metrics.committed_codec_artifact_analysis is derived only from the committed assets/algorithms/comparison.json.
- Synthetic analytic suite: all 7 shapes match expected (beta0,beta1,beta2) at 64^3; resolution failures at 16^3: R=16:thin_bridge.
- Rabbit decoded grids: native 128^3 reference occupancy has 1 component (6- and 26-connected) and 1 single-voxel cavity; at 48^3 trilinear validator sampling it has 6-connected components 2 (second component size 2 voxels) but 26-connected 1, matching the committed componentsRef=2 as a resolution/connectivity sensitivity artifact; rabbit.obj face connectivity is 1.
- Rabbit uniform16 is occupancy-identical to none at 48/64/128 (IoU 1.0, thinRecall 1.0, sign mismatch 0); native SDF difference RMS/max = 5.60e-5 / 2.44e-4 world units.
- Sampling/refinement prototype: topology-aware exact Betti matches 5/7 at 127 leaves, 7/7 at 414 and 1023 leaves; uniform 2/7, 4/7, 5/7; curvature 2/7, 2/7, 5/7. Mean semantic protected-feature score at 1023 leaves: topology-aware 0.960, curvature 0.836, uniform 0.485.
- Committed 24-codec artifact: 3 component mismatches, 2 marked thresholdSatisfied despite mismatch, 16 marked thresholdSatisfied despite IoU<1, 19 despite thinRecall<1, zero cavity/Betti/Euler/signMismatch fields, 7 entries with per-LOD thinRecall and zero with per-LOD component/cavity/Betti fields.
- Runtime estimator is pure CPU Python wall-clock (slope ~1.75e-6 s/voxel; rabbit 128^3 measured ~3.69 s) and byte accounting is deterministic; no GPU timing or overhead claims are made.

| Metric | Value |
|---|---:|
| Synthetic shapes with exact topology | 7 / 7 |
| Topology-aware 414-leaf exact topology rate | 1 |
| Uniform 414-leaf exact topology rate | 0.5714 |
| Topology-aware 1023-leaf exact topology rate | 1 |
| Uniform 1023-leaf exact topology rate | 0.7143 |
| Topology-aware 414-leaf semantic score | 0.9453 |
| Uniform 414-leaf semantic score | 0.4407 |
| Topology-aware 414-leaf occupancy IoU | 0.6812 |
| Uniform 414-leaf occupancy IoU | 0.3863 |
| Topology-aware 414-leaf thin recall | 0.7888 |
| Uniform 414-leaf thin recall | 0.3968 |
| Topology-aware 414-leaf sign mismatch | 0.0153 |
| Uniform 414-leaf sign mismatch | 0.0249 |
| Sampling oracle queries at 414 leaves | 473 |
| Committed codecs with exact components | 21 |
| Committed codecs with component mismatch | 3 |
| Committed codecs with IoU below 1 | 17 |
| Committed codecs with cavity/Betti metrics | 0 |
| Python topology time (128^3, s) | 3.6482 |
| Feature table 4 entries (bytes) | 256 |

![topology rabbit slices](report/figures/prototypes/topology_rabbit_slices.png)

*topology rabbit slices*

![topology synthetic slices](report/figures/prototypes/topology_synthetic_slices.png)

*topology synthetic slices*

![topology metric table](report/figures/prototypes/topology_metric_table.png)

*topology metric table*

![topology resolution sensitivity](report/figures/prototypes/topology_resolution_sensitivity.png)

*topology resolution sensitivity*

![topology sampling budget](report/figures/prototypes/topology_sampling_budget.png)

*topology sampling budget*

![topology sampling features](report/figures/prototypes/topology_sampling_features.png)

*topology sampling features*

![topology codec artifact](report/figures/prototypes/topology_codec_artifact.png)

*topology codec artifact*

![topology runtime overhead](report/figures/prototypes/topology_runtime_overhead.png)

*topology runtime overhead*

**Limitations / scope:** Voxel-grid topology metrics are empirical estimates at the stated resolution; they are not mathematical certificates and are sensitive to resolution/connectivity and reference sampling. The adaptive-octree prototype uses exact analytic SDF oracle samples and piecewise-constant leaf reconstruction on a dyadic 64^3 evaluation grid; it is not a polished surface-fitted codec and does not optimize bytes/RMS jointly. The offline reference profile (32^3 analytic oracle queries per shape) is counted separately from leaf-sampling queries; uniform sampling does not use it while curvature and topology-aware strategies share it. Thin-feature proxy recall follows the repository's +/-2-voxel axis heuristic; semantic thin/gap/cavity metrics are shape-specific analytic regions. Committed codec topology fields are taken from assets/algorithms/comparison.json and are distinct from prototype measurements; the comparison artifact contains no cavity/Betti/Euler fields and no per-LOD component/cavity/Betti fields. Runtime numbers are CPU Python wall-clock measurements/estimators only; no GPU timings are fabricated or claimed.

Code/results: [`tools/report_prototypes/topology/`](../tools/report_prototypes/topology/) · [`assets/prototypes/topology_results.json`](../assets/prototypes/topology_results.json)

## MVT — Continuous-Time Temporal SDF Runtime

- **Report source:** [`temporal_sdf_compression.tex`](report/temporal_sdf_compression.tex)
- **Algorithm:** temporal_rigid_similarity_motion_gpu_prototype_v0
- **Status:** measured_gpu_prototype_with_modeled_storage_baseline
- **Method:** Continuous rigid/similarity motion with GPU timestamp/random-access evaluation
- Runtime measured on GPU via existing Vulkan timestamp queries using build/sdfc render --profile-batches 3 --profile-frames 5 at 640x480, material=neutral, sky=gradient, eval-effort=1.
- Motion sidecars are separate text config files (not .sdfc serialization); motion is a closed-form 0.5 Hz oscillator evaluated at timestamp t and uploaded through RuntimeParams.
- RuntimeParams ABI extended from 656 to 720 bytes (+64 B measured via static_assert): timestamp t, world scale s(t), active flag, and three inverse-similarity affine rows applied in raymarch.comp and field_query.comp before static field evaluation.
- Storage baseline for K independent static frames is MODELED as K * actual static asset file size; no K independent frame assets were generated. Sidecar bytes, asset file bytes, GPU memory and GPU timings are measured.
- Static mode without motion and motion at identity timestamps t=0 and t=1 (osc=0) match the baseline static render with max abs pixel diff 0 (pre-change baseline also matched after patch).
- Field validation compares GPU query with motion against GPU query of the same asset at explicitly CPU inverse-transformed points times world scale s; normal validation compares finite-difference GPU motion gradients with forward-rotated static gradients (uniform scale does not rotate normals).
- Random-access validation renders/queries timestamps in reordered sequences and checks bit-identical PNG hashes / query values.

| Metric | Value |
|---|---:|
| Measured GPU | AMD Radeon Graphics (RADV REMBRANDT) |
| RuntimeParams ABI bytes baseline -> motion (+delta) | 656 -> 720 (+64 B) |
| Motion sidecar bytes (rigid / similarity) | 185 / 191 |
| Rabbit hybrid asset file bytes | 15,821,616 |
| Modeled independent-frame count K | 6 |
| Modeled K-frame baseline bytes (rabbit) | 94,929,696 |
| Core + rigid sidecar bytes (rabbit) | 15,821,801 |
| Modeled K-frame storage reduction factor (rabbit, rigid) | 5.9999 |
| Rabbit hybrid static GPU (ms) | 9.3367 |
| Rabbit hybrid rigid t=0.25 / 0.50 / 0.75 (ms) | 9.5802 / 9.8663 / 9.7008 |
| Rabbit hybrid similarity t=0.50 (ms) | 11.3661 |
| Analytical primitive static / rigid t=0.50 (ms) | 7.5344 / 8.0837 |
| Field max abs error vs transformed reference | 1.080e-06 |
| Field RMS error max | 4.663e-07 |
| Sign mismatches across validation points/timestamps | 0 |
| Normal mean angular error max (deg) | 1.4233 |
| Sidecar vs CLI render pixel-identical | true |
| Identity t=0/t=1 max pixel diff | 0 |
| Shuffled timestamp render pixel-identical | true |
| Reverse-order query max abs diff | 0 |

![temporal storyboard rabbit](report/figures/prototypes/temporal_storyboard_rabbit.png)

*temporal storyboard rabbit*

![temporal storyboard analytical](report/figures/prototypes/temporal_storyboard_analytical.png)

*temporal storyboard analytical*

![temporal rigid vs similarity](report/figures/prototypes/temporal_rigid_vs_similarity.png)

*temporal rigid vs similarity*

![temporal gpu timing](report/figures/prototypes/temporal_gpu_timing.png)

*temporal gpu timing*

![temporal field normal error](report/figures/prototypes/temporal_field_normal_error.png)

*temporal field normal error*

**Web animation:** [Rabbit hybrid — rigid motion](web/media/prototypes/animations/temporal_motion_rabbit.mp4) — Continuous-time rigid oscillator (0.5 Hz, 30° yaw, 0.12 translation) decoded by the Vulkan runtime from a 185-byte motion sidecar; 48 timestamp renders at 480×360. (480×360, 24 fps, 48 frames, 2.0 s loop).

**Web animation:** [Analytical CSG — rigid + uniform scale](web/media/prototypes/animations/temporal_motion_analytical.mp4) — Continuous-time rigid + similarity oscillator (0.5 Hz, 30° yaw, 0.12 translation, ±0.08 uniform scale) decoded from a 191-byte motion sidecar at 480×360. (480×360, 24 fps, 48 frames, 2.0 s loop).

**Limitations / scope:** Prototype applies one global rigid/similarity transform around the asset root center to the whole static field; no per-instance/articulated hierarchy, skinning, non-rigid deformation, temporal residual, or topology events. Trajectory is a single sinusoidal oscillator (translation/rotation/uniform scale); spline/Fourier/spline-keyframe authoring and offline motion fitting are not implemented. Motion is exact for rigid/similarity transforms of the compressed field, so residual/field approximation error relative to the original mesh is unchanged up to the uniform world scale; no new approximation error is introduced. General non-rigid motion would require conservative bounds and residual validation. The motion sidecar is an optional separate config file; .sdfc serialization format and existing 24 algorithm payload semantics are untouched. No asset embeds motion metadata, and temporal LOD/motion-aware LOD error terms are not implemented. Validation uses the same GPU evaluator for static baseline and motion field (with explicit CPU inverse transform), and finite-difference normals; it does not compare to a separately reconstructed mesh-refit sequence at every frame. Performance timings are best-of-three 5-frame best GPU raymarch durations on the local AMD RADV device; first-time shader pipeline compilation can be slow and is excluded by warmup.

Code/results: [`tools/report_prototypes/temporal/`](../tools/report_prototypes/temporal/) · [`assets/prototypes/temporal_results.json`](../assets/prototypes/temporal_results.json)

## XDF — Execution-Aware Predictive Cell Hierarchy

- **Report source:** [`EXECUTION_AWARE_COMPRESSION.md`](EXECUTION_AWARE_COMPRESSION.md)
- **Algorithm:** XDF offline/CPU prototype: sparse parent-predictive local quadratic cell hierarchy, state-carrying traversal, calibrated execution-cost model, compact page/cell byte accounting
- **Status:** completed_prototype
- **Method:** State-carrying traversal, calibrated execution cost and compact cell layout
- This is a standalone CPU/offline Python/NumPy prototype under tools/report_prototypes/xdf/; it does not modify or ship a GPU codec/shader and does not replace assets/algorithms/comparison.json.
- The rabbit reference grid is decoded directly from the existing none.sdfc FLDD dense 128^3 FP32 payload; all field accuracy numbers compare against its trilinear interpolation.
- State-carrying traversal evaluates each correction on the root->leaf path once and passes inherited state; ancestor re-evaluation mimics adaptive_field.glsl by recomputing absolute values via ancestor chains for every visited node.
- Cost-model kernel timings are measured CPU/offline NumPy timings; adaptive/self-optimizing hand evalCost values are parsed from the actual encoded FLDD descriptors in assets/algorithms/adaptive.sdfc and self_optimizing.sdfc, and GPU ray times are quoted from assets/algorithms/comparison.json and labelled GPU.
- Compact XDF byte accounting uses a concrete page layout (32-B global header, per-level 16-B header + sparse presence bitset, 4x4x4 cell pages with 16-B header + 8-B presence mask + 8-B page directory entry, 12-B cell record, 4-B-aligned int16 coefficient pool) and reports both raw runtime bytes and a zlib-compressed prototype stream.
- The model-selection experiment uses fixed leaves of the built hierarchy with const/linear/quadratic correction candidates and the source speed-preset weights/target error; selection differs slightly because measured CPU cost ratios differ from hand constants.

| Metric | Value |
|---|---:|
| Coarse hierarchy nodes / leaves | 20433 / 17879 |
| Random query RMS vs dense grid | 5.674e-04 |
| Surface-band RMS vs dense grid | 9.564e-04 |
| State-carrying model evals (5k queries) | 26,965 |
| Ancestor re-eval model evals (5k queries) | 87,262 |
| Model-eval reduction factor | 3.2361 |
| Query-tree speedup (5k queries) | 1.997 |
| Max field difference state vs ancestor | 0 |
| Analytic-gradient speedup vs 4-tap | 2.6195 |
| Analytic normal mean error (deg) | 4.3249 |
| Kernel cost-model fit R2 | 0.9842 |
| Traversal cost-model fit R2 | 0.992 |
| Compact XDF payload (zlib bytes) | 537,266 |
| Quantized query RMS vs dense | 5.674e-04 |
| Prototype runtime (s) | 6.3754 |

![xdf traversal](report/figures/prototypes/xdf_traversal.png)

*xdf traversal*

![xdf cost model](report/figures/prototypes/xdf_cost_model.png)

*xdf cost model*

![xdf byte accounting](report/figures/prototypes/xdf_byte_accounting.png)

*xdf byte accounting*

![xdf selection](report/figures/prototypes/xdf_selection.png)

*xdf selection*

**Limitations / scope:** CPU/offline Python/NumPy timings do not measure GPU latency, warp divergence, register pressure, cache coalescing or hardware texture sampling; calibrated weights are an offline surrogate, not a RADV GPU calibration. The prototype hierarchy uses one canonical quadratic model family for traversal experiments and only fit-sample validation (27 fit points + 64 validation points per cell) for build error; it does not implement certified conservative bounds, sign classification, smooth midplane C1 blending, temporal LOD activation, or all XDF XIR/SPIR-V specialization paths. The ray marcher is a simple sphere tracer on the reference grid, not the repository GPU renderer; hit mask agreement is against dense trilinear marching with the same camera/eps/steps, not against repo GPU render baselines. The calibrated kernel microbenchmarks use synthetic coefficients in cache-resident NumPy arrays and Python/NumPy overhead; per-node cost mapping for existing adaptive/self_optimizing families not directly microbenchmarked (primitive/expression/composed/BC4/predictive details) is approximate proxy mapping and covers <4% of adaptive nodes and <0.2% of self_optimizing nodes. Compact byte accounting is a prototype serialization layout estimate; it does not include a full FLDD/CDEC container, CRC, loader validation, cold sections, or GPU SPIR-V payload metadata. Selection experiment uses one rabbit grid, one fixed hierarchy, one target error (0.004) and one objective preset (speed weights); results should be re-validated on multiple scenes, depths, tolerances, GPUs and actual renderer timings.

Code/results: [`tools/report_prototypes/xdf/`](../tools/report_prototypes/xdf/) · [`assets/prototypes/xdf_results.json`](../assets/prototypes/xdf_results.json)

## BASIS — Mathematical Basis Benchmark Laboratory

- **Report source:** [`mathematical_basis_benchmark.tex`](report/mathematical_basis_benchmark.tex)
- **Algorithm:** Mathematical Basis Benchmark Laboratory: constant/linear/quadratic/parent-quadratic baselines versus Hermite shared/tricubic, Chebyshev, Legendre, Bernstein, compact Wendland RBF and local tensor-train representations
- **Status:** measured_prototype_complete
- **Method:** Independent CPU/offline mathematical-basis laboratory comparing local SDF approximations under identical geometry, partition, training, held-out validation, quantization, serialization and hierarchical residual protocols; no production codec/shader/format change.
- All timings are CPU Python/NumPy prototype wall-clock measurements; no GPU performance is claimed.
- All methods use the same geometry, adaptive partition, 5^3 local training lattice, held-out sets, quantization modes and serialization accounting.
- Conservative local bounds use the decoded stored model, the shared 5^3 covering radius and the declared reference-field Lipschitz bound under real-arithmetic assumptions; they are not GPU float32 proofs.
- Hierarchical residual fitting on the same polynomial degree adds no expressiveness per leaf for closed quadratic spaces; the measured coefficient/storage comparison reports this directly.

| Metric | Value |
|---|---:|
| Geometries evaluated | 8 |
| Representations per geometry | 10 |
| Shared partition leaves | 127 |
| Held-out points per geometry | 4,000 |
| Best mean SDF RMS | hermite_tricubic (0.0024322) |
| Best mean surface RMS | hermite_tricubic (0.0029615) |
| Best mean normal error (deg) | hermite_tricubic (5.477) |
| Rabbit quadratic SDF RMS / bytes | 0.012351 / 7441 |
| Rabbit Chebyshev SDF RMS / bytes | 0.0063453 / 13828 |
| Rabbit parent-quadratic hierarchical SDF RMS / bytes | 0.012351 / 7999 |
| Conservative bound violations (flat) | 0 |
| Quantization bound violations (flat) | 0 |
| Prototype runtime (s) | 243.9805 |

![Held-out SDF RMS (int16 primary storage) for every representation and geometry.](report/figures/prototypes/basis_error_comparison.png)

*Held-out SDF RMS (int16 primary storage) for every representation and geometry.*

![Surface RMS and mean normal angular error (int16 primary storage), averaged across geometries.](report/figures/prototypes/basis_surface_normal.png)

*Surface RMS and mean normal angular error (int16 primary storage), averaged across geometries.*

![Serialized size versus held-out SDF RMS (int16): memory/accuracy Pareto comparison.](report/figures/prototypes/basis_memory_accuracy_pareto.png)

*Serialized size versus held-out SDF RMS (int16): memory/accuracy Pareto comparison.*

![Coefficient counts, non-zero decoded counts and actual serialized bytes (int16).](report/figures/prototypes/basis_sparsity_storage.png)

*Coefficient counts, non-zero decoded counts and actual serialized bytes (int16).*

![Quantization sensitivity across fp32, fp16, int16, int8 and sparse int16/int8 storage modes.](report/figures/prototypes/basis_quantization_sensitivity.png)

*Quantization sensitivity across fp32, fp16, int16, int8 and sparse int16/int8 storage modes.*

![Flat leaf-only versus additive parent-predicted hierarchical residual representations (int16).](report/figures/prototypes/basis_hierarchical_residual.png)

*Flat leaf-only versus additive parent-predicted hierarchical residual representations (int16).*

![Theoretical arithmetic operations, coefficient loads and CPU evaluation time (not GPU timing).](report/figures/prototypes/basis_evaluation_complexity.png)

*Theoretical arithmetic operations, coefficient loads and CPU evaluation time (not GPU timing).*

![Adjacent-cell value jumps and held-out empirical maxima versus conservative local bounds.](report/figures/prototypes/basis_safety_boundary.png)

*Adjacent-cell value jumps and held-out empirical maxima versus conservative local bounds.*

![Spatial error distribution on the rabbit z=0 slice across representative representations (int16).](report/figures/prototypes/basis_spatial_error_maps.png)

*Spatial error distribution on the rabbit z=0 slice across representative representations (int16).*

![Progressive coefficient/rank activation error versus active fraction on the rabbit.](report/figures/prototypes/basis_progressive_activation.png)

*Progressive coefficient/rank activation error versus active fraction on the rabbit.*

**Limitations / scope:** Offline Python/NumPy prototypes only; no production codec, shader or .sdfc format change. Rabbit main metrics use the committed 128^3 trilinear reference grid and 12,000 RSFC samples; exact triangle-mesh distance is evaluated only on a deterministic held-out BVH subset and uses reference-grid sign. The synthetic geometries are exact analytic SDFs but axis-aligned/simple parametric shapes; results may differ on complex scanned geometry. Local fitting uses 125 samples per cell and no production smoothing/quantization-aware refinement or GPU traversal; GPU cost ordering requires later Vulkan implementation and measurement. The shared partition is error-driven using trilinear interpolation error independent of model family, but is fixed at 127 leaves; cell-budget and resolution trade-offs are not exhaustively swept. Sparse serialization uses a fixed 1% relative magnitude mask; better entropy coding/dictionaries are not explored. RBF fitting uses a fixed 9-centre template with adaptive support radius from four candidates rather than freely optimised centres; TT/CP/HT variants are limited to local TT-SVD rank 1-3 on 5^3 samples.

Code/results: [`tools/report_prototypes/basis/`](../tools/report_prototypes/basis/) · [`assets/prototypes/basis_results.json`](../assets/prototypes/basis_results.json)

## ADP2 — Adaptive Compression 2.0

- **Report source:** [`adaptive_compression_2.tex`](report/adaptive_compression_2.tex)
- **Algorithm:** Adaptive Compression 2.0
- **Status:** ok
- **Method:** Vulkan-calibrated costs, regional Pareto ablation, execution grouping and search-strategy study
- All ablation modes use the identical input mesh, preset, reference grid, validation samples, calibration and render protocol; only the stated Adaptive 2.0 layer changes.
- Calibration timings are measured with Vulkan timestamp queries after warm-up; host record/submit latency is reported separately in assets/calibration/current.json.
- Write-time build wall clock is recorded for transparency; the deterministic cost proxy is used for objective optimization so repeated runs produce byte-identical assets.
- Ablation B (calibrated costs) changes only the cost/objective layer and is reported honestly even where it trades storage for predicted execution cost; D/E/F/G carry the measurable multi-objective, grouping and safety gains.
- Search strategies operate on measured candidate records from the real production builder; only the bounded beam and feature-conditioned portfolio are enabled in production after this ablation.

| Metric | Value |
|---|---:|
| Mode G core KB | 596.4 |
| Mode A legacy core KB | 1239.0 |
| Mode G runtime field KB | 506.8 |
| Mode A runtime field KB | 1027.9 |
| Mode G finest 640x480 ms | 80.6192 |
| Mode A finest 640x480 ms | 102.909 |
| Mode G auto-LOD ms | 53.1584 |
| Mode G glass 8+8 ms | 116.8813 |
| Calibration held-out R2 | 0.983 |
| Calibration MAE (ns/eval) | 0.0342 |
| Best search strategy | multifidelity |
| Checkpoint resume deterministic | true |

![Adaptive 2.0 controlled ablations A-G: storage, GPU timings, accuracy and cost/search effort.](report/figures/prototypes/adaptive2_ablation.png)

*Adaptive 2.0 controlled ablations A-G: storage, GPU timings, accuracy and cost/search effort.*

![Vulkan timestamp microbenchmark calibration fit and working-set sensitivity.](report/figures/prototypes/adaptive2_calibration.png)

*Vulkan timestamp microbenchmark calibration fit and working-set sensitivity.*

![Root 10-objective Pareto frontier and retained per-region local frontier sizes.](report/figures/prototypes/adaptive2_pareto.png)

*Root 10-objective Pareto frontier and retained per-region local frontier sizes.*

![Search-strategy convergence, Pareto hypervolume and feasibility on measured regional candidate records.](report/figures/prototypes/adaptive2_search_strategies.png)

*Search-strategy convergence, Pareto hypervolume and feasibility on measured regional candidate records.*

**Limitations / scope:** Single GPU/vendor (RADV Rembrandt) and single scene/camera; calibration is device-specific and must be recalibrated elsewhere (portable fallback is provided but conservative). Regional feature descriptors drive candidate ordering and costs, but full neural-evolutionary model synthesis is not run per region inside the adaptive builder; the production neural codec is compared in the same-experiment benchmark. The optional analytic-gradient adaptive shader path is source-gated because enabling it in the monolithic generic raymarch shader triggered pathological RADV compile times; the portable tetrahedral normal path differentiates the smoothstep-blended field and remains the production default, while exact blended-gradient certificates and the production XDF runtime both implement the explicit weight-derivative formula. Search-strategy comparison is a controlled offline study on builder-exported regional records with a fixed 360-evaluation budget; results are not merged into the production benchmark JSON.

Code/results: [`tools/report_prototypes/adaptive2/`](../tools/report_prototypes/adaptive2/) · [`assets/prototypes/adaptive2_results.json`](../assets/prototypes/adaptive2_results.json)

## CGTP — Certified Geometry & Topology Preservation

- **Report source:** [`certified_geometry_topology.tex`](report/certified_geometry_topology.tex)
- **Algorithm:** Prompt 05 certified geometry/topology preservation: interval/Bernstein/Taylor/quantization/sign/isotopy/GPU/ablation study
- **Status:** success
- **Method:** Interval/Bernstein/Taylor/quantization/sign/isotopy certification, topology suite, LOD/GPU checks and ablations A-K
- Quantified covering-radius audit: production RecursiveBuilder/SelfOptimizingBuilder constants corrected to true sqrt(3)H/(N-1) via shared certTrueCoveringRadius; adaptive/symbol 4^3 and XDF expanded-cell formulas audited separately.
- Interval/Taylor/Bernstein/Lipschitz bounds apply to declared decoded coefficients and declared reference conventions; they are not proofs of arbitrary GPU shader execution.
- Topology metrics are empirical cubical-complex measurements at stated grids; 0D persistence is a diagnostic, not an unconditional topology guarantee.
- Zero-set isotopy condition is a sufficient mathematical condition under explicit C1/reach/gradient/boundary hypotheses; arbitrary meshes and non-smooth geometry remain conditional/unresolved.
- Unresolved branch-and-bound/subdivision regions are reported explicitly and never counted as certified.

| Metric | Value |
|---|---:|
| Analytic geometry shapes exact (48^3) | 27/28 |
| Simple / topological / adversarial exact | 6/6, 9/9, 12/13 |
| Covering witness true / legacy radius (H=1,N=5) | 0.4330 / 0.2165 |
| Legacy covering underbound factor | 2 |
| Bernstein rabbit pass @0.01 | 1 |
| Taylor finite / unresolved cells | 104 / 88 |
| Quantization formats dominate measured | 80/80 cells each |
| LOD endpoints same / intermediate differs | True / True |
| GPU max diff none (world units) | 5.467e-07 |
| GPU FP32 budget dominates measured | true |
| Rabbit mesh boundary / non-manifold edges | 223 / 0 |
| ToBe-unresolved cells (BnB) | 256 |
| Certificate record bytes (compact) | 32 |
| Prototype runtime (s) | 77.4218 |

![certtopo geometry suite](report/figures/prototypes/certtopo_geometry_suite.png)

*certtopo geometry suite*

![certtopo methods](report/figures/prototypes/certtopo_methods.png)

*certtopo methods*

![certtopo ablation](report/figures/prototypes/certtopo_ablation.png)

*certtopo ablation*

![certtopo quantization topology](report/figures/prototypes/certtopo_quantization_topology.png)

*certtopo quantization topology*

![certtopo lod isotopy](report/figures/prototypes/certtopo_lod_isotopy.png)

*certtopo lod isotopy*

![certtopo quantization formats](report/figures/prototypes/certtopo_quantization_formats.png)

*certtopo quantization formats*

**Limitations / scope:** Global topology proofs for arbitrary triangle-mesh SDFs are not provided; reference convention (trilinear grid vs analytic SDF) must be declared per certificate. The local-cell benchmark uses 256 synthetic + 48 rabbit surface-band cells; rabbit cells are a surface-band subset, not the entire production hierarchy. Taylor models are evaluated on smooth analytic references (sphere/torus/plane); box/sharp edges are non-smooth and not Taylor-certified. Full cubical persistent homology in degrees 1 and 2 is not implemented; 0D sublevel/superlevel diagnostics are provided as feature-persistence evidence only. Mesh self-intersection detection is exact only for the small invalid fixtures; rabbit.obj 69k-triangle exhaustive self-intersection is not checked. GPU validation measures compiled Vulkan shader output against CPU float64 trilinear evaluation and an FP32 arithmetic budget; it does not formally prove FMA/transcendental/device behavior. Strict/topology certification profiles reject candidates without the required evidence; unresolved fallback regions are explicit and may make strict builds fail when budgets are tight.

Code/results: [`tools/report_prototypes/certtopo/`](../tools/report_prototypes/certtopo/) · [`assets/prototypes/certtopo_results.json`](../assets/prototypes/certtopo_results.json)

## STRC — Hierarchical Shape Intelligence & Structural Compression

- **Report source:** [`hierarchical_shape_intelligence.tex`](report/hierarchical_shape_intelligence.tex)
- **Algorithm:** Prompt 06 hierarchical shape intelligence and structural compression prototype (geometry discovery, structural grammar, program synthesis, dictionary/residual/LOD ablations)
- **Status:** success
- **Method:** Geometry discovery, typed structural grammar, composite dictionary, neural-guided search, residual hierarchy and structural LOD
- Structural program synthesis is a standalone CPU prototype; no production codec, shader, .sdfc format or 25-codec benchmark was changed.
- All synthetic references are explicit analytic/implicit fields with listed conventions; rabbit reference is the committed 128^3 trilinear FP32 grid plus RSFC mesh surface samples.
- Symmetry/repetition/neural confidence values are heuristic detections/probabilities, never geometric certificates; every candidate is validated on held-out samples.
- Final reported geometric/metric values use independent test splits; training fits use train splits, and finalist/structural selection uses the separate validation split.
- The compiled representation is a typed bounded SSA/postfix subset compatible after lowering with FLDD type-14-style primitives/operators/residuals; actual production GPU integration is withheld because the prototype does not yet demonstrate a production-wide win over existing codecs across irregular meshes.
- Existing production assets (analytical, symbol, neural_evolutionary) were queried with the actual Vulkan sdfc query command on the same rabbit held-out points as the structure prototype; MESP/GLDCL/Symbol/Adaptive/CertTopo prototype records are retained as external context and never merged into the structure table.
- Neural inference is training/compression-time only; the exported structure programs are analytical and require no runtime neural inference.

| Metric | Value |
|---|---:|
| Analytic shapes / benchmark split | 26 + rabbit |
| Primitive family detection (simple) | 7/7 |
| Symmetry detection (explicit checks) | 17/17 |
| Repetition detection (explicit classes) | 6/6 |
| Controlled composite dictionary bytes | 429 -> 359 B |
| Dictionary bytes saved | 70 B (16.3%) |
| FP16 instance quantization RMSE / residual-corrected | 1.86e-05 / 1.37e-05 |
| Neural held-out / benchmark simple-family accuracy | 0.667 / 0.857 |
| Ablation F median field RMSE / bytes | 0.0262 / 81 B |
| Ablation M median field RMSE / bytes | 0.0131 / 218 B |
| Rabbit M field RMSE / total bytes | 0.0279 / 653 B |
| Residual-only rabbit field RMSE / bytes | 0.0285 / 608 B |
| Existing production same-point rabbit symbol field RMSE | 1.312e-03 |
| LOD interpolation pairs finite | true |
| Prototype runtime (s) | 71.2521 |

![structure discovery overview](report/figures/prototypes/structure_discovery_overview.png)

*structure discovery overview*

![structure method pareto](report/figures/prototypes/structure_method_pareto.png)

*structure method pareto*

![structure dictionary residual](report/figures/prototypes/structure_dictionary_residual.png)

*structure dictionary residual*

![structure search neural](report/figures/prototypes/structure_search_neural.png)

*structure search neural*

![structure ablation summary](report/figures/prototypes/structure_ablation_summary.png)

*structure ablation summary*

![structure lod](report/figures/prototypes/structure_lod.png)

*structure lod*

![structure slices](report/figures/prototypes/structure_slices.png)

*structure slices*

**Limitations / scope:** Python/NumPy offline prototype; no production C++/Vulkan evaluator integration, no GPU timings for the new structure programs, and no measured register/SPIR-V/occupancy pressure (only structural proxies). Primitive discovery uses PCA-oriented analytic fits and greedy selection; it can miss arbitrary warped/parametric primitives and composite structures with difficult segmentation; accuracy on irregular rabbit remains limited without residual hierarchies. Symmetry detection is a bounded sampling/local optimization method; approximate symmetries are accepted only with inlier/outlier reporting and residual correction; continuous symmetry axes/planes are represented by finite candidate planes. Repetition detection relies on connected solid components from a coarse 32^3 sign grid and normalized descriptors; touching/intersecting repeated structures or nested groups without separated components are not discovered. Controlled composite dictionary savings are measured on a synthetic repeated-composite program; simple single-primitive repetitions can be cheaper without template sharing, and the cost-aware selection keeps the cheaper representation. Residual hierarchy uses local quadratic polynomials on a bounded octree with C1 smoothstep partition weights; it is an approximate field correction, not an exact SDF or certified bound; quantization is FP16-style decoded evaluation without a formal GPU proof. Structural LOD levels are a bounded progression (structural prefix/structure-only plus residual depth truncation); interpolation validation is empirical on test samples, not a topology certificate. Neural guidance is trained on synthetic analytic shapes and predicts heuristic family/symmetry/repetition likelihoods; it is not used at runtime and does not guarantee improved search on arbitrary meshes. MESP/GLDCL/other prototype records are external context from different experiments and are not merged into a single numeric comparison; existing production codecs are reported separately under their own protocol note.

Code/results: [`tools/report_prototypes/structure/`](../tools/report_prototypes/structure/) · [`assets/prototypes/structure_results.json`](../assets/prototypes/structure_results.json)

## MRSC — Multi-Resolution SDF Intelligence & Adaptive Cross-Scale Compression

- **Report source:** [`multiresolution_sdf_intelligence.tex`](report/multiresolution_sdf_intelligence.tex)
- **Algorithm:** Prompt 07 multi-resolution SDF intelligence and adaptive cross-scale compression prototype
- **Status:** success
- **Method:** Procedural aircraft benchmark, scale-space probes, cross-scale prediction, anisotropic cells, adaptive representation selection, certification-aware allocation and progressive LOD
- Methods A--M and ablations 1--10 use the exact same disjoint train/validation/test splits and test metrics per shape.
- Production codec context (rabbit benchmark) is stored separately and never merged into prototype tables.
- Scale-space/probing uses a 19^3 grid; topology metrics use an 18^3 occupancy grid (components/cavities/thin recall).
- Complete M uses a bounded deterministic 4-candidate portfolio (anisotropic/octree x predictive/non-predictive x structural-base inheritance) selected on validation error with byte tie-break.
- Dense calibration grid for metrics is 128^3 FP32 bytes = 8,388,608 B.

| Metric | Value |
|---|---:|
| Common inputs / aircraft levels | 14 shapes (aircraft low/medium/high + rabbit) |
| Aircraft watertight meshes (low/medium/high) | True (=2 high components) |
| Scale-space component-change shapes | 14/14 |
| High-freq Hermite cubic median field RMSE / bytes | 0.0250 / 416 B |
| Method A median field RMSE / bytes | 0.0471 / 74 B |
| Method G median field RMSE / bytes | 0.0140 / 1982 B |
| Method M median field / surface / bytes | 0.0092 / 0.0141 / 2012 B |
| M aircraft high field RMSE / bytes | 0.0156 / 2046 B |
| Ablation 2 / 3 median field RMSE | 0.0302 / 0.0172 |
| Anisotropic L vs isotropic I median field RMSE | 0.0155 / 0.0186 |
| M quantization-certified leaf fraction (median) | 0.9844 |
| LOD interpolation finite / monotone shapes | 14/14 finite, 13 monotone |
| Scale-boundary probe max jump | 3.297e-04 |
| Prototype runtime (s) | 96.4589 |

![multiresolution aircraft benchmark](report/figures/prototypes/multiresolution_aircraft_benchmark.png)

*multiresolution aircraft benchmark*

![multiresolution scale space](report/figures/prototypes/multiresolution_scale_space.png)

*multiresolution scale space*

![multiresolution basis comparison](report/figures/prototypes/multiresolution_basis_comparison.png)

*multiresolution basis comparison*

![multiresolution method pareto](report/figures/prototypes/multiresolution_method_pareto.png)

*multiresolution method pareto*

![multiresolution ablation](report/figures/prototypes/multiresolution_ablation.png)

*multiresolution ablation*

![multiresolution lod progression](report/figures/prototypes/multiresolution_lod_progression.png)

*multiresolution lod progression*

![multiresolution anisotropic certification](report/figures/prototypes/multiresolution_anisotropic_certification.png)

*multiresolution anisotropic certification*

**Limitations / scope:** Standalone Python/NumPy CPU research prototype; no production C++/Vulkan codec integration, no new GPU shader, and no GPU timestamp timings for the new representation. GPU memory/access metrics are byte/access accounting on the compact representation, not measured kernel timings. Certification bounds cover stored-field quantization/sparse truncation relative to the fitted local polynomial only; they do not certify approximation error against the reference field, which remains empirical on held-out samples. The aircraft benchmark is an original deterministic CSG design extracted with standard Kuhn marching tetrahedra; it is not a proprietary aircraft and its analytic reference is a CSG SDF, not a certified engineering model. The simplified baseline reimplementations D (fixed-grid sparse Haar), E (patch symbol dictionary), F (global TT) and C/G approximate the corresponding production strategies for this common experiment and are not production codec benchmarks. Production benchmark values are reported separately and never merged. Gaussian scale-space smoothing changes distance and sign/topology properties; probe results are reported separately and smoothing is not used as a topology certificate. Quantization-aware allocation uses conservative coefficient-difference bounds for int8/int16/FP16 decoded coefficients; sparse term masks and polynomial conditioning are bounded conservatively in that limited sense. Greedy adaptive cell splitting and portfolio candidate selection are deterministic but bounded; test-field generalization can lag validation selection and deep progressive LOD error is not guaranteed monotone on every shape. The prototype did not clear the production-integration gate for replacing or extending XDF: production promotion would require the measured advantages, full GPU execution/validation, and same-experiment production benchmark runs.

Code/results: [`tools/report_prototypes/multiresolution/`](../tools/report_prototypes/multiresolution/) · [`assets/prototypes/multiresolution_results.json`](../assets/prototypes/multiresolution_results.json)

## NSE — Neural Structural Evolution

- **Report source:** [`neural_structural_evolution.tex`](report/neural_structural_evolution.tex)
- **Algorithm:** Prompt 08 neural structural evolution prototype (evolutionary search, neural-guided program synthesis and self-improving SDF compression)
- **Status:** success
- **Method:** Evolutionary typed-SDF program synthesis with offline neural guidance, failure targeting, multi-fidelity evaluation, transfer, multi-resolution and GPU-calibrated selection (methods A-K)
- Methods A-K share the same 15-shape splits and 32-candidate search budget; final reported metrics use the held-out test split via multiresolution_validation.
- Training-shape pilot evolution and training archive are built before method evaluation; held-out shapes are never used to train the neural model or populate the transfer archive.
- Production neural-evolutionary/XDF/etc. rabbit benchmark values are separate context and never merged into this prototype table.
- Per-run Pareto archives, operator success histories, multi-fidelity logs and failure classes are retained in raw results for auditability.

| Metric | Value |
|---|---:|
| Shapes / train-held-out split | 15 shapes: 9 train / 6 held-out |
| Method A field / combined RMSE (median) | 0.0416 / 0.0635 |
| Method B field / surface / bytes (median) | 0.0351 / 0.0284 / 91 B |
| Method E neural field / mutation success (median) | 0.0373 / 0.25 |
| Method H transfer field / combined (median) | 0.0351 / 0.0464 |
| Method I multires field / combined (median) | 0.0328 / 0.0453 |
| Method K complete field / combined / bytes (median) | 0.0334 / 0.0473 / 83 B |
| K mutation success / Pareto front / query savings | 0.32 / 14 / 46% |
| K held-out field / combined (median) | 0.0487 / 0.0637 |
| Best held-out field / combined method | F (0.0323) / F (0.0453) |
| K-no-neural all-shape field / combined Δ vs K | +0.0039 / +0.0080 |
| K-no-multifidelity query savings (ablation) | 0% (vs 46%) |
| Neural pilot validation acc / search-time acc | 0.883 / 0.560 |
| GPU surrogate held-out R2 / MAE ns | 0.931 / 0.074 |
| Finalists valid / type-14 compatible fraction | 165 / 0.945 |
| Determinism / checkpoint-resume equal | True / True |
| Prototype runtime (s) | 76.2895 |

![evolution architecture](report/figures/prototypes/evolution_architecture.png)

*evolution architecture*

![evolution geometry benchmark](report/figures/prototypes/evolution_geometry_benchmark.png)

*evolution geometry benchmark*

![evolution population operators](report/figures/prototypes/evolution_population_operators.png)

*evolution population operators*

![evolution pareto frontiers](report/figures/prototypes/evolution_pareto_frontiers.png)

*evolution pareto frontiers*

![evolution neural guidance](report/figures/prototypes/evolution_neural_guidance.png)

*evolution neural guidance*

![evolution failure analysis](report/figures/prototypes/evolution_failure_analysis.png)

*evolution failure analysis*

![evolution multifidelity transfer](report/figures/prototypes/evolution_multifidelity_transfer.png)

*evolution multifidelity transfer*

![evolution gpu costs](report/figures/prototypes/evolution_gpu_costs.png)

*evolution gpu costs*

![evolution search convergence](report/figures/prototypes/evolution_search_convergence.png)

*evolution search convergence*

**Limitations / scope:** Standalone Python/NumPy CPU research prototype; no production C++/Vulkan codec, shader or .sdfc format change. Exported programs are bounded typed SDF DAGs with structure-grammar/type-14 lowering compatibility checks, not a new production runtime codec. GPU execution objective uses a hardware-calibrated linear surrogate fitted to actual Vulkan timestamp microbenchmark rows in assets/calibration/current.json (held-out validation R2 ~0.93); no GPU timestamps were measured for evolved candidate programs. Actual production codec timings are reported only as separate context. Neural guidance is a lightweight offline model trained on measured pilot parent-child improvements; its held-out mutation-success prediction is modest and calibration/higher-capacity graph/transformer models remain future work. Exported assets contain no neural weights or inference. Evolution is bounded (32 candidate evaluations per method/shape); search can be outperformed by larger budgets and does not exhaust the structural design space. Transfer archive contains only training-shape discoveries; held-out shapes are never inserted before evaluation. Topology/preservation constraints use signed near-surface offset probes, thin-feature sign recall and validation sign mismatch; coarse occupancy-grid components/cavities are reported as empirical metrics, not exact persistent homology or mathematical certificates. Multi-fidelity promotion saves substantial reference queries but lower-fidelity screening may reject latent good candidates; intra-generation promotion is bounded and finalists are all independently validated on the held-out test split. Mechanical/aircraft geometry references are analytic deterministic CSG fields; the bunny reference uses the committed 128^3 trilinear grid; metrics are on fixed deterministic splits and shared-machine timing varies.

Code/results: [`tools/report_prototypes/evolution/`](../tools/report_prototypes/evolution/) · [`assets/prototypes/evolution_results.json`](../assets/prototypes/evolution_results.json)

## USIR — Universal SDF Representation Compiler

- **Report source:** [`universal_sdf_representation_compiler.tex`](report/universal_sdf_representation_compiler.tex)
- **Algorithm:** Prompt 09 Universal SDF Representation Compiler (USIR): typed semantics-preserving IR, bounded optimization/e-graph passes, target-aware CPU/GLSL/SPIR-V compilation, calibrated GPU cost model, error-budget planner, deterministic cache and actual Vulkan measurements
- **Status:** success
- **Method:** Universal multi-family SDF representation compiler with explicit semantic/error/Lipschitz contracts, typed USIR DAG and data-backed families, bounded canonicalization/algebraic/CSE/DCE/factoring/fusion/precision/error-trim/e-graph optimization, CPU and GLSL/SPIR-V target compilation, calibrated GPU cost model, error-budget planner and ten controlled experiments/ablations.
- Semantics are explicit and never silently merged: exact SDF, conservative SDF, zero-set-only implicit, approximate field and sampled field; each node/root also records distance/zero-set/sign class, error bound/class, Lipschitz bound/class, precision, LOD count, value bound, provenance and preservation flags.
- All GPU numbers come from actual Vulkan timestamp queries of generated SPIR-V kernels on the machine listed above; CPU numbers are separate NumPy/reference timings and never substituted for GPU claims.
- Approximate-family declared error bounds in this prototype are empirical training/valuation estimates, not global proofs; held-out test bound satisfaction and violations are reported explicitly.
- Precision optimization reduces logical payload bytes; generated prototype shaders currently always read float32 data from the SSBO, so GPU memory/time improvements from lower precision are not claimed.
- Existing production codecs, runtime, shaders and .sdfc/FLDD compatibility were not modified; production comparison data is context with a different protocol and is never merged into USIR experiment tables.
- The preceding minimal SDF-IR prototype and its compiler_results.json are preserved unchanged; the new prototype lives alongside it as universal_*.py.
- Intentional negative/mixed findings are retained: empirical bounds can under-bound on held-out points, GPU pass speedups vary with structural expansion/loops, planner selected candidates do not always match the measured-march oracle, and precision pass may leave GPU time statistically unchanged.

| Metric | Value |
|---|---:|
| Families audited / GPU-supported | 14 / 14 |
| Family audit max GPU–CPU diff | 1.806e-06 |
| Pass ablation repeated nodes | 87 -> 33 (84 -> 33 reachable) |
| Pass ablation USIR bytes | 38915 -> 14883 B |
| Pass ablation GPU eval ns/pt | 0.278 -> 0.265 |
| Target modules / variants valid | 6 / 3 (all SPIR-V valid=True) |
| Cost-model kernels / held-out | 28 / 7 |
| Cost-model held-out R² eval / march | 0.795 / 0.954 |
| Planner budget-feasible runs | 10 / 12 |
| Precision mean payload reduction (%) | 47.9161 |
| Selected test topology exact | 7 / 8 |
| Selected mean occupancy IoU / thin recall | 0.982 / 0.982 |
| Selected mean GPU ray hit IoU | 0.9732 |
| LOD trim / GPU LOD levels | 12 / 8 |
| Serialization/cache checks | 14 / 14 passed |
| Cache first vs hit wall (ms) | 362.9 vs 0.72 |
| End-to-end budget met | 8 / 8 |
| Selected median GPU eval / march | 0.441 ns/pt / 0.0207 ms |
| Selected names | sphere=exact, torus=exact, mechanical_assembly=exact, aircraft_assembly=exact, repeated_architecture=exact, thin_concavity=exact, curved_ripple=wavelet16, rabbit=grid12 |
| Total prototype runtime (s) | 110.8005 |

![Universal SDF representation compiler architecture, semantic contract classes and the ten controlled experiments.](report/figures/prototypes/universal_compiler_architecture.png)

*Universal SDF representation compiler architecture, semantic contract classes and the ten controlled experiments.*

![A2 pass ablation: nodes, serialized bytes, SPIR-V instructions and actual Vulkan timings.](report/figures/prototypes/universal_pass_ablation.png)

*A2 pass ablation: nodes, serialized bytes, SPIR-V instructions and actual Vulkan timings.*

![A3 target compilation: compile time, SPIR-V size, actual GPU eval time and CPU/GPU comparison.](report/figures/prototypes/universal_target_compilation.png)

*A3 target compilation: compile time, SPIR-V size, actual GPU eval time and CPU/GPU comparison.*

![A4 GPU cost model: measured vs predicted evaluation/march costs, held-out residuals and ridge coefficients.](report/figures/prototypes/universal_cost_model.png)

*A4 GPU cost model: measured vs predicted evaluation/march costs, held-out residuals and ridge coefficients.*

![A10 representation portfolio: asset bytes versus validation field error, measured GPU march size and planner selection.](report/figures/prototypes/universal_representation_pareto.png)

*A10 representation portfolio: asset bytes versus validation field error, measured GPU march size and planner selection.*

![A5 planner budget sweep: selected validation error and actual GPU march time versus error budget.](report/figures/prototypes/universal_budget_selection.png)

*A5 planner budget sweep: selected validation error and actual GPU march time versus error budget.*

![A6 precision optimization: logical payload reduction and held-out test error / declared bounds.](report/figures/prototypes/universal_precision.png)

*A6 precision optimization: logical payload reduction and held-out test error / declared bounds.*

![A7 geometry/topology/ray validation of selected representations on held-out test splits.](report/figures/prototypes/universal_geometry_topology.png)

*A7 geometry/topology/ray validation of selected representations on held-out test splits.*

![A7 GPU selected ray-march depth maps versus CPU reference for four representative objects.](report/figures/prototypes/universal_ray_validation.png)

*A7 GPU selected ray-march depth maps versus CPU reference for four representative objects.*

![A8 error-budget tree trimming and progressive LOD GPU costs; A9 cache hit timing and determinism checks.](report/figures/prototypes/universal_lod_cache.png)

*A8 error-budget tree trimming and progressive LOD GPU costs; A9 cache hit timing and determinism checks.*

**Limitations / scope:** The prototype is a Python/NumPy compiler and standalone Vulkan compute research runner; it is not integrated into the production C++20 runtime or .sdfc format. Approximate fit bounds are empirical on training/audit points; no global interval/Taylor/Bernstein proof is produced for arbitrary data families in this prompt. The GLSL backend supports forward evaluation and ray marching only; gradient nodes are rejected explicitly rather than compiled to shader code. Data-family GLSL generation expands reconstructed grids into float32 SSBO data and assumes cubic grids. Generated shaders use a fixed 160x120/96x72 fixed-camera ray-march validation and a 65,536-point eval batch; results do not model a full renderer, materials, multi-view perception or production upload costs. Cost-model held-out errors and planner feasibility depend on the finite 29-kernel calibration set and the eight-shape dataset; evaluation used held-out rows/points but is not a proof of generalisation to arbitrary SDFs. Precision pass does not yet pack half/int formats in shader ABI; actual GPU memory reduction would require additional backend work. Ray-march validation compares a fixed camera and conservative step factor derived from declared Lipschitz metadata; approximate Lipschitz bounds can make steps small and do not certify image-level visual equivalence. The e-graph pass uses a bounded deterministic rewrite subset (commutativity, identities, transforms) with explicit node/iteration budgets; it is not a full equality-saturation theorem prover.

Code/results: [`tools/report_prototypes/compiler/`](../tools/report_prototypes/compiler/) · [`assets/prototypes/universal_compiler_results.json`](../assets/prototypes/universal_compiler_results.json)

## RSP — SDF Runtime Scheduler & Execution Planner

- **Report source:** [`sdf_runtime_scheduler_execution_planner.tex`](report/sdf_runtime_scheduler_execution_planner.tex)
- **Algorithm:** Prompt 10 SDF Runtime Scheduler & Execution Planner research prototype: CPU priority/budget/temporal planner + standalone Vulkan compute scheduler kernels with actual timestamp measurements
- **Status:** success
- **Method:** Runtime scheduling and execution-planning architecture for SDF evaluation, hierarchical traversal, structural/data-family execution, adaptive LOD, active-ray compaction, persistent/wavefront work distribution, temporal reuse, frame-budget scheduling and combined scheduling; controlled 10-scene benchmark with stable and rapid-camera protocol, calibrated cost model and explicit negative results.
- All controlled experiment GPU numbers are real Vulkan timestamp measurements of generated compute kernels from the standalone research runner; CPU planning/cost-model code is isolated under tools/report_prototypes/runtime_scheduler/.
- The controlled scenes are procedural exact SDF primitive unions/subtractions; the production runtime audit uses existing .sdfc assets and is reported separately with a different protocol.
- Baseline is one-ray-per-pixel direct primitive field evaluation with inline secondary queries; hierarchical strategies use the occupied octree with leaf-local primitive lists and conservative interval bounds from 1-Lipschitz scene fields.
- Register counts (VGPRs/SGPRs/spills/code size) are actual RADV compiler statistics captured with RADV_DEBUG=shaderstats at pipeline creation; timing excludes pipeline compilation.
- The temporal strategy reuses a previous frame's hit/depth buffer ONLY when scene identity and the complete camera basis match bitwise within tolerance; any rapid camera change invalidates the cache and retraces (reported in frame2). LOD history is a hint revalidated every frame against projected error.
- Frame-budget planner always executes mandatory primary visibility and transmission; it defers optional shadows/detail/reflection under the priority plan, records budget exhaustion/overrun honestly instead of silently violating the budget.
- Negative results are retained: persistent queues and wavefront multi-pass scheduling are slower on several scenes; active compaction adds broad-phase/host-sync overhead when active rays are a large fraction or per-ray work dominates; hierarchy can lose to brute force on tiny primitive counts due node traversal/register pressure.
- Conservative visibility/transparency guarantees are enforced in the prototype: active-ray compaction only rejects rays that miss every occupied node (never opaque/transparent surface rays); queue overflow traces inline; the frame-budget planner always executes primary visibility and transmission for transparent materials; hierarchical pruning only drops nodes whose conservative 1-Lipschitz interval cannot contain the zero set.

| Metric | Value |
|---|---:|
| Scenes / strategies | 10 scenes / 10 strategies (3-frame stable+static+rapid sequences) |
| Baseline mean GPU ms/frame (frame0) | 1.9358 |
| Best mean GPU frame0 strategy | frame_budget (0.8377 ms, x2.07 geomean) |
| Best >=40 dB mean GPU strategy | hierarchical_pruning (0.9362 ms, PSNR 54.21 dB, x1.82) |
| Hierarchical pruning mean GPU / speedup | 0.9362 ms / x1.82 |
| Adaptive LOD mean GPU / speedup | 0.9900 ms / x1.73 |
| Active compaction mean GPU / speedup | 1.1361 ms / x1.52 |
| Persistent queue mean GPU / speedup | 2.9045 ms / x0.69 |
| Wavefront mean GPU / speedup | 1.2103 ms / x1.40 |
| Temporal mean GPU / rapid worst | 1.0107 ms / 1.1872 ms |
| Frame-budget mean GPU / PSNR | 0.8377 ms / 36.28 dB |
| Budget sweep compliant / total | 14 / 20 within 5% |
| Plan cost model heldout R2 / MAE (ms) | 0.420 / 0.1561 |
| Pass cost model heldout R2 / MAE (ms) | 0.699 / 0.3370 |
| Max VGPRs / spilled VGPRs | 168 / 0 |
| Adversarial overflow checks passed | 2 / 2 |
| Workgroup / persistent mapping rows | 36 (WG 32/64/128 + persistent groups 16/64/256) |
| Total prototype runtime (s) | 161.2 |

![Runtime scheduler architecture: work decomposition, priority/temporal/budget planning, GPU work distribution and ten controlled strategies.](report/figures/prototypes/runtime_scheduler_architecture.png)

*Runtime scheduler architecture: work decomposition, priority/temporal/budget planning, GPU work distribution and ten controlled strategies.*

![Main matrix performance: mean stable/rapid GPU times, geomean speedup versus baseline and measured host/scheduling overhead.](report/figures/prototypes/runtime_scheduler_main_performance.png)

*Main matrix performance: mean stable/rapid GPU times, geomean speedup versus baseline and measured host/scheduling overhead.*

![Per-scene × strategy GPU time and log2 speedup versus baseline, highlighting strategy/scene dependence.](report/figures/prototypes/runtime_scheduler_scene_matrix.png)

*Per-scene × strategy GPU time and log2 speedup versus baseline, highlighting strategy/scene dependence.*

![Work counters (field/primitive evaluations) and image quality/visibility validation for every strategy.](report/figures/prototypes/runtime_scheduler_work_quality.png)

*Work counters (field/primitive evaluations) and image quality/visibility validation for every strategy.*

![Temporal stability: LOD changes, frame-to-frame flicker and GPU cost with/without hysteresis on smooth-camera sequences.](report/figures/prototypes/runtime_scheduler_temporal.png)

*Temporal stability: LOD changes, frame-to-frame flicker and GPU cost with/without hysteresis on smooth-camera sequences.*

![Cost model measured-vs-predicted plan/pass GPU costs and actual RADV register pressure statistics.](report/figures/prototypes/runtime_scheduler_cost_model.png)

*Cost model measured-vs-predicted plan/pass GPU costs and actual RADV register pressure statistics.*

![Frame-budget sweep on held-out scenes: actual versus configured budget, quality/time trade-off and selected priority plans.](report/figures/prototypes/runtime_scheduler_budget.png)

*Frame-budget sweep on held-out scenes: actual versus configured budget, quality/time trade-off and selected priority plans.*

![Controlled scene library: baseline renders of the ten procedural benchmark scenes.](report/figures/prototypes/runtime_scheduler_scene_gallery.png)

*Controlled scene library: baseline renders of the ten procedural benchmark scenes.*

![Representative baseline renders and amplified absolute difference maps for adaptive LOD, combined and frame-budget strategies with measured PSNR/hit IoU.](report/figures/prototypes/runtime_scheduler_quality_diffs.png)

*Representative baseline renders and amplified absolute difference maps for adaptive LOD, combined and frame-budget strategies with measured PSNR/hit IoU.*

![Auxiliary GPU-mapping experiments: workgroup-size and persistent-pool sweeps, active/queued pixel fractions and per-pixel divergence proxies.](report/figures/prototypes/runtime_scheduler_mapping.png)

*Auxiliary GPU-mapping experiments: workgroup-size and persistent-pool sweeps, active/queued pixel fractions and per-pixel divergence proxies.*

**Limitations / scope:** The controlled scenes use exact short analytical primitive lists (10-145 primitives) with representative procedural geometry, not committed production assets; absolute timings are not comparable to the 640x480 production rabbit benchmark. The GPU kernels are standalone research shaders with one large common include; compiler register allocation (up to ~168 VGPRs) and local stack arrays may differ from a hand-tuned production shader. Register pressure is measured via RADV shaderstats, but hardware occupancy is not directly exposed. Subgroup-level warp primitives and batched multi-ray tensor evaluation were not implemented; workgroup sizes 32/64/128 and persistent group-pool sizes 16/64/256 are measured instead. Secondary shading is a simplified single-bounce model (diffuse + shadow, mirror reflection, transmission through glass) rather than full production PBR material lab / multi-bounce refraction; images validate scheduling correctness, not final production appearance. The adaptive LOD uses empirical projected-error samples per leaf and hysteresis, not formal global error certificates; coarse LOD levels intentionally trade image/detail error for cost and are measured against baseline. Temporal reuse caches only exact-camera hit/depth results plus LOD history hints; reprojected motion-vector hit reuse, shadow-map caching and structural subexpression cache across frames are investigated/listed but not implemented in the GPU prototype. Frame-budget decisions use a calibrated host-side linear surrogate; predicted plan costs can differ from measured GPU time on held-out scenes (overruns and exhaustions are reported). A real production implementation would need GPU-side timestamp feedback and tighter calibration. Wavefront secondary queues and active-ray compaction require host dispatch boundaries in this prototype; queue overhead and host waits are included in wall time and reported separately from GPU timestamp time. Queue overflow falls back inline for correctness, but a production queue would need device-side continuation. Only one GPU (AMD Radeon RADV Rembrandt) and one resolution (256x192) are measured; power/clock state and background desktop GPU load can affect absolute timestamps, mitigated with warmup/repeats/medians.

Code/results: [`tools/report_prototypes/runtime_scheduler/`](../tools/report_prototypes/runtime_scheduler/) · [`assets/prototypes/runtime_scheduler_results.json`](../assets/prototypes/runtime_scheduler_results.json)

## ASRI — Autonomous SDF Research & Compression Intelligence

- **Report source:** [`autonomous_sdf_research_compression_intelligence.tex`](report/autonomous_sdf_research_compression_intelligence.tex)
- **Algorithm:** Prompt 11 Autonomous SDF Research & Compression Intelligence research prototype: algorithm catalogue, deterministic 12-shape dataset, isolated checkpointable multi-objective experiment engine, hypothesis generation, composition/search strategies, transfer, failure memory, actual Vulkan finalist validation and strict production promotion gate
- **Status:** success
- **Method:** Autonomous research framework that catalogues actual repository algorithms, generates falsifiable representation-composition hypotheses, runs reproducible isolated experiments under explicit resource budgets, compares ten discovery/research strategies, learns from failure classes and cross-geometry features, validates finalists on actual Vulkan hardware and gates production promotion behind strict checks and explicit human review.
- All reported candidate quality/bytes/timing numbers are measured by executing actual encoders/evaluators and (for finalists) actual Vulkan compute kernels; no hand-entered measurements.
- The knowledge catalogue separates measured values, theoretical/documented semantics, and unverified transfer hypotheses; production rabbit metrics are never merged with autonomous candidate protocol numbers.
- Templates/hypotheses are unverified until measured; supported/rejected/inconclusive status is computed from actual per-shape comparisons.
- The composition engine requires semantic compatibility (analytic residual disabled, shapes/params valid, finite deterministic serialization); malformed/incompatible candidates are rejected and recorded.
- The frame-level production runtime and .sdfc/FLDD codecs are untouched; research candidates are USIR prototype modules, not production .sdfc assets.
- Failure classes drive corrective search and are archived with experiment IDs/config/seeds/dataset hashes/all raw objectives; previous archive records are never overwritten.
- Actual Vulkan measurements are CPU/SPIR-V compiled finalists run through the standalone Prompt 09 GPU runner; search-time GPU cost is a calibrated static surrogate and not presented as measured hardware time.
- The production promotion gate requires explicit human review and never self-approves; in this benchmark no human approval token was supplied, so candidates remain pending_review or rejected.

| Metric | Value |
|---|---:|
| Catalogue entries (production + prototypes) | 46 (25 + 21) |
| Benchmark shapes (train / heldout) | 12 (8 / 4) |
| Shared per-shape search budget | 8 |
| Pilot evaluations / observed failure labels | 152 / 1302 |
| Best development mean test max error | combined_pipeline (0.00732, bytes 2479, feasible 0.88) |
| Manual selection mean test max error / bytes | 0.01188 / 3008 |
| Hypotheses generated / supported subset / rejected / inconclusive | 8 / 2 / 0 / 6 |
| Cross-geometry transfer heldout mean test error | 0.038113045035022004 |
| Heldout oracle portfolio mean test error | 0.027702190746385767 |
| Heldout cold search mean test error / evals | 0.028535747887738827 / 32 |
| Reproducibility selected specs/metrics equal | True / True |
| Checkpoint cancel/resume passed | True (8/8) |
| Actual Vulkan finalists ok | 10 / 10 |
| Actual GPU eval mean ns/point / march ms (96x72) | 223.28846149999998 / 0.31832099999999997 |
| Max CPU/GPU abs diff | 1.1451780246307663e-07 |
| Production inventory unchanged | True |
| Total prototype runtime (s) | 69.42 |

![Controlled 12-shape dataset: 14 geometric descriptors per shape, split/category distribution and validation point budget; held-out shapes are reserved for transfer/final verification.](report/figures/prototypes/autonomous_research_dataset.png)

*Controlled 12-shape dataset: 14 geometric descriptors per shape, split/category distribution and validation point budget; held-out shapes are reserved for transfer/final verification.*

![Knowledge catalogue: 46 actual entries (25 production codecs + 21 prior prototypes), provenance classes, shared components/overlap groups and unexplored composition space derived from the repository audit.](report/figures/prototypes/autonomous_research_catalogue.png)

*Knowledge catalogue: 46 actual entries (25 production codecs + 21 prior prototypes), provenance classes, shared components/overlap groups and unexplored composition space derived from the repository audit.*

![Same-experiment comparison of the nine required discovery strategies on eight development shapes: test error, serialized size, feasibility/topology satisfaction and CPU evaluation cost.](report/figures/prototypes/autonomous_research_strategy_comparison.png)

*Same-experiment comparison of the nine required discovery strategies on eight development shapes: test error, serialized size, feasibility/topology satisfaction and CPU evaluation cost.*

![Anytime validation trace, wall/logical compute and logical-vs-physical evaluation counts for each strategy under the matched search budget and shared evaluation cache.](report/figures/prototypes/autonomous_research_search_efficiency.png)

*Anytime validation trace, wall/logical compute and logical-vs-physical evaluation counts for each strategy under the matched search budget and shared evaluation cache.*

![Error-versus-bytes Pareto fronts from all unique measured candidates on four representative development shapes; green = feasible, red x = failed constraints, star = manual baseline.](report/figures/prototypes/autonomous_research_pareto.png)

*Error-versus-bytes Pareto fronts from all unique measured candidates on four representative development shapes; green = feasible, red x = failed constraints, star = manual baseline.*

![Measured failure-class map by shape and failure label frequency across all unique evaluated candidates; failure records drive failure-informed search and are archived.](report/figures/prototypes/autonomous_research_failure_map.png)

*Measured failure-class map by shape and failure label frequency across all unique evaluated candidates; failure records drive failure-informed search and are archived.*

![Falsifiable hypotheses generated from the catalogue/pilot and their measured status; bars show feasible shape count and values Pareto-improving over the manual baseline.](report/figures/prototypes/autonomous_research_hypotheses.png)

*Falsifiable hypotheses generated from the catalogue/pilot and their measured status; bars show feasible shape count and values Pareto-improving over the manual baseline.*

![Cross-geometry transfer on four reserved held-out shapes versus nearest-shape, manual, portfolio-oracle and cold-search comparators; held-out shapes never contributed to candidate search.](report/figures/prototypes/autonomous_research_transfer.png)

*Cross-geometry transfer on four reserved held-out shapes versus nearest-shape, manual, portfolio-oracle and cold-search comparators; held-out shapes never contributed to candidate search.*

![Actual Vulkan/SPIR-V execution of strategy finalists: measured GPU evaluation time (ns/point), ray-march frame time (ms at 96x72) and CPU/GPU field consistency (all below the 1e-3 threshold) on AMD Radeon RADV.](report/figures/prototypes/autonomous_research_gpu_validation.png)

*Actual Vulkan/SPIR-V execution of strategy finalists: measured GPU evaluation time (ns/point), ray-march frame time (ms at 96x72) and CPU/GPU field consistency (all below the 1e-3 threshold) on AMD Radeon RADV.*

![Reproducibility and checkpoint/resume: cancelled run checkpoint, resumed evaluation count, per-shape selected-candidate and metric equality against the uninterrupted and repeated runs.](report/figures/prototypes/autonomous_research_reproducibility.png)

*Reproducibility and checkpoint/resume: cancelled run checkpoint, resumed evaluation count, per-shape selected-candidate and metric equality against the uninterrupted and repeated runs.*

![Resource accounting per strategy: wall/CPU time and unique physical builds versus logical cache hits, demonstrating budget enforcement and shared-cache reuse.](report/figures/prototypes/autonomous_research_resource_budget.png)

*Resource accounting per strategy: wall/CPU time and unique physical builds versus logical cache hits, demonstrating budget enforcement and shared-cache reuse.*

![Promotion gate matrix for finalist, hypothesis and positive-control candidates: mathematical correctness, error bounds, serialization, CPU/GPU consistency, measured performance, memory safety, regression smoke test, compatibility/immutability and explicit human review; no candidate was self-approved.](report/figures/prototypes/autonomous_research_promotion_gate.png)

*Promotion gate matrix for finalist, hypothesis and positive-control candidates: mathematical correctness, error bounds, serialization, CPU/GPU consistency, measured performance, memory safety, regression smoke test, compatibility/immutability and explicit human review; no candidate was self-approved.*

**Limitations / scope:** The autonomous candidate space is a bounded declarative grammar over the existing USIR research encoders and pass pipeline, not an unbounded arbitrary-code synthesis system; this is intentional for safety and reproducibility. The benchmark dataset is 12 deterministic procedural/reference shapes in one normalized domain; terrain/rabbit/aircraft/mechanical are research fields, not all committed production .sdfc assets, and absolute numbers are not comparable to the production rabbit codec benchmark. Cross-geometry transfer uses 8 development shapes only; 4 held-out shapes are a small statistical sample, so transfer correlations/regret are indicative rather than definitive. CPU search-time timings are single-process Python/NumPy measurements and subject to host load; actual GPU validation is limited to finalists at the 208 available test evaluation points and 96x72 ray-march frames. Offline neural guidance uses a tiny NumPy MLP trained on pilot outcomes; no runtime neural inference is performed by candidates. Its benefit may be modest or negative on small/biased pilots and is reported honestly. The production promotion gate validates research USIR candidates only; passing it would still require implementing a reviewed production adapter and format-compatible integration before any deployment. Only one GPU (AMD Radeon RADV REMBRANDT), one CPU host and one software environment were measured; resource budgets limit search but do not guarantee globally optimal algorithms. Hypothesis support is subset/context-specific and measured on validation/test splits of the selected shapes; it is not a theorem or proof of general superiority.

Code/results: [`tools/report_prototypes/autonomous_research/`](../tools/report_prototypes/autonomous_research/) · [`assets/prototypes/autonomous_research_results.json`](../assets/prototypes/autonomous_research_results.json)

## UGR — Universal Geometric Representation Discovery

- **Report source:** [`universal_geometric_representation_discovery.tex`](report/universal_geometric_representation_discovery.tex)
- **Algorithm:** Universal geometric representation discovery framework (11 representation families)
- **Status:** measured prototype
- **Method:** Isolated Prompt 12 research framework comparing the existing USIR SDF baseline against polynomial, rational, Fourier spectral, compact RBF, local Hermite, sparse volumetric, parametric Bezier patch, structural CSG program, hybrid and adaptive region-selection representations on a deterministic 14-shape dataset with automatic conversions, decomposition/selection, representation-specific LOD, joint compression/quantization/shared dictionaries and actual Vulkan GPU execution.
- Controlled 14-shape deterministic dataset (hash 8c3ce747e064...) covering organic, mechanical, aircraft, vehicle, architectural, terrain, smooth, sharp, thin, repeated, high-curvature and complex-topology geometry; 43 configurations fitted per shape under identical splits and target (RMS <= 0.025, max <= 0.09).
- USIR SDF baseline passes target on 14/14 validation and 14/14 test shapes (mean test RMS 0.0106, mean 2,313 complete zlib bytes) and remains on the test Pareto front on 7/14 shapes; alternatives win validation-feasible bytes on 11/14 shapes and test RMS on 7/14 shapes.
- Eleven families implemented with complete serialization, zero-set vs field semantics, automatic conversions (implicit<->mesh round trip and fitted-model zero-set exports), left/right/adaptive region selection, measured LOD transitions/topology/silhouettes, fp16/int16 quantization and shared patch dictionaries (41.6% byte saving on degree-3 patch corpus).
- Actual Vulkan/SPIR-V execution for 33 representative field/patch rows plus composite adaptive per-region kernels and RADV VGPR/SGPR statistics; max CPU/GPU difference 9.94e-06. Patches use ray-triangle intersection, not SDF marching; sparse occupancy and unconstrained patch seams are reported negative results.
- Prompt 11 artifacts and production codecs/shaders/.sdfc assets are unchanged; no production integration is claimed.

| Metric | Value |
|---|---:|
| Benchmark shapes / families / configs | 14 / 11 / 43 |
| Shared target RMS / max | 0.025 / 0.09 |
| USIR SDF test RMS / complete zlib bytes | 0.0106 / 2,313 B |
| SDF validation / test target pass | 14/14 / 14/14 |
| SDF test Pareto-optimal / alternative byte wins | 7/14 / 11/14 |
| Best non-SDF mean test RMS | fourier_spectral (0.0164) |
| Fourier / compact RBF / local Hermite mean test RMS | 0.0164 / 0.0291 / 0.0181 |
| Bezier mean surface RMS / seam gap / normal deg | 0.0325 / 0.0747 / 73.7 |
| Adaptive selection mean test RMS / bytes / boundary RMS | 0.0251 / 1,770 B / 0.0321 |
| Shared dict degree-3 patch saving | 41.6% |
| Quantization mean byte reduction / pass retention | 23.7% / 118/118 |
| Actual GPU representative rows / max CPU-GPU diff | 33 / 9.94e-06 |

![Family overview: test RMS vs complete zlib bytes, validation/test target passes, CPU evaluation cost, and normal error (all 14 shapes).](report/figures/prototypes/universal_geometry_family_overview.png)

*Family overview: test RMS vs complete zlib bytes, validation/test target passes, CPU evaluation cost, and normal error (all 14 shapes).*

![Test surface RMS matrix for all 14 shapes and 11 representation families; unsupported metrics are marked N/A.](report/figures/prototypes/universal_geometry_per_shape_errors.png)

*Test surface RMS matrix for all 14 shapes and 11 representation families; unsupported metrics are marked N/A.*

![Complete zlib byte matrix per shape × family and the per-shape validation-feasible minimum-byte winner counts.](report/figures/prototypes/universal_geometry_per_shape_storage.png)

*Complete zlib byte matrix per shape × family and the per-shape validation-feasible minimum-byte winner counts.*

![Actual Vulkan compute evaluation and fixed-camera rendering timings per family on representative shapes; patch rendering is ray-triangle, not SDF marching.](report/figures/prototypes/universal_geometry_gpu_eval.png)

*Actual Vulkan compute evaluation and fixed-camera rendering timings per family on representative shapes; patch rendering is ray-triangle, not SDF marching.*

![Actual RADV shader resource statistics (VGPR/SGPR) and compiled SPIR-V instruction counts for representative GPU kernels.](report/figures/prototypes/universal_geometry_gpu_resources.png)

*Actual RADV shader resource statistics (VGPR/SGPR) and compiled SPIR-V instruction counts for representative GPU kernels.*

![Measured Bezier patch seam gaps and normal discontinuities vs surface error; seams are not constrained watertight or G1.](report/figures/prototypes/universal_geometry_patch_seams.png)

*Measured Bezier patch seam gaps and normal discontinuities vs surface error; seams are not constrained watertight or G1.*

![Validation-constrained adaptive region selection: selected zlib bytes vs best uniform family, per-shape region candidate choices, and measured boundary residuals.](report/figures/prototypes/universal_geometry_adaptive_selection.png)

*Validation-constrained adaptive region selection: selected zlib bytes vs best uniform family, per-shape region candidate choices, and measured boundary residuals.*

![Conversion audits: implicit-field-to-mesh and mesh-distance-vs-field deviations, plus zero-set mesh export errors for fitted family models.](report/figures/prototypes/universal_geometry_conversion_audit.png)

*Conversion audits: implicit-field-to-mesh and mesh-distance-vs-field deviations, plus zero-set mesh export errors for fitted family models.*

![Representation-specific LOD error–storage trajectories and measured transition monotonicity rates across all families.](report/figures/prototypes/universal_geometry_lod_curves.png)

*Representation-specific LOD error–storage trajectories and measured transition monotonicity rates across all families.*

![Measured LOD topology changes and actual GPU silhouette IoU between adjacent representation-specific LOD levels.](report/figures/prototypes/universal_geometry_lod_transitions.png)

*Measured LOD topology changes and actual GPU silhouette IoU between adjacent representation-specific LOD levels.*

![Joint representation/compression optimization: selected bytes vs best FP32 base and measured quantization byte/validation-error trade-offs.](report/figures/prototypes/universal_geometry_joint_pareto.png)

*Joint representation/compression optimization: selected bytes vs best FP32 base and measured quantization byte/validation-error trade-offs.*

![Shared patch template dictionary encoding: per-shape FP32 patch bytes vs dictionary payload bytes and measured reconstruction RMS change.](report/figures/prototypes/universal_geometry_shared_dictionary.png)

*Shared patch template dictionary encoding: per-shape FP32 patch bytes vs dictionary payload bytes and measured reconstruction RMS change.*

![Configuration ablations across polynomial, rational, Fourier, compact RBF, local Hermite, sparse octree, patch and structural families (mean over 14 shapes).](report/figures/prototypes/universal_geometry_ablation_sweeps.png)

*Configuration ablations across polynomial, rational, Fourier, compact RBF, local Hermite, sparse octree, patch and structural families (mean over 14 shapes).*

![Direct SDF-vs-best-alternative synthesis on the same shapes: test surface RMS comparison and validation-feasible complete serialized bytes.](report/figures/prototypes/universal_geometry_synthesis.png)

*Direct SDF-vs-best-alternative synthesis on the same shapes: test surface RMS comparison and validation-feasible complete serialized bytes.*

![CPU vs actual Vulkan GPU evaluation cost and speed-up ratio per representation family on representative shapes.](report/figures/prototypes/universal_geometry_cpu_vs_gpu.png)

*CPU vs actual Vulkan GPU evaluation cost and speed-up ratio per representation family on representative shapes.*

**Limitations / scope:** The shared 14-shape dataset is synthetic/analytic plus a sampled organic bunny surface; results characterize this benchmark, not arbitrary Production assets. Field-capable alternatives represent arbitrary implicit zero sets; only the existing USIR/SDF baseline is a (approximate or analytic) signed distance field. Raw field RMSE and zero-set deviation measure different quantities and are never merged. Parametric patches and adaptive region models are surface-only: they expose no global field or topology query, and unsupported metrics are null/N/A rather than inferred. Patch decomposition fits local charts independently; seams are not enforced watertight or G1, and measured seam gaps/normal jumps are reported as real limitations. Adaptive region boundaries are not constrained during independent per-region fitting; boundary residual and seam behavior are measured separately from global surface RMS. Tileable/sparse occupancy uses conservative coarse classification and trilinear surface leaves; its zero set is only approximate and costs more storage/time than expected on several shapes. Structural primitive discovery is restricted to a primitive CSG grammar; organic/high-detail shapes are expected negative results and can fall back or miss targets. GPU measurements are actual Vulkan/SPIR-V kernel executions on AMD RADV REMBRANDT via the existing research runner; composite adaptive timings weight actual per-region kernels by held-out query share and are not a single mixed-representation dispatch. Field ray marching is restricted to the fitted domain box and uses empirical Lipschitz step factors, so silhouettes/hit fractions depend on the march protocol; tessellated patch rendering uses ray-triangle intersection and is not SDF ray marching. Serialization byte counts are complete research container sizes (UGR/UGRH headers + arrays compressed with zlib level 6); they are not integrated into the production .sdfc/FLDD codec. No production codecs, shaders, .sdfc assets or runtime were modified; production adoption requires format/API contracts and explicit review. All measurements are from one deterministic dataset/protocol/hardware run; timings are single-machine observations and selection uses validation metrics only.

Code/results: [`tools/report_prototypes/universal_geometry/`](../tools/report_prototypes/universal_geometry/) · [`assets/prototypes/universal_geometry_results.json`](../assets/prototypes/universal_geometry_results.json)

## UGC — Universal Geometry Compiler & Representation Interoperability

- **Report source:** [`universal_geometry_compiler_interoperability.tex`](report/universal_geometry_compiler_interoperability.tex)
- **Algorithm:** Universal geometric compilation architecture (typed contracts, multi-level IR, conversion graph, hybrid composition, execution planner, UGC1 container and mixed GPU dispatch)
- **Status:** measured prototype
- **Method:** Isolated Prompt 13 research prototype studying typed representation capability contracts, mathematical interoperability, conversion graph planning, multi-level cooperating IR, automatic region selection and execution planning, hybrid spatial composition/boundaries, deterministic versioned serialization and actual unified vs specialized Vulkan GPU execution.

| Metric | Value |
|---|---:|
| Benchmark shapes / contract families | 14 / 14 |
| Conversion graph nodes / edges | 14 / 142 (3 exact) |
| E1 SDF-only test RMS / mean zlib B / test pass | 0.0062 / 7,247 B / 13/14 |
| E2 specialized winners test pass / val feasible | 7/14 / 9/14 |
| E3 unified graph test pass / mean RMS / mean zlib B | 5/14 / 0.0294 / 7,984 B |
| Canonical hybrid objects with all boundaries passed | 2/2 |
| E4 auto boundary links passed (mean) / all-pass shapes | 1.79/4 / 2/14 |
| E5 conversions ok / cross-rep zlib bytes saved | 11/11 / 8,666 B on 6/14 shapes |
| E6 changed assignments / mean auto-vs-fixed speedup | 3/5 / 0.736x |
| E7 unified GPU mean ms / faster/4 | 0.7725 / 0/4 |
| E8 specialized GPU mean ms / dispatches / faster/4 | 0.3243 / 2.00 / 4/4 |
| E9 LOD family ladders / transitions measured | 7 / 7 families |
| E10 combined test pass / mean RMS / total zlib B | 5/14 / 0.0294 / 111,773 B |
| E10 precision LOD changed / feasible / mean bytes saved | 16/16 / 5/16 / 173.1 B |
| UGC1 deterministic / optional / mandatory / corrupt / version checks | True; True; True; True; True; True |
| Synthetic pass raw bytes saved / regions removed | 2,952 B / 1 |
| Production baseline files / hash prefix | 162 / b9a7c0382246 |

![E1/E2/E3/E10 overview: per-shape test surface error and complete UGC1 zlib bytes plus mean comparisons on the same 14-shape dataset.](report/figures/prototypes/universal_geometry_compiler_overview.png)

*E1/E2/E3/E10 overview: per-shape test surface error and complete UGC1 zlib bytes plus mean comparisons on the same 14-shape dataset.*

![E2 specialized families without interoperability: validation/test feasibility, mean test RMS vs complete bytes, winners selected using validation only, and CPU query cost.](report/figures/prototypes/universal_geometry_compiler_family_comparison.png)

*E2 specialized families without interoperability: validation/test feasibility, mean test RMS vs complete bytes, winners selected using validation only, and CPU query cost.*

![Canonical mixed-representation sphere objects, boundary contract pass fractions, and hard/overlap/smoothstep reconciliation measured on the partition sphere.](report/figures/prototypes/universal_geometry_compiler_hybrid_boundaries.png)

*Canonical mixed-representation sphere objects, boundary contract pass fractions, and hard/overlap/smoothstep reconciliation measured on the partition sphere.*

![Automatic spatial decomposition, validation-constrained family selection, Pareto archive sizes and candidate validation-score distributions across the 14 shapes.](report/figures/prototypes/universal_geometry_compiler_region_selection.png)

*Automatic spatial decomposition, validation-constrained family selection, Pareto archive sizes and candidate validation-score distributions across the 14 shapes.*

![Measured boundary continuity per auto-decomposed shape, position/normal residuals against contract tolerances, and grid granularity ablation.](report/figures/prototypes/universal_geometry_compiler_boundaries.png)

*Measured boundary continuity per auto-decomposed shape, position/normal residuals against contract tolerances, and grid granularity ablation.*

![Cross-representation conversion graph case studies from analytic sphere to 11 target families and compiler cross-representation byte optimization on all 14 auto-decomposed objects.](report/figures/prototypes/universal_geometry_compiler_conversions.png)

*Cross-representation conversion graph case studies from analytic sphere to 11 target families and compiler cross-representation byte optimization on all 14 auto-decomposed objects.*

![Measured per-strategy GPU calibration costs, E6 automatic vs fixed field-march execution timings, and strategy usage across the 14 auto-decomposed objects.](report/figures/prototypes/universal_geometry_compiler_planner.png)

*Measured per-strategy GPU calibration costs, E6 automatic vs fixed field-march execution timings, and strategy usage across the 14 auto-decomposed objects.*

![Actual Vulkan GPU timings, dispatch counts, SPIR-V code size and hit-mask agreement for unified mixed shaders versus grouped specialized kernels.](report/figures/prototypes/universal_geometry_compiler_gpu_unified_vs_specialized.png)

*Actual Vulkan GPU timings, dispatch counts, SPIR-V code size and hit-mask agreement for unified mixed shaders versus grouped specialized kernels.*

![Unified shader RADV register counts, CPU/GPU sampled hit-mask agreement and depth differences.](report/figures/prototypes/universal_geometry_compiler_gpu_consistency.png)

*Unified shader RADV register counts, CPU/GPU sampled hit-mask agreement and depth differences.*

![Representation-specific LOD ladders: error and size trajectories for all families, actual GPU LOD timing, and measured transition monotonicity rates.](report/figures/prototypes/universal_geometry_compiler_lod_curves.png)

*Representation-specific LOD ladders: error and size trajectories for all families, actual GPU LOD timing, and measured transition monotonicity rates.*

![Measured GPU silhouette IoU and topology changes between adjacent representation-specific LOD levels.](report/figures/prototypes/universal_geometry_compiler_lod_transitions.png)

*Measured GPU silhouette IoU and topology changes between adjacent representation-specific LOD levels.*

![Representation-specific precision LOD: FP32 vs FP16 complete bytes and RMS change across implicit families on four shapes.](report/figures/prototypes/universal_geometry_compiler_precision_lod.png)

*Representation-specific precision LOD: FP32 vs FP16 complete bytes and RMS change across implicit families on four shapes.*

![Deterministic UGC1 serialization size, header/payload byte breakdown, and versioning/unknown-feature/corruption validation outcomes.](report/figures/prototypes/universal_geometry_compiler_serialization.png)

*Deterministic UGC1 serialization size, header/payload byte breakdown, and versioning/unknown-feature/corruption validation outcomes.*

![Compiler pass ablation on the hybrid partition sphere, synthetic cross-representation optimization savings, and compile-time overhead.](report/figures/prototypes/universal_geometry_compiler_ablations.png)

*Compiler pass ablation on the hybrid partition sphere, synthetic cross-representation optimization savings, and compile-time overhead.*

![Actual Vulkan execution of the existing USIR SDF-only baseline on representative shapes and CPU/GPU field consistency.](report/figures/prototypes/universal_geometry_compiler_sdf_baseline_gpu.png)

*Actual Vulkan execution of the existing USIR SDF-only baseline on representative shapes and CPU/GPU field consistency.*

**Limitations / scope:** The 14-shape dataset is deterministic analytical/sampled geometry with two custom interoperability challenges; results characterize this benchmark, not arbitrary production assets or all mathematical representation families. Explicit capability contracts prevent semantic confusion, but conversions between zero-set fields, meshes and parametric patches are approximate unless marked exact; topology/watertightness/error bounds require empirical validation and are not formal proofs. Some representation boundaries fail validation on challenging shapes (e.g., fixed 2x1x2 decompositions of sharp/organic shapes); these are reported as real limitations, not hidden by blending. The automatic region planner uses a modest candidate pool (analytic sphere fit, local Taylor cells, local compact RBF) and validation samples; larger candidate pools and learned/joint region optimization remain future work. Unified GPU dispatch compiles all region strategy code into one shader (code size/register pressure grows with object complexity); specialized pipelines use grouped per-strategy kernels and actual GPU kernel time sums plus process-level dispatch-overhead estimates that include research-runner launch overhead. GPU rendering uses a fixed research camera at 96x72 and fixed domain; hit fractions are modest and empty rays dominate; timings are single-machine observations on the AMD RADV device and vary with shared load. The compiler's cross-representation optimization pass is deliberately conservative (only converts when validation error is bounded and bytes strictly decrease); measured savings on the 14 auto-decomposed objects are modest and reported honestly. Serialization container header is metadata-rich and dominates bytes for tiny objects; UGC1 is a research format, not a production on-disk contract, and no .sdfc asset or runtime path was modified. LOD ladders are distinct configurations, not guaranteed nested hierarchies; topology/silhouette changes are measured rather than assumed, and sparse volumetric/NURBS GPU LOD execution is only partially sampled.

Code/results: [`tools/report_prototypes/universal_compiler/`](../tools/report_prototypes/universal_compiler/) · [`assets/prototypes/universal_geometry_compiler_results.json`](../assets/prototypes/universal_geometry_compiler_results.json)

## IT14 — Geometry Compression at the Information-Theoretic Limit

- **Report source:** [`geometry_compression_information_theoretic_limits.tex`](report/geometry_compression_information_theoretic_limits.tex)
- **Algorithm:** Information-theoretic geometric rate-distortion analysis, conditional packing lower bounds, MDL selection, entropy-aware structural/spatial/predictive/hierarchical coding, adaptive quantization and joint storage/GPU optimization
- **Status:** measured prototype
- **Method:** Isolated Prompt 14 research prototype studying finite-bit geometry representation limits via information theory, computational geometry, approximation theory, statistical modeling and actual GPU execution; compares existing baselines and ten controlled experiments on a shared 14-shape dataset with explicit separation of proven/conditional bounds, statistical estimates and empirical codecs.

| Metric | Value |
|---|---:|
| Benchmark shapes / methods | 14 / 10 experiments |
| Conditional lower bound mean bytes | 9.40 B |
| Statistical entropy estimate mean bytes | 5,879 B |
| USIR d18 baseline mean bytes / best practical | 6,684 / 1,033 B |
| Predictability / structural reuse | 24.2% / 8.3% |
| E1 existing baselines mean bytes | 4,061 B |
| E2 MDL bytes / test RMS / test pass | 1,577 B / 0.0171 / 9/14 |
| E2 MDL saving vs error-only | 3,519 B |
| E3 dictionary saving vs independent | 1,650 B (reuse 8.3%) |
| E4 spatial prediction zlib saving / context delta_linear | 31.1% / -158 B |
| E5 adaptive mean4 RMS uniform vs feature | 0.0334 vs 0.0088 |
| E6 sensitivity mean5 RMS / bytes vs uniform5 | 0.0090 / 3,841 vs 0.0130 / 4,185 |
| E7 best residual method | res_delta_linear_zlib_sparse3 |
| E8 hierarchical saving vs independent zlib | -1,820 B |
| E9 RD target bytes vs baseline saving | 1,196 vs 3,136 B (save 1,940 B) |
| E10 GPU march ms fp32/fp16/int8/int4 | 0.0853 / 0.0719 / 0.1645 / 0.4477 |
| E10 serialized zlib B fp32/int4 | 21,436 / 4,596 B |
| Production baseline files / hash | 162 / b9a7c0382246 |

![Overview of all measured coding methods and experiments: mean complete zlib bytes versus mean test surface RMS, and target-feasible bytes per experiment.](report/figures/prototypes/information_theory_overview.png)

*Overview of all measured coding methods and experiments: mean complete zlib bytes versus mean test surface RMS, and target-feasible bytes per experiment.*

![E1 existing compression baselines: mean complete bytes, mean surface RMS and target pass counts across the 14 shapes.](report/figures/prototypes/information_theory_baselines.png)

*E1 existing compression baselines: mean complete bytes, mean surface RMS and target pass counts across the 14 shapes.*

![MDL representation selection: mean complete bytes, test RMS and validation/test target pass counts for each selection rule.](report/figures/prototypes/information_theory_mdl_selection.png)

*MDL representation selection: mean complete bytes, test RMS and validation/test target pass counts for each selection rule.*

![E4 entropy estimator behavior: conditional vs unconditional entropy, actual coder sizes across predictors/entropy coders and predictability fractions.](report/figures/prototypes/information_theory_entropy_estimators.png)

*E4 entropy estimator behavior: conditional vs unconditional entropy, actual coder sizes across predictors/entropy coders and predictability fractions.*

![E3 entropy-aware structural compression: structural bytecode container sizes, repeated-block dictionary totals and per-shape reuse versus actual serialized byte savings.](report/figures/prototypes/information_theory_structural_entropy.png)

*E3 entropy-aware structural compression: structural bytecode container sizes, repeated-block dictionary totals and per-shape reuse versus actual serialized byte savings.*

![Adaptive quantization and sensitivity-driven bit allocation: rate-distortion frontier, allocation performance at matched bit budgets and coefficient/scale parameter sensitivity.](report/figures/prototypes/information_theory_adaptive_quantization.png)

*Adaptive quantization and sensitivity-driven bit allocation: rate-distortion frontier, allocation performance at matched bit budgets and coefficient/scale parameter sensitivity.*

![E7 predictive residual coding: residual entropy/sparsity, actual bytes vs surface RMS for predictors, entropy coders and sparse thresholds, and residual autocorrelation.](report/figures/prototypes/information_theory_predictive_residual.png)

*E7 predictive residual coding: residual entropy/sparsity, actual bytes vs surface RMS for predictors, entropy coders and sparse thresholds, and residual autocorrelation.*

![E8 hierarchical multiresolution coding: actual bytes versus independent coding, conditional entropy estimates and decode time trade-off.](report/figures/prototypes/information_theory_hierarchical.png)

*E8 hierarchical multiresolution coding: actual bytes versus independent coding, conditional entropy estimates and decode time trade-off.*

![E9 joint rate-distortion optimization: sweep points across resolutions/bits/predictors, and per-shape target-feasible minimum bytes for existing baseline versus joint RD optimization.](report/figures/prototypes/information_theory_rate_distortion.png)

*E9 joint rate-distortion optimization: sweep points across resolutions/bits/predictors, and per-shape target-feasible minimum bytes for existing baseline versus joint RD optimization.*

![E10 joint storage and GPU execution: serialized versus GPU-buffer bytes, actual Vulkan ray-march time and shader instruction count for fp32/fp16/int8/int4 grid formats.](report/figures/prototypes/information_theory_gpu_tradeoff.png)

*E10 joint storage and GPU execution: serialized versus GPU-buffer bytes, actual Vulkan ray-march time and shader instruction count for fp32/fp16/int8/int4 grid formats.*

![E10 per-shape storage versus GPU ray-march time and quantization impact on hit-mask IoU relative to fp32.](report/figures/prototypes/information_theory_gpu_storage_quality.png)

*E10 per-shape storage versus GPU ray-march time and quantization impact on hit-mask IoU relative to fp32.*

![Practical information-limit estimator per shape: conditional lower bound, statistical entropy estimate, USIR baseline and best practical codec bytes, gap ratios and predictability/reuse indicators.](report/figures/prototypes/information_theory_limits_estimator.png)

*Practical information-limit estimator per shape: conditional lower bound, statistical entropy estimate, USIR baseline and best practical codec bytes, gap ratios and predictability/reuse indicators.*

![Conditional lower-bound scaling with geometric tolerance and surface area/curvature (construction-based, not universal tight bounds).](report/figures/prototypes/information_theory_lower_bounds.png)

*Conditional lower-bound scaling with geometric tolerance and surface area/curvature (construction-based, not universal tight bounds).*

![Per-shape MDL selection bytes under error-only, parameter-count, model-only, complete-byte MDL and decoder-aware MDL rules.](report/figures/prototypes/information_theory_mdl_per_shape.png)

*Per-shape MDL selection bytes under error-only, parameter-count, model-only, complete-byte MDL and decoder-aware MDL rules.*

![Selected technique ablations: mean complete serialized bytes versus mean test surface RMS.](report/figures/prototypes/information_theory_ablation_summary.png)

*Selected technique ablations: mean complete serialized bytes versus mean test surface RMS.*

**Limitations / scope:** The benchmark uses a deterministic 14-shape analytic/sampled dataset with shared splits. Results characterize this protocol, not arbitrary production assets or all geometry classes. Conditional lower bounds are construction-based for specified classes (parameter packing, C^0/C^2 bump perturbations) with explicit constants/assumptions; they are conservative, not tight and not universal lower bounds. No provable optimality or distance to Shannon/Kolmogorov limits is claimed. Entropy estimates from finite samples (plug-in, Miller-Madow, Chao-Shen, conditional entropies, spectral effective dimension) are statistical estimates and may under- or over-estimate true information; model/table/header overhead is counted only in actual serialized bytes, not in raw entropy estimates. Kolmogorov complexity is uncomputable; zlib/grammar sizes are empirical upper bounds on description length, not lower bounds. Quantized grid coding with trilinear reconstruction is only one family; continuous analytic/parametric primitives can be orders of magnitude smaller for exact shape classes (e.g., analytic sphere/torus parameter bounds and structural programs), and those structures are accounted for separately rather than assuming grid coding represents all geometry. Zlib/LZ77 exploits long-range repetition strongly on smooth quantized grids; order-0 Huffman/arithmetic and simple context models can be larger at the same nominal bit depth. Context table/stream overhead is included and sometimes exceeds conditional entropy gains. Adaptive sensitivity allocation uses an encoder-side geometric importance proxy; gains depend on bit budget and shape and are modest at high bit rates where trilinear interpolation error dominates. Metadata precision (float32 scales/minima) is included. Vulkan timings are single-machine observations on an AMD RADV Rembrandt device subject to shared-machine load; fixed-width GPU formats are actual packed shaders, while entropy-coded file decoding occurs on the CPU into GPU buffers and is measured separately. The MDL selection experiment uses a finite candidate pool and a small residual grid; it improves the error/rate trade-off under the tested pool but is not a globally optimal MDL encoder. No production codec, shader, runtime, .sdfc/FLDD asset, or prior prompt artifact is modified; this is an isolated research prototype.

Code/results: [`tools/report_prototypes/information_theory/`](../tools/report_prototypes/information_theory/) · [`assets/prototypes/information_theory_results.json`](../assets/prototypes/information_theory_results.json)

## PDG — Universal Procedural Geometry Discovery & Synthesis

- **Report source:** [`universal_procedural_geometry_discovery.tex`](report/universal_procedural_geometry_discovery.tex)
- **Algorithm:** Universal Procedural Geometry Discovery & Synthesis
- **Status:** measured prototype
- **Method:** Universal procedural geometry discovery and synthesis on a shared 25-shape protocol: typed executable program grammar with exact/approximate semantics, automatic primitive/rule/symbolic/recursive/symmetry/repetition/hybrid discovery, DAG/e-graph optimization, cross-object library, offline neural guidance, actual Vulkan/SPIR-V execution and validation-based procedural-vs-existing codec selection.
- Typed hash-consed procedural DAG with 53 operators, explicit exact/conservative/approximate/generic/residual semantics, deterministic CRC/SHA serialization and malformed-stream rejection.
- Primitive/rule discovery, symbolic regression, recursive kd-tree decomposition, symmetry/repetition folding, local and grid residual hybrid codes measured on identical 25-shape splits.
- Cross-object PDL1 skeleton library with verified reconstruction; offline synthetic MLP guidance with zero neural parameters in serialized programs.
- Actual Vulkan/SPIR-V compilation/execution of every selected program with CPU/GPU agreement and RADV statistics.
- Validation-based automatic representation selection against seven existing codecs; multi-seed variance, ablations, confidence calibration and genuine failure cases reported.

| Metric | Value |
|---|---:|
| Benchmark shapes / grammar operators | 25 / 53 |
| Primitive discovery test pass / mean test RMS | 16/25 / 0.0191 |
| Final procedural pass / mean zlib B / mean RMS | 16/25 / 519.6 B / 0.0191 |
| Symbolic / recursive test passes | 9/25 / 10/25 |
| Symmetry / repetition folding bytes saved | 86 / 462 raw B |
| E-graph redundant-suite raw bytes saved | 11,282 B |
| Cross-object library zlib saved / reuse / verified | 6,302 B / 16.0% / True |
| Offline neural top1 / top3 / runtime params | 52.5% / 89.4% / 0 |
| Vulkan eval/march compiled / max CPU-GPU diff | 25/25 & 25/25 / 4.40e-07 |
| Selection procedural / mean zlib B / test passes | 19/25 / 1,226.6 B / 19/25 |
| Best existing mean zlib B / selection savings | 4,275.8 B / 3,049.2 B |
| Multi-seed shapes/runs / calibration Brier / failures | 10/30 / 0.081 / 10 |
| Production baseline files / hash | 162 / b9a7c0382246 |

![Method overview: complete zlib bytes, test surface RMS and test target feasibility on the shared 25-shape protocol.](report/figures/prototypes/procedural_discovery_overview.png)

*Method overview: complete zlib bytes, test surface RMS and test target feasibility on the shared 25-shape protocol.*

![Shared 25-shape benchmark dataset: category counts and train/validation/test surface split sizes.](report/figures/prototypes/procedural_discovery_dataset.png)

*Shared 25-shape benchmark dataset: category counts and train/validation/test surface split sizes.*

![Automatic primitive/rule discovery: per-shape test error against the target budget, program bytes and selected primitive counts.](report/figures/prototypes/procedural_discovery_primitive_discovery.png)

*Automatic primitive/rule discovery: per-shape test error against the target budget, program bytes and selected primitive counts.*

![Symbolic regression candidates: validation surface RMS versus asset bytes by family, and selected symbolic programs per shape.](report/figures/prototypes/procedural_discovery_symbolic_frontier.png)

*Symbolic regression candidates: validation surface RMS versus asset bytes by family, and selected symbolic programs per shape.*

![Symmetry/repetition discovery: accepted folding byte savings and ground-truth detection/folding counts.](report/figures/prototypes/procedural_discovery_symmetry_repetition.png)

*Symmetry/repetition discovery: accepted folding byte savings and ground-truth detection/folding counts.*

![Recursive kd-tree decomposition: validation RMS versus geometric-grammar leaf count and per-shape test RMS.](report/figures/prototypes/procedural_discovery_decomposition.png)

*Recursive kd-tree decomposition: validation RMS versus geometric-grammar leaf count and per-shape test RMS.*

![Hybrid procedural+residual codes: local polynomial patch sweeps and local-versus-grid residual byte comparison.](report/figures/prototypes/procedural_discovery_hybrid_residual.png)

*Hybrid procedural+residual codes: local polynomial patch sweeps and local-versus-grid residual byte comparison.*

![DAG/e-graph optimization: redundant equivalent programs before/after linear and bounded e-graph optimization.](report/figures/prototypes/procedural_discovery_optimization.png)

*DAG/e-graph optimization: redundant equivalent programs before/after linear and bounded e-graph optimization.*

![Cross-object procedural library: shared skeleton library savings, held-out transfer and primitive-template quantization trade-off.](report/figures/prototypes/procedural_discovery_library.png)

*Cross-object procedural library: shared skeleton library savings, held-out transfer and primitive-template quantization trade-off.*

![Offline neural guidance: synthetic training curve and guided-versus-unguided discovery test RMS.](report/figures/prototypes/procedural_discovery_neural_guidance.png)

*Offline neural guidance: synthetic training curve and guided-versus-unguided discovery test RMS.*

![Vulkan/SPIR-V execution: compiled shader bytes, GPU timings and CPU/GPU ray-march hit-mask agreement.](report/figures/prototypes/procedural_discovery_gpu_execution.png)

*Vulkan/SPIR-V execution: compiled shader bytes, GPU timings and CPU/GPU ray-march hit-mask agreement.*

![Automatic representation selection: candidate byte/error scatter and selected-versus-best-existing codec bytes per shape.](report/figures/prototypes/procedural_discovery_selection_frontier.png)

*Automatic representation selection: candidate byte/error scatter and selected-versus-best-existing codec bytes per shape.*

![Ablations and component contributions: mean bytes, test RMS and target passes.](report/figures/prototypes/procedural_discovery_ablations.png)

*Ablations and component contributions: mean bytes, test RMS and target passes.*

![Confidence calibration and bootstrap test surface-RMS uncertainty intervals.](report/figures/prototypes/procedural_discovery_confidence_failures.png)

*Confidence calibration and bootstrap test surface-RMS uncertainty intervals.*

![Organic and mechanical group evaluation across procedural methods and automatic selection.](report/figures/prototypes/procedural_discovery_organic_mechanical.png)

*Organic and mechanical group evaluation across procedural methods and automatic selection.*

**Limitations / scope:** Controlled deterministic 25-shape benchmark; results characterize this protocol, not arbitrary scanned/industrial geometry. Primitive discovery uses heuristic segmentation, analytic fits and greedy search; it is not exhaustive program search and provides no optimality guarantee. Symbolic/recursive/hybrid strategies are bounded families (polynomial/Fourier/RBF/spline, kd-tree leaves, local quadratic patches), not universal function classes. Validation selects models; test is reported once. Held-out generalization failures occur on organic/high-curvature geometry and are reported individually. Neural guidance is a small offline NumPy MLP trained on synthetic analytic primitive clouds; it is not used at runtime and does not guarantee candidate optimality. Cross-object library savings are measured on serialized complete containers of the benchmark programs; savings are modest when parameter payloads dominate skeleton code. GPU timings are single-machine AMD RADV observations subject to shared-machine noise; CPU/GPU agreement is measured on fixed field-evaluation grids. Confidence calibration is a heuristic validation-margin logistic score, not a certified probabilistic guarantee; candidate rows are correlated by shape. No production codec, shader, runtime, .sdfc/FLDD asset or prior Prompt 06-14 artifact is modified.

Code/results: [`tools/report_prototypes/procedural_discovery/`](../tools/report_prototypes/procedural_discovery/) · [`assets/prototypes/procedural_discovery_results.json`](../assets/prototypes/procedural_discovery_results.json)

## GEA — Universal Geometry Evolution & Self-Improving Representations

- **Report source:** [`universal_geometry_evolution_self_improving_representations.tex`](report/universal_geometry_evolution_self_improving_representations.tex)
- **Algorithm:** Typed algorithm-graph evolution ecosystem (GEA1): contracts, multiobjective/Pareto/novelty/QD evolution, domain specialization, knowledge transfer, hypotheses, CEGIS refinement, mathematical composition, resource-aware orchestration, Vulkan validation, human-reviewed promotion gate and reusable library
- **Status:** measured prototype
- **Method:** Universal geometry evolution and self-improving representation ecosystem on a deterministic 25-shape protocol: typed contract-bearing algorithm graphs, deterministic GEA1 containers, multiobjective/Pareto and novelty/QD evolution, mutation/crossover, geometry-conditioned specialization, knowledge transfer, automated hypothesis generation/testing, counterexample-guided refinement, mathematical composition, resource-aware search, actual Vulkan/SPIR-V finalist validation, strict human-reviewed promotion gate and reusable algorithm library.
- Typed DAG algorithm representation with 19 contract-bearing operations, type validation, deterministic CRC32/SHA-256 GEA1 serialization and malformed-stream rejection.
- Main general evolution evaluated 96 candidates over 8 generations with Pareto, feasible, novelty and quality-diversity archives under explicit budgets.
- Geometry-conditioned specialized evolution, cross-domain transfer, 8 tested hypotheses (1 supported / 7 rejected), CEGIS refinement and 11 mathematical compositions measured on identical splits.
- Ten controlled ablations and actual Vulkan/SPIR-V finalist differential tests (21 rows) with calibrated GPU anchors and surrogate/actual correlation.
- Strict promotion gate: automated checks never auto-promote (human_approved always false); reusable algorithm library and knowledge archive exported and reload-verified.

| Metric | Value |
|---|---:|
| Benchmark shapes / typed operations | 25 / 19 |
| Existing baselines / main candidates | 10 / 96 |
| Main Pareto / feasible / QD bins | 48 / 64 / 33 |
| Main best bytes / RMS / feasible | 3,880.8 B / 0.0186 / True |
| Composition combos / meaningful / dominate | 11 / 3 / 2 |
| Hypotheses tested / supported / rejected | 8 / 1 / 7 |
| CEGIS RMS reduction / feasible gain | 0.0255 / 1 |
| Transfer domains / templates | 2 / 24 |
| Offline neural test corr / gain | 0.622 / 1.961 |
| Final evolved finalists / ablation variants | 11 / 10 |
| Vulkan rows / surrogate-actual corr | 21 / 0.293 |
| Promotion statuses | blocked_automated_checks_failed, blocked_automated_checks_failed, pending_human_review |
| Algorithm library verified | 11 / True |
| Production baseline files / hash | 162 / b9a7c0382246 |

![Final benchmark: complete bytes versus test surface RMS and target/topology coverage for evolved finalists.](report/figures/prototypes/geometry_evolution_overview.png)

*Final benchmark: complete bytes versus test surface RMS and target/topology coverage for evolved finalists.*

![Deterministic 25-shape evolution dataset by geometry domain and train/held-out partition.](report/figures/prototypes/geometry_evolution_dataset.png)

*Deterministic 25-shape evolution dataset by geometry domain and train/held-out partition.*

![Typed operation vocabulary (19 contracts across source/transform/composition kinds) and evolved program DAG.](report/figures/prototypes/geometry_evolution_architecture.png)

*Typed operation vocabulary (19 contracts across source/transform/composition kinds) and evolved program DAG.*

![General evolution trace: evaluated candidates, Pareto/novelty/QD archives, best feasible bytes and score.](report/figures/prototypes/geometry_evolution_search_trace.png)

*General evolution trace: evaluated candidates, Pareto/novelty/QD archives, best feasible bytes and score.*

![Main evolution Pareto and feasible archives with benchmarked finalists and the RMS target.](report/figures/prototypes/geometry_evolution_pareto.png)

*Main evolution Pareto and feasible archives with benchmarked finalists and the RMS target.*

![Actual Vulkan anchor calibration by grid format and GPU surrogate versus actual Vulkan evaluation time.](report/figures/prototypes/geometry_evolution_gpu_anchors.png)

*Actual Vulkan anchor calibration by grid format and GPU surrogate versus actual Vulkan evaluation time.*

![Geometry-conditioned winners: train-domain versus held-out domain RMS and storage.](report/figures/prototypes/geometry_evolution_specialization.png)

*Geometry-conditioned winners: train-domain versus held-out domain RMS and storage.*

![Mathematical composition: hybrid byte/RMS interaction effects and component comparisons.](report/figures/prototypes/geometry_evolution_composition.png)

*Mathematical composition: hybrid byte/RMS interaction effects and component comparisons.*

![Generated hypotheses, priorities and verdicts with measured byte/RMS deltas.](report/figures/prototypes/geometry_evolution_hypotheses.png)

*Generated hypotheses, priorities and verdicts with measured byte/RMS deltas.*

![Counterexample-guided refinement versus random mutation over refinement steps.](report/figures/prototypes/geometry_evolution_cegis.png)

*Counterexample-guided refinement versus random mutation over refinement steps.*

![Cross-domain transfer experiment with and without transferred templates.](report/figures/prototypes/geometry_evolution_transfer.png)

*Cross-domain transfer experiment with and without transferred templates.*

![Controlled sparse-ablation variants: common-validation bytes/RMS and search/archive usage.](report/figures/prototypes/geometry_evolution_ablations.png)

*Controlled sparse-ablation variants: common-validation bytes/RMS and search/archive usage.*

![Evolved finalist test RMS by geometry domain and domain storage versus the best existing baseline.](report/figures/prototypes/geometry_evolution_benchmark_domains.png)

*Evolved finalist test RMS by geometry domain and domain storage versus the best existing baseline.*

![Knowledge-archive counts, reusable algorithm library and operation reuse across benchmarked finalists.](report/figures/prototypes/geometry_evolution_knowledge_library.png)

*Knowledge-archive counts, reusable algorithm library and operation reuse across benchmarked finalists.*

![Strict automated promotion-gate checks for gated candidates; passing still yields pending human review.](report/figures/prototypes/geometry_evolution_promotion_gate.png)

*Strict automated promotion-gate checks for gated candidates; passing still yields pending human review.*

**Limitations / scope:** The benchmark is a deterministic 25-shape closed-form protocol; evolved algorithms are shape-agnostic pipelines fitted per shape on training samples, not production codecs or geometry-general theorems. Evolution search uses a constrained six-objective proxy with fast sampled validation metrics; full topology/normal/curvature/test metrics are measured for finalists in the benchmark, not for every evolved candidate. GPU search-time cost is a calibrated surrogate (actual Vulkan anchor measurements); actual Vulkan execution is measured for finalist subsets and promotion checks, not every search candidate. Type guarantees are structural contracts and empirical checks, not formal proofs of zero-set/distance/topology preservation for arbitrary inputs. Hypotheses are generated from limited benchmark/archive statistics and priority scores are heuristic expected-information-gain/cost estimates. Neural proposals are an offline NumPy MLP trained on finite pilot evaluations; no neural weights or inference exist in serialized algorithms or production runtime. Production promotion is deliberately blocked: all candidates require explicit human review; automated checks alone never promote or modify production codecs/.sdfc assets. Single-machine timings vary with load; multi-algorithm comparisons use identical test splits/metrics and complete serialized containers.

Code/results: [`tools/report_prototypes/geometry_evolution/`](../tools/report_prototypes/geometry_evolution/) · [`assets/prototypes/geometry_evolution_results.json`](../assets/prototypes/geometry_evolution_results.json)

## MCGR — Matched-Cost GPU Rendering Benchmark

- **Report source:** [`matched_gpu_rendering_benchmark.tex`](report/matched_gpu_rendering_benchmark.tex)
- **Algorithm:** Isolated matched-cost Vulkan rendering harness: hardware triangle-mesh rasterizer versus compute SDF ray-marchers (manual storage-buffer trilinear, hardware 3D-texture F16 trilinear, analytic torus) under identical camera and legacy shading.
- **Status:** measured isolated benchmark prototype
- **Method:** Matched-cost GPU rendering audit and benchmark design comparing original triangle meshes to uncompressed and executable SDF representations with actual Vulkan hardware timestamps, memory/upload accounting, image quality and RADV shader statistics.
- Isolated matched protocol uses identical simplified legacy diagnostic shading for both mesh and SDF; production codec times from comparison.json are separate context with Material Lab shading.
- Hardware mesh rasterization wins on the 69,674-triangle rabbit at 640x480 and 1280x720, while hardware-texture SDF execution is close and 5.77x faster than manual storage-buffer trilinear evaluation.
- Analytic SDF execution is 5.45x faster than the 1,048,576-triangle torus mesh at 640x480 with 32 B parameters versus 18,892,812 B position+index storage; measured crossover is about 118k triangles at 640x480.
- The software/execution representation matters more than persistent file size: production generic codecs span 4-3631 ms while specialized hardware-texture SDF runs in 0.105 ms for the same dense grid.
- Full Material Lab PBR matched mesh rasterization and full 640x480 shaded execution of Prompt 16 evolved typed graphs remain unmeasured gaps.
- No production codec, shader, runtime or .sdfc asset was modified; production inventory unchanged.

| Metric | Value |
|---|---:|
| Rabbit mesh vertices / triangles | 35952 / 69674 |
| Rabbit mesh raster 640x480 (ms) | 0.0828 |
| Rabbit SDF buffer F32 640x480 (ms) | 0.6077 |
| Rabbit SDF texture F16 640x480 (ms) | 0.1054 |
| Texture vs buffer speedup | 5.77x |
| Texture SDF vs mesh time ratio | 1.27x |
| Rabbit OBJ file bytes | 2,408,417 B (2.30 MiB) |
| Rabbit GPU mesh buffers | 1,698,936 B (1.62 MiB) |
| Rabbit dense FP32 grid | 8,388,608 B (8.00 MiB) |
| Rabbit F16 execution texture | 4,194,304 B (4.00 MiB) |
| Rabbit texture upload / prep (ms) | 5.9627 |
| Rabbit mesh vs texture PSNR / IoU | 34.48 dB / 0.9982 |
| Rabbit buffer vs texture PSNR | 55.56 dB |
| Torus 1.05M-triangle mesh raster 640x480 (ms) | 0.4115 |
| Torus analytic SDF 640x480 (ms) | 0.0756 |
| Torus SDF vs mesh speedup | 5.45x |
| Torus 1.05M mesh storage (positions+indices) | 18,892,812 B (18.02 MiB) |
| Analytic torus parameters | 32 B |
| Torus 1M mesh vs analytic PSNR / IoU | 46.08 dB / 0.9990 |
| Torus mesh/SDF crossover at 320 / 640 / 1280 px | 22k / 118k / 200k tris |
| Torus 1.05M mesh upload prep (ms) | 27.34 |
| RADV VGPRs texture / buffer / analytic | 32 / 48 / 24 |
| Production inventory unchanged | true |

![Production codec frontier and isolated matched-rendering points.](report/figures/prototypes/matched_rendering_frontier.png)

*Production codec frontier and isolated matched-rendering points.*

![Rabbit matched GPU timings across cameras and resolutions.](report/figures/prototypes/matched_rendering_rabbit_cameras.png)

*Rabbit matched GPU timings across cameras and resolutions.*

![Torus analytic SDF versus mesh raster triangle scaling and image agreement.](report/figures/prototypes/matched_rendering_torus_scaling.png)

*Torus analytic SDF versus mesh raster triangle scaling and image agreement.*

![Matched image comparison: rabbit mesh vs SDF texture and torus mesh vs analytic SDF, with 4x difference maps.](report/figures/prototypes/matched_rendering_quality.png)

*Matched image comparison: rabbit mesh vs SDF texture and torus mesh vs analytic SDF, with 4x difference maps.*

![Three-layer architecture and measured decision evidence.](report/figures/prototypes/matched_rendering_architecture.png)

*Three-layer architecture and measured decision evidence.*

**Limitations / scope:** Isolated benchmark uses identical simplified legacy diagnostic shading for mesh and SDF; full Material Lab PBR shading is not yet implemented in the mesh rasterizer, so production codec timings (from comparison.json) are context only and not directly time-comparable. RADV hardware counters for bandwidth/cache/occupancy/divergence are not exposed; RADV compiler register/code-size stats are captured instead. Torus analytic SDF is exact for the generated torus family; rabbit dense SDF uses the committed 128^3 FLDD grid and is not an exact analytical distance field. Resolution/camera timings are best-of-batches on one integrated AMD RADV GPU under shared-machine load; absolute sub-0.5 ms values have measurement noise (3-run medians and 5 batches used). Evolved Prompt 16 typed-graph candidates are not yet compiled into full 640x480 shaded shaders; only surrogate GPU costs and earlier 48x36 scalar/march checks exist. Mesh rasterization uses no culling and no shadows; this is a controlled baseline, not a production rasterizer.

Code/results: [`tools/report_prototypes/matched_rendering/`](../tools/report_prototypes/matched_rendering/) · [`assets/prototypes/matched_rendering_results.json`](../assets/prototypes/matched_rendering_results.json)

