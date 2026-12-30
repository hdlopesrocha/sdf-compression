import { kb, fixed, integer } from '../utils/format.js'

export function buildExtraFacts(a) {
  if (!a) return []
  const facts = []
  const add = (label, value) => {
    if (value !== undefined && value !== null && value !== '') facts.push({ label, value })
  }
  if (a.name === 'symbol') {
    add('Dictionary', `${a.symbolBlockSymbols + a.symbolCosineSymbols} symbols (${a.symbolBlockSymbols} block + ${a.symbolCosineSymbols} cosine)`)
    add('Dictionary refs', `${integer(a.symbolBlockNodes + a.symbolCosineNodes)} nodes`)
    add('Residual layers', `${integer(a.symbolResidualNodes)} nodes`)
    add('Local fallbacks', `${integer(a.symbolFallbackBlockNodes + a.symbolFallbackPolyNodes)}`)
    add('Entropy', `${fixed(a.symbolEntropyBits, 2)} bits/node`)
    add('Global pass', `${a.symbolOptimizationStatus} · pruned ${a.symbolPrunedSymbols}`)
  } else if (a.name === 'recursive') {
    add('Quantization', `${a.recursiveQuantBits}-bit`)
    add('Coefficients', integer(a.recursiveCoeffCount))
    add('Model mix', `${integer(a.recursiveConstantNodes)} const · ${integer(a.recursiveLinearNodes)} linear · ${integer(a.recursiveQuadraticNodes)} quad · ${integer(a.recursiveSpectralNodes)} spectral`)
    add('Nodes', integer(a.codecBlockCount))
  } else if (a.name === 'self_optimizing') {
    add('Coefficients', integer(a.selfOptCoeffCount))
    add('Candidates', `${integer(a.selfOptCandidateEvaluations)} evals · ${integer(a.selfOptParetoFrontierTotal)} Pareto`)
    add('Selected mix', `${integer(a.selfOptQuadraticNodes)} quad · ${integer(a.selfOptWaveletNodes)} wavelet · ${integer(a.selfOptSpectralNodes)} spectral`)
    add('Global pass', `${a.selfOptGlobalStatus}`)
    add('Certified nodes', integer(a.selfOptBoundCertifiedNodes))
  } else if (a.name === 'hybrid') {
    add('Octree nodes', integer(a.octreeNodeCount))
    add('Leaves', integer(a.octreeLeafCount))
    add('Expression bytes', `${kb(a.expressionBytes)} KB`)
    add('Residual bytes', `${kb(a.residualBytes)} KB`)
    add('Octree + bounds', `${kb(a.octreeBytes)} KB`)
  } else if (a.name === 'predictive') {
    add('Blocks', `${integer(a.codecBlockCount)} × ${a.codecBlockSize}³`)
    add('Quantization', `${a.codecQuantBits}-bit`)
    add('Layers', a.codecLayerCount)
    add('RLE blocks', integer(a.rleBlocks))
    add('Runtime', a.codecRuntimeMode)
  } else if (a.name === 'block_transform') {
    add('Blocks', `${integer(a.codecBlockCount)} × ${a.codecBlockSize}³`)
    add('Transform', a.codecTransform?.toUpperCase())
    add('Quantization', `${a.codecQuantBits}-bit`)
    add('Layers', a.codecLayerCount)
    add('Runtime', a.codecRuntimeMode)
  } else if (a.name === 'gpu_texture') {
    add('Format', a.codecTextureFormat?.toUpperCase())
    add('Blocks', `${integer(a.codecBlockCount)} × ${a.codecBlockSize}×${a.codecBlockSize}`)
    add('BC4 UNORM / SNORM', `${a.bc4UnormSupported ? 'supported' : 'no'} / ${a.bc4SnormSupported ? 'supported' : 'no'}`)
    add('Runtime', a.codecRuntimeMode)
  } else if (a.name === 'lifting_wavelet') {
    add('Blocks', `${integer(a.codecBlockCount)} × ${a.codecBlockSize}³`)
    add('Wavelet', a.codecWavelet?.toUpperCase())
    add('Boundary', a.codecBoundaryMode)
    add('Quantization', `${a.codecQuantBits}-bit`)
    add('Layers', a.codecLayerCount)
  } else if (a.name === 'tensor_train') {
    add('Blocks', `${integer(a.codecBlockCount)} × ${a.codecBlockSize}³`)
    add('Max rank', a.codecMaxRank)
    add('Quantization', `${a.codecQuantBits}-bit`)
    add('Layers', a.codecLayerCount)
    add('Runtime', a.codecRuntimeMode)
  } else if (a.name === 'neural_evolutionary') {
    add('Model', `${a.neuralModelSource === 1 ? 'trainer NEVS' : 'built-in C++'} · ${a.neuralModelFormat}`)
    add('Nodes', `${integer(a.neuralNodeCount)} (${integer(a.neuralLeafNodes)} leaves · depth ${a.neuralMaxDepth})`)
    add('Instructions', `${integer(a.neuralInstructionCount)} · ${integer(a.neuralPrimitiveCount)} primitives`)
    add('Dictionary', `${integer(a.neuralDictionaryEntries)} entries · ${integer(a.neuralDictionaryRefs)} refs`)
    add('Evolution', `${a.neuralGenerationCount} gens · pop ${a.neuralPopulationSize} · ${integer(a.neuralCandidateCount)} candidates`)
    add('Pareto', `${a.neuralParetoCount} solutions · selected ${a.neuralSelection}`)
    add('Guidance ablation', `Δ ${fixed(a.neuralGuidanceDelta, 3)}`)
    add('Trainer time', `${fixed(a.neuralTrainingTimeSec, 1)} s`)
    add('Params', `${a.neuralQuantBits}-bit`)
  } else if (a.name === 'adaptive') {
    add('Regions', `${integer(a.adaptiveRegions)} (${integer(a.adaptiveLeaves)} leaves · ${integer(a.adaptiveSubdivided)} internal)`)
    add('Selected codecs', `${a.adaptiveCodecUsage.hybrid} hybrid · ${a.adaptiveCodecUsage.recursive} recursive · ${a.adaptiveCodecUsage.predictive} predictive · ${a.adaptiveCodecUsage.gpu_texture} BC4 · ${a.adaptiveCodecUsage.lifting_wavelet || 0} lifting`)
    if (a.adaptiveVersion >= 2) {
      add('Version / mode', `FLDD type 13 v${a.adaptiveVersion} · mode ${a.adaptiveMode}`)
      add('Calibration', `${a.adaptiveCalibrationSource || 'fallback'} · held-out R² ${fixed(a.adaptiveCalibrationR2, 4)} · MAE ${fixed(a.adaptiveCalibrationMAE, 4)} ns`)
      add('Objectives', `${a.adaptiveObjectiveCount || 10}-objective Pareto · ${integer(a.adaptiveLocalFrontierTotal || 0)} local frontier · ${integer(a.adaptiveGlobalStates || 0)} global states (beam ${a.adaptiveGlobalBeamWidth || 0})`)
      add('Grouping', `${integer(a.adaptiveGroupingPages || 0)} pages · ${a.adaptiveGroupingFamilies || 0} families · ${integer(a.adaptiveGroupingPaddingWords || 0)} pad words`)
      add('Hot / cold runtime', `${kb(a.adaptiveHotRuntimeBytes || 0)} KB / ${kb(a.adaptiveColdRuntimeBytes || 0)} KB`)
      add('Safety leaves', `C1 ${integer(a.adaptiveC1Leaves || 0)} · grad ${integer(a.adaptiveGradientSafeLeaves || 0)} · topo ${integer(a.adaptiveTopologySafeLeaves || 0)} · quant ${integer(a.adaptiveQuantSafeLeaves || 0)} · fallback ${integer(a.adaptiveConservativeFallbacks || 0)}`)
      add('LOD schedule', `${a.adaptiveLodSchedule || '—'} · mean max error ${fixed(a.adaptiveMeanLodError || 0, 5)}`)
    }
    add('Candidates', `${integer(a.adaptiveCandidateCount)} · ${integer(a.adaptiveParetoTotal)} local Pareto`)
    add('Fallbacks', `${a.adaptiveFallbackRegions} · ${a.adaptiveOptimizationStatus || a.adaptiveStatus}`)
    add('Certified near', `${fixed(a.boundNear, 5)} vs empirical ${fixed(a.boundNearEmpirical, 5)}`)
  } else if (a.name === 'xdf') {
    add('Cells', `${integer(a.xdfCells)} (${integer(a.xdfInternalCells)} internal · ${integer(a.xdfLeafCells)} leaves)`)
    add('Morton pages', `${integer(a.xdfPages)} · 64 cells/page`)
    add('Active coefficients', `${integer(a.xdfCoeffCount)} in ${integer(a.xdfCoeffWords)} pool words`)
    add('Quantization', `${a.xdfQuantBits}-bit page-shared`)
    add('Certified outside / inside', `${integer(a.xdfClassifiedOutside)} / ${integer(a.xdfClassifiedInside)} leaves`)
    add('Certified near', `${fixed(a.boundNear, 5)} vs empirical ${fixed(a.boundNearEmpirical, 5)}`)
    add('Hot paged payload', `${kb(a.xdfHotPayloadBytes)} KB · ${fixed(a.xdfHotPayloadBytes / Math.max(a.xdfCells, 1), 1)} B/cell`)
    add('Cold octree metadata', `${kb(a.xdfColdMetadataBytes)} KB`)
    add('Field / node visits', `${fixed(a.fieldEvalsPerPixel, 2)} / ${fixed(a.xdfNodeVisitsPerPixel, 2)} per px`)
  } else if (a.name === 'wavelet') {
    add('Detail cells', integer(a.keptDetailCells))
    add('Threshold', a.waveletThreshold)
    add('Bound kind', a.boundKind)
  } else if (a.name === 'narrowband') {
    add('Kept bricks', integer(a.keptBricks))
    add('Band width', a.bandWidth)
    add('Bound kind', a.boundKind)
  } else if (a.name === 'neural_lod_mimic' || a.name === 'neural_lod_mimic_normal' || a.name === 'neural_lod_mimic_lipschitz' || a.name === 'neural_lod_mimic_lipschitz_interp' || a.name === 'neural_evolutionary_lod_mimic' || a.name === 'neural_evolutionary_mixed_lod_mimic' || a.name === 'neural_evolutionary_skeleton_lod_mimic') {
    const m = a.neuralLodMimic || {}
    const sk = m.skeletonSummary || a.skeletonSummary || {}
    if (m.evolutionaryNlmMode) {
      add('Base model', m.evolutionarySkeletonNlmMode
        ? `Neural evolutionary octree warm start + rabbit-skeleton-anchored LOD-0 root (${sk.joint_count ?? 69} joints · ${sk.bone_count ?? 68} bones · ${sk.vertebra_count ?? 19}-vertebra spine · ${sk.rib_pair_count ?? 5} rib pairs · 25 bone-anchored shapes) · ${integer(a.neuralNodeCount)} nodes · ${integer(a.neuralPrimitiveCount)} root primitives · ${integer(a.neuralInstructionCount)} instructions`
        : m.evolutionaryMixedNlmMode
        ? `Neural evolutionary octree warm start + mixed-shape LOD-0 root (all 9 basic SDF types · scale + rotation) · ${integer(a.neuralNodeCount)} nodes · ${integer(a.neuralPrimitiveCount)} root primitives · ${integer(a.neuralInstructionCount)} instructions`
        : `Neural evolutionary octree warm start + NLM multi-ellipsoid root distillation · ${integer(a.neuralNodeCount)} nodes · ${integer(a.neuralPrimitiveCount)} root primitives · ${integer(a.neuralInstructionCount)} instructions`)
      if (m.evolutionarySkeletonNlmMode) {
        const counts = m.rootPrimitiveTypeCounts || {}
        const types = m.rootPrimitiveTypes || []
        const rf = m.rootFit || {}
        add('Rabbit skeleton', `${sk.joint_count ?? 69} joints · ${sk.bone_count ?? 68} bones · ${sk.vertebra_count ?? 19} vertebrae (3 sacral, 5 lumbar, 7 thoracic, 4 cervical) · ${sk.rib_pair_count ?? 5} rib pairs · skull/jaw/snout · two 3-joint ears · forelimbs/rotated head, shoulder/elbow/wrist · hindlimbs/hip/knee/hock · tail`)
        add('Skeleton shapes', `${types.length} anchored shapes around bones · ${Object.entries(counts).map(([k, v]) => `${v} ${k.replace('_', ' ')}`).join(' · ')}${rf.mean_anchor_deviation != null ? ` · mean anchor offset ${fixed(rf.mean_anchor_deviation, 4)} (max ${fixed(rf.max_anchor_deviation, 4)} ≤ ${fixed(rf.max_anchor_offset ?? 0.12, 2)})` : ''}`)
        add('Scale + rotation', `non-uniform scale and quaternion rotation optimized per primitive${rf.nonuniform_scale_primitives != null ? ` (${rf.nonuniform_scale_primitives} non-unit scales · ${rf.rotated_primitives} rotated)` : ''}${rf.k != null ? ` · ${fixed(rf.k, 4)} smooth-union radius · ${integer(rf.opt_iters)} iterations` : ''}`)
        add('Skeleton overlay', 'skeleton.json + skeleton.overlay · color-coded bones/joints projected onto renders and embedded in Basic + Glass 8+8 MP4 videos (--skeleton-overlay)')
      } else if (m.evolutionaryMixedNlmMode) {
        const counts = m.rootPrimitiveTypeCounts || {}
        const types = m.rootPrimitiveTypes || []
        add('Root shapes', `${types.length} primitives · ${Object.entries(counts).map(([k, v]) => `${v} ${k.replace('_', ' ')}`).join(' · ')}`)
        add('Scale + rotation', `non-uniform scale and quaternion rotation optimized on every primitive${m.rootFit?.nonuniform_scale_primitives != null ? ` (${m.rootFit.nonuniform_scale_primitives} non-unit scales · ${m.rootFit.rotated_primitives} rotated)` : ''}`)
      }
      add('NLM techniques', 'normal-aware per-LOD students · 1-Lipschitz/eikonal + unit-normal penalties · coupled adjacent-LOD fine-tuning · conservative 1-Lipschitz root · smoothstep blending (delta 0.08) · six-pass endpoint/interpolation refit · audited descriptor lip')
    }
    add('LOD students', `${m.studentLods?.length ?? 6} neural students · ${m.studentEpochs ?? (m.normalAware ? 200 : 60)} epochs · hidden ${m.studentHidden ?? 32}${m.normalAware ? ' · normal head' : ''}`)
    add('Student RMS', `${fixed(m.studentAverageSurfaceRms, 5)} average surface RMS`)
    if (m.normalAware) add('Student normal', `${fixed(m.studentAverageNormalDeg, 2)}° mean normal head error`)
    if (m.normalAware) add('Normal refit', `${m.normalRefit?.fitted ?? 0} leaves fitted · ${m.normalRefit?.rejected ?? 0} rejected · w ${fixed(m.normalRefit?.gradient_weight ?? m.normalLossWeight, 2)}`)
    if (m.lipschitzMode) {
      add('Lipschitz objective', `student hinge weight ${fixed(m.lipschitz?.lossWeight, 2)} · eikonal ${fixed(m.lipschitz?.eikonalWeight, 2)} · normal-unit ${fixed(m.lipschitz?.normalUnitWeight, 2)}`)
      add('Root projection', m.evolutionarySkeletonNlmMode
        ? `${m.lipschitzRootProjection?.flagged ?? 0} conservative 1-Lipschitz ellipsoids + ${25 - (m.lipschitzRootProjection?.flagged ?? 0)} exact 1-Lipschitz skeleton-anchored primitives · grad max ${fixed(m.lipschitzRootProjection?.root_gradient?.grad_norm_max, 4)}`
        : m.evolutionaryMixedNlmMode
        ? `${m.lipschitzRootProjection?.flagged ?? 0} conservative 1-Lipschitz ellipsoids + 1-Lipschitz basic primitives · grad max ${fixed(m.lipschitzRootProjection?.root_gradient?.grad_norm_max, 4)}`
        : `${m.lipschitzRootProjection?.flagged ?? 0} conservative 1-Lipschitz ellipsoids · grad max ${fixed(m.lipschitzRootProjection?.root_gradient?.grad_norm_max, 4)}`)
      add('Lipschitz refit', `${m.lipschitzRefit?.fitted ?? 0} internal/leaf nodes · cap ${fixed(m.lipschitzRefit?.lipschitz_cap ?? 1.0, 2)} · residual scale ${fixed(m.lipschitzResidualScale ?? 1.0, 2)}`)
      add('Blending', `${m.lipschitzLinearBlend ? 'linear' : 'smoothstep'} octree blend · δ ${fixed(m.lipschitzBlendDelta, 2)}`)
      add('Gradient audit', `max ${fixed(m.lipschitzFinestGradMax, 3)} · p99 ${fixed(m.lipschitzFinestGradP99, 3)} · >1.05 ${(100 * (m.lipschitzViolationFraction ?? 0)).toFixed(2)}%`)
      add('Exported lip bound', `${fixed(m.lipschitzDescriptorLip ?? 1.0, 3)} (descriptor step divisor)`)
    }
    if (m.interpolationMode) {
      const imeta = m.interpolation || {}
      const im = m.interpolationMetrics || m.interpolation || {}
      const stu = imeta.studentMetrics || {}
      add('Interpolation objective', `student blend w ${fixed(imeta.studentWeight, 2)} · ${imeta.studentEpochs ?? 0} epochs · refit w ${fixed(imeta.refitWeight, 2)} · endpoint w ${fixed(imeta.endpointWeight, 2)} · ${imeta.refitPasses ?? 1} passes`)
      if (stu.before && stu.after) {
        add('Student interpolation', `${fixed(stu.before.mean_surface_rms, 5)} → ${fixed(stu.after.mean_surface_rms, 5)} mean surface RMS · ${fixed(stu.before.mean_sdf_rms, 5)} → ${fixed(stu.after.mean_sdf_rms, 5)} SDF RMS`)
      }
      add('Interpolation validation', `${fixed(imeta.meanSurfaceRmsBefore, 6)} → ${fixed(imeta.meanSurfaceRmsAfter, 6)} surface RMS · ${fixed(imeta.meanSdfRmsBefore, 6)} → ${fixed(imeta.meanSdfRmsAfter, 6)} SDF RMS`)
      const ilip = imeta.lipschitzAudit || {}
      if (Object.keys(ilip).length) {
        add('Interpolation lip audit', `max ${fixed(ilip.grad_norm_max, 3)} · p99 ${fixed(ilip.grad_norm_p99, 3)} · >1.05 ${(100 * (ilip.lipschitz_violation_frac ?? 0)).toFixed(2)}%`)
      }
      if (Array.isArray(im.pairs) && im.pairs.length) {
        add('Adjacent LOD pairs', `${im.pairs.length} pairs × ${(im.alphas || imeta.evalAlphas || []).length} α samples · mean surface RMS ${fixed(im.mean_surface_rms ?? imeta.meanSurfaceRmsAfter, 6)}`)
      }
    }
    add('Warm start', m.warmStart || '—')
    if (m.baseModel) add('Warm-start base', m.baseModel)
    const cuts = (a.perLod || []).map((p) => p.depthCutoff).filter((d) => Number.isFinite(d) && d >= 0)
    add('LOD cutoffs', cuts.length ? cuts.join(', ') : (a.perLod || []).map((p) => p.lod).join(', '))
    add('Runtime', m.runtimeNote || 'analytical FLDD type-14 only')
  }
  if (a.animation) {
    const anim = a.animation
    const basic = anim.materials?.basic ?? { videoKB: anim.videoKB }
    const glass = anim.materials?.glass
    const clip = Number(anim.durationSec).toFixed(1)
    const glassPart = glass ? ` · Glass ${Number(glass.videoKB).toFixed(1)} KB` : ''
    add('LOD animation', anim.singleLod
      ? `static 1 s MP4 · Basic ${Number(basic.videoKB ?? 0).toFixed(1)} KB${glassPart} · 480×360 @ ${anim.fps} fps`
      : `${anim.lods} LODs · ${anim.transitionSegments} × ${Number(anim.transitionSec).toFixed(2)} s linear field blends · ping-pong ${clip} s MP4 · Basic ${Number(basic.videoKB ?? 0).toFixed(1)} KB${glassPart}`)
    add('Video default', 'Basic / Glass 8+8 per material · click a LOD to pause frame · click Play loop to resume')
  }
  if (!facts.length && a.storedFieldBytes !== a.runtimeFieldBytes) {
    add('Stored field', `${kb(a.storedFieldBytes)} KB`)
    add('Runtime field', `${kb(a.runtimeFieldBytes)} KB`)
  } else if (facts.length && a.storedFieldBytes !== a.runtimeFieldBytes) {
    add('Stored / runtime field', `${kb(a.storedFieldBytes)} / ${kb(a.runtimeFieldBytes)} KB`)
  }
  return facts
}

export function algorithmCaution(a) {
  if (!a) return ''
  switch (a.name) {
    case 'neural_evolutionary':
      return 'The neural network, classifiers, ensembles and adaptive optimizer are training-time only: the exported artifact stores compact analytical expressions and local quadratic residuals (no per-ray neural inference). Current training balances solid interior/exterior volume with surface fitting (35% volume weight, sign-margin loss, weighted sign-guarded refinement and volume/sign metrics) so surface-only shells do not create holes or phantom solids; multi-generation evolution evaluates offspring before selection, preserves accuracy/parsimony/balanced champion elites, adds lower-error and fewer-shape challengers each generation and records monotonic best-so-far history; the committed rabbit artifact predates sampler v3 and meets measured geometry/normal thresholds, while certified leaf bounds stay loose (conservative refinement target NOT met) and topology component counting differs on some LODs while IoU stays above 0.98.'
    case 'neural_lod_mimic':
      return 'The per-LOD neural students are training-time teachers only: the exported 345.1 KB artifact is an analytical FLDD type-14 hierarchy (4 primitives, 2,049 nodes, 6 LODs) with no per-ray neural inference. It reaches 0.00170 surface RMS and 0.00752 max error with 10.92° mean normal error, IoU 0.9860 and thresholds satisfied; standalone CPU validation is used for its committed metrics. The rabbit artifact warm-starts its octree from the EHSC analytical prior while retraining the neural LOD students and revalidating every LOD; certified bounds remain empirical/local.'
    case 'neural_lod_mimic_normal':
      return 'Normal-aware Neural LOD Mimic adds an auxiliary surface-normal head to every per-LOD neural student and refits leaf quadratic residuals with value-plus-normal-gradient constraints against 60,000 exact surface samples and 30,000 near-surface probes. The exported 345.1 KB FLDD type-14 hierarchy keeps the same 2,049 nodes and 6 LODs with no per-ray neural inference, improving surface RMS from 0.00170 to 0.001486, max error from 0.00752 to 0.008984, normal error from 11.40° to 9.79° and IoU to 0.9884 while thresholds remain satisfied; standalone CPU validation is used for its committed metrics and certified bounds remain empirical/local.'
    case 'neural_lod_mimic_lipschitz':
      return 'Lipschitz-constrained Neural LOD Mimic adds analytic 1-Lipschitz/eikonal input-gradient penalties to the normal-aware per-LOD students, projects the LOD-0 primitive root to conservative 1-Lipschitz ellipsoid bounds, and refits every internal/leaf quadratic residual with value + normal-gradient + 1-Lipschitz hinge constraints on dense surface, near-surface and per-node lattice probes. Residuals are safety-scaled, octree blending uses linear weights, and the exported FLDD type-14 descriptor carries an audited conservative Lipschitz bound so sphere tracing never overshoots. The block gradient cap and eikonal/normal objectives are enforced at every training/refit sample; the reported empirical blended gradient audit (max, p99, violation fraction) and descriptor bound are stored in the asset metadata with standalone CPU validation; runtime performs no neural inference.'
    case 'neural_lod_mimic_lipschitz_interp':
      return 'Interpolation-aware Neural LOD Mimic extends the Lipschitz-constrained mode with an interpolation-optimized six-LOD cutoff schedule (0/2/3/4/5/6), smoothstep C1 spatial octree blending, a coupled adjacent-LOD linear interpolation blend loss during student fine-tuning and four-pass endpoint/interpolation residual refits; all are training-time only. The runtime keeps executing the same analytical FLDD type-14 hierarchy with exact linear temporal field blending between adjacent LODs and no per-ray neural inference. The strict 1-Lipschitz/eikonal constraint is enforced on the individual analytical residual blocks and conservative ellipsoid root (analytic non-blended gradient max 1.0020), while the runtime descriptor lip (2.6315) conservatively covers the audited blended endpoint and interpolated-field gradients so sphere tracing never overshoots; empirical blended audit values and per-pair continuous interpolation metrics are stored in the model/asset metadata with standalone CPU validation.'
    case 'neural_evolutionary_lod_mimic':
      return 'Neural evolutionary + NLM warm-starts the committed evolved octree hierarchy (2,801 nodes, depth 5, 6 LODs at cutoffs 0–5) and distills an NLM multi-ellipsoid LOD-0 root over it (8 conservative 1-Lipschitz ellipsoids, all flagged with the fold-Lipschitz flag; root audit gradient max 0.9985, p99 0.9309, violation fraction 0). It applies all Neural LOD Mimic techniques: six four-output per-LOD students with normal heads, analytic 1-Lipschitz/eikonal and unit-normal penalties trained 300 epochs, 120 epochs of coupled adjacent-LOD interpolation fine-tuning (student mean interp surface RMS 0.039445→0.037547), smoothstep C1 spatial blending at blend delta 0.08 (temporal LOD blending stays linear), and six-pass endpoint/interpolation residual refits over 2,800 nodes with value + normal-gradient + 1-Lipschitz hinge constraints on 90,000 surface, 45,000 near-surface and 42,000 lattice/domain probes (16,793 fits, 7 rejects; analytic non-blended gradient max 1.0020, p99 0.9978, 0% >1.05 over 178,400 samples). All computation is training-time; runtime executes only analytical FLDD type-14 instructions with no per-ray neural inference. The exported hierarchical FLDD type-14 asset (472.1 KB core, 17.35× vs grid, 8 conservative root primitives, 2,815 instructions) reaches dense-surface validation 0.001200 surface RMS, 0.007047 max, 9.22° normal mean, IoU 0.9889 and thin recall 0.958 with thresholds satisfied; continuous interpolation mean surface RMS improves 0.094379→0.009563 before→after refit (vs evolved baseline 0.025506→0.009563 surface and 0.029240→0.022883 SDF). Endpoint blended audit max is 6.6816 at LOD 2 (finest 3.9879) and interpolated audit max 5.5961 (p99 2.0795); the exported conservative descriptor lip is 6.8820, covering endpoints and interpolated fields so sphere tracing remains bounded by d/lip. Standalone CPU validation is used for the committed metrics.'
    case 'neural_evolutionary_mixed_lod_mimic':
      return 'Neural evolutionary + mixed-shape NLM warm-starts the committed evolved octree hierarchy (2,801 nodes, depth 5, 6 LODs at cutoffs 0–5) and replaces the LOD-0 root with a mixed-shape analytical expression using all nine basic SDF primitive types — 3 ellipsoids, 2 spheres, 3 rounded boxes, 2 boxes, 2 capsules, 1 cylinder, 2 cones, 1 torus and 1 smooth-subtracted plane (17 primitives; 17 non-uniform scales and 16 rotated quaternions; 20,000 deterministic hill-climb iterations, k 0.0576, loss 2.827e-4) — optimizing centers, quaternion rotations, non-uniform scales, shape dimensions, amplitudes and biases. The mixed root is projected conservatively (3 ellipsoids flagged with the fold-Lipschitz flag; the 14 other exact basic primitives are scaled by min(scale), giving a root gradient audit max 1.0000, p99 1.0000, violation fraction 0) and then the evolved octree undergoes all Neural LOD Mimic techniques: six four-output per-LOD students with normal heads, analytic 1-Lipschitz/eikonal and unit-normal penalties trained 300 epochs, 120 epochs of coupled adjacent-LOD interpolation fine-tuning (student interp surface RMS 0.039445→0.037547), smoothstep C1 spatial blending at blend delta 0.08 (temporal LOD blending stays linear), and six-pass endpoint/interpolation residual refits over 2,800 nodes with value + normal-gradient + 1-Lipschitz hinge constraints on 90,000 surface, 45,000 near-surface and 42,000 lattice/domain probes (2,796/2,798/2,799/2,799/2,799/2,799 fitted; 4/2/1/1/1/1 rejected; 16,790 fits, 10 rejects; 447.1 s). The post-refit non-blended analytic audit has gradient max 1.6779, p99 0.9984, violation fraction 0.0003 over 178,400 samples; the endpoint blended audit max is 4.0588 at LOD 4/5 (finest 4.0588) and interpolated-field audit max is 4.0588 (p99 1.6016, >1.05 fraction 9.82%), covered by conservative descriptor lip 4.1806. Dense-surface validation reaches 0.001444 surface RMS, 0.009850 max, 0.001036 mean, 10.60° normal mean, grad dev 0.1197, IoU 0.9878, thin recall 0.986, SDF RMS 0.003443 / max 0.029453, thresholds satisfied; per-LOD surface RMS is 0.010257/0.010499/0.007876/0.004200/0.002050/0.001444 (coarse LODs improve over Nevo + NLM; LOD 1 is slightly above LOD 0 rather than strictly monotone) with normal 23.84°/23.90°/23.07°/22.44°/16.94°/10.60° and IoU 0.8875/0.8921/0.9163/0.9583/0.9837/0.9878. Continuous interpolation mean surface RMS improves 0.091667→0.007069 before→after refit (−92.3%) and mean SDF RMS 0.095762→0.011358 (−88.1%); versus the pure evolved baseline (0.025506 surface, 0.029240 SDF) final surface RMS is −72.3% and SDF RMS −61.2%; per-pair after-refit surface RMS is 0.011645/0.010215/0.006949/0.004084/0.002451. The 17-primitive mixed root is heavier per step: fresh basic ray times are 597.37/879.66/1299.48/1919.10/2498.25/2828.03 ms per LOD, 2827.50 ms finest, 1889.84 ms auto-LOD 480×360 (avg LOD 4.28), 2828.04 ms auto 640×480 and 9846.28 ms glass 8+8; 803.23 s CPU training (3.0 s mesh/BVH, 52.0 s students, 212.9 s mixed root fit, 447.1 s six-pass refit, 46.7 s evaluation). All computation is training-time; runtime executes only analytical FLDD type-14 instructions with no per-ray neural inference. Standalone CPU validation is used for the committed metrics.'
    case 'neural_evolutionary_skeleton_lod_mimic':
      return 'Neural evolutionary + rabbit-skeleton NLM warm-starts the committed evolved octree hierarchy (2,801 nodes, depth 5, 6 LODs at cutoffs 0–5), constructs the detailed articulated rabbit skeleton (69 joints, 68 bones, 19-vertebra vertebral column with 3 sacral/5 lumbar/7 thoracic/4 cervical segments, five rib pairs, skull/jaw/snout, two 3-joint ears, forelimbs, hindlimbs and tail, stored head pose rotation [yaw 12°, pitch −6°, roll 4°] and shoulder/elbow/wrist + hip/knee/hock pose quaternions, plus 11 animation rules), and places 25 shapes around skeleton bones using all nine basic SDF primitive types — 4 ellipsoids, 3 rounded boxes, 9 capsules, 1 sphere, 3 cones, 1 cylinder, 2 boxes, 1 torus and 1 smooth-subtracted plane — with 24 non-unit scales and 24 rotated quaternions. A deterministic 12,000-iteration hill climb confines every shape center within a 0.12 bone-anchor radius (25/25 anchored; mean offset 0.0426, max 0.12; k 0.0359, loss 4.369e-3 → 2.467e-4, 69.0 s), then conservative projection flags 4 1-Lipschitz ellipsoids and scales the 21 other exact primitives by min(scale) (root gradient audit max 1.0000, violation fraction 0). The skeleton is serialized as skeleton.json + skeleton.overlay and drawn as a color-coded 69-joint/68-bone/11-rule overlay over basic renders and both Basic and Glass 8+8 MP4 videos. All Neural LOD Mimic techniques then apply: six four-output per-LOD students with normal heads and analytic 1-Lipschitz/eikonal/unit-normal penalties trained 300 epochs, 120 epochs of coupled adjacent-LOD interpolation fine-tuning, smoothstep C1 spatial blending at blend delta 0.08 (temporal LOD blending stays linear), and six-pass endpoint/interpolation residual refits over 2,800 nodes on 90,000 surface, 45,000 near-surface and 42,000 lattice/domain probes (2,797/2,800/2,800/2,800/2,800/2,800 fitted; 3/0/0/0/0/0 rejected; 16,797 fits, 3 rejects; 582.6 s). The post-refit non-blended analytic audit has gradient max 1.0019, p99 0.9992 and violation fraction 0 over 178,400 samples; endpoint blended audit max is 3.5066 at LOD 3 (finest 3.2070, p99 2.0410) and interpolated-field audit max is 3.2070 (p99 1.7011, 9.90% >1.05), covered by conservative descriptor lip 3.6118. Dense-surface validation reaches 0.001318 surface RMS, 0.008707 max, 0.000953 mean, 9.90° normal mean, 0.1245 grad dev, IoU 0.9890, thin recall 0.958 and SDF RMS 0.003763 / max 0.049114, thresholds satisfied; per-LOD surface RMS is 0.010341/0.009794/0.007477/0.004152/0.001917/0.001318, max 0.042944/0.043815/0.036469/0.025180/0.017316/0.008707, normal 22.64°/22.84°/21.33°/19.08°/13.95°/9.90° and IoU 0.9029/0.8984/0.9155/0.9580/0.9852/0.9890 at cutoffs 0–5. Continuous interpolation mean surface RMS improves 0.090009 → 0.007101 before→after refit (−92.1%) and mean SDF RMS 0.093140 → 0.010683 (−88.5%); versus the pure evolved baseline (0.025506 surface, 0.029240 SDF) final surface RMS is −72.2% and SDF RMS −63.5%; per-pair after-refit surface RMS is 0.011621/0.010023/0.007115/0.004221/0.002525. Training takes 815.67 s CPU (2.9 s mesh/BVH, 34.2 s students, 69.1 s skeleton root fit, 582.6 s six-pass refit, 67.5 s evaluation); the 25-primitive skeleton root raises per-step evaluation cost: fresh basic times are 767.20/1153.54/1650.97/2279.72/3256.36/3631.75 ms per LOD, 3632.32 ms finest, 2448.64 ms auto-LOD 480×360 (avg LOD 4.28), 3631.46 ms auto 640×480 and 14805.70 ms glass 8+8 (best of three two-band tiled renders (--tile-bands 2) because the ~13.86 s full frame exceeds the RADV ~10 s per-submission watchdog). Runtime executes only analytical FLDD type-14 instructions with no per-ray neural inference. Standalone CPU validation is used for the committed metrics.'
    case 'analytical':
      return 'Analytical CSG alone fails the measured geometry and normal thresholds (surface max 0.123 vs 0.025 limit, normal mean 42.6° vs 35°) and is reported as UNSATISFIED. It is kept as the LOD 0 base of hybrid.'
    case 'symbol':
      return 'Smallest accurate multi-LOD core, but the slowest ray march measured: multi-family dispatch, conservative Lipschitz-aware stepping and near-hit fallback raise traversal cost. Certified bounds are valid but very loose (0.256 vs ≈0.004 empirical).'
    case 'recursive':
      return 'Certified Lipschitz+covering bounds are valid but intentionally loose (near-surface 0.091 vs ≈0.005 empirical), so the conservative refinement target is reported NOT met while measured thresholds pass.'
    case 'self_optimizing':
      return 'Certified bounds are valid but very conservative (0.090 vs ≈0.010 empirical); candidate fitting and multi-family evaluation make it one of the slower codecs on the shared test GPU.'
    case 'adaptive':
      return 'Adaptive 2.0 calibrates GPU costs with Vulkan timestamps and optimizes 10 objectives over a bounded diverse portfolio and global beam, packing payloads into homogeneous 256-word pages. On the rabbit it builds 3,009 regions (2,633 leaves) with 82,956 candidate evaluations, 79,234 local frontier records, 6 dictionary entries (768 B) and 161 pages; selected models mix 2,202 predictive, 348 hybrid quadratic, 200 BC4, 114 analytical, 126 recursive/XDF-cell, 9 symbol, 8 tensor-train and 1 block-transform regions with 0 fallbacks. Core is 596.4 KB (13.74× vs grid; 353.0/506.8 KB stored/runtime field), surface RMS 0.001735, max 0.009043, normal 8.81°, IoU 0.9826, 5 LODs at cutoffs 0/2/3/4/5, 67.57 ms finest and 177.74 ms glass 8+8. Certified near/far bounds are conservative (0.314/0.413 vs 0.006 empirical), so the conservative refinement target is reported NOT met while measured thresholds are SATISFIED. Prompt 05 adds shared interval/Bernstein/Taylor/quantization certification profiles, 32-byte cold manifests and corrected true covering radius; strict profiles reject unresolved regions explicitly.'
    case 'hybrid':
      return 'Satisfies measured thresholds, while the conservative leaf-bound target is explicitly reported NOT met (0.0233 sampled bound vs 0.004 target). Most of the payload is octree metadata and bounds, not residuals.'
    case 'narrowband':
      return 'Near-surface bricks are clamped to ±0.10; far-field queries rely on the conservative 32³ proxy, which dominates volume SDF error (0.020 RMS) while surface accuracy stays identical to the dense grid.'
    case 'wavelet':
      return 'Sparse multi-level traversal is slower than dense trilinear lookup; 26-neighbour detail-cell dilation removes most boundary artifacts at the cost of extra detail cells.'
    case 'none':
    case 'uniform16':
    case 'deflate16':
      return 'Ratios are measured against the 8,192,000-byte 128³ FP32 grid. The raw OBJ is 2,352 KB, so dense representations can be larger than the source mesh (ratio vs OBJ below 1×).'
    default:
      return ''
  }
}
