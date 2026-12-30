# Procedural aircraft benchmark (Prompt 07)

This directory contains an **original, deterministic, licence-free** generic
twin-engine swept-wing aircraft design used by the multi-resolution SDF
research prototype. No proprietary or external aircraft model is used.

- Generator source: `tools/report_prototypes/multiresolution/aircraft_generator.py`
- Reproduce geometry: `python3 tools/report_prototypes/multiresolution/aircraft_generator.py`
- Shared design parameters: `aircraft_specs.json`
- Per-level parameters and mesh statistics: `aircraft_{low,medium,high}.json`
- Generated watertight triangle meshes: `aircraft_{low,medium,high}.obj`

The aircraft is defined analytically as an ordered CSG field of primitive
parts on the normalised box `[-0.72,0.72]^3` (nose +x, span ±y, up +z):
fuselage capsule, nose and tail ellipsoids, swept rounded-box wings,
horizontal/vertical stabilizers, cockpit canopy, engine nacelles and pylons.
The high-detail level adds wingtip pods and winglets, inlet recesses and lips,
exhausts, control-surface gaps, dorsal antenna, nose probe, and an intentionally
disconnected external sensor pod (two components in the extracted mesh).

Mesh extraction uses a standard Kuhn 6-tetrahedron marching-tetrahedra
decomposition with globally shared edge keys on deterministic uniform grids:

| level | parts | grid | vertices | triangles | components | watertight |
|---|---:|---|---:|---:|---:|---|
| low | 8 | 36×28×28 | 2,066 | 4,128 | 1 | yes |
| medium | 13 | 48×36×36 | 4,244 | 8,484 | 1 | yes |
| high | 34 | 64×48×44 | 7,860 | 15,748 | 2 | yes |

Meshes are independent of the compression algorithms; the analytic CSG field is
the reference for field/normal validation and the extracted mesh is the
benchmark reference geometry. Mesh parameters are fixed in source and JSON;
regeneration is byte-deterministic.
