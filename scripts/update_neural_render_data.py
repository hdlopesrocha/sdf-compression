#!/usr/bin/env python3
"""Refresh render-dependent benchmark fields for the neural FLDD type-14 codecs.

Reads models/<dir>/render_measurements.json produced by
scripts/probe_lod_mimic_render.py and updates the corresponding entries in
assets/algorithms/comparison.json (render timings, hit rate / step counters,
per-LOD basic render times, octree accounting and estimated traffic).  Glass
fields are preserved; run scripts/measure_glass_experiment.py afterwards (or
before) to refresh those.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMP = ROOT / "assets" / "algorithms" / "comparison.json"

TARGETS = {
    "neural_evolutionary": "models/rabbit_evolved",
    "neural_lod_mimic": "models/rabbit_lod_mimic",
    "neural_lod_mimic_normal": "models/rabbit_lod_mimic_normal",
    "neural_lod_mimic_lipschitz": "models/rabbit_lod_mimic_lipschitz",
    "neural_lod_mimic_lipschitz_interp": "models/rabbit_lod_mimic_lipschitz_interp",
    "neural_evolutionary_lod_mimic": "models/rabbit_neural_evolutionary_lod_mimic",
    "neural_evolutionary_mixed_lod_mimic": "models/rabbit_neural_evolutionary_mixed_lod_mimic",
    "neural_evolutionary_skeleton_lod_mimic": "models/rabbit_neural_evolutionary_skeleton_lod_mimic",
}


def main():
    data = json.loads(COMP.read_text())
    by = {a["name"]: a for a in data["algorithms"]}
    for name, model_rel in TARGETS.items():
        model_dir = ROOT / model_rel
        render = json.loads((model_dir / "render_measurements.json").read_text())
        model = json.loads((model_dir / "model.json").read_text())
        a = by[name]
        max_lod = int(a.get("lods", 6)) - 1
        finest = render.get(f"lod{max_lod}") or render["finest"]
        finest_img = render.get("finest", finest)
        auto480 = render["auto480"]
        auto640 = render["auto640"]
        nodes = len(model["nodes"])
        leaves = sum(1 for n in model["nodes"] if n.get("first_child", -1) < 0)
        max_lods = int(model.get("max_lods", 6))
        octree_bytes = nodes * (52 + 6 * max_lods)
        stored = int(a.get("storedFieldBytes", 0))
        # Keep serialized core accounting consistent with the actual model hierarchy.
        a["octreeNodeCount"] = nodes
        a["octreeLeafCount"] = leaves
        a["octreeBytes"] = octree_bytes
        a["coreBytes"] = 1024 + stored + octree_bytes
        a["fileBytes"] = max(int(a.get("fileBytes", 0)), a["coreBytes"])
        a["finestRayMs"] = round(float(finest_img["march_ms"]), 4)
        a["autoRayMs"] = round(float(auto480["march_ms"]), 4)
        a["autoRayMs640"] = round(float(auto640["march_ms"]), 4)
        a["autoAvgLod"] = float(auto480["avg_lod"])
        a["hitRate"] = float(finest["hit_rate"])
        a["avgSteps"] = float(finest["avg_steps"])
        a["avgTraversalSteps"] = float(finest.get("avg_traversal_steps", 0.0))
        a["avgCorrectionEvals"] = float(finest.get("avg_residual_accesses", 0.0))
        a["fallbackHitFrac"] = float(finest.get("fallback_hit_frac", 0.0))
        bytes_per_model = 32.0 + (stored + octree_bytes) / max(1, nodes)
        per_pixel_bytes = a["avgTraversalSteps"] * 48.0 + a["avgCorrectionEvals"] * bytes_per_model
        frame_bytes = per_pixel_bytes * 640.0 * 480.0
        a["estTrafficMB"] = round(frame_bytes / (1024.0 * 1024.0), 4)
        a["estBandwidthGBs"] = round(frame_bytes / (max(a["finestRayMs"], 1e-6) * 1e-3) / 1e9, 4)
        for p in a.get("perLod", []):
            lid = int(p["lod"])
            r = render.get(f"lod{lid}")
            if r:
                p["renderMs"] = round(float(r["march_ms"]), 4)
                p["renderEstimated"] = False
        print(f"{name}: finest {a['finestRayMs']:.2f} ms, auto480 {a['autoRayMs']:.2f} ms, "
              f"auto640 {a['autoRayMs640']:.2f} ms, hits {a['hitRate']*100:.2f}%, "
              f"nodes {nodes}, octree {octree_bytes/1024:.1f} KB, core {a['coreBytes']/1024:.1f} KB")
    COMP.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
