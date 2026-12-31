#!/usr/bin/env python3
"""Automated artifact/report checks for the isolated matched-cost GPU rendering benchmark.

Does not re-run GPU timings; verifies committed raw measurements, figures/WebP derivatives,
standalone and unified reports, prototype index/web integration, reproduction scripts and
production immutability.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MR = ROOT / "tools" / "report_prototypes" / "matched_rendering"
RES_PATH = ROOT / "assets" / "prototypes" / "matched_rendering_results.json"
REPORT_TEX = ROOT / "docs" / "report" / "matched_gpu_rendering_benchmark.tex"
REPORT_PDF = ROOT / "docs" / "report" / "matched_gpu_rendering_benchmark.pdf"
WEB_PDF = ROOT / "web" / "public" / "report" / "matched_gpu_rendering_benchmark.pdf"

passed = 0
failed = 0
failures: list[str] = []


def check(cond, name, detail=""):
    global passed, failed
    if cond:
        passed += 1
        print(f"[PASS] {name}" + (f" — {detail}" if detail else ""))
    else:
        failed += 1
        failures.append(name)
        print(f"[FAIL] {name}" + (f" — {detail}" if detail else ""))


def production_inventory():
    h = hashlib.sha256()
    paths = []
    for rel in ("src", "include", "shaders", "assets/algorithms"):
        p = ROOT / rel
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts and f.suffix not in (".pyc", ".o"):
                    paths.append(f)
        elif p.is_file():
            paths.append(p)
    p = ROOT / "CMakeLists.txt"
    if p.is_file():
        paths.append(p)
    for f in sorted(set(paths)):
        rel = str(f.relative_to(ROOT))
        h.update(rel.encode())
        h.update(hashlib.sha256(f.read_bytes()).hexdigest().encode())
    return h.hexdigest(), len(set(paths))


def no_nan_strings(obj, path="root"):
    bad = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(no_nan_strings(v, f"{path}/{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(no_nan_strings(v, f"{path}/{i}"))
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append(path)
    elif isinstance(obj, str) and obj.strip().lower() in ("nan", "infinity", "-inf"):
        bad.append(path)
    return bad


def main():
    inv_before = production_inventory()
    check(MR.is_dir(), "isolated matched_rendering tool directory exists")
    for name in ("matched_bench.cpp", "build.sh", "run_matched_benchmark.py", "generate_report.py", "RESULTS.md"):
        check((MR / name).is_file() and (MR / name).stat().st_size > 500, f"tool artifact present: {name}")
    for sh in ("bg.vert", "bg.frag", "mesh.vert", "mesh.frag", "sdf_buffer.comp", "sdf_texture.comp",
               "sdf_analytic.comp", "sdf_params.glsl", "sdf_common.glsl", "sdf_march.glsl"):
        check((MR / "shaders" / sh).is_file() and (MR / "shaders" / sh).stat().st_size > 100,
              f"isolated shader present: {sh}")

    check(RES_PATH.is_file() and RES_PATH.stat().st_size > 30000, "raw matched-rendering results JSON exists")
    res = json.loads(RES_PATH.read_text())
    check(res.get("schema") == "matched-rendering-results-v1", "results schema metadata correct")
    check(not no_nan_strings(res), "results JSON contains no NaN/Infinity values")
    check(res.get("protocol", {}).get("resolution_primary") == [640, 480], "primary protocol is 640x480")
    check(res.get("protocol", {}).get("frames_per_batch") == 256, "benchmark uses 256-frame timing batches")
    check(all(k in res.get("protocol", {}).get("camera", {}).get("views", {})
              for k in ("medium", "close", "distant", "grazing", "back")), "five camera views recorded")
    check("identical legacy" in res.get("protocol", {}).get("shading", "").lower(),
          "matched legacy shading protocol documented")
    check(res.get("production_inventory_unchanged") is True, "raw results record production inventory unchanged")

    s = res.get("summary", {})
    q = res.get("quality", {})
    check(s.get("rabbit_medium_mesh_ms", 0) > 0 and s.get("rabbit_medium_sdf_buffer_ms", 0) > 0 and
          s.get("rabbit_medium_sdf_texture_f16_ms", 0) > 0, "rabbit mesh/buffer/texture timings are positive")
    check(s.get("rabbit_texture_vs_buffer_speedup", 0) > 5.0, "texture SDF is >5x faster than manual buffer SDF",
          f"{s.get('rabbit_texture_vs_buffer_speedup'):.2f}x")
    check(0.9 < s.get("rabbit_texture_vs_mesh_ratio", 0) < 1.6, "rabbit texture SDF and mesh raster are within 1.6x")
    check(s.get("rabbit_dense_grid_bytes") == 8388608 and s.get("rabbit_texture_f16_bytes") == 4194304,
          "dense FP32 grid and FP16 texture byte sizes match")
    check(s.get("rabbit_mesh_obj_bytes", 0) > s.get("rabbit_mesh_gpu_bytes", 0) > 1000000,
          "rabbit OBJ and GPU mesh buffer bytes recorded")
    check(q.get("rabbit", {}).get("mesh_vs_sdf_texture_f16", {}).get("psnr_db", 0) > 30 and
          q.get("rabbit", {}).get("mesh_vs_sdf_texture_f16", {}).get("silhouette_iou", 0) > 0.99,
          "rabbit mesh-vs-SDF image quality recorded (>30 dB, IoU>0.99)")
    check(q.get("rabbit", {}).get("sdf_buffer_vs_sdf_texture_f16", {}).get("psnr_db", 0) > 50,
          "buffer-vs-texture PSNR exceeds 50 dB")

    check(s.get("torus_1048576_mesh_ms", 0) > s.get("torus_analytic_grad_ms", 0) > 0,
          "analytic torus SDF beats 1.05M-triangle mesh at 640x480")
    check(s.get("torus_1048576_speedup_sdf_vs_mesh", 0) > 5.0, "analytic torus SDF speedup >5x",
          f"{s.get('torus_1048576_speedup_sdf_vs_mesh'):.2f}x")
    check(s.get("torus_analytic_storage_bytes") == 32 and s.get("torus_1048576_mesh_storage_bytes", 0) > 18_000_000,
          "torus analytic vs 1M-triangle storage bytes recorded")
    check(60000 < s.get("torus_crossover_triangles_640", 0) < 200000, "measured 640x480 crossover in plausible range",
          f"{s.get('torus_crossover_triangles_640', 0)/1000:.1f}k tris")
    check(0 < s.get("torus_crossover_triangles_320", 0) < s.get("torus_crossover_triangles_640", 1e18) <
          s.get("torus_crossover_triangles_1280", 1e18), "crossover increases with resolution")
    check(q.get("torus", {}).get("mesh_1M_vs_sdf_analytic_grad", {}).get("psnr_db", 0) > 40 and
          q.get("torus", {}).get("mesh_1M_vs_sdf_analytic_grad", {}).get("silhouette_iou", 0) > 0.99,
          "torus analytic quality vs 1M mesh recorded")
    check(res.get("existing_production_codecs", {}).get("source") == "assets/algorithms/comparison.json" and
          len(res.get("existing_production_codecs", {}).get("rows", [])) == 25,
          "25 production codec context rows carried without mixing protocols")
    check("NOT directly time-comparable" in res.get("existing_production_codecs", {}).get("material_shading_warning", ""),
          "production Material Lab shading caveat explicit")

    radv = res.get("radv_shader_stats", {})
    check(radv.get("available") is True and len(radv.get("shaders", {})) == 8, "RADV shader statistics captured")
    check(all(int(v.get("spilled_vgprs") or 0) == 0 and int(v.get("spilled_sgprs") or 0) == 0
              for v in radv.get("shaders", {}).values()), "RADV shader statistics report zero register spills")
    check((radv.get("shaders", {}).get("sdf_texture") or {}).get("vgprs") == 32 and
          (radv.get("shaders", {}).get("sdf_buffer") or {}).get("vgprs") == 48,
          "specialized texture/buffer VGPR counts match")

    figs = res.get("figures", [])
    check(len(figs) == 5 and all(f["path"].startswith("docs/report/figures/prototypes/matched_rendering_") for f in figs),
          "five benchmark figures registered under prototype namespace")
    check(all((ROOT / f["path"]).is_file() and (ROOT / f["path"]).stat().st_size > 10000 for f in figs),
          "all five benchmark PNG figures exist and are non-trivial")
    webp_dir = ROOT / "docs" / "web" / "media" / "prototypes"
    check(len(list(webp_dir.glob("matched_rendering_*.webp"))) >= 5,
          "optimized WebP derivatives exist for matched-rendering figures")
    md = (MR / "RESULTS.md").read_text()
    check("limitations" in md.lower() and "takeaways" in md.lower() and "rabbit" in md.lower(),
          "prototype RESULTS.md contains headline, limitations and takeaways")

    check(REPORT_TEX.is_file(), "standalone LaTeX report exists")
    tex = REPORT_TEX.read_text() if REPORT_TEX.exists() else ""
    m_auth = re.search(r"\\author\{\s*Henrique Lopes Rocha\s*\\\\\s*\\href\{https://hdlopesrocha\.github\.io/\}\{https://hdlopesrocha\.github\.io/\}\s*\}", tex)
    email = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", tex)
    check(m_auth is not None and "pdfauthor={Henrique Lopes Rocha}" in tex and email is None,
          "standalone report has required author/URL lines, pdfauthor metadata and no email")
    secs = [l for l in tex.splitlines() if l.strip().startswith("\\section{")]
    check(len(secs) >= 14, "standalone report has detailed section structure", f"{len(secs)} sections")
    need_topics = ("architecture audit", "benchmark design", "measurement methodology", "vulkan",
                   "hardware", "texture", "analytic", "psnr", "silhouette iou", "radv",
                   "explicit gaps", "recommended production architecture", "prioritized", "no production")
    low = tex.lower()
    check(all(k in low for k in need_topics), "standalone report covers audit, benchmark, methodology, results, gaps and tasks")
    check(all(f["path"].split("/")[-1] in tex for f in figs), "standalone report embeds all five figures")
    check(REPORT_PDF.is_file() and REPORT_PDF.stat().st_size > 100000, "standalone report PDF exists and is non-trivial")
    try:
        info = subprocess.run(["pdfinfo", str(REPORT_PDF)], capture_output=True, text=True, timeout=10).stdout
        m = re.search(r"Pages:\s+(\d+)", info)
        pages = int(m.group(1)) if m else 0
        check(pages >= 15 and "Henrique Lopes Rocha" in info, "standalone PDF has >=15 pages and correct author metadata",
              f"{pages} pages")
        txt = subprocess.run(["pdftotext", str(REPORT_PDF), "-"], capture_output=True, text=True, timeout=10).stdout
        check("Henrique Lopes Rocha" in txt and "https://hdlopesrocha.github.io/" in txt and
              re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", txt) is None,
              "standalone PDF text contains author/URL and no email")
    except Exception as exc:
        check(False, "standalone PDF metadata inspection", str(exc))
    check(WEB_PDF.is_file() and WEB_PDF.read_bytes() == REPORT_PDF.read_bytes(),
          "web public copy of standalone PDF matches source")

    unified = ROOT / "docs" / "report" / "unified" / "matched_rendering.tex"
    check(unified.is_file() and "Matched-Cost GPU Rendering" in unified.read_text() and
          "matched_rendering_results" in unified.read_text(), "unified matched-rendering section exists")
    tech = ROOT / "docs" / "report" / "technical_report.tex"
    ttext = tech.read_text()
    check("unified/matched_rendering" in ttext and "matched-cost GPU rendering study" in ttext,
          "unified technical report integrates matched-rendering section/abstract")
    check((ROOT / "docs" / "report" / "technical_report.pdf").is_file() and
          (ROOT / "web" / "public" / "report" / "technical_report.pdf").is_file(),
          "unified technical report PDF and web copy exist")

    idx_path = ROOT / "assets" / "prototypes" / "index.json"
    idx = json.loads(idx_path.read_text())
    protos = idx.get("prototypes", [])
    slugs = [p.get("slug") for p in protos]
    check("matched_rendering" in slugs and len(slugs) >= 28, "prototype index includes matched_rendering and 28 prototypes",
          f"{len(slugs)} prototypes")
    mp = next((p for p in protos if p.get("slug") == "matched_rendering"), {})
    check(len(mp.get("metrics", [])) >= 20 and len(mp.get("figures", [])) == 5,
          "matched_rendering prototype index carries metrics and 5 figures")
    check(mp.get("group") == "Matched-cost rendering" and mp.get("short") == "MCGR",
          "matched_rendering prototype problem-class metadata correct")
    proto_md = ROOT / "docs" / "PROTOTYPE_RESULTS.md"
    check(proto_md.exists() and "MCGR" in proto_md.read_text() and "Matched-Cost GPU Rendering Benchmark" in proto_md.read_text(),
          "docs/PROTOTYPE_RESULTS.md includes matched-rendering prototype")
    web_data = ROOT / "web" / "src" / "data" / "prototypes.generated.json"
    check(web_data.exists() and "matched_rendering" in web_data.read_text(),
          "web generated prototype dataset includes matched_rendering")
    makefile = (ROOT / "Makefile").read_text()
    check("test_matched_rendering.py" in makefile, "Makefile includes matched-rendering tests")
    testing_md = (ROOT / "docs" / "TESTING.md").read_text()
    check("tests/test_matched_rendering.py" in testing_md, "docs/TESTING.md documents matched-rendering tests")

    inv_after = production_inventory()
    check(inv_after == inv_before, "tests leave production source/shaders/CMake/assets unchanged")
    check(inv_after[0] == "b9a7c03822460a015ef46c029a0b038c04fe8b4073187aa8b12979138c03c9c5",
          "production inventory hash matches published baseline", inv_after[0][:16])

    print(f"\n{passed} passed, {failed} failed")
    if failures:
        print("Failures:", failures)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
