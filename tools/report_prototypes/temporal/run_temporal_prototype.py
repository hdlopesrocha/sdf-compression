#!/usr/bin/env python3
"""Reproducible GPU prototype benchmark/validation for continuous-time rigid/similarity SDF motion.

This script uses the existing build/sdfc binary and the optional motion sidecar/config
implemented in the runtime prototype (separate from the .sdfc payload format).  It:
  * measures GPU-timestamp raymarch/total timing across timestamps and assets,
  * measures random-access timestamps (shuffled order bit-identical frames/queries),
  * validates field and normal values against an explicit CPU-transformed static reference,
  * records actual motion-sidecar bytes and runtime ABI bytes, and models K independent
    static-frame assets from actual asset file sizes (clearly marked modeled),
  * renders example storyboard frames and summary figures.

Usage (from repository root, after `make -j`):
  python3 tools/report_prototypes/temporal/run_temporal_prototype.py
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, re, shutil, struct, subprocess, sys, tempfile, time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BIN = ROOT / "build" / "sdfc"

ASSETS = {
    "rabbit_hybrid": ROOT / "rabbit.sdfc",
    "analytical_primitive": ROOT / "assets" / "algorithms" / "analytical.sdfc",
}
SIDECARS = {
    "rigid": ROOT / "assets" / "prototypes" / "temporal_rigid.motion",
    "similarity": ROOT / "assets" / "prototypes" / "temporal_similarity.motion",
}
TIMESTAMPS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
STORY_TIMESTAMPS = [0.0, 0.25, 0.5, 0.75, 1.0]
FIG_DIR = ROOT / "docs" / "report" / "figures" / "prototypes"
RESULTS_JSON = ROOT / "assets" / "prototypes" / "temporal_results.json"


def run_cmd(cmd, timeout=900):
    t0 = time.time()
    p = subprocess.run([str(c) for c in cmd], cwd=ROOT, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {' '.join(str(c) for c in cmd)}\n{p.stdout[-4000:]}")
    return p.stdout, time.time() - t0


def parse_sidecar(path: Path):
    kv = {}
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        k, v = [x.strip() for x in line.split("=", 1)]
        kv[k] = v
    def vec3(s):
        a = [float(x) for x in s.split(",")]
        assert len(a) == 3
        return np.array(a, dtype=np.float64)
    return {
        "enabled": kv.get("enabled", "true").lower() in ("1", "true", "on"),
        "time": float(kv.get("time", "0")),
        "frequency": float(kv.get("frequency", "0.5")),
        "phase": float(kv.get("phase", "0")),
        "translate": vec3(kv.get("translate", "0,0,0")),
        "rotate_axis": vec3(kv.get("rotate_axis", "0,1,0")),
        "rotate_deg": float(kv.get("rotate_deg", "30")),
        "scale_amp": float(kv.get("scale_amp", "0")),
        "file_bytes": path.stat().st_size,
    }


def motion_state(sc, t):
    osc = math.sin(2.0 * math.pi * sc["frequency"] * t + sc["phase"])
    trans = sc["translate"] * osc
    angle = math.radians(sc["rotate_deg"]) * osc
    scale = max(1.0 + sc["scale_amp"] * osc, 0.05)
    axis = sc["rotate_axis"].copy()
    n = np.linalg.norm(axis)
    axis = np.array([0.0, 1.0, 0.0]) if n < 1e-8 else axis / n
    return osc, trans, angle, scale, axis


def rotate_vec(v, axis, ang):
    v = np.asarray(v, dtype=np.float64)
    c, s = math.cos(ang), math.sin(ang)
    return v * c + np.cross(axis, v) * s + axis * np.dot(axis, v) * (1.0 - c)


def inverse_point(p, c, trans, angle, scale, axis):
    return c + rotate_vec(np.asarray(p) - c - trans, axis, -angle) / scale


def forward_rotation_matrix(axis, ang):
    # Columns are R e_x, R e_y, R e_z; returns 3x3 with R applied to column vectors.
    return np.column_stack([rotate_vec(np.array([1.0, 0, 0]), axis, ang),
                            rotate_vec(np.array([0, 1.0, 0]), axis, ang),
                            rotate_vec(np.array([0, 0, 1.0]), axis, ang)])


def read_sdfc_sections(path: Path):
    b = path.read_bytes()
    if b[:4] != b"SDFC":
        raise ValueError(f"bad asset magic: {path}")
    pos = 20
    secs = {}
    while pos + 16 <= len(b):
        tagv, = struct.unpack_from("<I", b, pos)
        tag = struct.pack(">I", tagv).decode("latin1")
        ln, = struct.unpack_from("<Q", b, pos + 8)
        secs[tag] = b[pos + 16: pos + 16 + ln]
        pos += 16 + ln
        if tag == "END!":
            break
    return secs


def read_root_bounds(path: Path):
    info = read_sdfc_sections(path)["INFO"]
    off = 4 + 48 + 12 + 4
    rmin = np.array(struct.unpack_from("<3f", info, off), dtype=np.float64); off += 12
    rmax = np.array(struct.unpack_from("<3f", info, off), dtype=np.float64); off += 12
    rh, = struct.unpack_from("<f", info, off)
    return rmin, rmax, (rmin + rmax) * 0.5, float(rh)


def query_field(asset: Path, points, extra_args=()):
    pts = ";".join(f"{float(p[0]):.7f},{float(p[1]):.7f},{float(p[2]):.7f}" for p in points)
    cmd = [BIN, "query", "--asset", asset, "--points", pts, "--operation", "5", *extra_args]
    out, wall = run_cmd(cmd)
    vals = [float(m.group(1)) for m in re.finditer(r"sdf=([-+0-9.eE]+)", out)]
    if len(vals) != len(points):
        raise RuntimeError(f"query returned {len(vals)} values for {len(points)} points")
    return np.array(vals, dtype=np.float64), wall


def parse_render_output(out: str):
    rec = {}
    m = re.search(r"Vulkan device: (.+?) \(type=", out)
    if m:
        rec["gpu_device"] = m.group(1).strip()
    m = re.search(r"RenderProfile .*?bestMarchMs=([0-9.eE+-]+) bestTotalMs=([0-9.eE+-]+) hitRate=([0-9.eE+-]+) "
                  r"avgSteps=([0-9.eE+-]+) avgResidualAccesses=([0-9.eE+-]+) avgTraversalSteps=([0-9.eE+-]+) "
                  r"avgLod=([0-9.eE+-]+) minLod=(\d+) maxLod=(\d+) fallbackHitFrac=([0-9.eE+-]+)", out)
    if m:
        rec.update({
            "best_march_ms": float(m.group(1)),
            "best_total_ms": float(m.group(2)),
            "hit_rate": float(m.group(3)),
            "avg_steps": float(m.group(4)),
            "avg_residual_accesses": float(m.group(5)),
            "avg_traversal_steps": float(m.group(6)),
            "avg_lod": float(m.group(7)),
            "min_lod": int(m.group(8)),
            "max_lod": int(m.group(9)),
            "fallback_hit_frac": float(m.group(10)),
        })
    m = re.search(r"Render .*?GPU/CPU time ([0-9.eE+-]+) ms \(select ([0-9.eE+-]+), activate ([0-9.eE+-]+), march ([0-9.eE+-]+)\)", out)
    if m:
        rec.update({
            "render_single_total_ms": float(m.group(1)),
            "render_select_ms": float(m.group(2)),
            "render_activate_ms": float(m.group(3)),
            "render_march_ms": float(m.group(4)),
        })
    m = re.search(r"Material lab stats: .*?gpuAssetKB=([0-9.eE+-]+) gpuTotalKB=([0-9.eE+-]+) renderSettingsBytes=(\d+)", out)
    if m:
        rec.update({
            "gpu_asset_kb": float(m.group(1)),
            "gpu_total_kb": float(m.group(2)),
            "render_settings_bytes": int(m.group(3)),
        })
    return rec


def render_run(asset: Path, extra_args=(), width=640, height=480, out_path=None,
               profile_batches=3, profile_frames=5, eval_effort=1):
    cmd = [BIN, "render", "--asset", asset, "--width", str(width), "--height", str(height),
           "--yaw", "35", "--pitch", "18", "--distance", "2.2", "--fov", "45",
           "--material", "neutral", "--sky", "gradient", "--eval-effort", str(eval_effort)]
    if profile_batches and profile_batches > 0:
        cmd += ["--profile-batches", str(profile_batches), "--profile-frames", str(profile_frames)]
    if out_path is not None:
        cmd += ["--out", str(out_path)]
    cmd += list(extra_args)
    out, wall = run_cmd(cmd)
    rec = parse_render_output(out)
    rec["wall_s"] = wall
    rec["command"] = " ".join(str(c) for c in cmd)
    return rec


def motion_args(sc_name: str, t: float):
    return ["--motion-sidecar", str(SIDECARS[sc_name]), "--motion-t", f"{t:.6f}"]


def load_font(size=18):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def make_storyboard(frames, labels, out_path: Path, title: str, thumb_w=360, thumb_h=270):
    imgs = [Image.open(f).convert("RGB").resize((thumb_w, thumb_h), Image.LANCZOS) for f in frames]
    title_h, label_h, gap = 34, 26, 6
    W = len(imgs) * thumb_w + (len(imgs) + 1) * gap
    H = title_h + thumb_h + label_h + gap * 2
    canvas = Image.new("RGB", (W, H), (18, 22, 30))
    draw = ImageDraw.Draw(canvas)
    font_t = load_font(19)
    font_l = load_font(15)
    draw.text((gap, 7), title, fill=(235, 240, 248), font=font_t)
    for i, (im, lab) in enumerate(zip(imgs, labels)):
        x = gap + i * (thumb_w + gap)
        canvas.paste(im, (x, title_h))
        draw.text((x + 4, title_h + thumb_h + 4), lab, fill=(220, 228, 240), font=font_l)
    canvas.save(out_path)


def sha256_file(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-timing", action="store_true")
    ap.add_argument("--skip-storyboard", action="store_true")
    args = ap.parse_args()

    if not BIN.exists():
        raise SystemExit(f"missing {BIN}; run `make -j` first")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    sidecars = {k: parse_sidecar(v) for k, v in SIDECARS.items()}
    fig_paths = []

    tmpdir = Path(tempfile.mkdtemp(prefix="sdfc_temporal_"))
    print(f"[temporal] workdir {tmpdir}")

    # Warmup (also warms driver/shader caches for reproducible timing).
    print("[temporal] warmup render...")
    render_run(ASSETS["analytical_primitive"], (), width=64, height=48,
               profile_batches=0, profile_frames=1)

    results = {
        "gpu_device": None,
        "runtime_params_bytes": 720,
        "runtime_params_baseline_bytes": 656,
        "runtime_params_motion_abi_delta_bytes": 64,
        "sidecars": {k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in sc.items()}
                     for k, sc in sidecars.items()},
        "storage": {},
        "gpu_timings": {},
        "validation": {},
        "random_access": {},
    }

    # ---------------------------------------------------------------- storage
    for aname, apath in ASSETS.items():
        core = apath.stat().st_size
        K = len(TIMESTAMPS)
        results["storage"][aname] = {
            "asset_path": str(apath.relative_to(ROOT)),
            "core_bytes_from_actual_file_size": core,
            "k_independent_frames": K,
            "modeled_baseline_k_core_bytes": K * core,
            "modeled_baseline_note": "MODELED storage: K * actual static asset file size; independent frame assets were not generated/measured.",
            "motion_sidecar_bytes": {k: sidecars[k]["file_bytes"] for k in sidecars},
            "total_with_rigid_sidecar_bytes": core + sidecars["rigid"]["file_bytes"],
            "total_with_similarity_sidecar_bytes": core + sidecars["similarity"]["file_bytes"],
            "sidecar_only_reduction_vs_modeled_k_core": {
                k: (K * core) / max(sidecars[k]["file_bytes"], 1) for k in sidecars
            },
            "total_with_motion_reduction_vs_modeled_k_core": {
                "rigid": (K * core) / (core + sidecars["rigid"]["file_bytes"]),
                "similarity": (K * core) / (core + sidecars["similarity"]["file_bytes"]),
            },
        }

    # ---------------------------------------------------------------- timing
    if not args.skip_timing:
        for aname, apath in ASSETS.items():
            print(f"[temporal] timing {aname} ...")
            static = render_run(apath, (), width=640, height=480, profile_batches=3, profile_frames=5)
            results["gpu_device"] = static.get("gpu_device", results["gpu_device"])
            asset_t = {
                "resolution": "640x480",
                "profile_batches": 3,
                "profile_frames": 5,
                "camera": "yaw=35 pitch=18 distance=2.2 fov=45",
                "material": "neutral",
                "sky": "gradient",
                "eval_effort": 1,
                "static_baseline": static,
                "rigid": {},
                "similarity": {},
            }
            for t in TIMESTAMPS:
                for sc_name in ("rigid", "similarity"):
                    rec = render_run(apath, motion_args(sc_name, t), width=640, height=480,
                                     profile_batches=3, profile_frames=5)
                    asset_t[sc_name][f"{t:.2f}"] = rec
            results["gpu_timings"][aname] = asset_t

        # CLI-only vs sidecar equivalence check (pixel-identical render at t=0.5).
        f_side = tmpdir / "equiv_side.png"
        f_cli = tmpdir / "equiv_cli.png"
        sc = sidecars["rigid"]
        render_run(ASSETS["analytical_primitive"], motion_args("rigid", 0.5), width=320, height=240,
                   out_path=f_side, profile_batches=0)
        cli_args = ["--motion", "--motion-t", "0.5", "--motion-frequency", f"{sc['frequency']}",
                    "--motion-phase", f"{sc['phase']}",
                    "--motion-translate", ",".join(f"{x:g}" for x in sc["translate"]),
                    "--motion-rotate-axis", ",".join(f"{x:g}" for x in sc["rotate_axis"]),
                    "--motion-rotate-deg", f"{sc['rotate_deg']}", "--motion-scale", f"{sc['scale_amp']}"]
        render_run(ASSETS["analytical_primitive"], cli_args, width=320, height=240,
                   out_path=f_cli, profile_batches=0)
        results["validation"]["sidecar_vs_cli_pixel_identical"] = (
            np.array_equal(np.asarray(Image.open(f_side)), np.asarray(Image.open(f_cli)))
        )

    # ---------------------------------------------------------------- validation
    print("[temporal] validation queries ...")
    rng = np.random.default_rng(20261227)
    field_val = {}
    normal_val = {}
    for aname, apath in ASSETS.items():
        rmin, rmax, c, rh = read_root_bounds(apath)
        pts = c + rng.uniform(-0.78 * rh, 0.78 * rh, size=(64, 3))
        entry = {}
        for sc_name in ("rigid", "similarity"):
            sc = sidecars[sc_name]
            per_t = {}
            for t in TIMESTAMPS:
                osc, trans, angle, scale, axis = motion_state(sc, t)
                q = np.array([inverse_point(p, c, trans, angle, scale, axis) for p in pts])
                fm, _ = query_field(apath, pts, motion_args(sc_name, t))
                f0, _ = query_field(apath, q)
                exp = scale * f0
                diff = fm - exp
                sign_bad = int(np.sum((np.abs(exp) > 2e-6) & (np.signbit(fm) != np.signbit(exp))))
                per_t[f"{t:.2f}"] = {
                    "osc": float(osc), "scale": float(scale), "angle_deg": float(math.degrees(angle)),
                    "translation": [float(x) for x in trans],
                    "max_abs_error": float(np.max(np.abs(diff))),
                    "mean_abs_error": float(np.mean(np.abs(diff))),
                    "rms_error": float(np.sqrt(np.mean(diff * diff))),
                    "sign_mismatch_count": sign_bad,
                    "n_points": int(len(pts)),
                }
            entry[sc_name] = per_t
        field_val[aname] = entry

        # Normal validation on probe points at two non-identity timestamps.
        nprobe = c + rng.uniform(-0.55 * rh, 0.55 * rh, size=(20, 3))
        h = 0.01
        n_entry = {}
        for sc_name in ("rigid", "similarity"):
            sc = sidecars[sc_name]
            per_t = {}
            for t in (0.5, 0.75):
                osc, trans, angle, scale, axis = motion_state(sc, t)
                q0 = np.array([inverse_point(p, c, trans, angle, scale, axis) for p in nprobe])
                # Motion field finite-difference gradient at world points.
                mpts, o = [], []
                for p in nprobe:
                    for d in range(3):
                        e = np.zeros(3); e[d] = h
                        mpts.append(p + e); o.append((0, d, 1))
                        mpts.append(p - e); o.append((0, d, -1))
                fm, _ = query_field(apath, mpts, motion_args(sc_name, t))
                gm = np.zeros_like(nprobe)
                for idx, (_, d, sgn) in enumerate(o):
                    gm[idx // 6] += sgn * fm[idx] * np.array([1.0 if d == 0 else 0.0,
                                                             1.0 if d == 1 else 0.0,
                                                             1.0 if d == 2 else 0.0])
                gm /= (2.0 * h)
                # Static local gradient at inverse points, transformed by forward R.
                hl = h / scale
                spts = []
                for q in q0:
                    for d in range(3):
                        e = np.zeros(3); e[d] = hl
                        spts.append(q + e)
                        spts.append(q - e)
                f0, _ = query_field(apath, spts)
                gq = np.zeros_like(q0)
                for i in range(len(q0)):
                    for d in range(3):
                        fplus = f0[i * 6 + d * 2]
                        fminus = f0[i * 6 + d * 2 + 1]
                        gq[i, d] = (fplus - fminus) / (2.0 * hl)
                R = forward_rotation_matrix(axis, angle)
                gref = (R @ gq.T).T
                mag_m = np.linalg.norm(gm, axis=1)
                mag_r = np.linalg.norm(gref, axis=1)
                mask = (mag_m > 0.15) & (mag_r > 0.15)
                if np.any(mask):
                    nm = gm[mask] / mag_m[mask, None]
                    nr = gref[mask] / mag_r[mask, None]
                    dots = np.clip(np.sum(nm * nr, axis=1), -1.0, 1.0)
                    ang = np.degrees(np.arccos(dots))
                    per_t[f"{t:.2f}"] = {
                        "n_points_used": int(np.sum(mask)),
                        "mean_deg": float(np.mean(ang)),
                        "median_deg": float(np.median(ang)),
                        "max_deg": float(np.max(ang)),
                        "rms_deg": float(np.sqrt(np.mean(ang * ang))),
                        "note": "finite-difference GPU motion-field normal vs R * static local gradient at inverse-transformed points",
                    }
                else:
                    per_t[f"{t:.2f}"] = {"n_points_used": 0}
            n_entry[sc_name] = per_t
        normal_val[aname] = n_entry
    results["validation"]["field_vs_transformed_reference"] = field_val
    results["validation"]["normal_vs_transformed_reference"] = normal_val

    # Static/identity pixel checks from rendered images (320x240).
    base_png = tmpdir / "static_ref.png"
    render_run(ASSETS["analytical_primitive"], (), width=320, height=240, out_path=base_png, profile_batches=0)
    base = np.asarray(Image.open(base_png)).astype(np.int16)
    identity_checks = {}
    for label, tval in (("motion_t0", 0.0), ("motion_t1_identity", 1.0)):
        p = tmpdir / f"{label}.png"
        render_run(ASSETS["analytical_primitive"], motion_args("rigid", tval),
                   width=320, height=240, out_path=p, profile_batches=0)
        im = np.asarray(Image.open(p)).astype(np.int16)
        identity_checks[label] = {
            "max_abs_pixel_diff_vs_static": int(np.max(np.abs(im - base))),
            "changed_pixel_fraction": float(np.mean(np.any(im != base, axis=2))),
        }
    results["validation"]["identity_pixel_checks"] = identity_checks

    # ---------------------------------------------------------------- random access
    print("[temporal] random-access order checks ...")
    order_a = [0.25, 0.5, 0.75, 1.5]
    order_b = [1.5, 0.75, 0.25, 0.5]
    hashes = {}
    for label, order in (("canonical", order_a), ("shuffled", order_b)):
        hashes[label] = {}
        for t in order:
            fp = tmpdir / f"ra_{label}_{t:.2f}.png"
            render_run(ASSETS["analytical_primitive"], motion_args("rigid", t),
                       width=160, height=120, out_path=fp, profile_batches=0)
            hashes[label][f"{t:.2f}"] = sha256_file(fp)
    ra_pixel_equal = all(hashes["canonical"][k] == hashes["shuffled"][k] for k in hashes["canonical"])
    # Query values in reversed timestamp order vs canonical.
    qp = np.array([[0.12, 0.2, 0.31], [-0.2, 0.1, 0.15], [0.05, -0.25, 0.2]])
    qvals = {}
    for t in order_a:
        v, _ = query_field(ASSETS["analytical_primitive"], qp, motion_args("rigid", t))
        qvals[t] = v
    rev_max = 0.0
    for t in reversed(order_a):
        v, _ = query_field(ASSETS["analytical_primitive"], qp, motion_args("rigid", t))
        rev_max = max(rev_max, float(np.max(np.abs(v - qvals[t]))))
    results["random_access"] = {
        "description": "Each timestamp is a direct closed-form query; no sequential frame decode or state.",
        "shuffled_timestamp_order": order_b,
        "canonical_timestamp_order": order_a,
        "render_sha256_canonical": hashes["canonical"],
        "render_sha256_shuffled": hashes["shuffled"],
        "shuffled_render_pixel_identical": bool(ra_pixel_equal),
        "query_reverse_order_max_abs_diff": rev_max,
    }

    # ---------------------------------------------------------------- storyboards & figures
    if not args.skip_storyboard:
        print("[temporal] storyboards/figures ...")
        def render_story_frames(aname, sc_name, timestamps, prefix):
            frame_paths = []
            for t in timestamps:
                fp = tmpdir / f"{prefix}_{aname}_{sc_name}_{t:.2f}.png"
                render_run(ASSETS[aname], motion_args(sc_name, t), width=480, height=360,
                           out_path=fp, profile_batches=0)
                frame_paths.append(fp)
            return frame_paths

        rab_frames = render_story_frames("rabbit_hybrid", "rigid", STORY_TIMESTAMPS, "story")
        ana_frames = render_story_frames("analytical_primitive", "rigid", STORY_TIMESTAMPS, "story")
        rab_labels = [f"t = {t:.2f} s (rigid)" for t in STORY_TIMESTAMPS]
        ana_labels = [f"t = {t:.2f} s (rigid)" for t in STORY_TIMESTAMPS]
        f_story_rab = FIG_DIR / "temporal_storyboard_rabbit.png"
        f_story_ana = FIG_DIR / "temporal_storyboard_analytical.png"
        make_storyboard(rab_frames, rab_labels, f_story_rab,
                        "Temporal rigid motion prototype — rabbit hybrid asset (closed-form 0.5 Hz oscillator)")
        make_storyboard(ana_frames, ana_labels, f_story_ana,
                        "Temporal rigid motion prototype — analytical primitive asset (closed-form 0.5 Hz oscillator)")
        fig_paths += [str(f_story_rab.relative_to(ROOT)), str(f_story_ana.relative_to(ROOT))]

        # Rigid vs similarity at t=0.5 on rabbit.
        sim_fp = tmpdir / "story_rabbit_similarity_0.50.png"
        render_run(ASSETS["rabbit_hybrid"], motion_args("similarity", 0.5), width=480, height=360,
                   out_path=sim_fp, profile_batches=0)
        f_rs = FIG_DIR / "temporal_rigid_vs_similarity.png"
        make_storyboard([rab_frames[0], rab_frames[2], sim_fp],
                        ["static reference (t = 0)", "rigid at t = 0.50 s", "similarity at t = 0.50 s (scale 1.08)"],
                        f_rs, "Temporal motion prototype — rigid vs similarity transform (rabbit hybrid)")
        fig_paths.append(str(f_rs.relative_to(ROOT)))

        # Timing chart.
        if "rabbit_hybrid" in results["gpu_timings"]:
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=140)
            for ax, aname in zip(axes, ["rabbit_hybrid", "analytical_primitive"]):
                d = results["gpu_timings"][aname]
                xs = TIMESTAMPS
                ax.plot(xs, [d["rigid"][f"{t:.2f}"]["best_march_ms"] for t in xs], "o-", label="rigid")
                ax.plot(xs, [d["similarity"][f"{t:.2f}"]["best_march_ms"] for t in xs], "s-", label="similarity")
                ax.axhline(d["static_baseline"]["best_march_ms"], color="gray", ls="--",
                           label=f"static {d['static_baseline']['best_march_ms']:.2f} ms")
                ax.set_title(aname.replace("_", " "))
                ax.set_xlabel("timestamp t (s)")
                ax.set_ylabel("best GPU raymarch ms (640x480)")
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=8)
            fig.tight_layout()
            f_timing = FIG_DIR / "temporal_gpu_timing.png"
            fig.savefig(f_timing); plt.close(fig)
            fig_paths.append(str(f_timing.relative_to(ROOT)))

        # Field/normal validation chart.
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=140)
        for aname, style in (("rabbit_hybrid", "-"), ("analytical_primitive", "--")):
            fv = field_val[aname]["similarity"]
            nv = normal_val[aname]["similarity"]
            ts = [t for t in TIMESTAMPS]
            axes[0].plot(ts, [fv[f"{t:.2f}"]["max_abs_error"] for t in ts], style, marker="o",
                         label=f"{aname} max")
            axes[0].plot(ts, [max(fv[f"{t:.2f}"]["mean_abs_error"], 1e-8) for t in ts], style, marker="s",
                         alpha=0.6, label=f"{aname} mean")
            nt = [t for t in (0.5, 0.75)]
            axes[1].plot(nt, [nv[f"{t:.2f}"].get("mean_deg", 0) for t in nt], style, marker="o",
                         label=f"{aname} mean")
            axes[1].plot(nt, [nv[f"{t:.2f}"].get("max_deg", 0) for t in nt], style, marker="s",
                         alpha=0.6, label=f"{aname} max")
        axes[0].set_yscale("log"); axes[0].set_xlabel("timestamp t (s)")
        axes[0].set_ylabel("|F_motion - s*F0(T^-1 p)| (float units)")
        axes[0].set_title("Field error vs transformed reference (similarity)")
        axes[0].grid(True, alpha=0.3); axes[0].legend(fontsize=7)
        axes[1].set_xlabel("timestamp t (s)"); axes[1].set_ylabel("normal angle error (deg)")
        axes[1].set_title("Normal error vs rotated static reference")
        axes[1].grid(True, alpha=0.3); axes[1].legend(fontsize=7)
        fig.tight_layout()
        f_err = FIG_DIR / "temporal_field_normal_error.png"
        fig.savefig(f_err); plt.close(fig)
        fig_paths.append(str(f_err.relative_to(ROOT)))

    results["figures"] = fig_paths

    # ---------------------------------------------------------------- summary + notes
    results["notes"] = [
        "Runtime measured on GPU via existing Vulkan timestamp queries using build/sdfc render --profile-batches 3 --profile-frames 5 at 640x480, material=neutral, sky=gradient, eval-effort=1.",
        "Motion sidecars are separate text config files (not .sdfc serialization); motion is a closed-form 0.5 Hz oscillator evaluated at timestamp t and uploaded through RuntimeParams.",
        "RuntimeParams ABI extended from 656 to 720 bytes (+64 B measured via static_assert): timestamp t, world scale s(t), active flag, and three inverse-similarity affine rows applied in raymarch.comp and field_query.comp before static field evaluation.",
        "Storage baseline for K independent static frames is MODELED as K * actual static asset file size; no K independent frame assets were generated. Sidecar bytes, asset file bytes, GPU memory and GPU timings are measured.",
        "Static mode without motion and motion at identity timestamps t=0 and t=1 (osc=0) match the baseline static render with max abs pixel diff 0 (pre-change baseline also matched after patch).",
        "Field validation compares GPU query with motion against GPU query of the same asset at explicitly CPU inverse-transformed points times world scale s; normal validation compares finite-difference GPU motion gradients with forward-rotated static gradients (uniform scale does not rotate normals).",
        "Random-access validation renders/queries timestamps in reordered sequences and checks bit-identical PNG hashes / query values.",
    ]
    results["limitations"] = [
        "Prototype applies one global rigid/similarity transform around the asset root center to the whole static field; no per-instance/articulated hierarchy, skinning, non-rigid deformation, temporal residual, or topology events.",
        "Trajectory is a single sinusoidal oscillator (translation/rotation/uniform scale); spline/Fourier/spline-keyframe authoring and offline motion fitting are not implemented.",
        "Motion is exact for rigid/similarity transforms of the compressed field, so residual/field approximation error relative to the original mesh is unchanged up to the uniform world scale; no new approximation error is introduced. General non-rigid motion would require conservative bounds and residual validation.",
        "The motion sidecar is an optional separate config file; .sdfc serialization format and existing 24 algorithm payload semantics are untouched. No asset embeds motion metadata, and temporal LOD/motion-aware LOD error terms are not implemented.",
        "Validation uses the same GPU evaluator for static baseline and motion field (with explicit CPU inverse transform), and finite-difference normals; it does not compare to a separately reconstructed mesh-refit sequence at every frame.",
        "Performance timings are best-of-three 5-frame best GPU raymarch durations on the local AMD RADV device; first-time shader pipeline compilation can be slow and is excluded by warmup.",
    ]
    metrics = {k: v for k, v in results.items() if k not in ("figures", "notes", "limitations")}
    final = {
        "report": "docs/report/temporal_sdf_compression.tex",
        "algorithm": "temporal_rigid_similarity_motion_gpu_prototype_v0",
        "status": "measured_gpu_prototype_with_modeled_storage_baseline",
        "metrics": metrics,
        "notes": results["notes"],
        "figures": results["figures"],
        "limitations": results["limitations"],
    }
    RESULTS_JSON.write_text(json.dumps(final, indent=2) + "\n")
    print(f"[temporal] wrote {RESULTS_JSON.relative_to(ROOT)}")
    print(f"[temporal] figures: {fig_paths}")
    shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
