#!/usr/bin/env python3
"""Render continuous LOD interpolation MP4 animations for every benchmark algorithm.

Each algorithm is exported for two materials:
  * basic  — opaque neutral material, primary rays, photosphere sky, effort 1
  * glass  — realistic dielectric glass 8+8 bounces (8 reflection + 8 refraction steps),
             photosphere sky, effort 2

The runtime timeline is exact: with N exported LODs, time t in seconds maps to a
linear blend of adjacent LOD SDFs, one second per transition:
    t in [0,1)  -> LOD 0 -> LOD 1  (alpha = t)
    t in [1,2)  -> LOD 1 -> LOD 2  (alpha = t - 1)
    ...
    t in [N-2,N-1] -> LOD N-2 -> LOD N-1
Single-LOD assets render a static 1 s clip at LOD 0.

Multi-LOD videos are exported as seamless ping-pong loops: forward LOD 0 -> LOD N-1,
then reverse LOD N-1 -> LOD 0, repeating.  ``sdfc animate`` renders the forward frames
once and pipes forward + reverse frames to ffmpeg (H.264 yuv420p + faststart), so the
field interpolation, lighting and glass refraction all play backwards in sync.

Videos are written to docs/web/media/animations/ and metrics to
assets/algorithms/lod_animation_metrics.json.  Storyboards (basic and glass) are
regenerated in docs/report/figures/.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "sdfc"
COMP = ROOT / "assets" / "algorithms" / "comparison.json"
OUT_DIR = ROOT / "docs" / "web" / "media" / "animations"
METRICS = ROOT / "assets" / "algorithms" / "lod_animation_metrics.json"
FIG = ROOT / "docs" / "report" / "figures"
ALG_ORDER = [
    "none", "uniform16", "deflate16", "narrowband", "wavelet", "recursive",
    "self_optimizing", "symbol", "analytical", "hybrid", "predictive",
    "block_transform", "gpu_texture", "lifting_wavelet", "tensor_train",
    "adaptive", "neural_evolutionary", "neural_lod_mimic",
    "neural_lod_mimic_normal", "neural_lod_mimic_lipschitz",
    "neural_lod_mimic_lipschitz_interp", "neural_evolutionary_lod_mimic",
    "neural_evolutionary_mixed_lod_mimic",
    "neural_evolutionary_skeleton_lod_mimic", "xdf",
]

MATERIAL_SPECS = {
    "basic": {
        "label": "Basic material",
        "material": "neutral",
        "effort": 1,
        "sky": "photosphere",
        "reflection_steps": 0,
        "refraction_steps": 0,
        "file_suffix": "_lod",
    },
    "glass": {
        "label": "Glass 8+8",
        "material": "glass",
        "effort": 2,
        "sky": "photosphere",
        "reflection_steps": 8,
        "refraction_steps": 8,
        "file_suffix": "_lod_glass",
    },
}

STORYBOARD_ALGS = [
    "recursive",
    "adaptive",
    "neural_evolutionary",
    "neural_lod_mimic_lipschitz",
    "neural_lod_mimic_lipschitz_interp",
    "neural_evolutionary_lod_mimic",
    "neural_evolutionary_mixed_lod_mimic",
    "neural_evolutionary_skeleton_lod_mimic",
    "xdf",
]


def parse_animate_line(stdout: str):
    line = next((x for x in stdout.splitlines() if x.startswith("Animate ")), None)
    if line is None:
        return None
    out = {}
    for token in line.split():
        if "=" in token:
            k, v = token.split("=", 1)
            out[k] = v
    return out


SKELETON_OVERLAYS = {
    "neural_evolutionary_skeleton_lod_mimic": "models/rabbit_neural_evolutionary_skeleton_lod_mimic/skeleton.overlay",
}

# Very slow 480x360 glass interpolation frames can exceed the RADV ~10 s
# per-submission watchdog; render those clips as exact horizontal GPU bands.
GLASS_TILE_BANDS = {
    "neural_evolutionary_skeleton_lod_mimic": 3,
}


def run_animate(asset: Path, out: Path, *, width: int, height: int, fps: int,
                crf: int, lod_seconds: float, hold: float, pingpong: bool,
                spec: dict, skeleton_overlay: str = "", tile_bands: int = 0) -> dict:
    cmd = [
        str(BIN), "animate", "--asset", str(asset), "--out", str(out),
        "--width", str(width), "--height", str(height), "--fps", str(fps),
        "--crf", str(crf), "--lod-seconds", str(lod_seconds), "--hold", str(hold),
        "--debug", "1", "--material", spec["material"], "--sky", spec["sky"],
        "--eval-effort", str(spec["effort"]),
    ]
    if tile_bands > 1:
        cmd += ["--tile-bands", str(tile_bands)]
    if skeleton_overlay:
        overlay_path = ROOT / skeleton_overlay
        if not overlay_path.exists():
            raise RuntimeError(f"missing skeleton overlay: {overlay_path}")
        cmd += ["--skeleton-overlay", str(overlay_path)]
    if spec.get("reflection_steps"):
        cmd += ["--reflection-steps", str(spec["reflection_steps"])]
    if spec.get("refraction_steps"):
        cmd += ["--refraction-steps", str(spec["refraction_steps"])]
    if pingpong:
        cmd.append("--pingpong")
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, timeout=72000)
    wall = time.time() - t0
    if p.returncode != 0:
        raise RuntimeError(f"animate failed for {asset.name} ({spec['material']}):\n{p.stdout[-5000:]}")
    info = parse_animate_line(p.stdout) or {}
    return {"info": info, "stdout": p.stdout, "wall": wall}


def lod_badge(t: float, lods: int, transition: float) -> str:
    if lods <= 1:
        return "L0 · static"
    dur = (lods - 1) * transition
    tt = min(max(t, 0.0), dur)
    la = min(int(math.floor(tt / transition + 1e-9)), lods - 1)
    if la >= lods - 1:
        return f"L{lods - 1} · finest"
    lb = la + 1
    a = max(0.0, min(1.0, tt / transition - la))
    if a <= 0.01:
        return f"L{la}"
    return f"L{la}→L{lb} · α {a:.2f}"


def extract_frame(video: Path, t: float, out: Path, width: int, height: int):
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", f"{max(t, 0.0):.3f}", "-i", str(video),
        "-frames:v", "1", "-vf", f"scale={width}:{height}",
        str(out),
    ]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return p.returncode == 0 and out.exists()


def poster_rel(name: str, lods: int, material: str) -> str:
    if material == "glass":
        return (f"media/algorithms/{name}_glass.webp" if lods <= 1
                else f"media/lod/{name}_lod0_glass.webp")
    return f"media/lod/{name}_lod0.webp"


def storyboard_endpoint_paths(name: str, lods: int, material: str):
    if material == "glass":
        first = (FIG / "algorithms" / f"{name}_glass.png" if lods <= 1
                 else FIG / "lod" / f"{name}_lod0_glass.png")
        last = FIG / "algorithms" / f"{name}_glass.png"
    else:
        first = FIG / "lod" / f"{name}_lod0.png"
        last = FIG / "algorithms" / f"{name}_render.png"
    return first, last


def build_storyboard(metrics: dict, material: str = "basic", force: bool = False) -> Path | None:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception as exc:  # pragma: no cover
        print(f"storyboard skipped: Pillow unavailable ({exc})")
        return None
    out_name = "lod_animation_storyboard.png" if material == "basic" else "lod_animation_storyboard_glass.png"
    out_path = FIG / out_name
    if out_path.exists() and not force:
        print(f"storyboard exists: {out_path.relative_to(ROOT)} (use --force to rebuild)")
        return out_path

    algs = metrics.get("algorithms", {})
    rows = []
    for name in STORYBOARD_ALGS:
        entry = algs.get(name)
        if not entry:
            continue
        mat = entry.get("materials", {}).get(material)
        if not mat or not mat.get("video"):
            continue
        video = ROOT / "docs" / "web" / mat["video"]
        if not video.exists():
            continue
        rows.append((name, entry, video))
    if not rows:
        return None

    def load_font(size):
        for cand in [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]:
            if Path(cand).exists():
                try:
                    return ImageFont.truetype(cand, size)
                except Exception:
                    pass
        return ImageFont.load_default()

    def load_font_bold(size):
        for cand in [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]:
            if Path(cand).exists():
                try:
                    return ImageFont.truetype(cand, size)
                except Exception:
                    pass
        return load_font(size)

    f_title = load_font_bold(24)
    f_row = load_font_bold(15)
    f_small = load_font(13)
    tile_w, tile_h = 286, 214
    label_h = 38
    row_header_w = 250
    pad = 14
    max_cols = max(int(e["lods"]) + 1 for _, e, _ in rows)
    header_h = 86
    row_h = tile_h + label_h + 22
    W = pad * 2 + row_header_w + max_cols * (tile_w + pad)
    H = header_h + len(rows) * row_h + pad
    sheet = Image.new("RGB", (W, H), (8, 12, 22))
    draw = ImageDraw.Draw(sheet)
    mat_label = MATERIAL_SPECS[material]["label"]
    draw.text((pad, 18),
              f"Continuous SDF LOD interpolation · {mat_label} · L0 → L1 → ... → Ln → ... → L0 (ping-pong)",
              font=f_title, fill=(235, 240, 248))
    draw.text((pad, 52),
              "Field-level linear blend evaluated by the Vulkan runtime (same ray marching, normals and shading); sampled from the exported MP4s.",
              font=f_small, fill=(140, 162, 190))

    tmp = Path(tempfile.mkdtemp(prefix="sdfc_anim_story_", dir="/tmp/opencode" if Path("/tmp/opencode").exists() else None))
    try:
        for ri, (name, entry, video) in enumerate(rows):
            lods = int(entry.get("lods", 1))
            transition = float(entry.get("transitionSec", 1.0))
            timeline = float(entry.get("timelineDurationSec", max(0.0, (lods - 1) * transition) if lods > 1 else 0.0))
            clip = float(entry.get("durationSec", timeline if lods > 1 else 1.0))
            y0 = header_h + ri * row_h
            draw.text((pad, y0 + 8), name, font=f_row, fill=(69, 240, 208))
            draw.text((pad, y0 + 32), f"{lods} LOD{'s' if lods != 1 else ''} · {mat_label}", font=f_small, fill=(160, 178, 204))
            draw.text((pad, y0 + 50), f"{timeline:.1f} s timeline · {clip:.1f} s clip · {entry.get('fps', 24)} fps", font=f_small, fill=(160, 178, 204))
            draw.text((pad, y0 + 68), f"{entry.get('width', 480)}×{entry.get('height', 360)}", font=f_small, fill=(160, 178, 204))
            if lods <= 1:
                times = [0.0]
            else:
                times = [0.0] + [k * transition + 0.5 * transition for k in range(lods - 1)] + [timeline]
            x = pad + row_header_w
            first_png, last_png = storyboard_endpoint_paths(name, lods, material)
            # Clips with a skeleton overlay extract every tile (including endpoints)
            # from the exported video so the overlay is visible on all frames.
            overlay_clip = bool(entry.get("skeletonOverlay"))
            for ci, t in enumerate(times):
                frame_path = tmp / f"{name}_{ci}.png"
                ok = False
                src = None if overlay_clip else (first_png if ci == 0 else (last_png if ci == len(times) - 1 else None))
                if src is not None and src.exists():
                    try:
                        im = Image.open(src).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
                        im.save(frame_path)
                        ok = True
                    except Exception:
                        ok = False
                if not ok:
                    ok = extract_frame(video, min(t, max(timeline - 0.04, 0.0)), frame_path, tile_w, tile_h)
                if ok:
                    im = Image.open(frame_path).convert("RGB")
                    sheet.paste(im, (x, y0))
                    badge = lod_badge(t, lods, transition)
                    draw.text((x + 2, y0 + tile_h + 5),
                              f"{'t = ' + format(t, '.1f') + ' s'} · {badge}",
                              font=f_small, fill=(220, 230, 244))
                else:
                    draw.rectangle((x, y0, x + tile_w, y0 + tile_h), outline=(80, 100, 130), width=1)
                    draw.text((x + 8, y0 + tile_h // 2), "frame unavailable", font=f_small, fill=(160, 178, 204))
                x += tile_w + pad
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    print(f"wrote storyboard {out_path.relative_to(ROOT)} ({sheet.width}x{sheet.height})")
    return out_path


def material_params_match(entry: dict | None, spec: dict, *, width: int, height: int,
                          fps: int, crf: int, lod_seconds: float, hold: float,
                          pingpong: bool, skeleton_overlay: str = "", tile_bands: int = 0) -> bool:
    if not entry:
        return False
    return (
        entry.get("material") == spec["material"] and
        entry.get("evalEffort") == spec["effort"] and
        entry.get("sky") == spec["sky"] and
        int(entry.get("reflectionSteps", 0)) == int(spec["reflection_steps"]) and
        int(entry.get("refractionSteps", 0)) == int(spec["refraction_steps"]) and
        int(entry.get("width", 0)) == width and int(entry.get("height", 0)) == height and
        int(entry.get("fps", 0)) == fps and int(entry.get("crf", 0)) == crf and
        abs(float(entry.get("transitionSec", 0)) - lod_seconds) < 1e-6 and
        abs(float(entry.get("holdSec", 0)) - hold) < 1e-6 and
        bool(entry.get("pingPong", False)) == bool(pingpong) and
        str(entry.get("skeletonOverlay", "")) == str(skeleton_overlay) and
        int(entry.get("tileBands", 1) or 1) == max(int(tile_bands), 1)
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--algorithms", default="", help="comma-separated algorithm names (default: all 24)")
    ap.add_argument("--materials", default="basic,glass", help="comma-separated materials: basic,glass (default: both)")
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--crf", type=int, default=23)
    ap.add_argument("--lod-seconds", type=float, default=1.0)
    ap.add_argument("--hold", type=float, default=0.0)
    ap.add_argument("--no-pingpong", action="store_true", help="export forward-only clips instead of seamless ping-pong loops")
    ap.add_argument("--force", action="store_true", help="re-render existing videos")
    ap.add_argument("--no-storyboard", action="store_true")
    args = ap.parse_args()

    if not BIN.exists():
        raise SystemExit(f"missing {BIN}; build with make -j6 app shaders")
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is required to export MP4 animations")
    materials = [x.strip() for x in args.materials.split(",") if x.strip()]
    for m in materials:
        if m not in MATERIAL_SPECS:
            raise SystemExit(f"unknown material '{m}' (expected basic,glass)")
    pingpong = not args.no_pingpong
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    data = json.loads(COMP.read_text())
    by_name = {a["name"]: a for a in data.get("algorithms", [])}
    all_order = [n for n in ALG_ORDER if n in by_name] + [a["name"] for a in data.get("algorithms", []) if a["name"] not in ALG_ORDER]
    wanted = {x.strip() for x in args.algorithms.split(",") if x.strip()}
    order = [n for n in all_order if n in wanted] if wanted else list(all_order)

    metrics = json.loads(METRICS.read_text()) if METRICS.exists() else {}
    metrics.setdefault("algorithms", {})
    metrics["protocol"] = (
        "Vulkan ray march pipeline via `sdfc animate`; continuous field-level linear blend "
        "between adjacent LOD SDFs, one second per transition (t in [0,1) L0->L1, [1,2) L1->L2, ..., "
        "L0->Ln then reversed Ln->L0 for a seamless ping-pong loop in the web viewer); single-LOD "
        "assets render a static 1 s LOD 0 clip. Two materials per codec: basic (opaque neutral, "
        "primary rays, effort 1) and glass 8+8 (material glass, 8 reflection + 8 refraction steps, "
        "photosphere sky, effort 2). H.264 yuv420p MP4 with faststart. Frames rendered at the exact "
        "linear timeline; normals and raymarch steps evaluate the blended field. "
        "The neural_evolutionary_skeleton_lod_mimic clips additionally render the codec's "
        "rabbit skeleton bone/joint overlay (69 joints, 68 bones, color-coded by group) over every frame; "
        "its glass clip uses exact horizontal GPU bands (--tile-bands 3) to stay below the RADV ~10 s "
        "per-submission watchdog."
    )
    metrics["defaults"] = {
        "width": args.width, "height": args.height, "fps": args.fps, "crf": args.crf,
        "lodSeconds": args.lod_seconds, "holdSec": args.hold, "pingPong": pingpong,
        "materials": {k: dict(MATERIAL_SPECS[k]) for k in ("basic", "glass")},
        "interpolation": "linear scalar field blend of adjacent LOD values (explicit cutoff depths)",
        "playback": "seamless ping-pong loop L0->Ln->L0 for multi-LOD clips; static 1 s clip for single-LOD",
        "videoFormat": "mp4 (H.264 yuv420p, +faststart)",
        "posterPattern": "basic: media/lod/<name>_lod0.webp; glass: media/lod/<name>_lod0_glass.webp (single-LOD glass: media/algorithms/<name>_glass.webp)",
    }

    total_new = 0
    for idx, name in enumerate(order, 1):
        alg = by_name[name]
        lods = int(alg.get("lods") or 1)
        asset = ROOT / "assets" / "algorithms" / f"{name}.sdfc"
        if not asset.exists():
            raise SystemExit(f"missing asset: {asset}")
        prev = metrics["algorithms"].get(name, {})
        mats = dict(prev.get("materials", {})) if isinstance(prev.get("materials"), dict) else {}
        skeleton_overlay = SKELETON_OVERLAYS.get(name, "")
        # Backward compatibility: seed basic from an older top-level entry if needed.
        if "basic" not in mats and prev.get("video"):
            mats["basic"] = {
                "video": prev.get("video"), "poster": prev.get("poster"),
                "videoBytes": prev.get("videoBytes", 0), "videoKB": prev.get("videoKB", 0),
                "renderWallSec": prev.get("renderWallSec", 0),
            }
        any_changed = args.force or not prev
        expected_pingpong = bool(pingpong and lods > 1)
        for material in materials:
            spec = MATERIAL_SPECS[material]
            rel = f"media/animations/{name}{spec['file_suffix']}.mp4"
            out = ROOT / "docs" / "web" / rel
            pstat = mats.get(material)
            tile_bands = GLASS_TILE_BANDS.get(name, 0) if material == "glass" else 0
            needs = (
                args.force or
                not out.exists() or out.stat().st_size < 1000 or
                not material_params_match(
                    pstat, spec, width=args.width, height=args.height, fps=args.fps, crf=args.crf,
                    lod_seconds=args.lod_seconds, hold=args.hold, pingpong=expected_pingpong,
                    skeleton_overlay=skeleton_overlay, tile_bands=tile_bands,
                ) or int((pstat or {}).get("lods", -1)) != lods
            )
            if not needs:
                print(f"[{idx}/{len(order)}] {name} ({material}): up to date ({rel})", flush=True)
                continue
            any_changed = True
            total_new += 1
            print(f"[{idx}/{len(order)}] {name} ({material}): rendering {lods} LOD animation"
                  + (" (ping-pong)" if pingpong and lods > 1 else "") + " ...", flush=True)
            res = run_animate(asset, out, width=args.width, height=args.height, fps=args.fps,
                              crf=args.crf, lod_seconds=args.lod_seconds, hold=args.hold,
                              pingpong=pingpong, spec=spec, skeleton_overlay=skeleton_overlay,
                              tile_bands=tile_bands)
            info = res["info"]
            frames = int(info.get("frames", 0) or 0)
            clip_duration = float(str(info.get("duration", "0")).replace("s", "")) if info.get("duration") else 0.0
            timeline = float(str(info.get("timeline", "0")).replace("s", "")) if info.get("timeline") else 0.0
            forward_frames = int(info.get("forwardFrames", frames) or frames)
            ping = int(info.get("pingpong", 0) or 0)
            if frames == 0 or clip_duration <= 0:
                base = max(1.0, (lods - 1) * args.lod_seconds) if lods <= 1 else (lods - 1) * args.lod_seconds
                F = max(1, round((base + args.hold) * args.fps))
                if pingpong and lods > 1:
                    frames, forward_frames, ping = 2 * F, F + 1, 1
                    clip_duration = frames / args.fps
                    timeline = base
                else:
                    frames, forward_frames, ping = F, F, 0
                    clip_duration = frames / args.fps
                    timeline = base if lods > 1 else 0.0
            size = out.stat().st_size
            wall = float(str(info.get("wall", res["wall"])).replace("s", ""))
            mats[material] = {
                "video": rel,
                "poster": poster_rel(name, lods, material),
                "videoBytes": size,
                "videoKB": round(size / 1024.0, 2),
                "renderWallSec": round(wall, 2),
                "lods": lods,
                "width": args.width,
                "height": args.height,
                "fps": args.fps,
                "crf": args.crf,
                "frames": frames,
                "forwardFrames": forward_frames,
                "durationSec": round(clip_duration, 4),
                "timelineDurationSec": round(timeline, 4),
                "transitionSec": args.lod_seconds,
                "holdSec": args.hold,
                "pingPong": bool(ping and lods > 1),
                "material": spec["material"],
                "evalEffort": spec["effort"],
                "sky": spec["sky"],
                "reflectionSteps": spec["reflection_steps"],
                "refractionSteps": spec["refraction_steps"],
                **({"skeletonOverlay": skeleton_overlay, "skeletonOverlayDrawn": True} if skeleton_overlay else {}),
                **({"tileBands": tile_bands} if tile_bands > 1 else {}),
            }
            print(f"    -> {rel}: {size / 1024:.1f} KB, {frames} frames, {clip_duration:.2f} s, "
                  f"wall {wall:.1f} s", flush=True)

        if any_changed:
            primary = mats.get("basic") or mats.get("glass") or {}
            entry = {
                "lods": lods,
                "singleLod": lods <= 1,
                "transitionSec": args.lod_seconds,
                "transitionSegments": max(lods - 1, 0),
                "holdSec": args.hold,
                "timelineDurationSec": round(primary.get("timelineDurationSec", max(0.0, (lods - 1) * args.lod_seconds) if lods > 1 else 0.0), 4),
                "pingPong": bool(primary.get("pingPong", False)),
                "fps": args.fps,
                "width": args.width,
                "height": args.height,
                "crf": args.crf,
                "frames": int(primary.get("frames", 0)),
                "forwardFrames": int(primary.get("forwardFrames", 0)),
                "durationSec": round(float(primary.get("durationSec", 0.0)), 4),
                "interpolation": "linear-field-blend",
                "formula": (
                    "static LOD 0" if lods <= 1 else
                    "forward: t in [k,k+1) (1-a)Lk+a L(k+1); L0->Ln; then reverse Ln->L0 (seamless ping-pong)"
                ),
                "video": primary.get("video"),
                "poster": primary.get("poster"),
                "videoBytes": int(primary.get("videoBytes", 0)),
                "videoKB": float(primary.get("videoKB", 0.0)),
                "renderWallSec": float(primary.get("renderWallSec", 0.0)),
                "totalRenderWallSec": round(sum(float(m.get("renderWallSec", 0.0)) for m in mats.values()), 2),
                "materials": {k: mats[k] for k in ("basic", "glass") if k in mats},
                **({"skeletonOverlay": skeleton_overlay} if skeleton_overlay else {}),
            }
            metrics["algorithms"][name] = entry
            METRICS.write_text(json.dumps(metrics, indent=2) + "\n")

    # Preserve entries for non-selected algorithms and keep deterministic order.
    ordered = {n: metrics["algorithms"][n] for n in all_order if n in metrics["algorithms"]}
    for n, v in metrics["algorithms"].items():
        ordered.setdefault(n, v)
    metrics["algorithms"] = ordered
    total_bytes = 0
    total_frames = 0
    total_duration = 0.0
    material_counts = {"basic": 0, "glass": 0}
    for n, e in ordered.items():
        for mk in ("basic", "glass"):
            if mk in e.get("materials", {}):
                material_counts[mk] += 1
                total_bytes += int(e["materials"][mk].get("videoBytes", 0))
                total_frames += int(e["materials"][mk].get("frames", 0))
                total_duration += float(e["materials"][mk].get("durationSec", 0.0))
    metrics["summary"] = {
        "videos": material_counts["basic"] + material_counts["glass"],
        "basicVideos": material_counts["basic"],
        "glassVideos": material_counts["glass"],
        "totalVideoBytes": total_bytes,
        "totalVideoKB": round(total_bytes / 1024.0, 2),
        "multiLodAlgorithms": sum(1 for e in ordered.values() if int(e.get("lods", 1)) > 1),
        "singleLodAlgorithms": sum(1 for e in ordered.values() if int(e.get("lods", 1)) <= 1),
        "totalFrames": total_frames,
        "totalDurationSec": round(total_duration, 2),
        "pingPong": bool(metrics.get("defaults", {}).get("pingPong", False)),
    }
    METRICS.write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"wrote {METRICS.relative_to(ROOT)} ({metrics['summary']['videos']} videos, "
          f"{metrics['summary']['totalVideoKB']:.1f} KB total)")

    if not args.no_storyboard and not wanted:
        build_storyboard(metrics, material="basic", force=args.force)
        build_storyboard(metrics, material="glass", force=args.force)
    print(f"done: {total_new} new animation(s)")


if __name__ == "__main__":
    main()
