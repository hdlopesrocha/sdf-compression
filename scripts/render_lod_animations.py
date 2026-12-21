#!/usr/bin/env python3
"""Render continuous LOD interpolation MP4 animations for every benchmark algorithm.

The runtime timeline is exact: with N exported LODs, time t in seconds maps to a
linear blend of adjacent LOD SDFs, one second per transition:
    t in [0,1)  -> LOD 0 -> LOD 1  (alpha = t)
    t in [1,2)  -> LOD 1 -> LOD 2  (alpha = t - 1)
    ...
    t in [N-2,N-1] -> LOD N-2 -> LOD N-1
Single-LOD assets render a static 1 s clip at LOD 0.

Each video is produced by the real Vulkan runtime through ``sdfc animate``,
which evaluates both adjacent LOD fields with explicit cutoff depths and
linearly blends the scalar field values (ray marching, normals and shading all
see the interpolated SDF, not an image cross-fade).  Videos are written to
docs/web/media/animations/ and metrics to assets/algorithms/lod_animation_metrics.json.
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
]

STORYBOARD_ALGS = [
    "recursive",
    "adaptive",
    "neural_evolutionary",
    "neural_lod_mimic_lipschitz",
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


def run_animate(asset: Path, out: Path, *, width: int, height: int, fps: int,
                crf: int, lod_seconds: float, hold: float, effort: int,
                material: str, sky: str) -> dict:
    cmd = [
        str(BIN), "animate", "--asset", str(asset), "--out", str(out),
        "--width", str(width), "--height", str(height), "--fps", str(fps),
        "--crf", str(crf), "--lod-seconds", str(lod_seconds), "--hold", str(hold),
        "--debug", "1", "--material", material, "--sky", sky,
        "--eval-effort", str(effort),
    ]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, timeout=7200)
    wall = time.time() - t0
    if p.returncode != 0:
        raise RuntimeError(f"animate failed for {asset.name}:\n{p.stdout[-5000:]}")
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


def build_storyboard(metrics: dict, force: bool = False) -> Path | None:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception as exc:  # pragma: no cover
        print(f"storyboard skipped: Pillow unavailable ({exc})")
        return None
    out_path = FIG / "lod_animation_storyboard.png"
    if out_path.exists() and not force:
        print(f"storyboard exists: {out_path.relative_to(ROOT)} (use --force to rebuild)")
        return out_path

    algs = metrics.get("algorithms", {})
    rows = []
    for name in STORYBOARD_ALGS:
        entry = algs.get(name)
        if not entry or not entry.get("video"):
            continue
        video = ROOT / "docs" / "web" / entry["video"]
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
    f_row = load_font_bold(16)
    f_small = load_font(13)
    f_sub = load_font(15)
    tile_w, tile_h = 286, 214
    label_h = 38
    row_header_w = 214
    pad = 14
    max_cols = max(int(e["lods"]) + 1 for _, e, _ in rows)
    header_h = 86
    row_h = tile_h + label_h + 22
    W = pad * 2 + row_header_w + max_cols * (tile_w + pad)
    H = header_h + len(rows) * row_h + pad
    sheet = Image.new("RGB", (W, H), (8, 12, 22))
    draw = ImageDraw.Draw(sheet)
    draw.text((pad, 18), "Continuous SDF LOD interpolation  ·  L0 → L1 → ... → Ln  ·  1 s per transition",
              font=f_title, fill=(235, 240, 248))
    draw.text((pad, 52),
              "Field-level linear blend evaluated by the Vulkan runtime (same ray marching, normals and shading); sampled from the exported MP4s.",
              font=f_small, fill=(140, 162, 190))

    tmp = Path(tempfile.mkdtemp(prefix="sdfc_anim_story_", dir="/tmp/opencode" if Path("/tmp/opencode").exists() else None))
    try:
        for ri, (name, entry, video) in enumerate(rows):
            lods = int(entry.get("lods", 1))
            transition = float(entry.get("transitionSec", 1.0))
            duration = float(entry.get("durationSec", max(1.0, (lods - 1) * transition)))
            base_duration = max(0.0, (lods - 1) * transition) if lods > 1 else 0.0
            y0 = header_h + ri * row_h
            draw.text((pad, y0 + 8), name, font=f_row, fill=(69, 240, 208))
            draw.text((pad, y0 + 32), f"{lods} LOD{'s' if lods != 1 else ''}", font=f_small, fill=(160, 178, 204))
            draw.text((pad, y0 + 50), f"{duration:.1f} s · {entry.get('fps', 24)} fps", font=f_small, fill=(160, 178, 204))
            draw.text((pad, y0 + 68), f"{entry.get('width', 480)}×{entry.get('height', 360)}", font=f_small, fill=(160, 178, 204))
            if lods <= 1:
                times = [0.0]
            else:
                times = [0.0] + [k * transition + 0.5 * transition for k in range(lods - 1)] + [base_duration]
            x = pad + row_header_w
            for ci, t in enumerate(times):
                frame_path = tmp / f"{name}_{ci}.png"
                ok = False
                if ci == 0:
                    src = FIG / "lod" / f"{name}_lod0.png"
                    if src.exists():
                        try:
                            im = Image.open(src).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
                            im.save(frame_path)
                            ok = True
                        except Exception:
                            ok = False
                elif ci == len(times) - 1:
                    src = FIG / "algorithms" / f"{name}_render.png"
                    if src.exists():
                        try:
                            im = Image.open(src).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
                            im.save(frame_path)
                            ok = True
                        except Exception:
                            ok = False
                if not ok:
                    ok = extract_frame(video, min(t, max(duration - 0.04, 0.0)), frame_path, tile_w, tile_h)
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--algorithms", default="", help="comma-separated algorithm names (default: all 20)")
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--crf", type=int, default=23)
    ap.add_argument("--lod-seconds", type=float, default=1.0)
    ap.add_argument("--hold", type=float, default=0.0)
    ap.add_argument("--effort", type=int, default=1)
    ap.add_argument("--material", default="neutral")
    ap.add_argument("--sky", default="photosphere")
    ap.add_argument("--force", action="store_true", help="re-render existing videos")
    ap.add_argument("--no-storyboard", action="store_true")
    args = ap.parse_args()

    if not BIN.exists():
        raise SystemExit(f"missing {BIN}; build with make -j6 app shaders")
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is required to export MP4 animations")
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
        "between adjacent LOD SDFs, one second per transition (t in [0,1) L0->L1, [1,2) L1->L2, "
        "...); single-LOD assets render a static 1 s LOD 0 clip. Neutral opaque material, "
        "photosphere sky, primary rays, debug mode 1, H.264 yuv420p MP4 with faststart. "
        "Frames rendered at the exact linear timeline; normals and raymarch steps evaluate the blended field."
    )
    metrics["defaults"] = {
        "width": args.width, "height": args.height, "fps": args.fps, "crf": args.crf,
        "lodSeconds": args.lod_seconds, "holdSec": args.hold, "evalEffort": args.effort,
        "material": args.material, "sky": args.sky,
        "interpolation": "linear scalar field blend of adjacent LOD values (explicit cutoff depths)",
        "videoFormat": "mp4 (H.264 yuv420p, +faststart)",
        "posterPattern": "media/lod/<name>_lod0.webp",
    }

    total_new = 0
    for i, name in enumerate(order, 1):
        alg = by_name[name]
        lods = int(alg.get("lods") or 1)
        asset = ROOT / "assets" / "algorithms" / f"{name}.sdfc"
        if not asset.exists():
            raise SystemExit(f"missing asset: {asset}")
        out = OUT_DIR / f"{name}_lod.mp4"
        prev = metrics["algorithms"].get(name)
        needs = args.force or not out.exists() or not prev
        if not needs:
            d = metrics.get("defaults", {})
            needs = (
                prev.get("width") != d.get("width") or prev.get("height") != d.get("height") or
                prev.get("fps") != d.get("fps") or prev.get("crf") != d.get("crf") or
                abs(float(prev.get("transitionSec", 0)) - args.lod_seconds) > 1e-6 or
                abs(float(prev.get("holdSec", 0)) - args.hold) > 1e-6 or
                int(prev.get("lods", -1)) != lods
            )
        if needs:
            total_new += 1
            print(f"[{i}/{len(order)}] {name}: rendering {lods} LOD animation ...", flush=True)
            res = run_animate(asset, out, width=args.width, height=args.height, fps=args.fps,
                              crf=args.crf, lod_seconds=args.lod_seconds, hold=args.hold,
                              effort=args.effort, material=args.material, sky=args.sky)
            info = res["info"]
            frames = int(info.get("frames", 0) or 0)
            if frames == 0:
                base = max(1.0, (lods - 1) * args.lod_seconds) if lods <= 1 else (lods - 1) * args.lod_seconds
                frames = max(1, round((base + args.hold) * args.fps))
            duration = float(frames) / float(args.fps)
            size = out.stat().st_size
            wall = float(info.get("wall", f"{res['wall']:.2f}").replace("s", "")) if "wall" in info else res["wall"]
            entry = {
                "video": f"media/animations/{name}_lod.mp4",
                "asset": f"assets/algorithms/{name}.sdfc",
                "poster": f"media/lod/{name}_lod0.webp",
                "lods": lods,
                "singleLod": lods <= 1,
                "transitionSec": args.lod_seconds,
                "transitionSegments": max(lods - 1, 0),
                "holdSec": args.hold,
                "durationSec": round(duration, 4),
                "timelineDurationSec": round(max(0.0, (lods - 1) * args.lod_seconds), 4) if lods > 1 else 0.0,
                "fps": args.fps,
                "frames": frames,
                "width": args.width,
                "height": args.height,
                "crf": args.crf,
                "videoBytes": size,
                "videoKB": round(size / 1024.0, 2),
                "renderWallSec": round(wall, 2),
                "interpolation": "linear-field-blend",
                "formula": (
                    "static LOD 0" if lods <= 1 else
                    "t in [0,1) (1-a)L0+a L1; ...; t in [k,k+1) (1-a)Lk+a L(k+1); t>=N-1 L(N-1)"
                ),
            }
            metrics["algorithms"][name] = entry
            METRICS.write_text(json.dumps(metrics, indent=2) + "\n")
            print(f"    -> {out.relative_to(ROOT)}: {size / 1024:.1f} KB, {frames} frames, {duration:.2f} s, wall {wall:.1f} s", flush=True)
        else:
            print(f"[{i}/{len(order)}] {name}: up to date ({out.relative_to(ROOT)})", flush=True)
            metrics["algorithms"][name] = prev

    # Preserve entries for non-selected algorithms and keep deterministic order.
    ordered = {n: metrics["algorithms"][n] for n in all_order if n in metrics["algorithms"]}
    for n, v in metrics["algorithms"].items():
        ordered.setdefault(n, v)
    metrics["algorithms"] = ordered
    metrics["summary"] = {
        "videos": len(ordered),
        "totalVideoBytes": sum(int(x.get("videoBytes", 0)) for x in ordered.values()),
        "totalVideoKB": round(sum(int(x.get("videoBytes", 0)) for x in ordered.values()) / 1024.0, 2),
        "multiLodVideos": sum(1 for x in ordered.values() if int(x.get("lods", 1)) > 1),
        "singleLodVideos": sum(1 for x in ordered.values() if int(x.get("lods", 1)) <= 1),
        "totalFrames": sum(int(x.get("frames", 0)) for x in ordered.values()),
        "totalDurationSec": round(sum(float(x.get("durationSec", 0.0)) for x in ordered.values()), 2),
    }
    METRICS.write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"wrote {METRICS.relative_to(ROOT)} ({len(ordered)} videos, {metrics['summary']['totalVideoKB']:.1f} KB total)")

    if not args.no_storyboard and not wanted:
        build_storyboard(metrics, force=args.force)
    print(f"done: {total_new} new animation(s)")


if __name__ == "__main__":
    main()
