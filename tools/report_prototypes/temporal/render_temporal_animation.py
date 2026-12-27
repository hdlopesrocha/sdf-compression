#!/usr/bin/env python3
"""Render short looping continuous-time motion clips for the web showcase.

Uses the existing Vulkan runtime (`build/sdfc render`) with the temporal
prototype motion sidecars.  Each clip samples one full 0.5 Hz oscillator period
(2 s at 24 fps = 48 frames) so the MP4 loops seamlessly.  The clips are real
GPU renders of the same compressed assets used by the temporal prototype
experiments; no image-space cross-fade or synthetic motion is used.

Outputs
-------
docs/web/media/prototypes/animations/temporal_motion_rabbit.mp4      (rigid, rabbit hybrid)
docs/web/media/prototypes/animations/temporal_motion_analytical.mp4  (similarity, analytical CSG)
docs/web/media/prototypes/animations/*_poster.webp                    (first-frame posters)
assets/prototypes/temporal_animations.json                           (measured metadata)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent
BIN = ROOT / "build" / "sdfc"
OUT_DIR = ROOT / "docs" / "web" / "media" / "prototypes" / "animations"
META_OUT = ROOT / "assets" / "prototypes" / "temporal_animations.json"

CLIPS = [
    {
        "id": "rabbit_rigid",
        "asset": "assets/algorithms/hybrid.sdfc",
        "sidecar": "assets/prototypes/temporal_rigid.motion",
        "filename": "temporal_motion_rabbit.mp4",
        "poster": "temporal_motion_rabbit_poster.webp",
        "title": "Rabbit hybrid — rigid motion",
        "description": (
            "Continuous-time rigid oscillator (0.5 Hz, 30° yaw, 0.12 translation) decoded by "
            "the Vulkan runtime from a 185-byte motion sidecar; 48 timestamp renders at 480×360."
        ),
    },
    {
        "id": "analytical_similarity",
        "asset": "assets/algorithms/analytical.sdfc",
        "sidecar": "assets/prototypes/temporal_similarity.motion",
        "filename": "temporal_motion_analytical.mp4",
        "poster": "temporal_motion_analytical_poster.webp",
        "title": "Analytical CSG — rigid + uniform scale",
        "description": (
            "Continuous-time rigid + similarity oscillator (0.5 Hz, 30° yaw, 0.12 translation, "
            "±0.08 uniform scale) decoded from a 191-byte motion sidecar at 480×360."
        ),
    },
]


def run(cmd: list[str], timeout: int = 300) -> str:
    p = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {' '.join(cmd)}\n{p.stdout[-4000:]}")
    return p.stdout


def render_clip(spec: dict, width: int, height: int, fps: int, duration: float,
                crf: int, tmp: Path) -> dict:
    out_mp4 = OUT_DIR / spec["filename"]
    out_poster = OUT_DIR / spec["poster"]
    frames = max(1, round(duration * fps))
    frame_dir = tmp / spec["id"]
    frame_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i in range(frames):
        t = i / fps
        frame = frame_dir / f"frame_{i:04d}.png"
        cmd = [
            str(BIN), "render",
            "--asset", str(ROOT / spec["asset"]),
            "--out", str(frame),
            "--width", str(width), "--height", str(height),
            "--yaw", "35", "--pitch", "18", "--distance", "2.2", "--fov", "45",
            "--material", "neutral", "--sky", "gradient", "--eval-effort", "1",
            "--motion-sidecar", str(ROOT / spec["sidecar"]),
            "--motion-t", f"{t:.6f}",
        ]
        run(cmd)
        if not frame.exists():
            raise RuntimeError(f"missing rendered frame {frame}")
    print(f"[temporal-anim] rendered {frames} frames for {spec['id']} in {time.time() - t0:.1f}s")

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-framerate", str(fps), "-start_number", "0",
        "-i", str(frame_dir / "frame_%04d.png"),
        "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    run(cmd)
    if not out_mp4.exists():
        raise RuntimeError(f"ffmpeg did not write {out_mp4}")

    # Poster from the first frame (real GPU frame, not a chart).
    try:
        from PIL import Image
        with Image.open(frame_dir / "frame_0000.png") as im:
            im.convert("RGB").save(out_poster, "WEBP", quality=86, method=6)
    except Exception as exc:  # pragma: no cover - Pillow is required for web media
        print(f"warning: poster write failed for {spec['id']}: {exc}")

    return {
        "id": spec["id"],
        "title": spec["title"],
        "description": spec["description"],
        "path": out_mp4.relative_to(ROOT).as_posix(),
        "poster": out_poster.relative_to(ROOT).as_posix() if out_poster.exists() else "",
        "asset": spec["asset"],
        "sidecar": spec["sidecar"],
        "width": width,
        "height": height,
        "fps": fps,
        "frames": frames,
        "duration_sec": duration,
        "loop": True,
        "bytes": out_mp4.stat().st_size,
        "sha256": hashlib.sha256(out_mp4.read_bytes()).hexdigest(),
        "render_wall_s": round(time.time() - t0, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--duration", type=float, default=2.0,
                    help="seconds per clip; 2.0 matches the 0.5 Hz oscillator period")
    ap.add_argument("--crf", type=int, default=22)
    args = ap.parse_args()

    if not BIN.exists():
        raise SystemExit(f"missing {BIN}; run make -j6 first")
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found on PATH")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="sdfc_temporal_anim_"))
    try:
        clips = []
        for spec in CLIPS:
            clips.append(render_clip(spec, args.width, args.height, args.fps,
                                     args.duration, args.crf, tmp))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    payload = {
        "slug": "temporal",
        "gpu": "AMD Radeon Graphics (RADV REMBRANDT)",
        "method": "Vulkan GPU sdfc render with --motion-sidecar at 24 fps over one 0.5 Hz oscillator period",
        "animations": clips,
    }
    META_OUT.write_text(json.dumps(payload, indent=2) + "\n")
    total = sum(c["bytes"] for c in clips)
    print(f"[temporal-anim] wrote {len(clips)} clips ({total / 1024:.1f} KB total) -> {META_OUT.relative_to(ROOT)}")
    for c in clips:
        print(f"  {c['id']}: {c['frames']} frames, {c['bytes'] / 1024:.1f} KB, {c['duration_sec']:.1f} s loop")


if __name__ == "__main__":
    main()
