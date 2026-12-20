#!/usr/bin/env python3
"""Regenerate the Photosphere & Material Lab report figures.

Renders the default neutral photosphere view, all 13 material presets in a
4-column montage, the glass/water/ice transmission comparison and the two-layer
mixer demo from the compressed hybrid bunny without recompressing the asset.
"""
from __future__ import annotations
import argparse
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "build" / "sdfc"
ASSET = ROOT / "assets" / "algorithms" / "hybrid.sdfc"
OUT = ROOT / "docs" / "report" / "figures" / "material_lab"
OUT.mkdir(parents=True, exist_ok=True)

MATERIALS = [
    ("neutral", "neutral"),
    ("glass", "glass"),
    ("water", "water"),
    ("stone", "stone"),
    ("earth", "earth"),
    ("sand", "sand"),
    ("mud", "mud"),
    ("metal", "metal"),
    ("wood", "wood"),
    ("ceramic", "ceramic"),
    ("ice", "ice"),
    ("snow", "snow"),
    ("grass", "grass"),
]


def render(out: Path, material: str, extra: list[str] | None = None,
           width: int = 640, height: int = 480):
    cmd = [
        str(BIN), "render", "--asset", str(ASSET), "--out", str(out),
        "--width", str(width), "--height", str(height),
        "--lod", "manual", "--manual-lod", "4", "--eval-effort", "2",
        "--material", material, "--sky", "photosphere", "--settle", "1",
    ] + (extra or [])
    p = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
    if p.returncode != 0:
        raise RuntimeError(f"render failed for {material} ({p.returncode}):\n{p.stdout[-4000:]}")
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def label_tile(tile: Image.Image, text: str) -> Image.Image:
    tile = tile.convert("RGB")
    draw = ImageDraw.Draw(tile)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 12)
    except Exception:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad = 4
    draw.rectangle((0, 0, tw + pad * 2 + 2, th + pad * 2 + 2), fill=(0, 0, 0))
    draw.text((pad + 1, pad), text, fill=(255, 255, 255), font=font)
    return tile


def hstack(images: list[Image.Image]) -> Image.Image:
    w = sum(i.width for i in images)
    h = max(i.height for i in images)
    out = Image.new("RGB", (w, h), (0, 0, 0))
    x = 0
    for im in images:
        out.paste(im, (x, 0))
        x += im.width
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default="", help="comma-separated: default,montage,transmission,mixer")
    args = ap.parse_args()
    wanted = {x.strip() for x in args.only.split(",") if x.strip()} or {"default", "montage", "transmission", "mixer"}

    tmp = ROOT / "build" / "material_lab_tmp"
    tmp.mkdir(parents=True, exist_ok=True)

    if "default" in wanted:
        print("Rendering default_photosphere.png ...", flush=True)
        render(OUT / "default_photosphere.png", "neutral")

    if "montage" in wanted:
        print("Rendering materials_montage.png ...", flush=True)
        tiles = []
        for slug, name in MATERIALS:
            p = render(tmp / f"mat_{slug}.png", slug, width=320, height=240)
            tiles.append(label_tile(Image.open(p), name))
        tile_w, tile_h = 320, 240
        montage = Image.new("RGB", (tile_w * 4, tile_h * 4), (0, 0, 0))
        for i, tile in enumerate(tiles):
            col, row = i % 4, i // 4
            montage.paste(tile, (col * tile_w, row * tile_h))
        montage.save(OUT / "materials_montage.png")

    if "transmission" in wanted:
        print("Rendering transmission_demo.png ...", flush=True)
        panels = []
        for slug, text in [
            ("glass", "Glass (IOR 1.50)"),
            ("water", "Water (IOR 1.333)"),
            ("ice", "Ice (translucent)"),
        ]:
            p = render(tmp / f"trans_{slug}.png", slug,
                       ["--refraction-steps", "8", "--reflection-steps", "8"], width=320, height=240)
            panels.append(label_tile(Image.open(p), text))
        hstack(panels).save(OUT / "transmission_demo.png")

    if "mixer" in wanted:
        print("Rendering mixer_demo.png ...", flush=True)
        panels = []
        p = render(tmp / "mixer_primary.png", "stone", width=320, height=240)
        panels.append(label_tile(Image.open(p), "Stone (primary)"))
        p = render(tmp / "mixer_height.png", "stone",
                   ["--material-secondary", "sand", "--material-blend", "0.45",
                    "--material-blend-mode", "height"], width=320, height=240)
        panels.append(label_tile(Image.open(p), "Stone + Sand · height 45%"))
        p = render(tmp / "mixer_noise.png", "stone",
                   ["--material-secondary", "sand", "--material-blend", "0.45",
                    "--material-blend-mode", "noise", "--material-noise-seed", "7"], width=320, height=240)
        panels.append(label_tile(Image.open(p), "Stone + Sand · noise 45% (seed 7)"))
        hstack(panels).save(OUT / "mixer_demo.png")

    print("Material lab figures written to", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
