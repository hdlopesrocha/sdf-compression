#!/usr/bin/env python3
"""Generate all figures used by the LaTeX technical report.

Reads the measured benchmark summary (assets/algorithms/comparison.json) and the
per-algorithm renders/difference maps produced by `sdfc compare`, then renders
publication-ready PNG figures into docs/report/figures/.
"""
import json, os, glob
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Polygon

HERE = os.path.abspath(os.path.dirname(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FIG = os.path.join(HERE, "figures")
ALGDIR = os.path.join(FIG, "algorithms")
os.makedirs(FIG, exist_ok=True)

with open(os.path.join(ROOT, "assets", "algorithms", "comparison.json")) as f:
    DATA = json.load(f)
ALGS = {a["name"]: a for a in DATA["algorithms"]}
ORDER = ["none", "uniform16", "deflate16", "narrowband", "wavelet", "recursive", "analytical", "hybrid"]
COLORS = {
    "none": "#4d4d4d", "uniform16": "#1f77b4", "deflate16": "#17becf",
    "narrowband": "#2ca02c", "wavelet": "#ff7f0e", "recursive": "#e377c2",
    "analytical": "#9467bd", "hybrid": "#d62728",
}
PRETTY = {
    "none": "None (uncompressed)", "uniform16": "Uniform16", "deflate16": "Deflate16",
    "narrowband": "Narrow-band", "wavelet": "Wavelet", "recursive": "Recursive (parent-pred.)",
    "analytical": "Analytical", "hybrid": "Hybrid (octree+LOD)",
}
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "figure.dpi": 180, "savefig.bbox": "tight", "axes.grid": True,
    "grid.alpha": 0.25, "grid.linewidth": 0.5,
})

def save(fig, name):
    path = os.path.join(FIG, name)
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)

# ---------------------------------------------------------------- 1. montage of renders
def montage(names, suffix, out_name, ncols=4, title_fn=None):
    n = len(names)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.4, nrows * 2.75))
    axes = np.atleast_1d(axes).ravel()
    for i in range(nrows * ncols):
        ax = axes[i]
        ax.axis("off")
        if i >= n:
            continue
        name = names[i]
        img = Image.open(os.path.join(ALGDIR, f"{name}_{suffix}.png")).convert("RGB")
        ax.imshow(img)
        ax.set_title(title_fn(name) if title_fn else PRETTY[name], fontsize=9, pad=3)
    plt.tight_layout(pad=0.5, h_pad=1.4, w_pad=0.6)
    save(fig, out_name)

montage(ORDER, "render", "algorithm_renders.png",
        title_fn=lambda n: f"{PRETTY[n]}\n({ALGS[n]['coreBytes']/1024:.0f} KB, {ALGS[n]['ratioVsGrid']:.2f}x grid)")
montage(ORDER, "diff", "algorithm_diffs.png",
        title_fn=lambda n: f"{PRETTY[n]} — field error")

# ---------------------------------------------------------------- 2. compression vs accuracy scatter
fig, ax = plt.subplots(figsize=(9.6, 4.4))
num = {n: i + 1 for i, n in enumerate(ORDER)}
x = [max(ALGS[n]["coreBytes"] / 1024.0, 0.5) for n in ORDER]
y = [max(ALGS[n]["surfaceRms"], 1e-5) for n in ORDER]
for n, xi, yi in zip(ORDER, x, y):
    ax.scatter(xi, yi, s=95, color=COLORS[n], edgecolor="black", linewidth=0.5, zorder=3)
    ax.annotate(str(num[n]), (xi, yi), xytext=(7, 5), textcoords="offset points",
                fontsize=8, weight="bold", color=COLORS[n])
    ax.plot([], [], marker="o", ls="none", color=COLORS[n], markeredgecolor="black",
            markersize=7, label=f"{num[n]}. {PRETTY[n]} — {ALGS[n]['coreBytes']/1024:.1f} KB, RMS {ALGS[n]['surfaceRms']:.5f}")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(1.4, 30000)
ax.set_ylim(1.0e-4, 8e-2)
ax.set_xlabel("Core compressed payload (KB, log scale)")
ax.set_ylabel("Surface RMS displacement (log)")
ax.set_title("Compression vs. accuracy on Stanford bunny (finest representation)")
ax.axhline(ALGS["none"]["surfaceRms"], color="#888", lw=0.8, ls="--", zorder=1)
ax.axvline(ALGS["none"]["coreBytes"] / 1024.0, color="#888", lw=0.8, ls=":", zorder=1)
ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=7.5, title="Algorithm — payload, accuracy", title_fontsize=8)
fig.subplots_adjust(right=0.56)
save(fig, "compression_scatter.png")

# ---------------------------------------------------------------- 3. storage + performance bars
fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8))
ax = axes[0]
xs = np.arange(len(ORDER))
core = [ALGS[n]["coreBytes"] / 1024.0 for n in ORDER]
ax.bar(xs, core, color=[COLORS[n] for n in ORDER], edgecolor="black", linewidth=0.4)
ax.set_yscale("log")
ax.set_xticks(xs); ax.set_xticklabels([PRETTY[n] for n in ORDER], rotation=25, ha="right")
ax.set_ylabel("Core payload (KB, log scale)")
ax.set_title("Compressed representation size")
for i, v in enumerate(core):
    ax.text(i, v * 1.3, f"{v:.1f}" if v < 100 else f"{v:.0f}", ha="center", va="bottom", fontsize=7)
ax.axhline(ALGS["none"]["coreBytes"] / 1024.0, color="#4d4d4d", ls="--", lw=0.8)
ax.set_ylim(1, max(core) * 5)
ax = axes[1]
ray = [ALGS[n]["finestRayMs"] for n in ORDER]
autoray = [ALGS[n]["autoRayMs"] for n in ORDER]
w = 0.38
ax.bar(xs - w / 2, ray, width=w, color=[COLORS[n] for n in ORDER], edgecolor="black", linewidth=0.4, label="finest LOD (640x480)")
ax.bar(xs + w / 2, autoray, width=w, color=[COLORS[n] for n in ORDER], alpha=0.45, hatch="//", edgecolor="black", linewidth=0.4, label="auto LOD 1 px (480x360)")
ax.set_xticks(xs); ax.set_xticklabels([PRETTY[n] for n in ORDER], rotation=25, ha="right")
ax.set_ylabel("Ray-march time (ms, GPU timestamps)")
ax.set_title("Rendering cost per frame")
ax.legend(loc="upper left", frameon=False)
for i, v in enumerate(ray):
    ax.text(i - w / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
save(fig, "storage_performance.png")

# ---------------------------------------------------------------- 4. LOD progression
fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.7))
for alg, marker, ls in [("hybrid", "o", "-"), ("wavelet", "s", "--"), ("recursive", "^", ":")]:
    per = ALGS[alg]["perLod"]
    lods = [p["lod"] for p in per]
    axes[0].plot(lods, [p["surfaceRms"] for p in per], marker=marker, ls=ls, color=COLORS[alg], label=f"{PRETTY[alg]} RMS")
    axes[0].plot(lods, [p["surfaceMax"] for p in per], marker=marker, ls=":", color=COLORS[alg], alpha=0.7, label=f"{PRETTY[alg]} max")
    axes[1].plot(lods, [p["normalMeanDeg"] for p in per], marker=marker, ls=ls, color=COLORS[alg], label=PRETTY[alg])
axes[0].set_yscale("log")
axes[0].set_xlabel("LOD index"); axes[0].set_ylabel("Surface error (log)")
axes[0].set_title("Progressive geometric error by LOD")
axes[0].legend(frameon=False, fontsize=7, ncol=2)
axes[1].set_xlabel("LOD index"); axes[1].set_ylabel("Mean normal error (degrees)")
axes[1].set_title("Progressive normal error by LOD")
axes[1].legend(frameon=False, fontsize=8)
for ax in axes:
    ax.set_xticks(range(0, 5))
plt.tight_layout()
save(fig, "lod_progression.png")

# ---------------------------------------------------------------- 5. LOD visual montage
fig, axes = plt.subplots(3, 5, figsize=(13.5, 8.8))
for r, alg in enumerate(["hybrid", "recursive", "wavelet"]):
    for l in range(5):
        ax = axes[r][l]
        img = Image.open(os.path.join(FIG, "lod", f"{alg}_lod{l}.png")).convert("RGB")
        ax.imshow(img); ax.axis("off")
        if r == 0:
            ax.set_title(f"LOD {l}", fontsize=10, pad=2)
        if l == 0:
            ax.text(-0.04, 0.5, PRETTY[alg], transform=ax.transAxes, rotation=90,
                    va="center", ha="right", fontsize=10, weight="bold")
plt.tight_layout(pad=0.35)
save(fig, "lod_montage.png")

# ---------------------------------------------------------------- 6. symmetry folding chart
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
labels = ["Symmetry on\n(folded)", "Symmetry off"]
vals1 = [964, 1960]; vals2 = [103.2, 207.9]
for ax, vals, title, ylab in [(axes[0], vals1, "Residual records stored", "records"),
                              (axes[1], vals2, "Core payload", "KB")]:
    bars = ax.bar(labels, vals, color=["#2ca02c", "#7f7f7f"], edgecolor="black", linewidth=0.4)
    ax.set_title(title); ax.set_ylabel(ylab)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.02, f"{v:g}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, max(vals) * 1.18)
plt.tight_layout()
save(fig, "symmetry_folding.png")

# ---------------------------------------------------------------- 7. architecture pipeline diagram
fig, ax = plt.subplots(figsize=(12.5, 7.6))
ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis("off")

def box(x, y, w, h, text, fc="#eef3fb", ec="#31527a", fs=8.2, bold=False, tc="#111"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=0.8",
                       fc=fc, ec=ec, lw=1.0, zorder=2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            zorder=3, weight="bold" if bold else "normal", color=tc)

def arrow(x1, y1, x2, y2, color="#31527a", style="-|>", lw=1.1, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=11,
                                 color=color, lw=lw, zorder=1,
                                 connectionstyle=f"arc3,rad={rad}"))

box(2, 52, 16, 7, "Source mesh\n(OBJ, rabbit.obj)", fc="#f5f5f5")
box(23, 52, 20, 7, "Mesh preprocessing\nnormalize · cap holes · samples")
box(48, 52, 21, 7, "GPU BVH + 128³ reference SDF\nMorton sort + closest point + parity")
box(74, 52, 23, 7, "GPU analysis\n3D FFT/wavelet · symmetry · primitives")
arrow(18, 55.5, 23, 55.5); arrow(43, 55.5, 48, 55.5); arrow(69, 55.5, 74, 55.5)

ax.text(2, 49.6, "Compression algorithms (selectable, compared in benchmark and live editor)",
        ha="left", fontsize=9.5, weight="bold", color="#31527a")

algs = [
    (2, "none / uniform16 /\ndeflate16\n(dense grid, zlib)", "#e8f1fb"),
    (16.8, "narrowband\n(sparse FP16 bricks\n+ sign bits)", "#e8f7ea"),
    (31.6, "wavelet\n(3D Haar/WHT,\nbitsets + int8\ndetails)", "#fff1e0"),
    (46.4, "analytical\n(primitive dictionary\n+ CSG graph)", "#f3e9fa"),
    (61.2, "recursive\n(parent-predicted local\nmodels, quantized\ncorrections, LODs)", "#fce4f1"),
    (76.0, "hybrid\n(CSG base + adaptive\noctree trilinear\nresiduals, LODs)", "#fdeaea"),
]
for x0, txt, fc in algs:
    box(x0, 31, 13.2, 13, txt, fc=fc, fs=7.4)
# distribution bus from reference SDF to every compression algorithm
centers = [2 + 13.2/2 + i*14.8 for i in range(6)]
ax.plot([centers[0], centers[-1]], [46.6, 46.6], color="#6b7f99", lw=0.8, zorder=1)
arrow(58.5, 52, 58.5, 46.6, lw=0.8, color="#6b7f99")
for x0 in centers:
    arrow(x0, 46.6, x0, 44.4, lw=0.8, color="#6b7f99")

box(2, 20, 28, 8, "GPU validation\nvolume SDF error · surface displacement\nnormals · topology · transition blending", fc="#eef7f8", ec="#1d6f78")
box(36, 20, 27, 8, "Versioned .sdfc serialization\nheader + CRC32 · INFO/EXPR/OCTREE/BOUNDS\nMETA/VALID/FLDD + optional ref chunks", fc="#f5f5f5")
box(68, 20, 29, 8, "Real-time interactive comparison\nGLFW + Vulkan + ImGui editor\nsingle / split A|B / wipe views + live stats", fc="#fff8e1", ec="#8a6d1f")
# algorithm outputs collect into GPU validation
ax.plot([centers[0], centers[-1]], [29.6, 29.6], color="#6b7f99", lw=0.8, zorder=1)
for x0 in centers:
    ax.plot([x0, x0], [31, 29.6], color="#6b7f99", lw=0.8, zorder=1)
arrow(16, 29.6, 16, 28.2, lw=0.8, color="#6b7f99")
arrow(30, 24, 36, 24); arrow(63, 24, 68, 24)

box(2, 5, 20, 9, "GPU LOD selection\nlod_select: screen-space error\northo / perspective · hysteresis\noverrides · distance fallback", fc="#e8f1fb")
box(25, 5, 20, 9, "GPU LOD activation\nlod_activate: per-node weights\nprogressive residual blending\nvalidated transition safety", fc="#e8f1fb")
box(49, 5, 20, 9, "GPU evaluator & ray marcher\nCSG + octree + trilinear residuals\n+ recursive FLDD models (poly/spectral)\nor grid/brick/wavelet fields", fc="#e8f1fb")
box(73, 5, 24, 9, "Outputs & queries\n17 debug modes · picking · PNG\noperation-specific queries\nGPU timestamps & live statistics", fc="#eef7f8", ec="#1d6f78")
arrow(50, 20, 22, 14); arrow(22, 9.5, 25, 9.5); arrow(45, 9.5, 49, 9.5); arrow(69, 9.5, 73, 9.5)
arrow(84, 20, 84, 14.2, lw=0.8, color="#8a6d1f")
save(fig, "architecture_pipeline.png")

# ---------------------------------------------------------------- 8. octree residual schematic
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), gridspec_kw={"width_ratios": [1.05, 1]})
ax = axes[0]
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.axis("off")
# quadtree cells
def quad(x, y, s, depth):
    if depth == 0:
        ax.add_patch(Rectangle((x, y), s, s, fill=False, ec="#7aa0c4", lw=0.6))
        return
    # split cells near the curve y = 0.5 + 0.18*sin(6x)
    cx, cy = x + s / 2, y + s / 2
    curve_y = 0.48 + 0.15 * np.sin(6.0 * cx)
    if abs(cy - curve_y) < 0.16 or x + s > 0.9 or y < 0.08:
        hs = s / 2
        for dx in (0, hs):
            for dy in (0, hs):
                quad(x + dx, y + dy, hs, depth - 1)
    else:
        ax.add_patch(Rectangle((x, y), s, s, fill=True, fc="#eef4fb", ec="#7aa0c4", lw=0.7))
quad(0, 0, 1, 4)
xx = np.linspace(0, 1, 300)
ax.plot(xx, 0.48 + 0.15 * np.sin(6.0 * xx), color="#c0392b", lw=2.0)
ax.fill_between(xx, 0, 0.48 + 0.15 * np.sin(6.0 * xx), color="#c0392b", alpha=0.08)
ax.set_title("Adaptive octree refinement (2D cut)", fontsize=9.5)
ax.text(0.02, 0.02, "refined near surface", fontsize=7, color="#555")

ax = axes[1]
ax.set_xlim(-0.1, 1.1); ax.set_ylim(-0.1, 1.1); ax.axis("off")
# draw cube
front = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
back = front + np.array([0.22, 0.22])
for poly, style in [(front, "-"), (back, "-")]:
    ax.add_patch(Polygon(poly, closed=True, fill=False, ec="#31527a", lw=1.1))
for i in range(4):
    ax.plot([front[i][0], back[i][0]], [front[i][1], back[i][1]], color="#31527a", lw=0.9)
corners = [(0, 0, "#1f77b4"), (1, 0, "#1f77b4"), (1, 1, "#1f77b4"), (0, 1, "#1f77b4"),
           (0.22, 0.22, "#ff7f0e"), (1.22, 0.22, "#ff7f0e"), (1.22, 1.22, "#ff7f0e"), (0.22, 1.22, "#ff7f0e")]
for cx, cy, col in corners:
    ax.scatter(cx, cy, s=55, color=col, edgecolor="black", linewidth=0.4, zorder=4)
ax.text(0.5, -0.06, "shared lattice-vertex residual values c₀ … c₇", ha="center", fontsize=8, color="#333")
ax.text(0.5, 1.37, "C(p) = Σ cᵢ · φᵢ(u),  u ∈ [−1,1]³\n(trilinear, C⁰ continuous across cells)", ha="center", fontsize=9)
ax.set_title("Progressive trilinear residual cell", fontsize=9.5)
save(fig, "octree_residual.png")

print("all figures generated")
