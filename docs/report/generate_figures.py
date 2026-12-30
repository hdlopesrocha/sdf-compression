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
_METRICS_PATH = os.path.join(ROOT, "assets", "algorithms", "image_metrics.json")
METRICS = json.load(open(_METRICS_PATH)) if os.path.exists(_METRICS_PATH) else {"algorithms": {}}


def _fmt_ms(value, estimated=False):
    return f"{'~' if estimated else ''}{value:.2f} ms"


def _fmt_flops(value):
    if value >= 1e9:
        return f"~{value / 1e9:.2f} GFLOP"
    return f"~{value / 1e6:.0f} MFLOP"


def _fmt_compress(alg):
    metrics = METRICS.get("algorithms", {}).get(alg, {})
    return f"{float(metrics.get('compressSec', 0.0)):.2f} s"


def cost_line(alg, key="render"):
    item = METRICS.get("algorithms", {}).get(alg, {}).get("images", {}).get(key)
    if not item:
        return ""
    return (
        f"{_fmt_ms(item['renderMs'], item.get('renderEstimated', False))} · "
        f"{_fmt_flops(item['flops'])} est.\ncompress {_fmt_compress(alg)}"
    )


def cost_inline(alg, key="render"):
    return cost_line(alg, key).replace("\n", " · ")


def lod_cost_line(alg, lod):
    item = next((x for x in METRICS.get("algorithms", {}).get(alg, {}).get("lods", []) if int(x["lod"]) == int(lod)), None)
    if not item:
        return ""
    return f"{_fmt_ms(item['renderMs'], item.get('renderEstimated', False))} · {_fmt_flops(item['flops'])}"
ORDER = [
    "none", "uniform16", "deflate16", "narrowband", "wavelet", "recursive",
    "self_optimizing", "symbol", "analytical", "hybrid", "predictive",
    "block_transform", "gpu_texture", "lifting_wavelet", "tensor_train",
    "adaptive", "neural_evolutionary", "neural_lod_mimic", "neural_lod_mimic_normal",
    "neural_lod_mimic_lipschitz",
    "neural_lod_mimic_lipschitz_interp",
    "neural_evolutionary_lod_mimic",
    "neural_evolutionary_mixed_lod_mimic",
    "neural_evolutionary_skeleton_lod_mimic",
    "xdf",
]
COLORS = {
    "none": "#4d4d4d", "uniform16": "#1f77b4", "deflate16": "#17becf",
    "narrowband": "#2ca02c", "wavelet": "#ff7f0e", "recursive": "#e377c2",
    "self_optimizing": "#8c564b", "symbol": "#bcbd22", "analytical": "#9467bd",
    "hybrid": "#d62728", "predictive": "#393b79", "block_transform": "#637939",
    "gpu_texture": "#8c6d31", "lifting_wavelet": "#843c39", "tensor_train": "#7b4173",
    "adaptive": "#3182bd", "neural_evolutionary": "#e6550d", "neural_lod_mimic": "#9e2a8f",
    "neural_lod_mimic_normal": "#d95f0e",
    "neural_lod_mimic_lipschitz": "#7b3294",
    "neural_lod_mimic_lipschitz_interp": "#b2182b",
    "neural_evolutionary_lod_mimic": "#006d2c",
    "neural_evolutionary_mixed_lod_mimic": "#54278f",
    "neural_evolutionary_skeleton_lod_mimic": "#c51b7d",
    "xdf": "#00897b",
}
PRETTY = {
    "none": "None (uncompressed)", "uniform16": "Uniform16", "deflate16": "Deflate16",
    "narrowband": "Narrow-band", "wavelet": "Wavelet", "recursive": "Recursive (parent-pred.)",
    "self_optimizing": "Self-optimizing", "symbol": "Symbol dictionary",
    "analytical": "Analytical", "hybrid": "Hybrid (octree+LOD)",
    "predictive": "Predictive", "block_transform": "Block transform",
    "gpu_texture": "BC4 texture", "lifting_wavelet": "Lifting wavelet",
    "tensor_train": "Tensor train", "adaptive": "Adaptive multi-codec",
    "neural_evolutionary": "Neural evolutionary",
    "neural_lod_mimic": "Neural LOD mimic",
    "neural_lod_mimic_normal": "Neural LOD mimic + normal",
    "neural_lod_mimic_lipschitz": "Neural LOD mimic + Lipschitz",
    "neural_lod_mimic_lipschitz_interp": "Neural LOD mimic + Lipschitz + interp.",
    "neural_evolutionary_lod_mimic": "Neural evolutionary + NLM",
    "neural_evolutionary_mixed_lod_mimic": "Neural evolutionary + mixed NLM",
    "neural_evolutionary_skeleton_lod_mimic": "Neural evolutionary + rabbit-skeleton NLM",
    "xdf": "XDF paged GPU runtime",
}
SHORT = {
    "none": "None", "uniform16": "Uniform16", "deflate16": "Deflate16",
    "narrowband": "Narrow-band", "wavelet": "Wavelet", "recursive": "Recursive",
    "self_optimizing": "Self-opt.", "symbol": "Symbol", "analytical": "Analytical",
    "hybrid": "Hybrid", "predictive": "Predictive", "block_transform": "Block transform",
    "gpu_texture": "BC4 texture", "lifting_wavelet": "Lifting wavelet",
    "tensor_train": "Tensor train", "adaptive": "Adaptive",
    "neural_evolutionary": "Neural evol.",
    "neural_lod_mimic": "Neural LOD mimic",
    "neural_lod_mimic_normal": "NLM + normal",
    "neural_lod_mimic_lipschitz": "NLM + Lipschitz",
    "neural_lod_mimic_lipschitz_interp": "NLM+L+interp",
    "neural_evolutionary_lod_mimic": "Nevo+NLM",
    "neural_evolutionary_mixed_lod_mimic": "Nevo+mixed NLM",
    "neural_evolutionary_skeleton_lod_mimic": "Nevo+skeleton NLM",
    "xdf": "XDF",
}
LOD_ALGS = [n for n in ORDER if ALGS[n].get("lods", 1) > 1]
LODMAP_ALGS = [n for n in ORDER if os.path.exists(os.path.join(ALGDIR, f"{n}_lodmap.png"))]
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
    # Keep report figures crisp (~300 dpi at full text width) without oversized PNGs.
    im = Image.open(path).convert("RGB")
    if im.width > 2000:
        im = im.resize((2000, round(im.height * 2000 / im.width)), Image.LANCZOS)
    im.save(path, optimize=True)
    print("wrote", path)

# ---------------------------------------------------------------- 1. montage of renders
def montage(names, suffix, out_name, ncols=5, title_fn=None):
    n = len(names)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.15, nrows * 3.05))
    axes = np.atleast_1d(axes).ravel()
    for i in range(nrows * ncols):
        ax = axes[i]
        ax.axis("off")
        if i >= n:
            continue
        name = names[i]
        img = Image.open(os.path.join(ALGDIR, f"{name}_{suffix}.png")).convert("RGB")
        ax.imshow(img)
        ax.set_title(title_fn(name) if title_fn else PRETTY[name], fontsize=8.5, pad=3)
    plt.tight_layout(pad=0.5, h_pad=1.4, w_pad=0.6)
    save(fig, out_name)

montage(ORDER, "render", "algorithm_renders.png", ncols=5,
        title_fn=lambda n: f"{PRETTY[n]}\n({ALGS[n]['coreBytes']/1024:.1f} KB, {ALGS[n]['ratioVsGrid']:.2f}x grid)\n{cost_line(n)}")
montage(ORDER, "diff", "algorithm_diffs.png", ncols=5,
        title_fn=lambda n: f"{PRETTY[n]} — field error")

# ---------------------------------------------------------------- 2. compression vs accuracy scatter
fig, ax = plt.subplots(figsize=(12.2, 5.2))
num = {n: i + 1 for i, n in enumerate(ORDER)}
x = [max(ALGS[n]["coreBytes"] / 1024.0, 0.5) for n in ORDER]
y = [max(ALGS[n]["surfaceRms"], 1e-5) for n in ORDER]
for n, xi, yi in zip(ORDER, x, y):
    ax.scatter(xi, yi, s=78, color=COLORS[n], edgecolor="black", linewidth=0.5, zorder=3)
    ax.annotate(str(num[n]), (xi, yi), xytext=(6, 5), textcoords="offset points",
                fontsize=7.5, weight="bold", color=COLORS[n])
    ax.plot([], [], marker="o", ls="none", color=COLORS[n], markeredgecolor="black",
            markersize=6, label=f"{num[n]}. {SHORT[n]} — {ALGS[n]['coreBytes']/1024:.1f} KB, RMS {ALGS[n]['surfaceRms']:.5f}")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(1.2, 30000)
ax.set_ylim(1.0e-4, 8e-2)
ax.set_xlabel("Core compressed payload (KB, log scale)")
ax.set_ylabel("Surface RMS displacement (log)")
ax.set_title("Compression vs. accuracy on Stanford bunny (finest representation)")
ax.axhline(ALGS["none"]["surfaceRms"], color="#888", lw=0.8, ls="--", zorder=1)
ax.axvline(ALGS["none"]["coreBytes"] / 1024.0, color="#888", lw=0.8, ls=":", zorder=1)
ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=6.8,
          ncol=1, title="Algorithm — payload, accuracy", title_fontsize=7.5)
fig.subplots_adjust(right=0.62)
save(fig, "compression_scatter.png")

# ---------------------------------------------------------------- 3. storage + performance bars
fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.6))
ax = axes[0]
xs = np.arange(len(ORDER))
core = [ALGS[n]["coreBytes"] / 1024.0 for n in ORDER]
ax.bar(xs, core, color=[COLORS[n] for n in ORDER], edgecolor="black", linewidth=0.4)
ax.set_yscale("log")
ax.set_xticks(xs); ax.set_xticklabels([SHORT[n] for n in ORDER], rotation=38, ha="right", fontsize=7)
ax.set_ylabel("Core payload (KB, log scale)")
ax.set_title("Compressed representation size (all codecs)")
for i, v in enumerate(core):
    ax.text(i, v * 1.28, f"{v:.1f}" if v < 100 else f"{v:.0f}", ha="center", va="bottom", fontsize=5.6)
ax.axhline(ALGS["none"]["coreBytes"] / 1024.0, color="#4d4d4d", ls="--", lw=0.8)
ax.set_ylim(1, max(core) * 6)
ax = axes[1]
ray = [ALGS[n]["finestRayMs"] for n in ORDER]
autoray = [ALGS[n]["autoRayMs"] for n in ORDER]
w = 0.38
ax.bar(xs - w / 2, ray, width=w, color=[COLORS[n] for n in ORDER], edgecolor="black", linewidth=0.4, label="finest LOD (640x480)")
ax.bar(xs + w / 2, autoray, width=w, color=[COLORS[n] for n in ORDER], alpha=0.45, hatch="//", edgecolor="black", linewidth=0.4, label="auto LOD 1 px (480x360)")
ax.set_yscale("log")
ax.set_xticks(xs); ax.set_xticklabels([SHORT[n] for n in ORDER], rotation=38, ha="right", fontsize=7)
ax.set_ylabel("Ray-march time (ms, log, GPU timestamps)")
ax.set_title("Rendering cost per frame")
ax.legend(loc="upper left", frameon=False, fontsize=7)
for i, v in enumerate(ray):
    ax.text(i - w / 2, v * 1.18, f"{v:.1f}", ha="center", va="bottom", fontsize=5.2, rotation=90)
ax.set_ylim(1, max(ray) * 5)
plt.tight_layout()
save(fig, "storage_performance.png")

# ---------------------------------------------------------------- 4. LOD progression
fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
markers = ["o", "s", "^", "v", "D", "P", "X", "*", "h", "<", ">"]
linestyles = ["-", "--", ":", "-."]
for i, alg in enumerate(LOD_ALGS):
    per = ALGS[alg]["perLod"]
    lods = [p["lod"] for p in per]
    mk = markers[i % len(markers)]
    ls = linestyles[i % len(linestyles)]
    axes[0].plot(lods, [p["surfaceRms"] for p in per], marker=mk, ls=ls, color=COLORS[alg],
                 label=SHORT[alg], markersize=5, linewidth=1.3)
    axes[1].plot(lods, [p["normalMeanDeg"] for p in per], marker=mk, ls=ls, color=COLORS[alg],
                 label=SHORT[alg], markersize=5, linewidth=1.3)
axes[0].set_yscale("log")
axes[0].set_xlabel("LOD index"); axes[0].set_ylabel("Surface RMS (log)")
axes[0].set_title("Progressive geometric error by LOD")
axes[1].set_xlabel("LOD index"); axes[1].set_ylabel("Mean normal error (degrees)")
axes[1].set_title("Progressive normal error by LOD")
for ax in axes:
    ax.set_xticks(range(0, 6))
axes[0].legend(frameon=False, fontsize=6.3, ncol=2)
axes[1].legend(frameon=False, fontsize=6.3, ncol=2)
plt.tight_layout()
save(fig, "lod_progression.png")

# ---------------------------------------------------------------- 5. LOD visual montages
def lod_image(alg, level):
    return Image.open(os.path.join(FIG, "lod", f"{alg}_lod{level}.png")).convert("RGB")

# Complete manual-LOD gallery for every multi-LOD codec (one tile per exported level),
# including the 2-, 3- and 6-LOD codecs as well as the five-LOD hierarchy codecs.
MULTI_LOD = [n for n in ORDER if len(ALGS[n].get("perLod", [])) > 1]
MAX_LODS = max(len(ALGS[n]["perLod"]) for n in MULTI_LOD)
FIG_W = 11.4
MARGIN_L, MARGIN_R, MARGIN_B = 0.10, 0.10, 0.08
LABEL_W = 1.95
COL_GAP = 0.055
IMG_W = (FIG_W - MARGIN_L - MARGIN_R - LABEL_W - COL_GAP * MAX_LODS) / MAX_LODS
IMG_H = IMG_W * 0.75
ROW_GAP = 0.07
HEADER_H = 0.34
FIG_H = HEADER_H + len(MULTI_LOD) * (IMG_H + ROW_GAP) - ROW_GAP + MARGIN_B
fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")
x0 = MARGIN_L + LABEL_W
head_y = 1 - (HEADER_H * 0.55) / FIG_H
fig.text(MARGIN_L / FIG_W, head_y, "Algorithm", fontsize=10.5, weight="bold",
         va="center", ha="left", color="#223344")
for c in range(MAX_LODS):
    cx = x0 + c * (IMG_W + COL_GAP) + IMG_W / 2
    fig.text(cx / FIG_W, head_y, f"LOD {c}", fontsize=10.5, weight="bold",
             va="center", ha="center", color="#223344")
for r, alg in enumerate(MULTI_LOD):
    per = ALGS[alg]["perLod"]
    top_in = HEADER_H + r * (IMG_H + ROW_GAP)
    bottom = 1 - (top_in + IMG_H) / FIG_H
    axlab = fig.add_axes([MARGIN_L / FIG_W, bottom, LABEL_W / FIG_W, IMG_H / FIG_H])
    axlab.axis("off")
    axlab.text(0.0, 0.61, PRETTY[alg], transform=axlab.transAxes, va="center", ha="left",
               fontsize=10.2, weight="bold", color="#111111")
    axlab.text(0.0, 0.30,
               f"{len(per)} LODs · finest RMS {per[-1]['surfaceRms']:.5f}\n"
               f"finest {cost_line(alg)}",
               transform=axlab.transAxes, va="center", ha="left",
               fontsize=6.6, color="#555555")
    for l in range(len(per)):
        x_in = x0 + l * (IMG_W + COL_GAP)
        ax = fig.add_axes([x_in / FIG_W, bottom, IMG_W / FIG_W, IMG_H / FIG_H])
        ax.imshow(lod_image(alg, l))
        ax.axis("off")
        item = next((x for x in METRICS.get("algorithms", {}).get(alg, {}).get("lods", []) if int(x["lod"]) == l), None)
        if item:
            msv = f"{'~' if item.get('renderEstimated', False) else ''}{item['renderMs']:.1f}ms"
            fv = f"~{item['flops']/1e9:.2f}GF" if item["flops"] >= 1e9 else f"~{item['flops']/1e6:.0f}MF"
            comp = f"{float(item.get('compressSec', 0.0)):.2f}s"
            lab = f"{msv} · {comp} · {fv}"
        else:
            lab = ""
        ax.text(0.02, 0.03, lab, transform=ax.transAxes, fontsize=5.5, color="white",
                va="bottom", ha="left",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="black", edgecolor="none", alpha=0.62))
save(fig, "lod_montage.png")

# Single-LOD codecs still have a manual-LOD image (LOD 0); show them in a compact 2x3 grid.
SINGLE_LOD = [n for n in ORDER if len(ALGS[n].get("perLod", [])) == 1]
S_COLS = 3
S_ROWS = (len(SINGLE_LOD) + S_COLS - 1) // S_COLS
S_FIG_W = 9.4
S_MARGIN_L, S_MARGIN_R, S_MARGIN_T, S_MARGIN_B = 0.10, 0.10, 0.10, 0.08
S_COL_GAP, S_ROW_GAP, S_TITLE_H = 0.10, 0.16, 0.50
S_IMG_W = (S_FIG_W - S_MARGIN_L - S_MARGIN_R - S_COL_GAP * (S_COLS - 1)) / S_COLS
S_IMG_H = S_IMG_W * 0.75
S_FIG_H = S_MARGIN_T + S_MARGIN_B + S_ROWS * (S_TITLE_H + S_IMG_H) + S_ROW_GAP * (S_ROWS - 1)
fig = plt.figure(figsize=(S_FIG_W, S_FIG_H), facecolor="white")
for i, alg in enumerate(SINGLE_LOD):
    r, c = divmod(i, S_COLS)
    per = ALGS[alg]["perLod"]
    x_in = S_MARGIN_L + c * (S_IMG_W + S_COL_GAP)
    top_in = S_MARGIN_T + r * (S_TITLE_H + S_IMG_H + S_ROW_GAP)
    cx = (x_in + S_IMG_W / 2) / S_FIG_W
    fig.text(cx, 1 - (top_in + 0.13) / S_FIG_H, PRETTY[alg],
             fontsize=10.5, weight="bold", va="center", ha="center", color="#111111")
    fig.text(cx, 1 - (top_in + 0.33) / S_FIG_H,
             f"LOD 0 · {per[0]['surfaceRms']:.5f} RMS · {_fmt_ms(METRICS['algorithms'][alg]['finest']['renderMs'])} · "
             f"{_fmt_compress(alg)} comp · {_fmt_flops(METRICS['algorithms'][alg]['finest']['flops'])}",
             fontsize=7.2, va="center", ha="center", color="#555555")
    bottom = 1 - (top_in + S_TITLE_H + S_IMG_H) / S_FIG_H
    ax = fig.add_axes([x_in / S_FIG_W, bottom, S_IMG_W / S_FIG_W, S_IMG_H / S_FIG_H])
    ax.imshow(lod_image(alg, 0))
    ax.axis("off")
save(fig, "lod_single_montage.png")

# ---------------------------------------------------------------- 5b. v1.5 + all LOD maps
V15 = ["predictive", "block_transform", "gpu_texture", "lifting_wavelet", "tensor_train", "adaptive"]
montage(V15, "render", "multicodec_renders.png", ncols=3,
        title_fn=lambda n: f"{PRETTY[n]}\n({ALGS[n]['coreBytes']/1024:.1f} KB, {ALGS[n]['ratioVsGrid']:.2f}x grid, RMS {ALGS[n]['surfaceRms']:.5f})\n{cost_line(n)}")
montage(V15, "diff", "multicodec_diffs.png", ncols=3,
        title_fn=lambda n: f"{PRETTY[n]} — field error")
montage([n for n in V15 if n in LODMAP_ALGS], "lodmap", "multicodec_lodmaps.png", ncols=3,
        title_fn=lambda n: f"{PRETTY[n]} — auto-LOD map")
montage(LODMAP_ALGS, "lodmap", "lodmaps_overview.png", ncols=4,
        title_fn=lambda n: PRETTY[n])

# ---------------------------------------------------------------- 5c. neural-evolutionary results
with open(os.path.join(ROOT, "models", "rabbit_evolved", "training_summary.json")) as f:
    NEURAL = json.load(f)
ab = NEURAL["ablation"]
sel = NEURAL["selected_metrics"]

fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.2))
ax = axes[0][0]
hist = ab.get("loss_history", [])
epochs = list(range(46 - len(hist), 46))
ax.plot(epochs, hist, color="#e6550d", marker="o", markersize=3.5, linewidth=1.6,
        label="final 20 epochs (recorded checkpoints)")
ax.axhline(ab["initial_loss"], color="#4d4d4d", ls="--", lw=1.0,
           label=f"initial loss {ab['initial_loss']:.4f}")
ax.axhline(ab["final_loss"], color="#2ca02c", ls=":", lw=1.0,
           label=f"final loss {ab['final_loss']:.4f}")
ax.set_xlabel("epoch"); ax.set_ylabel("normalized loss")
ax.set_title("Neural proposal MLP training loss (45 epochs)")
ax.legend(frameon=False, fontsize=7.5, loc="center right")
ax.set_ylim(0.18, 0.88)

ax = axes[0][1]
bars = ax.bar(["random proposals", "neural proposals"],
              [ab["ablation_random_best"], ab["ablation_neural_best"]],
              color=["#8c8c8c", "#e6550d"], edgecolor="black", linewidth=0.5)
for b, v in zip(bars, [ab["ablation_random_best"], ab["ablation_neural_best"]]):
    ax.text(b.get_x() + b.get_width()/2, v + 0.12, f"{v:.3f}", ha="center", fontsize=8)
ax.annotate(f"$\\Delta={ab['ablation_delta']:.3f}$ (-{100*ab['ablation_delta']/ab['ablation_random_best']:.1f}%)",
            xy=(0.5, 6.8), ha="center", fontsize=9, color="#e6550d", weight="bold")
ax.set_ylabel("normalized best fitness (lower is better)")
ax.set_title("Neural guidance ablation (seed 42)")
ax.set_ylim(0, ab["ablation_random_best"] * 1.12)

ax = axes[1][0]
labels = ["evolved root\nsurface RMS", "refined train\nSDF RMS", "refined validation\nSDF RMS"]
vals = [NEURAL["history"][0]["best_surface_rms"], sel["sdf_rms"], sel["validation_sdf_rms"]]
bars = ax.bar(labels, vals, color=["#8c8c8c", "#e6550d", "#fdae6b"], edgecolor="black", linewidth=0.5)
ax.set_yscale("log")
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width()/2, v * 1.15, f"{v:.6f}", ha="center", fontsize=7.5)
ax.set_ylabel("RMS error (log scale)")
ax.set_title("Evolution root vs. adaptive refinement")
ax.set_ylim(1e-4, 0.4)
ax.tick_params(axis="x", labelsize=7.5)

ax = axes[1][1]
seen = {}
for p in NEURAL["pareto_solutions"]:
    w = p.get("validation", {})
    key = (p["nodes"], p["serialized_bytes"])
    if key not in seen:
        seen[key] = (p["name"], p["serialized_bytes"], w.get("sdf_rms", 0),
                     w.get("surface_max", 0), w.get("normal_mean_deg", 0))
for name, byt, vrms, vmax, vnorm in seen.values():
    ax.scatter(byt, vrms, s=80, edgecolor="black", linewidth=0.5, zorder=3)
    ax.annotate(name.replace("_", " "), (byt, vrms), xytext=(6, 4), textcoords="offset points",
                fontsize=7.5)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("FLDD serialized bytes (log)")
ax.set_ylabel("independent validation SDF RMS (log)")
ax.set_title("Pareto export solutions (unique payloads)")
ax.set_xlim(120, 500000)
ax.set_ylim(0.0008, 0.5)
ax.grid(alpha=0.25)
plt.tight_layout()
save(fig, "neural_training.png")

fig, axes = plt.subplots(1, 3, figsize=(13.4, 3.9))
lm = NEURAL["lod_metrics"]
lods = [p["lod"] for p in lm]
ax = axes[0]
ax.plot(lods, [p["sdf_rms"] for p in lm], marker="o", color="#e6550d", label="SDF RMS")
ax.plot(lods, [p["surface_rms"] for p in lm], marker="s", color="#3182bd", label="Surface RMS")
ax.plot(lods, [p["surface_max"] for p in lm], marker="^", color="#31a354", label="Surface max")
ax.set_yscale("log"); ax.set_xlabel("LOD index"); ax.set_ylabel("error (log)")
ax.set_title("Trainer validation (800 exact samples)")
ax.legend(frameon=False, fontsize=7)
ax.set_xticks(range(0, 6))
ax = axes[1]
gp = ALGS["neural_evolutionary"]["perLod"]
gl = [p["lod"] for p in gp]
ax.plot(gl, [p["surfaceRms"] for p in gp], marker="o", color="#e6550d", label="Surface RMS")
ax.plot(gl, [p["surfaceMax"] for p in gp], marker="^", color="#31a354", label="Surface max")
ax.set_yscale("log"); ax.set_xlabel("LOD index"); ax.set_ylabel("error (log)")
ax.set_title("C++/GPU validation (12,000 samples)")
ax.legend(frameon=False, fontsize=7)
ax.set_xticks(range(0, 6))
ax = axes[2]
ax2 = ax.twinx()
l1 = ax.plot(gl, [p["normalMeanDeg"] for p in gp], marker="o", color="#3182bd", label="Normal mean (deg)")
l2 = ax2.plot(gl, [p["iou"] for p in gp], marker="s", color="#756bb1", label="IoU")
ax.set_xlabel("LOD index"); ax.set_ylabel("normal mean error (deg)")
ax2.set_ylabel("occupancy IoU"); ax2.set_ylim(0, 1.05)
ax.set_title("C++/GPU normal error and IoU")
lines = l1 + l2; labels = [l.get_label() for l in lines]
ax.legend(lines, labels, frameon=False, fontsize=7, loc="center right")
ax.set_xticks(range(0, 6))
plt.tight_layout()
save(fig, "neural_lod.png")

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

ax.text(2, 50.2, "Compression algorithms (selectable, compared in benchmark and live editor)",
        ha="left", fontsize=9.5, weight="bold", color="#31527a")
ax.text(2, 48.0, "Primary 8 + v1.3-1.7: self-optimizing, symbol, predictive, block transform, BC4, lifting, tensor train, adaptive, neural-evolutionary, XDF paged runtime",
        ha="left", fontsize=7.2, color="#31527a")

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
box(49, 5, 20, 9, "GPU evaluator & ray marcher\n25 codecs · FLDD types 1-15\nCSG/octree/wavelet/BC4/neural/XDF paged\nglass 8+8 render lab & queries", fc="#e8f1fb")
box(73, 5, 24, 9, "Outputs & queries\n48 debug modes · picking · PNG\noperation-specific queries\nGPU timestamps & live statistics", fc="#eef7f8", ec="#1d6f78")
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

# ---------------------------------------------------------------- 8. Neural LOD Mimic training/evaluation
NLM_DIR = os.path.join(ROOT, "models", "rabbit_lod_mimic")
if os.path.exists(os.path.join(NLM_DIR, "training_summary.json")):
    nlm = json.load(open(os.path.join(NLM_DIR, "training_summary.json")))
    nlm_eval = json.load(open(os.path.join(NLM_DIR, "evaluation_summary.json")))
    stu = nlm["student_lod_metrics"]
    mod = nlm_eval["lods"]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.0))
    lods_s = [x["lod"] for x in stu]
    lods_m = [x["lod"] for x in mod]
    ax = axes[0]
    ax.plot(lods_s, [x["validation"]["surface_rms"] for x in stu], marker="o", color="#9e2a8f",
            label="neural student surface RMS")
    ax.plot(lods_m, [x["surfaceRms"] for x in mod], marker="s", color="#1f77b4",
            label="distilled FLDD surface RMS")
    ax.plot(lods_m, [x["surfaceMax"] for x in mod], marker="^", color="#2ca02c",
            label="distilled surface max")
    ax.set_yscale("log"); ax.set_xticks(range(0, len(mod))); ax.set_xlabel("LOD index")
    ax.set_ylabel("surface error (log)"); ax.set_title("Per-LOD neural student vs distilled model")
    ax.legend(frameon=False, fontsize=7)
    ax = axes[1]
    ax.plot(lods_m, [x["sdfRms"] for x in mod], marker="o", color="#e6550d", label="distilled SDF RMS")
    ax.plot(lods_m, [x["sdfMax"] for x in mod], marker="^", color="#31a354", label="distilled SDF max")
    ax.set_yscale("log"); ax.set_xticks(range(0, len(mod))); ax.set_xlabel("LOD index")
    ax.set_ylabel("SDF error (log)"); ax.set_title("Distilled FLDD SDF error by LOD")
    ax.legend(frameon=False, fontsize=7)
    ax = axes[2]
    ax2 = ax.twinx()
    l1 = ax.plot(lods_m, [x["normalMeanDeg"] for x in mod], marker="o", color="#3182bd", label="Normal mean (deg)")
    l2 = ax2.plot(lods_m, [x["iou"] for x in mod], marker="s", color="#756bb1", label="IoU")
    ax.set_xticks(range(0, len(mod))); ax.set_xlabel("LOD index"); ax.set_ylabel("normal mean error (deg)")
    ax2.set_ylabel("occupancy IoU"); ax2.set_ylim(0, 1.05); ax.set_title("Normal error and topology IoU")
    lines = l1 + l2; ax.legend(lines, [l.get_label() for l in lines], frameon=False, fontsize=7, loc="center right")
    plt.tight_layout()
    save(fig, "neural_lod_mimic_training.png")

# ---------------------------------------------------------------- 9. Normal-aware Neural LOD Mimic comparison
NLMN_DIR = os.path.join(ROOT, "models", "rabbit_lod_mimic_normal")
if os.path.exists(os.path.join(NLMN_DIR, "training_summary.json")):
    nbase = json.load(open(os.path.join(ROOT, "models", "rabbit_lod_mimic", "evaluation_summary.json")))
    nnorm = json.load(open(os.path.join(NLMN_DIR, "evaluation_summary.json")))
    nsumm = json.load(open(os.path.join(NLMN_DIR, "training_summary.json")))
    bmod = nbase["lods"]; nmod = nnorm["lods"]
    lods_b = [x["lod"] for x in bmod]; lods_n = [x["lod"] for x in nmod]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.0))
    ax = axes[0]
    ax.plot(lods_b, [x["normalMeanDeg"] for x in bmod], marker="o", color="#9e2a8f", label="Neural LOD mimic")
    ax.plot(lods_n, [x["normalMeanDeg"] for x in nmod], marker="s", color="#d95f0e", label="+ normal-aware")
    ax.set_xticks(range(0, max(len(bmod), len(nmod)))); ax.set_xlabel("LOD index")
    ax.set_ylabel("mean normal error (degrees)")
    ax.set_title("Normal-vector error by LOD")
    ax.legend(frameon=False, fontsize=7)
    ax.annotate(f"{bmod[-1]['normalMeanDeg']:.2f}° → {nmod[-1]['normalMeanDeg']:.2f}°", xy=(0.04, 0.92), xycoords="axes fraction", fontsize=8.5, color="#b03a00")
    ax = axes[1]
    ax.plot(lods_b, [x["surfaceRms"] for x in bmod], marker="o", color="#9e2a8f", label="Neural LOD mimic")
    ax.plot(lods_n, [x["surfaceRms"] for x in nmod], marker="s", color="#d95f0e", label="+ normal-aware")
    ax.set_yscale("log"); ax.set_xticks(range(0, max(len(bmod), len(nmod)))); ax.set_xlabel("LOD index")
    ax.set_ylabel("surface RMS (log)"); ax.set_title("Surface RMS by LOD")
    ax.legend(frameon=False, fontsize=7)
    ax = axes[2]
    st = nsumm["student_lod_metrics"]
    lods_s = [x["lod"] for x in st]
    ax.plot(lods_s, [x["validation"]["surface_rms"] for x in st], marker="o", color="#9e2a8f", label="student surface RMS")
    if any("normal_mean_deg" in x.get("validation", {}) for x in st):
        ax2 = ax.twinx()
        l1 = ax.plot(lods_s, [x["validation"].get("normal_mean_deg", 0.0) for x in st], marker="s", color="#2ca02c", label="student normal head (deg)")
        ax2.set_ylabel("student normal head error (deg)")
    ax.set_xticks(range(0, len(st))); ax.set_xlabel("LOD index")
    ax.set_ylabel("student surface RMS")
    ax.set_title("Normal-aware per-LOD neural students")
    lines = ax.get_lines() + (ax2.get_lines() if 'ax2' in locals() else [])
    ax.legend(lines, [l.get_label() for l in lines], frameon=False, fontsize=7)
    plt.tight_layout()
    save(fig, "neural_lod_mimic_normal_training.png")

# ---------------------------------------------------------------- 9b. Lipschitz-constrained Neural LOD Mimic
NLML_DIR = os.path.join(ROOT, "models", "rabbit_lod_mimic_lipschitz")
if os.path.exists(os.path.join(NLML_DIR, "training_summary.json")):
    lbase = json.load(open(os.path.join(ROOT, "models", "rabbit_lod_mimic_normal", "evaluation_summary.json")))
    llip = json.load(open(os.path.join(NLML_DIR, "evaluation_summary.json")))
    lsumm = json.load(open(os.path.join(NLML_DIR, "training_summary.json")))
    bmod = lbase["lods"]; lmod = llip["lods"]
    lods_b = [x["lod"] for x in bmod]; lods_l = [x["lod"] for x in lmod]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.0))
    ax = axes[0]
    ax.plot(lods_b, [x["surfaceRms"] for x in bmod], marker="o", color="#d95f0e", label="NLM + normal")
    ax.plot(lods_l, [x["surfaceRms"] for x in lmod], marker="s", color="#7b3294", label="+ Lipschitz constraints")
    ax.set_yscale("log"); ax.set_xticks(range(0, max(len(bmod), len(lmod)))); ax.set_xlabel("LOD index")
    ax.set_ylabel("surface RMS (log)"); ax.set_title("Surface RMS by LOD")
    ax.legend(frameon=False, fontsize=7)
    ax = axes[1]
    ax.plot(lods_b, [x["normalMeanDeg"] for x in bmod], marker="o", color="#d95f0e", label="NLM + normal")
    ax.plot(lods_l, [x["normalMeanDeg"] for x in lmod], marker="s", color="#7b3294", label="+ Lipschitz constraints")
    ax.set_xticks(range(0, max(len(bmod), len(lmod)))); ax.set_xlabel("LOD index")
    ax.set_ylabel("mean normal error (degrees)"); ax.set_title("Normal-vector error by LOD")
    ax.legend(frameon=False, fontsize=7)
    ax = axes[2]
    lm = lsumm.get("lod_metrics", [])
    ls = [x["lod"] for x in lm]
    gmax = [x.get("lipschitz", {}).get("grad_norm_max", 0.0) for x in lm]
    gp99 = [x.get("lipschitz", {}).get("grad_norm_p99", 0.0) for x in lm]
    ax.plot(ls, gmax, marker="o", color="#7b3294", label="empirical grad max")
    ax.plot(ls, gp99, marker="^", color="#2ca02c", label="empirical grad p99")
    ax.axhline(1.0, color="#888", lw=0.8, ls="--", label="unit-gradient target")
    ax.axhline(float(lsumm.get("lipschitz_descriptor_lip", 1.0)), color="#b03a00", lw=0.9, ls=":", label="exported lip bound")
    ax.set_xticks(ls); ax.set_xlabel("LOD index"); ax.set_ylabel("gradient norm")
    ax.set_title("SDF gradient audit by LOD (blended field)")
    ax.legend(frameon=False, fontsize=6.5, loc="upper right")
    plt.tight_layout()
    save(fig, "neural_lod_mimic_lipschitz_training.png")

# ---------------------------------------------------------------- 9c. Interpolation-aware Lipschitz Neural LOD Mimic
NLMI_DIR = os.path.join(ROOT, "models", "rabbit_lod_mimic_lipschitz_interp")
if os.path.exists(os.path.join(NLMI_DIR, "training_summary.json")):
    ibase = json.load(open(os.path.join(ROOT, "models", "rabbit_lod_mimic_lipschitz", "evaluation_summary.json")))
    iinterp = json.load(open(os.path.join(NLMI_DIR, "evaluation_summary.json")))
    isumm = json.load(open(os.path.join(NLMI_DIR, "training_summary.json")))
    bmod = ibase["lods"]; imod = iinterp["lods"]
    lods_b = [x["lod"] for x in bmod]; lods_i = [x["lod"] for x in imod]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.0))
    ax = axes[0]
    ax.plot(lods_b, [x["surfaceRms"] for x in bmod], marker="o", color="#7b3294", label="NLM + Lipschitz")
    ax.plot(lods_i, [x["surfaceRms"] for x in imod], marker="s", color="#b2182b", label="+ interpolation-aware")
    ax.set_yscale("log"); ax.set_xticks(range(0, max(len(bmod), len(imod)))); ax.set_xlabel("LOD index")
    ax.set_ylabel("surface RMS (log)"); ax.set_title("Per-LOD endpoint surface RMS")
    ax.legend(frameon=False, fontsize=7)
    ax = axes[1]
    ib = (isumm.get("interpolation", {}).get("beforeRefit") or {})
    ia = (isumm.get("interpolation", {}).get("afterRefit") or {})
    bp = ib.get("pairs") or []; ap = ia.get("pairs") or []
    if bp and ap:
        xs = np.arange(len(bp))
        ax.bar(xs - 0.18, [p.get("mean_surface_rms", 0.0) for p in bp], width=0.34,
               color="#7b3294", edgecolor="black", linewidth=0.35, label="before refit (warm-start Lipschitz fields)")
        ax.bar(xs + 0.18, [p.get("mean_surface_rms", 0.0) for p in ap], width=0.34,
               color="#b2182b", edgecolor="black", linewidth=0.35, label="after interpolation-aware refit")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"L{p.get('lodA','?')}→L{p.get('lodB','?')}" for p in bp], fontsize=7)
        ax.set_ylabel("mean surface RMS over α")
        ax.set_title("Continuous adjacent-LOD interpolation error")
        ax.legend(frameon=False, fontsize=6.8)
    else:
        ax.axis("off")
    ax = axes[2]
    if bp and ap and ap[0].get("alphas"):
        al = [x["alpha"] for x in ap[0]["alphas"]]
        ax.plot(al, [np.mean([next((a["surface_rms"] for a in p["alphas"] if abs(a["alpha"] - x) < 1e-9), 0.0) for p in bp]) for x in al],
                marker="o", color="#7b3294", label="before")
        ax.plot(al, [np.mean([next((a["surface_rms"] for a in p["alphas"] if abs(a["alpha"] - x) < 1e-9), 0.0) for p in ap]) for x in al],
                marker="s", color="#b2182b", label="after")
    ax.set_xlabel("interpolation fraction α"); ax.set_ylabel("mean surface RMS across pairs")
    ax.set_title("Continuous LOD blend error vs α")
    ax.legend(frameon=False, fontsize=7)
    desc = float(isumm.get("lipschitz_descriptor_lip", 1.0))
    ilip = isumm.get("interpolation_lipschitz", {})
    ax.text(0.04, 0.06,
            f"descriptor lip {desc:.3f}\ninterp grad max {float(ilip.get('grad_norm_max', 0.0)):.3f}",
            transform=ax.transAxes, fontsize=7, color="#333")
    plt.tight_layout()
    save(fig, "neural_lod_mimic_lipschitz_interp_training.png")

# ---------------------------------------------------------------- 9d. Neural evolutionary + all NLM techniques
NEVO_NLM_DIR = os.path.join(ROOT, "models", "rabbit_neural_evolutionary_lod_mimic")
if os.path.exists(os.path.join(NEVO_NLM_DIR, "training_summary.json")):
    ebase = ALGS.get("neural_evolutionary", {}).get("perLod", [])
    einterp = json.load(open(os.path.join(NEVO_NLM_DIR, "evaluation_summary.json")))
    esumm = json.load(open(os.path.join(NEVO_NLM_DIR, "training_summary.json")))
    emod = einterp["lods"]
    lods_b = [x["lod"] for x in ebase]; lods_e = [x["lod"] for x in emod]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.0))
    ax = axes[0]
    ax.plot(lods_b, [x["surfaceRms"] for x in ebase], marker="o", color="#e6550d", label="Neural evolutionary")
    ax.plot(lods_e, [x["surfaceRms"] for x in emod], marker="s", color="#006d2c", label="+ all NLM techniques")
    ax.set_yscale("log"); ax.set_xticks(range(0, max(len(ebase), len(emod)))); ax.set_xlabel("LOD index")
    ax.set_ylabel("surface RMS (log)"); ax.set_title("Per-LOD endpoint surface RMS")
    ax.legend(frameon=False, fontsize=7)
    ax = axes[1]
    eb = (esumm.get("interpolation", {}).get("beforeRefit") or {})
    ea = (esumm.get("interpolation", {}).get("afterRefit") or {})
    bp = eb.get("pairs") or []; ap = ea.get("pairs") or []
    if bp and ap:
        xs = np.arange(len(bp))
        ax.bar(xs - 0.18, [p.get("mean_surface_rms", 0.0) for p in bp], width=0.34,
               color="#e6550d", edgecolor="black", linewidth=0.35, label="before refit (NLM root over evolved octree)")
        ax.bar(xs + 0.18, [p.get("mean_surface_rms", 0.0) for p in ap], width=0.34,
               color="#006d2c", edgecolor="black", linewidth=0.35, label="after all NLM techniques")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"L{p.get('lodA','?')}\u2192L{p.get('lodB','?')}" for p in bp], fontsize=7)
        ax.set_ylabel("mean surface RMS over \u03b1")
        ax.set_title("Continuous adjacent-LOD interpolation error")
        ax.legend(frameon=False, fontsize=6.8)
    else:
        ax.axis("off")
    ax = axes[2]
    if bp and ap and ap[0].get("alphas"):
        al = [x["alpha"] for x in ap[0]["alphas"]]
        ax.plot(al, [np.mean([next((a["surface_rms"] for a in p["alphas"] if abs(a["alpha"] - x) < 1e-9), 0.0) for p in bp]) for x in al],
                marker="o", color="#e6550d", label="before")
        ax.plot(al, [np.mean([next((a["surface_rms"] for a in p["alphas"] if abs(a["alpha"] - x) < 1e-9), 0.0) for p in ap]) for x in al],
                marker="s", color="#006d2c", label="after")
    ax.set_xlabel("interpolation fraction \u03b1"); ax.set_ylabel("mean surface RMS across pairs")
    ax.set_title("Continuous LOD blend error vs \u03b1")
    ax.legend(frameon=False, fontsize=7)
    desc = float(esumm.get("lipschitz_descriptor_lip", 1.0))
    ilip = esumm.get("interpolation_lipschitz", {})
    ax.text(0.04, 0.06,
            f"descriptor lip {desc:.3f}\ninterp grad max {float(ilip.get('grad_norm_max', 0.0)):.3f}",
            transform=ax.transAxes, fontsize=7, color="#333")
    plt.tight_layout()
    save(fig, "neural_evolutionary_lod_mimic_training.png")

# ---------------------------------------------------------------- 9e. Neural evolutionary + mixed-shape NLM
NEVO_MIXED_DIR = os.path.join(ROOT, "models", "rabbit_neural_evolutionary_mixed_lod_mimic")
if os.path.exists(os.path.join(NEVO_MIXED_DIR, "training_summary.json")):
    ebase = ALGS.get("neural_evolutionary", {}).get("perLod", [])
    einterp = json.load(open(os.path.join(NEVO_MIXED_DIR, "evaluation_summary.json")))
    esumm = json.load(open(os.path.join(NEVO_MIXED_DIR, "training_summary.json")))
    emod = einterp["lods"]
    lods_b = [x["lod"] for x in ebase]; lods_e = [x["lod"] for x in emod]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.0))
    ax = axes[0]
    ax.plot(lods_b, [x["surfaceRms"] for x in ebase], marker="o", color="#e6550d", label="Neural evolutionary")
    ax.plot(lods_e, [x["surfaceRms"] for x in emod], marker="s", color="#54278f", label="+ mixed-shape NLM")
    ax.set_yscale("log"); ax.set_xticks(range(0, max(len(ebase), len(emod)))); ax.set_xlabel("LOD index")
    ax.set_ylabel("surface RMS (log)"); ax.set_title("Per-LOD endpoint surface RMS")
    ax.legend(frameon=False, fontsize=7)
    ax = axes[1]
    eb = (esumm.get("interpolation", {}).get("beforeRefit") or {})
    ea = (esumm.get("interpolation", {}).get("afterRefit") or {})
    bp = eb.get("pairs") or []; ap = ea.get("pairs") or []
    if bp and ap:
        xs = np.arange(len(bp))
        ax.bar(xs - 0.18, [p.get("mean_surface_rms", 0.0) for p in bp], width=0.34,
               color="#e6550d", edgecolor="black", linewidth=0.35, label="before refit (mixed-shape NLM root over evolved octree)")
        ax.bar(xs + 0.18, [p.get("mean_surface_rms", 0.0) for p in ap], width=0.34,
               color="#54278f", edgecolor="black", linewidth=0.35, label="after all NLM techniques")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"L{p.get('lodA','?')}\u2192L{p.get('lodB','?')}" for p in bp], fontsize=7)
        ax.set_ylabel("mean surface RMS over \u03b1")
        ax.set_title("Continuous adjacent-LOD interpolation error")
        ax.legend(frameon=False, fontsize=6.8)
    else:
        ax.axis("off")
    ax = axes[2]
    if bp and ap and ap[0].get("alphas"):
        al = [x["alpha"] for x in ap[0]["alphas"]]
        ax.plot(al, [np.mean([next((a["surface_rms"] for a in p["alphas"] if abs(a["alpha"] - x) < 1e-9), 0.0) for p in bp]) for x in al],
                marker="o", color="#e6550d", label="before")
        ax.plot(al, [np.mean([next((a["surface_rms"] for a in p["alphas"] if abs(a["alpha"] - x) < 1e-9), 0.0) for p in ap]) for x in al],
                marker="s", color="#54278f", label="after")
    ax.set_xlabel("interpolation fraction \u03b1"); ax.set_ylabel("mean surface RMS across pairs")
    ax.set_title("Continuous LOD blend error vs \u03b1")
    ax.legend(frameon=False, fontsize=7)
    desc = float(esumm.get("lipschitz_descriptor_lip", 1.0))
    ilip = esumm.get("interpolation_lipschitz", {})
    ax.text(0.04, 0.06,
            f"descriptor lip {desc:.3f}\ninterp grad max {float(ilip.get('grad_norm_max', 0.0)):.3f}",
            transform=ax.transAxes, fontsize=7, color="#333")
    plt.tight_layout()
    save(fig, "neural_evolutionary_mixed_lod_mimic_training.png")

# ---------------------------------------------------------------- 9f. Neural evolutionary + rabbit-skeleton NLM
NEVO_SKEL_DIR = os.path.join(ROOT, "models", "rabbit_neural_evolutionary_skeleton_lod_mimic")
if os.path.exists(os.path.join(NEVO_SKEL_DIR, "training_summary.json")):
    ebase = ALGS.get("neural_evolutionary", {}).get("perLod", [])
    mixedbase = ALGS.get("neural_evolutionary_mixed_lod_mimic", {}).get("perLod", [])
    sinterp = json.load(open(os.path.join(NEVO_SKEL_DIR, "evaluation_summary.json")))
    ssumm = json.load(open(os.path.join(NEVO_SKEL_DIR, "training_summary.json")))
    smod = sinterp["lods"]
    lods_b = [x["lod"] for x in ebase]; lods_m = [x["lod"] for x in mixedbase]; lods_s = [x["lod"] for x in smod]
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.0))
    ax = axes[0]
    ax.plot(lods_b, [x["surfaceRms"] for x in ebase], marker="o", color="#e6550d", label="Neural evolutionary")
    if mixedbase:
        ax.plot(lods_m, [x["surfaceRms"] for x in mixedbase], marker="^", color="#54278f", label="+ mixed-shape NLM", alpha=0.85)
    ax.plot(lods_s, [x["surfaceRms"] for x in smod], marker="s", color="#c51b7d", label="+ rabbit-skeleton NLM")
    ax.set_yscale("log"); ax.set_xticks(range(0, max(len(ebase), len(smod)))); ax.set_xlabel("LOD index")
    ax.set_ylabel("surface RMS (log)"); ax.set_title("Per-LOD endpoint surface RMS")
    ax.legend(frameon=False, fontsize=7)
    ax = axes[1]
    sb = (ssumm.get("interpolation", {}).get("beforeRefit") or {})
    sa = (ssumm.get("interpolation", {}).get("afterRefit") or {})
    bp = sb.get("pairs") or []; ap = sa.get("pairs") or []
    if bp and ap:
        xs = np.arange(len(bp))
        ax.bar(xs - 0.18, [p.get("mean_surface_rms", 0.0) for p in bp], width=0.34,
               color="#e6550d", edgecolor="black", linewidth=0.35, label="before refit (skeleton-anchored root over evolved octree)")
        ax.bar(xs + 0.18, [p.get("mean_surface_rms", 0.0) for p in ap], width=0.34,
               color="#c51b7d", edgecolor="black", linewidth=0.35, label="after all NLM techniques")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"L{p.get('lodA','?')}\u2192L{p.get('lodB','?')}" for p in bp], fontsize=7)
        ax.set_ylabel("mean surface RMS over \u03b1")
        ax.set_title("Continuous adjacent-LOD interpolation error")
        ax.legend(frameon=False, fontsize=6.6)
    else:
        ax.axis("off")
    ax = axes[2]
    rf = ssumm.get("root_fit", {})
    sk = ssumm.get("skeleton", {})
    counts = rf.get("primitive_type_counts", {})
    names = list(counts.keys()); vals = [counts[k] for k in names]
    if names:
        ax.barh(range(len(names)), vals, color="#c51b7d", edgecolor="black", linewidth=0.35)
        ax.set_yticks(range(len(names))); ax.set_yticklabels([n.replace("_", " ") for n in names], fontsize=8)
        ax.invert_yaxis(); ax.set_xlabel("skeleton-anchored root shapes")
        ax.set_title("25 shapes placed around skeleton bones (9 SDF types)")
    if bp and ap and ap[0].get("alphas"):
        pass
    desc = float(ssumm.get("lipschitz_descriptor_lip", 1.0))
    ilip = ssumm.get("interpolation_lipschitz", {})
    ax.text(0.98, 0.04,
            f"{sk.get('joint_count', rf.get('skeleton_joint_count', 69))} joints / {sk.get('bone_count', rf.get('skeleton_bone_count', 68))} bones\n"
            f"{sk.get('vertebra_count', 19)} vertebrae \u00b7 {sk.get('rib_pair_count', 5)} rib pairs\n"
            f"mean anchor offset {float(rf.get('mean_anchor_deviation', 0.0)):.4f}\n"
            f"descriptor lip {desc:.3f}\ninterp grad max {float(ilip.get('grad_norm_max', 0.0)):.3f}",
            transform=ax.transAxes, fontsize=7, color="#333", ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#ccc", alpha=0.85))
    plt.tight_layout()
    save(fig, "neural_evolutionary_skeleton_lod_mimic_training.png")

# ---------------------------------------------------------------- 10. Glass 8+8 render experiment
if all("glass" in ALGS[n] for n in ORDER):
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.8))
    ax = axes[0]
    xs = np.arange(len(ORDER))
    basic = [ALGS[n]["finestRayMs"] for n in ORDER]
    glass = [ALGS[n]["glass"]["renderMs"] for n in ORDER]
    w = 0.38
    ax.bar(xs - w / 2, basic, width=w, color="#8c9bb5", edgecolor="black", linewidth=0.35, label="basic neutral (effort 1)")
    ax.bar(xs + w / 2, glass, width=w, color=[COLORS[n] for n in ORDER], edgecolor="black", linewidth=0.35, label="glass 8+8 (effort 2)")
    ax.set_yscale("log")
    ax.set_xticks(xs); ax.set_xticklabels([SHORT[n] for n in ORDER], rotation=42, ha="right", fontsize=6.5)
    ax.set_ylabel("ray-march time (ms, log, GPU timestamps)")
    ax.set_title("Basic vs glass 8+8 rendering cost by codec")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax = axes[1]
    refl = [ALGS[n]["glass"]["reflectionSteps"] for n in ORDER]
    trans = [ALGS[n]["glass"]["transmissionSteps"] for n in ORDER]
    ax.bar(xs - w / 2, refl, width=w, color="#7b8cff", edgecolor="black", linewidth=0.35, label="reflection steps")
    ax.bar(xs + w / 2, trans, width=w, color="#31a354", edgecolor="black", linewidth=0.35, label="transmission steps")
    ax.set_yscale("log")
    ax.set_xticks(xs); ax.set_xticklabels([SHORT[n] for n in ORDER], rotation=42, ha="right", fontsize=6.5)
    ax.set_ylabel("total traced steps per 640x480 frame (log)")
    ax.set_title("Glass 8+8 reflection and transmission work")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    plt.tight_layout()
    save(fig, "glass_performance.png")
    montage(ORDER, "glass", "glass_renders.png", ncols=5,
            title_fn=lambda n: (f"{PRETTY[n]}\n({ALGS[n]['coreBytes']/1024:.1f} KB, {ALGS[n]['ratioVsGrid']:.2f}x grid)\n"
                                f"glass 8+8: {ALGS[n]['glass']['renderMs']:.1f} ms · basic {ALGS[n]['finestRayMs']:.1f} ms"))

# ---------------------------------------------------------------- 11. XDF paged GPU runtime profile
if "xdf" in ALGS:
    xa = ALGS["xdf"]
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.0))
    ax = axes[0]
    names = [n for n in ("xdf", "recursive", "adaptive", "hybrid", "symbol") if n in ALGS]
    vals = [ALGS[n].get("fieldEvalsPerPixel", 0.0) for n in names]
    bars = ax.bar([SHORT[n] for n in names], vals, color=[COLORS[n] for n in names],
                  edgecolor="black", linewidth=0.4)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals + [1]) * 0.02, f"{v:.2f}",
                ha="center", va="bottom", fontsize=7)
    ax.set_ylabel("XDF field evaluations per pixel (incl. analytic normals)")
    ax.set_title("Measured per-pixel field evaluations")
    ax.tick_params(axis="x", rotation=20, labelsize=7)
    ax = axes[1]
    labels = ["XDF", "Recursive", "Adaptive"]
    hot = [xa.get("xdfHotPayloadBytes", 0) / 1024.0,
           ALGS.get("recursive", {}).get("storedFieldBytes", 0) / 1024.0,
           ALGS.get("adaptive", {}).get("runtimeFieldBytes", 0) / 1024.0]
    cold = [xa.get("xdfColdMetadataBytes", 0) / 1024.0, 0, 0]
    ax.bar(labels, hot, color=["#00897b", "#e377c2", "#3182bd"], edgecolor="black", linewidth=0.4,
           label="hot paged/field payload")
    ax.bar(labels, cold, bottom=hot, color="#c8d0da", edgecolor="black", linewidth=0.4,
           label="cold OCTREE metadata (XDF)")
    for i, (h, c) in enumerate(zip(hot, cold)):
        ax.text(i, h + c + 25, f"{h + c:.0f} KB", ha="center", fontsize=7)
    ax.set_ylabel("KB (finest LOD)")
    ax.set_title("Hot/cold payload accounting")
    ax.legend(frameon=False, fontsize=7)
    ax = axes[2]
    per = xa.get("perLod", [])
    lv = [p["lod"] for p in per]
    ax.plot(lv, [p["surfaceRms"] for p in per], marker="o", color="#00897b", label="surface RMS")
    ax.plot(lv, [p["surfaceMax"] for p in per], marker="^", color="#e67e22", label="surface max")
    ax.set_yscale("log")
    ax.set_xlabel("XDF LOD")
    ax.set_ylabel("surface error (log)")
    ax.set_title("XDF progressive error")
    ax.set_xticks(lv)
    ax.legend(frameon=False, fontsize=7)
    plt.tight_layout()
    save(fig, "xdf_runtime_profile.png")

print("all figures generated")
