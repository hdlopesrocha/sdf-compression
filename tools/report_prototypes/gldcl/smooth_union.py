"""Second GLDCL prototype operator: generalized smooth-union discovery.

Reference: exponential/log-sum-exp smooth union of two fixed-vocabulary spheres
(analytic implicit field, 1-Lipschitz, smooth).  Candidate grammar includes the
existing repository polynomial smooth union (shader `sminPoly`), LSE smooth
union and hard union.  The fixed-vocabulary baseline fits the single k parameter
of `sminPoly`; the discovered operator fits the LSE k parameter and is compiled
to a versioned operator definition + instance record.  A second pair of spheres
reuses the discovered definition byte-identically with a refitted k.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

import gldcl as g

PAIR_A = {
    "spheres": [((-0.55, 0.0, 0.0), 0.55), ((0.55, 0.08, 0.0), 0.50)],
    "k_true": 0.22,
    "bbox": np.array([[-1.45, 1.45], [-1.25, 1.25], [-1.0, 1.0]]),
}
PAIR_B = {
    "spheres": [((-0.50, -0.15, 0.10), 0.45), ((0.50, 0.15, -0.05), 0.55)],
    "k_true": 0.32,
    "bbox": np.array([[-1.45, 1.45], [-1.25, 1.25], [-1.0, 1.0]]),
}

CANDIDATE_FAMILIES = ("hard_union", "smin_poly", "lse_smin")


def _sphere_vals_grads(p, spheres):
    vals, grads = [], []
    for c, r in spheres:
        d = p - np.asarray(c, float)
        n = np.sqrt(np.sum(d * d, axis=1))
        vals.append(n - float(r))
        grads.append(d / np.maximum(n, 1e-9)[:, None])
    return vals, grads


def smin_poly_val(a, b, k):
    if k <= 1e-6:
        return np.minimum(a, b)
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def smin_poly_val_grad(a, b, ga, gb, k):
    if k <= 1e-6:
        swap = (b < a)[:, None]
        return np.minimum(a, b), np.where(swap, gb, ga)
    diff = np.abs(a - b)
    h = np.maximum(k - diff, 0.0) / k
    val = np.minimum(a, b) - h * h * k * 0.25
    in_blend = diff < k
    a_lt_b = a < b
    # weights for min term and quadratic correction
    wa = np.where(in_blend, np.where(a_lt_b, 1.0 - 0.5 * h, 0.5 * h), np.where(a_lt_b, 1.0, 0.0))
    wb = np.where(in_blend, np.where(a_lt_b, 0.5 * h, 1.0 - 0.5 * h), np.where(a_lt_b, 0.0, 1.0))
    return val, wa[:, None] * ga + wb[:, None] * gb


def lse_val(a, b, k):
    m = np.minimum(a, b)
    ea = np.exp(-(a - m) / k)
    eb = np.exp(-(b - m) / k)
    return m - k * np.log(ea + eb)


def lse_val_grad(a, b, ga, gb, k):
    m = np.minimum(a, b)
    ea = np.exp(-(a - m) / k)
    eb = np.exp(-(b - m) / k)
    z = ea + eb
    val = m - k * np.log(z)
    grad = (ea[:, None] * ga + eb[:, None] * gb) / z[:, None]
    return val, grad


def eval_family(p, family, k, spheres):
    (a, b), (ga, gb) = _sphere_vals_grads(p, spheres)
    if family == "hard_union":
        val = np.minimum(a, b)
        swap = (b < a)[:, None]
        grad = np.where(swap, gb, ga)
        return val, grad
    if family == "smin_poly":
        return smin_poly_val_grad(a, b, ga, gb, k)
    if family == "lse_smin":
        return lse_val_grad(a, b, ga, gb, k)
    raise ValueError(family)


def reference_vals(p, pair):
    (a, b), _ = _sphere_vals_grads(p, pair["spheres"])
    return lse_val(a, b, pair["k_true"])


def reference_vals_grads(p, pair):
    (a, b), (ga, gb) = _sphere_vals_grads(p, pair["spheres"])
    return lse_val_grad(a, b, ga, gb, pair["k_true"])


def sample_surface(rng, pair, n):
    bbox = pair["bbox"]
    out = []
    remaining = n
    for _ in range(25):
        if remaining <= 0:
            break
        m = max(4 * remaining, 256)
        p = np.stack([rng.uniform(lo, hi, m) for lo, hi in bbox], axis=-1)
        for _it in range(8):
            f, gr = reference_vals_grads(p, pair)
            g2 = np.maximum(np.sum(gr * gr, axis=1), 1e-9)
            step = (f / g2)[:, None] * gr
            sn = np.linalg.norm(step, axis=1)
            scale = np.minimum(1.0, 0.3 / np.maximum(sn, 1e-9))
            p = p - step * scale[:, None]
            p = np.clip(p, bbox[:, 0] - 0.2, bbox[:, 1] + 0.2)
        f = reference_vals(p, pair)
        take = p[np.abs(f) < 1e-8][:remaining]
        if len(take):
            out.append(take)
            remaining -= len(take)
    if remaining > 0:
        raise RuntimeError("smooth-union surface sampling failed")
    return np.concatenate(out, axis=0)


def sample_dataset(pair, n_field, n_surface, seed):
    rng = np.random.default_rng(seed)
    surf = sample_surface(rng, pair, n_surface)
    _, gr = reference_vals_grads(surf, pair)
    nrm = gr / np.maximum(np.linalg.norm(gr, axis=1, keepdims=True), 1e-9)
    near = surf + nrm * rng.uniform(-0.14, 0.14, size=(n_surface, 1))
    n_near = min(n_field // 3, len(near))
    n_uniform = n_field - n_near
    bbox = pair["bbox"]
    uni = np.stack([rng.uniform(lo, hi, n_uniform) for lo, hi in bbox], axis=-1)
    field = np.concatenate([uni, near[:n_near]], axis=0)
    return {
        "field": field,
        "field_values": reference_vals(field, pair),
        "surface": surf,
    }


def fit_k(family, p, y, pair):
    if family == "hard_union":
        pred, _ = eval_family(p, family, 0.0, pair["spheres"])
        return 0.0, float(np.sqrt(np.mean((pred - y) ** 2)))
    lo, hi = (1e-4, 0.9) if family == "smin_poly" else (0.01, 1.0)
    ks = np.linspace(lo, hi, 320)
    errs = []
    for k in ks:
        pred, _ = eval_family(p, family, float(k), pair["spheres"])
        errs.append(float(np.mean((pred - y) ** 2)))
    i = int(np.argmin(errs))
    a = float(ks[max(0, i - 1)])
    b = float(ks[min(len(ks) - 1, i + 1)])
    gr = (math.sqrt(5) - 1) / 2
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    def mse(k):
        pred, _ = eval_family(p, family, k, pair["spheres"])
        return float(np.mean((pred - y) ** 2))
    fc, fd = mse(c), mse(d)
    for _ in range(45):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = mse(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = mse(d)
    kbest = 0.5 * (a + b)
    return float(kbest), float(math.sqrt(mse(kbest)))


def compile_smooth_operator(family, k, validity="A"):
    """Serialize a smooth-blend operator definition + instance record.

    For the new LSE operator we emit a versioned definition with an explicit
    body IR (6 ops: scale, exp, add, log, scale, offset) and a 16 B call record
    carrying one float32 k parameter.  The fixed polynomial opcode is existing
    vocabulary, so its baseline pays only a 16 B expression instruction.
    """
    body_ir = ["SCALE_NEG", "EXP", "ADD", "LOG", "SCALE", "OFFSET", "RET"]
    pnames = ["k"]
    lo, hi = 0.01, 1.0
    payload = {
        "family": family, "params": pnames, "body_ir": body_ir,
        "validity": validity, "ir_version": 1,
    }
    h = hashlib.sha256(json.dumps(payload, sort_keys=True,
                                  separators=(",", ":")).encode()).hexdigest()
    header = struct.pack("<8sHHHH8sHI", g.MAGIC, 1, 1, len(pnames), len(body_ir),
                         bytes.fromhex(h[:16]), 0, len(pnames) * 8 + len(body_ir) * 16)
    schema = struct.pack("<Iff", 0, lo, hi)
    ops = b"".join(struct.pack("<HHHHHHHH", 100 + i, 0, 0, 0, 0, 0, 0, 0)
                   for i in range(len(body_ir)))
    definition = header + schema + ops
    definition += struct.pack("<I", g._adler32(definition))
    call = struct.pack("<8sII", bytes.fromhex(h[:16]), 0, len(pnames))
    instance = call + struct.pack("<f", float(np.float32(k)))
    return {
        "family": family,
        "k": float(k),
        "k_serialized": float(np.float32(k)),
        "canonical_hash": h,
        "body_ir": body_ir,
        "n_ir_ops": len(body_ir),
        "definition_bytes": len(definition),
        "instance_bytes": len(instance),
        "definition_sha256": hashlib.sha256(definition).hexdigest(),
        "definition_blob": definition,
        "instance_blob": instance,
        "validity_class": validity,
    }


def fixed_blend_bytes():
    # two sphere primitive defs (40 B), two instances (76 B), three instructions
    # (2 PRIM + 1 smooth-union op, 16 B each) = 280 B.
    return {
        "primitive_defs": 2, "instances": 2, "instructions": 3,
        "bytes": 2 * 40 + 2 * 76 + 3 * 16,
        "breakdown_bytes": {"definitions": 80, "instances": 152, "instructions": 48},
    }


def _metrics(pair, test, family, k, spheres, timing_pts, fn_grad_extra=None):
    fn = lambda q: eval_family(q, family, k, spheres)[0]
    fgrad = lambda q: eval_family(q, family, k, spheres)[1]
    fn_surf = test["surface"]
    _, gr_ref = reference_vals_grads(fn_surf, pair)
    nref = gr_ref / np.maximum(np.linalg.norm(gr_ref, axis=1, keepdims=True), 1e-9)
    field = g.field_metrics(fn, test["field"], test["field_values"])
    sign = g.sign_metrics(fn, test["field"], test["field_values"])
    surf = g.surface_metrics(fn, fgrad, fn_surf, nref)
    deriv = g.derivative_metrics(fn, fgrad, test["field"])
    grad_ref = g.gradient_comparison(fgrad,
                                     lambda q: reference_vals_grads(q, pair)[1],
                                     test["field"])
    timing = g.timed_eval(fn, timing_pts, repeats=7, warmup=2)
    gn = np.linalg.norm(fgrad(test["field"]), axis=1)
    return {
        "field": field, "sign": sign, "surface": surf, "derivative": deriv,
        "gradient_vs_reference": grad_ref, "timing": timing,
        "lipschitz": {
            "validity_class": "A" if family == "lse_smin" else "reference-control",
            "conservative_gradient_norm_bound": 1.0 if family == "lse_smin" else None,
            "empirical_max_gradient_norm": float(np.max(gn)),
            "bound_holds": bool(np.max(gn) <= 1.0 + 1e-6) if family == "lse_smin" else None,
            "note": ("LSE smooth union is non-expansive for 1-Lipschitz operands: "
                     "convex combination of unit sphere gradients, hence 1-Lipschitz; "
                     "sign-safe smooth implicit field but not exact Euclidean distance."),
        },
    }


def _discover_metrics(pair, test, timing_pts):
    # NOTE: discovery is called with separate train/val datasets; see run_experiment.
    pass


def run_experiment(seed, timing_pts, fig_dir: Path):
    t_start = time.perf_counter()
    # ---- Shape pair A ----
    train = sample_dataset(PAIR_A, 2200, 1000, seed + 201)
    val = sample_dataset(PAIR_A, 2500, 1000, seed + 202)
    test = sample_dataset(PAIR_A, 5000, 1000, seed + 203)
    rows = []
    fits = {}
    for ci, fam in enumerate(CANDIDATE_FAMILIES):
        k, train_rmse = fit_k(fam, train["field"], train["field_values"], PAIR_A)
        pred, _ = eval_family(val["field"], fam, k, PAIR_A["spheres"])
        res = pred - val["field_values"]
        val_rmse = float(np.sqrt(np.mean(res ** 2)))
        fits[fam] = (k, train_rmse, val_rmse)
        rows.append({
            "family": fam,
            "k": float(k),
            "n_params": 0 if fam == "hard_union" else 1,
            "complexity_ops": {"hard_union": 1, "smin_poly": 4, "lse_smin": 6}[fam],
            "train_rmse": float(train_rmse),
            "val_rmse": val_rmse,
            "val_max_abs": float(np.max(np.abs(res))),
        })
    best_val = min(r["val_rmse"] for r in rows)
    # Select the cheapest candidate within 2e-4 absolute (or 5% relative) validation error.
    threshold = max(1.05 * best_val, best_val + 2e-4, 2e-4)
    admissible = [r for r in rows if r["val_rmse"] <= threshold]
    selected = min(admissible, key=lambda r: (r["complexity_ops"], r["n_params"],
                                              r["val_rmse"]))
    k_sel = selected["k"]
    compiled = compile_smooth_operator("lse_smin", k_sel, validity="A")
    # use serialized float32 k for held-out validation of compiled definition
    k_compiled = compiled["k_serialized"]
    val_sel = _metrics(PAIR_A, test, "lse_smin", k_compiled, PAIR_A["spheres"],
                       timing_pts)
    base_poly = _metrics(PAIR_A, test, "smin_poly", fits["smin_poly"][0],
                         PAIR_A["spheres"], timing_pts)
    base_hard = _metrics(PAIR_A, test, "hard_union", 0.0, PAIR_A["spheres"],
                         timing_pts)
    fp32_vals = eval_family(test["field"], "lse_smin",
                            np.float32(k_compiled), PAIR_A["spheres"])[0]
    val_sel["precision"] = {
        "k_true": PAIR_A["k_true"],
        "k_recovered_double": float(k_sel),
        "k_recovered_serialized_fp32": float(k_compiled),
        "k_abs_error_double": float(abs(k_sel - PAIR_A["k_true"])),
        "fp32_eval_vs_fp64_max_abs": float(np.max(np.abs(
            fp32_vals - eval_family(test["field"], "lse_smin", k_compiled,
                                    PAIR_A["spheres"])[0]))),
    }
    compiled_bytes_one = {
        "primitive_defs": 80,
        "primitive_instances": 152,
        "primitive_instructions": 32,
        "operator_definition": compiled["definition_bytes"],
        "operator_instance_call": compiled["instance_bytes"],
        "total_bytes": 80 + 152 + 32 + compiled["definition_bytes"] + compiled["instance_bytes"],
    }
    fixed_bytes = fixed_blend_bytes()
    overhead = compiled_bytes_one["total_bytes"] - fixed_bytes["bytes"]

    # ---- Shape pair B: reuse discovered definition byte-identically ----
    train_b = sample_dataset(PAIR_B, 2200, 1000, seed + 211)
    val_b = sample_dataset(PAIR_B, 2500, 1000, seed + 212)
    test_b = sample_dataset(PAIR_B, 5000, 1000, seed + 213)
    k_b_double, train_rmse_b = fit_k("lse_smin", train_b["field"],
                                     train_b["field_values"], PAIR_B)
    compiled_b = compile_smooth_operator("lse_smin", k_b_double, validity="A")
    k_b_compiled = compiled_b["k_serialized"]
    val_b_sel = _metrics(PAIR_B, test_b, "lse_smin", k_b_compiled, PAIR_B["spheres"],
                         timing_pts)
    k_b_poly, _ = fit_k("smin_poly", train_b["field"], train_b["field_values"], PAIR_B)
    base_b_poly = _metrics(PAIR_B, test_b, "smin_poly", k_b_poly, PAIR_B["spheres"],
                           timing_pts)
    definition_same = (compiled["definition_sha256"] == compiled_b["definition_sha256"] and
                       compiled["definition_blob"] == compiled_b["definition_blob"])
    val_b_sel["precision"] = {
        "k_true": PAIR_B["k_true"],
        "k_recovered_double": float(k_b_double),
        "k_recovered_serialized_fp32": float(k_b_compiled),
        "k_abs_error_double": float(abs(k_b_double - PAIR_B["k_true"])),
    }
    shared_two = (2 * (80 + 152 + 32) + compiled["definition_bytes"] +
                  2 * compiled["instance_bytes"])
    fixed_two = 2 * fixed_bytes["bytes"]
    double_def_two = shared_two + compiled["definition_bytes"]

    runtime = time.perf_counter() - t_start

    # ---- Figure ----
    plt.rcParams.update({"font.size": 9})
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3))
    ax = axes[0]
    z0 = 0.0
    lin = np.linspace(-1.45, 1.45, 161)
    X, Y = np.meshgrid(lin, lin)
    P = np.stack([X.ravel(), Y.ravel(), np.full(X.size, z0)], axis=1)
    F_ref = reference_vals(P, PAIR_A).reshape(X.shape)
    F_lse = eval_family(P, "lse_smin", k_compiled, PAIR_A["spheres"])[0].reshape(X.shape)
    F_poly = eval_family(P, "smin_poly", fits["smin_poly"][0], PAIR_A["spheres"])[0].reshape(X.shape)
    im = ax.imshow(F_ref, extent=[lin[0], lin[-1], lin[0], lin[-1]], origin="lower",
                   cmap="RdBu_r", vmin=-0.8, vmax=0.8)
    ax.contour(X, Y, F_ref, levels=[0], colors="k", linewidths=1.3)
    ax.contour(X, Y, F_lse, levels=[0], colors="lime", linewidths=1.2, linestyles="--")
    ax.contour(X, Y, F_poly, levels=[0], colors="orange", linewidths=1.2, linestyles=":")
    ax.set_title("z=0 cross-section\nreference (black), LSE (green), poly-smin (orange)")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_aspect("equal")

    ax = axes[1]
    names = ["hard union", "fixed sminPoly", "discovered LSE"]
    ferr = [base_hard["field"]["field_rmse"],
            base_poly["field"]["field_rmse"],
            val_sel["field"]["field_rmse"]]
    serr = [base_hard["surface"]["surface_proj_rms"],
            base_poly["surface"]["surface_proj_rms"],
            val_sel["surface"]["surface_proj_rms"]]
    xx = np.arange(3)
    ax.bar(xx - 0.18, [max(v, 1e-12) for v in ferr], width=0.36, label="field RMSE")
    ax.bar(xx + 0.18, [max(v, 1e-12) for v in serr], width=0.36, label="surface RMS")
    ax.set_yscale("log")
    ax.set_ylim(1e-12, max(max(ferr), max(serr)) * 12.0)
    ax.set_xticks(xx); ax.set_xticklabels(names, fontsize=7.5)
    ax.set_ylabel("held-out error (log)")
    ax.set_title("Smooth-union accuracy on LSE reference")
    for i in range(3):
        ax.text(i - 0.18, max(ferr[i], 1e-12) * 1.6, f"{ferr[i]:.1e}", ha="center", fontsize=6.5)
        ax.text(i + 0.18, max(serr[i], 1e-12) * 1.6, f"{serr[i]:.1e}", ha="center", fontsize=6.5)
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.25, which="both")

    ax = axes[2]
    labels = ["fixed sminPoly", "discovered LSE"]
    bvals = [fixed_bytes["bytes"], compiled_bytes_one["total_bytes"]]
    tvals = [base_poly["timing"]["us_per_sample"], val_sel["timing"]["us_per_sample"]]
    ax2 = ax.twinx()
    bars = ax.bar([0, 1], bvals, width=0.45, color="#5b8db8", alpha=0.7, label="bytes")
    ax2.plot([0, 1], tvals, color="#c0392b", marker="o", lw=2, label="eval us/sample")
    ax.set_xticks([0, 1]); ax.set_xticklabels(labels)
    ax.set_ylabel("asset bytes")
    ax2.set_ylabel("eval time (us/sample)", color="#c0392b")
    ax2.set_ylim(0, max(tvals) * 1.8)
    ax.set_title("Cost trade-off (new operator definition overhead)")
    for i, (b, t) in enumerate(zip(bvals, tvals)):
        ax.text(i, b * 1.03, f"{b} B", ha="center", fontsize=7.5)
        ax2.text(i, t + max(tvals) * 0.08, f"{t:.3f} us", color="#c0392b",
                 ha="center", fontsize=7.5)
    ax.set_ylim(0, max(bvals) * 1.25)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig_path = Path(fig_dir) / "gldcl_smooth_union.png"
    fig.savefig(fig_path, dpi=170)
    plt.close(fig)

    summary = {
        "reference": {
            "operands": [{"center": list(c), "radius": r} for c, r in PAIR_A["spheres"]],
            "true_family": "lse_smin",
            "true_k": PAIR_A["k_true"],
        },
        "discovery_candidates": rows,
        "selected_family": selected["family"],
        "operator": {
            "family": compiled["family"],
            "canonical_hash": compiled["canonical_hash"],
            "definition_sha256": compiled["definition_sha256"],
            "definition_bytes": compiled["definition_bytes"],
            "instance_bytes": compiled["instance_bytes"],
            "n_ir_ops": compiled["n_ir_ops"],
            "body_ir": compiled["body_ir"],
            "definition_reused_byte_identical_on_pair_b": bool(definition_same),
            "reuse_fit_time_note": "k refitted on pair B training split only",
        },
        "validation_pair_a": val_sel,
        "baseline_poly_pair_a": {"k": fits["smin_poly"][0], **base_poly},
        "baseline_hard_pair_a": base_hard,
        "bytes_pair_a": {
            "fixed_poly": fixed_bytes,
            "discovered_lse": compiled_bytes_one,
            "discovered_minus_fixed": overhead,
            "discovered_overhead_ratio": float(overhead / fixed_bytes["bytes"]),
        },
        "reuse_pair_b": {
            "reference": {
                "operands": [{"center": list(c), "radius": r} for c, r in PAIR_B["spheres"]],
                "true_k": PAIR_B["k_true"],
            },
            "k_fit_double": float(k_b_double),
            "k_serialized_fp32": float(k_b_compiled),
            "validation": val_b_sel,
            "baseline_poly": {"k": k_b_poly, **base_b_poly},
            "shared_bytes_two_assets": shared_two,
            "fixed_poly_bytes_two_assets": fixed_two,
            "duplicated_definition_bytes_two_assets": double_def_two,
            "definition_reuse_saves_bytes": int(double_def_two - shared_two),
        },
        "runtime_seconds": float(runtime),
        "figure": str(fig_path),
    }
    return summary, fig_path
