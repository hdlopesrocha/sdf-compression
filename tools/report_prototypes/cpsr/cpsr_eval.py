"""CPSR bundle loader, page-local evaluators and data sources.

All CPSR evaluators operate only on bytes unpacked from a serialized CPSR bundle.
"""
from __future__ import annotations

import math
import struct
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from asset import _decode_adaptive_predictive, _reconstruct_node_rh
from common import (
    bitsf, bytes_from_u32_words, decode_half_array, decode_half_bits_scalar,
    encode_half_bits_scalar, f32, f32bits, unpack_quant_bytes, unpack_quant_words,
)
from cpsr_format import (
    CpsrBundle, FMT_BC4_PAGE, FMT_DENSE_FP16, FMT_DENSE_FP32, FMT_MISC,
    FMT_NARROW_PAGE, FMT_NARROW_PROXY, FMT_PROGRAM_PAGE,
    FMT_TRANSFORM_PAGE, FMT_TREE_PAGE, FMT_TT_PAGE, FMT_WAVELET_LEVEL,
    K_ADAPTIVE, K_BC4, K_DENSE, K_NEURAL, K_NARROWBAND, K_RECURSIVE,
    K_TENSOR_TRAIN, K_TRANSFORM, K_WAVELET, REF_NONE, ref_unpack,
)
from orig_eval import (
    ExprEvaluator, _vlen, apply_instance_folds,
    bc4_texel, clamp, combine_expr_k, decode_sparse_transform_block,
    eval_adaptive_field, eval_neural_field, eval_narrowband_from_accessor,
    eval_recursive_field, eval_wavelet_alg, mix, neural_axis_weight_plus,
    neural_poly_value, neural_residual_window, neural_rotate, neural_safe_scale,
    neural_shape_sdf, rec_axis_weight_plus, rec_model_value, sparse_transform_spec_from_header,
    trilinear_from_sampler, tt_block_values, unpack_tt_core_arrays,
)


def load_cpsr_expr(bundle: CpsrBundle) -> ExprEvaluator:
    h = bundle.header
    nd = h["expr_defs"]; ni = h["expr_insts"]; no = h["expr_ops"]
    if no == 0 and nd == 0 and ni == 0:
        return ExprEvaluator([], [], [])
    pages = bundle.pages_of_format(FMT_PROGRAM_PAGE)
    if not pages:
        raise ValueError("missing program page")
    page = pages[0]
    data = page.data
    off = 0
    defs = []
    for _ in range(nd):
        t, *p = struct.unpack_from("<I7f", data, off); off += 32
        defs.append((t, tuple(list(p) + [0.0])))
    insts = []
    for _ in range(ni):
        vals = struct.unpack_from("<I12f f 4f", data, off); off += 72
        w0 = vals[0]
        invM = list(vals[1:13])
        ds = vals[13]
        fp = list(vals[14:18])
        insts.append({"primDef": w0 & 0xFFFF, "foldFlags": (w0 >> 16) & 0xFFFF,
                      "invM": invM, "distScale": ds, "foldParams": fp})
    ops = []
    for _ in range(no):
        w0, kbits = struct.unpack_from("<2I", data, off); off += 8
        op = w0 & 0xF
        arg = (w0 >> 4) & 0xFFFF
        ops.append((op, arg, bitsf(kbits)))
    return ExprEvaluator(defs, insts, ops)


class TreeNode(dict):
    """Dict node with attribute access (mirrors OctreeNode used by evaluators)."""
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)


class CpsrTreeData:
    """Parsed page-local tree nodes/descriptors shared by hierarchical evaluators."""

    def __init__(self, bundle: CpsrBundle):
        self.bundle = bundle
        self.h = bundle.header
        self.kernel = self.h["kernel"]
        self.lod_count = self.h["lod_count"]
        self.entries_by_id = {e["page_id"]: e for e in bundle.directory}
        tree_pages = sorted(bundle.pages_of_format(FMT_TREE_PAGE), key=lambda p: p.page_id)
        # First assign global dense indices page-contiguously.
        self.page_base: Dict[int, int] = {}
        base = 0
        for pg in tree_pages:
            self.page_base[pg.page_id] = base
            base += pg.entry["node_count"]
        self.node_count = base
        self.ref_to_global: Dict[int, int] = {}
        nodes: List[Dict[str, Any] | None] = [None] * base
        for pg in tree_pages:
            e = pg.entry
            n = e["node_count"]
            pbase = self.page_base[pg.page_id]
            nodes_off = e["node_offset"]
            desc_off = e["desc_offset"]
            stride_bytes = e["desc_stride_words"] * 4
            err_off = e["err_offset"]
            # cold slice in global cold sidecar
            cold_off = e["cold_offset"]
            cold_words = e["cold_words"]
            cold_stride = e["extra1"]
            cold_bytes = self.bundle.cold[cold_off:cold_off + cold_words * 4]
            # error section: f32[n*lod_count] then u16[n*lod_count]
            L = self.lod_count
            err_f32_n = n * L * 4
            err_bytes = pg.data[err_off:err_off + err_f32_n + n * L * 2]
            err_vals = list(struct.unpack_from("<%df" % (n * L), err_bytes, 0)) if n * L else []
            rms_vals = list(struct.unpack_from("<%dH" % (n * L), err_bytes, err_f32_n)) if n * L else []
            page_payload_words = pg.payload_words()
            for li in range(n):
                raw = pg.data[nodes_off + li * 16: nodes_off + (li + 1) * 16]
                from cpsr_format import unpack_hot_node
                hd = unpack_hot_node(raw)
                packed = hd["ix"] | (hd["iy"] << 10) | (hd["iz"] << 20)
                center, half, coords = _reconstruct_node_rh(self.h["root_min"], self.h["root_max"], packed, hd["depth"])
                gi = pbase + li
                self.ref_to_global[(pg.page_id << 12) | li] = gi
                cold = list(struct.unpack_from("<%dI" % cold_stride, cold_bytes, li * cold_stride * 4)) if cold_stride else []
                if self.kernel in (K_RECURSIVE, K_NEURAL):
                    prim = struct.unpack("<i", struct.pack("<I", cold[0]))[0] if cold else 0
                    resid = struct.unpack("<i", struct.pack("<I", cold[1]))[0] if len(cold) > 1 else -1
                elif self.kernel == K_ADAPTIVE:
                    prim = struct.unpack("<i", struct.pack("<I", cold[0]))[0] if cold else 0
                    resid = struct.unpack("<i", struct.pack("<I", cold[1]))[0] if len(cold) > 1 else -1
                else:
                    prim = 0; resid = -1
                nodes[gi] = TreeNode({
                    "index": gi, "page_id": pg.page_id, "local_idx": li,
                    "page": pg, "center": center, "half": half, "depth": hd["depth"],
                    "max_lod": hd["max_lod"], "flags": hd["flags"],
                    "explanation": hd["explanation"], "coords": coords,
                    "child_ref": hd["child_ref"], "parent_ref": hd["parent_ref"],
                    "payload_ref": hd["payload_ref"], "node_type": hd["node_type"],
                    "firstChild_raw": hd["child_ref"], "parent_raw": hd["parent_ref"],
                    "primitiveCount": prim, "residualIndex": resid, "cold": cold,
                    "error_bounds": err_vals[li * L:(li + 1) * L] if L else [],
                    "rms_raw": rms_vals[li * L:(li + 1) * L] if L else [],
                    "page_payload_words": page_payload_words,
                    "desc_off": desc_off + li * 0,
                    "stride_bytes": stride_bytes,
                })
        # Resolve references to dense global indices.
        for gi, nd in enumerate(nodes):
            if nd["child_ref"] == REF_NONE:
                nd["firstChild"] = -1
            else:
                page_id, local0 = ref_unpack(nd["child_ref"])
                # Validate that 8 children are contiguous in that page.
                base_g = self.page_base[page_id] + local0
                nd["firstChild"] = base_g
            if nd["parent_ref"] == REF_NONE:
                nd["parent"] = -1
            else:
                nd["parent"] = self.ref_to_global[nd["parent_ref"]]
        self.nodes: List[Dict[str, Any]] = nodes  # type: ignore
        roots = [nd for nd in self.nodes if nd["parent"] == -1 and nd["depth"] == 0]
        if len(roots) != 1:
            # Fall back to node with minimal index among parentless.
            roots = [nd for nd in self.nodes if nd["parent"] == -1]
        if not roots:
            raise ValueError("CPSR tree has no root")
        self.root_index = roots[0]["index"]

    def node(self, idx: int):
        return self.nodes[idx]

    def descriptor_ref(self, node_idx: int):
        ref = self.nodes[node_idx]["payload_ref"]
        if ref == REF_NONE:
            return None
        return ref_unpack(ref)

    def desc_raw_words(self, page_id: int, desc_idx: int) -> Tuple[int, List[int], bytes]:
        e = self.entries_by_id[page_id]
        pg = self.bundle.page(page_id)
        stride_words = e["desc_stride_words"]
        off = e["desc_offset"] + desc_idx * stride_words * 4
        words = list(struct.unpack_from("<%dI" % stride_words, pg.data, off))
        payload_bytes = pg.payload_slice()
        return page_id, words, payload_bytes


# ---------------------------------------------------------------------------
# CPSR sources for hierarchical kernels
# ---------------------------------------------------------------------------
class CpsrRecursiveSource:
    def __init__(self, bundle: CpsrBundle):
        self.bundle = bundle
        self.tree = CpsrTreeData(bundle)
        self.h = bundle.header
        self.qbits = self.h["param_u32"][1]
        self._blend_delta = self.h["blend_delta"]
        self.expr = load_cpsr_expr(bundle)
        self._desc_cache: Dict[int, Dict[str, Any]] = {}
        self._coeff_cache: Dict[int, List[float]] = {}

    def root_index(self):
        return self.tree.root_index

    def node(self, idx: int):
        return self.tree.nodes[idx]

    def desc(self, idx: int) -> Dict[str, Any]:
        if idx in self._desc_cache:
            return self._desc_cache[idx]
        ref = self.tree.descriptor_ref(idx)
        if ref is None:
            d = {"type": 0, "flags": 0, "off": 0, "count": 0, "step": 1.0, "lip": 0.0,
                 "mask": 0, "cert": 0.0, "emp": 0.0, "page_id": 0, "payload_bytes": b""}
            self._desc_cache[idx] = d
            return d
        page_id, desc_idx = ref
        _, w, payload_bytes = self.tree.desc_raw_words(page_id, desc_idx)
        w0 = w[0]
        d = {
            "type": w0 & 0xF, "flags": (w0 >> 4) & 0xF,
            "count": (w0 >> 8) & 0xFF, "off": (w0 >> 16) & 0xFFFF,
            "step": bitsf(w[1]), "lip": bitsf(w[2]), "mask": w[3],
            "cert": bitsf(w[4]), "emp": bitsf(w[5]),
            "page_id": page_id, "payload_bytes": payload_bytes,
        }
        self._desc_cache[idx] = d
        return d

    def coeffs(self, idx: int) -> List[float]:
        if idx in self._coeff_cache:
            return self._coeff_cache[idx]
        d = self.desc(idx)
        cnt = d["count"]; bits = self.qbits; step = d["step"]
        if cnt <= 0:
            out = []
        else:
            data = d["payload_bytes"]
            off = d["off"]
            out = []
            if bits == 32:
                words = struct.unpack_from("<%dI" % cnt, data, off * 4)
                out = [bitsf(u) for u in words]
            elif bits == 16:
                for k in range(cnt):
                    word = struct.unpack_from("<I", data, (off + (k >> 1)) * 4)[0]
                    u = (word >> 16) & 0xFFFF if (k & 1) else word & 0xFFFF
                    if u >= 32768: u -= 65536
                    out.append(float(u) * step)
            else:
                for k in range(cnt):
                    word = struct.unpack_from("<I", data, (off + (k >> 2)) * 4)[0]
                    u = (word >> ((k & 3) * 8)) & 0xFF
                    if u >= 128: u -= 256
                    out.append(float(u) * step)
        self._coeff_cache[idx] = out
        return out

    def expr_value(self, p):
        return self.expr.eval(p)

    def blend_delta(self):
        return self._blend_delta

    def parent(self, idx: int):
        return self.tree.nodes[idx]["parent"]


class CpsrAdaptiveSource:
    def __init__(self, bundle: CpsrBundle):
        self.bundle = bundle
        self.tree = CpsrTreeData(bundle)
        self.h = bundle.header
        self.qbits = self.h["param_u32"][1]
        self.max_depth_v = self.h["param_u32"][2]
        self._blend_delta = self.h["blend_delta"]
        self.expr = load_cpsr_expr(bundle)
        self._desc_cache: Dict[int, Dict[str, Any]] = {}
        self._model_cache: Dict[Tuple[int, str], Any] = {}

    def root_index(self):
        return self.tree.root_index

    def max_depth(self):
        return self.max_depth_v

    def blend_delta(self):
        return self._blend_delta

    def node(self, idx: int):
        return self.tree.nodes[idx]

    def desc(self, idx: int) -> Dict[str, Any]:
        if idx in self._desc_cache:
            return self._desc_cache[idx]
        ref = self.tree.descriptor_ref(idx)
        if ref is None:
            raise ValueError("missing adaptive descriptor")
        page_id, desc_idx = ref
        _, w, payload_bytes = self.tree.desc_raw_words(page_id, desc_idx)
        orig_w0 = w[0]
        local_off = w[1] & 0xFFFFFF
        pwords = (w[1] >> 24) & 0xFF
        d = {
            "codec": orig_w0 & 0xFF, "decision": (orig_w0 >> 8) & 0xF,
            "boundType": (orig_w0 >> 12) & 1, "flags": (orig_w0 >> 16) & 0xFFFF,
            "pOff": local_off, "pWords": pwords,
            "w3": w[2], "pA_bits": w[3], "pB_bits": w[4], "pA": bitsf(w[3]), "pB": bitsf(w[4]),
            "w12": w[5], "w13": w[6], "w14": w[7], "w15": w[8],
            "lip": bitsf(w[9]),
            "coeffCount": w[6] & 0xFFFF,
            "page_id": page_id, "payload_bytes": payload_bytes,
        }
        self._desc_cache[idx] = d
        return d

    def _payload_words_slice(self, d: Dict[str, Any]) -> List[int]:
        data = d["payload_bytes"]
        off = d["pOff"]
        n = d["pWords"]
        return list(struct.unpack_from("<%dI" % n, data, off * 4)) if n else []

    def _poly_coeffs(self, idx: int, d: Dict[str, Any]) -> List[float]:
        key = (idx, "poly")
        if key in self._model_cache:
            return self._model_cache[key]
        pwords = self._payload_words_slice(d)
        qbits = self.qbits
        if qbits >= 32:
            coeff = [bitsf(pwords[k]) for k in range(10)]
        else:
            q = unpack_quant_words(pwords, 0, len(pwords), 10, qbits)
            step = d["pA"]
            coeff = [f32(float(q[k]) * step) for k in range(10)]
        self._model_cache[key] = coeff
        return coeff

    def _predictive_grid(self, idx: int, d: Dict[str, Any]) -> List[float]:
        key = (idx, "pred")
        if key in self._model_cache:
            return self._model_cache[key]
        pwords = self._payload_words_slice(d)
        grid = _decode_adaptive_predictive(
            pwords, 0, len(pwords), d["w3"], d["pA_bits"], d["pB_bits"],
            d["w12"] & 0xFF, d["w14"])
        # Runtime cache stores each value as FP16.
        grid = [decode_half_bits_scalar(encode_half_bits_scalar(v)) for v in grid]
        self._model_cache[key] = grid
        return grid

    def _model_raw(self, idx: int, p, terms: int, reduced: bool):
        d = self.desc(idx)
        codec = d["codec"]
        flags = d["flags"]
        local_lip = max(d["lip"], 0.0)
        is_rel = codec == 2 and (flags & 16) != 0
        n = self.tree.nodes[idx]
        center = n["center"]; half = max(n["half"], 1e-8)
        u = ((p[0] - center[0]) / half, (p[1] - center[1]) / half, (p[2] - center[2]) / half)
        if codec == 0:
            val = self.expr.eval(p)
        elif codec == 1:
            ev = self.expr.eval(p)
            cs = self._poly_coeffs(idx, d)
            val = ev + half * self._poly(cs, u, terms)
        elif codec == 2:
            cs = self._poly_coeffs(idx, d)
            val = half * self._poly(cs, u, terms)
        elif codec == 3:
            grid = self._predictive_grid(idx, d)
            val = half * self._trilinear_grid_half(grid, u)
        elif codec == 5:
            pwords = self._payload_words_slice(d)
            val = half * self._bc4_eval(pwords, d["pA"], d["pB"], u)
        else:
            raise NotImplementedError(f"CPSR adaptive local codec {codec} not implemented")
        return val, local_lip, is_rel

    @staticmethod
    def _poly(cs, u, terms):
        lim = 10
        if terms <= 0: lim = 1
        elif terms == 1: lim = 4
        x, y, z = u
        val = 0.0
        if lim > 0: val += cs[0]
        if lim > 1: val += cs[1] * x
        if lim > 2: val += cs[2] * y
        if lim > 3: val += cs[3] * z
        if lim > 4: val += cs[4] * x * x
        if lim > 5: val += cs[5] * x * y
        if lim > 6: val += cs[6] * x * z
        if lim > 7: val += cs[7] * y * y
        if lim > 8: val += cs[8] * y * z
        if lim > 9: val += cs[9] * z * z
        return val

    def _trilinear_grid_half(self, grid, u):
        g = [clamp((u[i] + 1.0) * 1.5, 0.0, 3.0) for i in range(3)]
        i0 = [min(int(math.floor(g[i])), 2) for i in range(3)]
        f = [clamp(g[i] - i0[i], 0.0, 1.0) for i in range(3)]
        i1 = [i0[i] + 1 for i in range(3)]
        def at(x, y, z): return grid[x + 4 * (y + 4 * z)]
        c000 = at(i0[0], i0[1], i0[2]); c100 = at(i1[0], i0[1], i0[2])
        c010 = at(i0[0], i1[1], i0[2]); c110 = at(i1[0], i1[1], i0[2])
        c001 = at(i0[0], i0[1], i1[2]); c101 = at(i1[0], i0[1], i1[2])
        c011 = at(i0[0], i1[1], i1[2]); c111 = at(i1[0], i1[1], i1[2])
        c00 = mix(c000, c100, f[0]); c10 = mix(c010, c110, f[0])
        c01 = mix(c001, c101, f[0]); c11 = mix(c011, c111, f[0])
        return mix(mix(c00, c10, f[1]), mix(c01, c11, f[1]), f[2])

    @staticmethod
    def _bc4_eval(words, offset, rng, u):
        g = [clamp((u[i] + 1.0) * 1.5, 0.0, 3.0) for i in range(3)]
        i0 = [min(int(math.floor(g[i])), 2) for i in range(3)]
        f = [clamp(g[i] - i0[i], 0.0, 1.0) for i in range(3)]
        i1 = [i0[i] + 1 for i in range(3)]
        def sample(c):
            x = int(clamp(c[0], 0, 3)); y = int(clamp(c[1], 0, 3)); z = int(clamp(c[2], 0, 3))
            w0 = words[z * 2]; w1 = words[z * 2 + 1]
            return offset + rng * bc4_texel(w0, w1, 0, x + 4 * y)
        vals = {}
        for k in range(8):
            c = (i1[0] if (k & 1) else i0[0], i1[1] if (k & 2) else i0[1], i1[2] if (k & 4) else i0[2])
            vals[k] = sample(c)
        c00 = mix(vals[0], vals[1], f[0]); c10 = mix(vals[2], vals[3], f[0])
        c01 = mix(vals[4], vals[5], f[0]); c11 = mix(vals[6], vals[7], f[0])
        return mix(mix(c00, c10, f[1]), mix(c01, c11, f[1]), f[2])

    def node_absolute(self, idx: int, p, terms: int, reduced: bool):
        path = []
        cur = idx
        for _ in range(10):
            if cur < 0: break
            path.append(cur)
            cur = self.tree.nodes[cur]["parent"]
        baseK = -1
        for k in range(len(path)):
            d = self.desc(path[k])
            if not (d["codec"] == 2 and (d["flags"] & 16) != 0):
                baseK = k; break
        startK = baseK if baseK >= 0 else len(path) - 1
        val = 0.0; max_lip = 0.0
        for k in range(startK, -1, -1):
            mv, lip, rel = self._model_raw(path[k], p, terms, reduced)
            if k == startK:
                if rel: val += mv
                else: val = mv
            else:
                val += mv
            max_lip = max(max_lip, lip)
        return val, max(max_lip, 0.0)


class CpsrNeuralSource:
    def __init__(self, bundle: CpsrBundle):
        self.bundle = bundle
        self.tree = CpsrTreeData(bundle)
        self.h = bundle.header
        self.quant_bits = self.h["param_u32"][1]
        self.max_depth = self.h["param_u32"][2]
        self.root_idx = self.tree.root_index
        self.dict_count = self.h["param_u32"][4]
        self.header15 = self.h["param_u32"][5]
        self._blend_delta = self.h["blend_delta"]
        self.blend_delta = self._blend_delta
        self._desc_cache: Dict[int, Dict[str, Any]] = {}
        self._page_ctx: Dict[int, Dict[str, Any]] = {}
        self.max_depth_v = self.max_depth

    def node(self, idx: int):
        return self.tree.nodes[idx]

    def _page_context(self, page_id: int):
        if page_id in self._page_ctx:
            return self._page_ctx[page_id]
        e = self.tree.entries_by_id[page_id]
        pg = self.bundle.page(page_id)
        payload_words = pg.payload_words()
        instr_records = e["extra0"]
        param_base_word = instr_records * 2
        ctx = {"entry": e, "page": pg, "payload_words": payload_words,
               "instr_records": instr_records, "param_base_word": param_base_word}
        self._page_ctx[page_id] = ctx
        return ctx

    def desc(self, idx: int) -> Dict[str, Any]:
        if idx in self._desc_cache:
            return self._desc_cache[idx]
        ref = self.tree.descriptor_ref(idx)
        if ref is None:
            raise ValueError("missing neural descriptor")
        page_id, desc_idx = ref
        _, w, _ = self.tree.desc_raw_words(page_id, desc_idx)
        d = {
            "kind": w[0] & 0xFF, "flags": (w[0] >> 8) & 0xFF,
            "instrStart": w[1], "instrCount": w[2],
            "lip": bitsf(w[3]), "emp": bitsf(w[4]), "cert": bitsf(w[5]),
            "evalCost": bitsf(w[6]),
            "primCount": w[7] & 0xFFFF, "dictRefCount": (w[7] >> 16) & 0xFFFF,
            "meta": w[8], "storage": bitsf(w[9]),
            "page_id": page_id,
        }
        self._desc_cache[idx] = d
        return d

    def read_param(self, ctx: Dict[str, Any], slot: int) -> float:
        base = ctx["param_base_word"]
        if self.quant_bits == 32:
            return bitsf(ctx["payload_words"][base + slot])
        word = ctx["payload_words"][base + (slot >> 1)]
        h = (word >> 16) & 0xFFFF if (slot & 1) else word & 0xFFFF
        return decode_half_bits_scalar(h)

    def eval_instructions(self, page_id: int, start_record: int, count: int, p, center, half,
                          terms: int, reduced: bool) -> float:
        ctx = self._page_context(page_id)
        pw = ctx["payload_words"]
        count = int(clamp(count, 0, 96))
        u = ((p[0] - center[0]) / max(half, 1e-8),
             (p[1] - center[1]) / max(half, 1e-8),
             (p[2] - center[2]) / max(half, 1e-8))
        stack: List[float] = []
        rp = lambda slot: self.read_param(ctx, slot)
        for ii in range(count):
            w0 = pw[(start_record + ii) * 2]
            w1 = pw[(start_record + ii) * 2 + 1]
            op = w0 & 0xF
            val = 0.0
            push = False
            if op == 0:
                prim_type = (w0 >> 4) & 0xF
                fold_flags = (w0 >> 8) & 0xFF
                param_off = w1
                centerp = (rp(param_off + 0), rp(param_off + 1), rp(param_off + 2))
                q = (rp(param_off + 3), rp(param_off + 4), rp(param_off + 5), rp(param_off + 6))
                scale = neural_safe_scale((rp(param_off + 7), rp(param_off + 8), rp(param_off + 9)))
                amp = rp(param_off + 10); bias = rp(param_off + 11)
                foldp = (rp(param_off + 20), rp(param_off + 21), rp(param_off + 22), rp(param_off + 23))
                loc = neural_rotate((p[0] - centerp[0], p[1] - centerp[1], p[2] - centerp[2]), q)
                loc = (loc[0] / scale[0], loc[1] / scale[1], loc[2] / scale[2])
                loc = apply_instance_folds(loc, fold_flags, foldp)
                d = neural_shape_sdf(prim_type, rp, param_off + 12, loc, (fold_flags & 128) != 0)
                sf = min(abs(scale[0]), min(abs(scale[1]), abs(scale[2])))
                val = amp * (sf * d) + bias
                push = True
            elif op == 9:
                off = w1; cc = (w0 >> 4) & 0xFF
                val = half * neural_poly_value(rp, off, cc, u, terms)
                push = True
            elif 2 <= op <= 8:
                if len(stack) < 2:
                    break
                b = stack.pop(); a = stack.pop()
                k = bitsf(w1)
                if op == 2: val = combine_expr_k(1, a, b, k)
                elif op == 3: val = combine_expr_k(2, a, b, k)
                elif op == 4: val = combine_expr_k(3, a, b, k)
                elif op == 5: val = combine_expr_k(4, a, b, k)
                elif op == 6: val = combine_expr_k(6, a, b, k)
                elif op == 7: val = combine_expr_k(5, a, b, k)
                else: val = a + b
                push = True
            else:
                raise NotImplementedError(f"CPSR neural opcode {op} not implemented")
            if push and len(stack) < 16:
                stack.append(val)
        d = stack[-1] if stack else 1e9
        if reduced:
            d = decode_half_bits_scalar(encode_half_bits_scalar(d))
        return d

    def model_value(self, node_idx: int, p, terms: int, reduced: bool):
        corr = 0.0
        lip = 1.0
        cur = node_idx
        base_val = 1e9
        have_base = False
        for _ in range(16):
            if cur < 0: break
            d = self.desc(cur)
            if d["instrCount"] > 0 and d["kind"] != 1:
                n = self.tree.nodes[cur]
                mv = self.eval_instructions(d["page_id"], d["instrStart"], d["instrCount"],
                                            p, n["center"], max(n["half"], 1e-8), terms, reduced)
                if d["kind"] == 0:
                    base_val = mv; have_base = True; break
                elif d["kind"] == 2:
                    if (d["flags"] & 128) != 0:
                        half_ = max(n["half"], 1e-8)
                        u = ((p[0] - n["center"][0]) / half_,
                             (p[1] - n["center"][1]) / half_,
                             (p[2] - n["center"][2]) / half_)
                        # residual window reads blendDelta only.
                        delta = max(abs(self._blend_delta), 1e-4)
                        edge = max(0.55, 1.0 - 2.0 * delta)
                        inner = max(edge - 0.30, 0.0)
                        inv = 1.0 / max(edge - inner, 1e-3)
                        def axis(v):
                            s = clamp((edge - abs(v)) * inv, 0.0, 1.0)
                            return s * s * (3.0 - 2.0 * s)
                        mv *= axis(u[0]) * axis(u[1]) * axis(u[2])
                    corr += mv
            if cur == self.root_idx:
                break
            cur = self.tree.nodes[cur]["parent"]
        return (base_val + corr) if have_base else (corr + 1e9), max(lip, 1.0)


# ---------------------------------------------------------------------------
# Sampled CPSR field evaluator
# ---------------------------------------------------------------------------
class CpsrFieldEvaluator:
    def __init__(self, bundle: CpsrBundle):
        self.bundle = bundle
        self.h = bundle.header
        self.kernel = self.h["kernel"]
        self.entries = {e["page_id"]: e for e in bundle.directory}
        self._caches: Dict[Any, Any] = {}
        if self.kernel == K_DENSE:
            self.T = self.h["param_u32"][0]
            self.dim = self.h["param_u32"][1]
            self.et = self.h["param_u32"][2]
            self._tile_arrays: Dict[int, np.ndarray] = {}
        elif self.kernel == K_NARROWBAND:
            p = self.h["param_u32"]
            self.nb_B = p[0]; self.nb_axis = p[1]; self.nb_dim = p[2]
            self.nb_total = p[3]; self.BPN = p[4]; self.coarse_dim = p[5]
            self.coarse_pid = p[6]; self.n_brick_pages = p[7]
            self.band_width = self.h["param_f32"][0]
            self._nb_words: Dict[int, List[int]] = {}
        elif self.kernel == K_WAVELET:
            p = self.h["param_u32"]
            self.wave_max_level = p[0]; self.wave_root = bitsf(p[1]); self.wave_dim = p[2]
            self._build_wavelet_levels()
        elif self.kernel == K_TRANSFORM:
            p = self.h["param_u32"]
            self.tr_B = p[0]; self.tr_axis = p[1]; self.tr_qb = p[2]
            self.tr_layers = p[3]; self.tr_mode = p[4]; self.tr_weight_pid = p[5]
            self.TBLK = p[6]; self.tiles_axis = p[7]
            wpage = bundle.page(self.tr_weight_pid)
            ww = wpage.payload_words()
            self.tr_weights = np.array([bitsf(x) for x in ww], dtype=np.float32)
            self.tr_spec = {"mode": self.tr_mode, "layers": self.tr_layers}
            self._tr_block_cache: Dict[Tuple[int, int], np.ndarray] = {}
        elif self.kernel == K_TENSOR_TRAIN:
            p = self.h["param_u32"]
            self.tt_B = p[0]; self.tt_axis = p[1]; self.tt_qb = p[2]
            self.tt_lods = p[3]; self.tt_cache_mode = p[4] != 0
            self.TBLK = p[5]; self.tiles_axis = p[6]
            self._tt_block_cache: Dict[Tuple[int, int], np.ndarray] = {}
        elif self.kernel == K_BC4:
            p = self.h["param_u32"]
            self.bc4_fmt = p[0]; self.bc4_dim = p[1]; self.bc4_axis = p[2]
            self.bc4_offset = self.h["param_f32"][0]; self.bc4_scale = self.h["param_f32"][1]
        elif self.kernel == K_RECURSIVE:
            self.rec_src = CpsrRecursiveSource(bundle)
        elif self.kernel == K_ADAPTIVE:
            self.ad_src = CpsrAdaptiveSource(bundle)
        elif self.kernel == K_NEURAL:
            self.neu_src = CpsrNeuralSource(bundle)
        else:
            raise NotImplementedError(f"CPSR kernel {self.kernel} not implemented")

    # dense
    def _tile_array(self, pid: int):
        if pid in self._tile_arrays:
            return self._tile_arrays[pid]
        pg = self.bundle.page(pid)
        T = self.T
        if pg.format == FMT_DENSE_FP32:
            arr = np.frombuffer(pg.data, dtype="<f4").reshape((T, T, T))
        elif pg.format == FMT_DENSE_FP16:
            raw = np.frombuffer(pg.data, dtype="<u2")
            arr = decode_half_array(raw).reshape((T, T, T))
        else:
            raise ValueError("bad dense page format")
        self._tile_arrays[pid] = arr
        return arr

    def _dense_voxel(self, x, y, z):
        T = self.T
        nt = self.dim // T
        tx = x // T; ty = y // T; tz = z // T
        pid = tx + nt * (ty + nt * tz)
        arr = self._tile_array(pid)
        return float(arr[z % T, y % T, x % T])

    # narrowband
    def _nb_page_words(self, pid: int):
        if pid in self._nb_words:
            return self._nb_words[pid]
        words = self.bundle.page(pid).payload_words()
        self._nb_words[pid] = words
        return words

    def _narrow_field(self, p):
        def lookup(brick_idx):
            pid = brick_idx // self.BPN
            local = brick_idx % self.BPN
            words = self._nb_page_words(pid)
            w = words[local >> 1]
            return (w >> 16) & 0xFFFF if (local & 1) else w & 0xFFFF
        def sign(brick_idx):
            pid = brick_idx // self.BPN
            local = brick_idx % self.BPN
            words = self._nb_page_words(pid)
            return ((words[64 + (local >> 5)] >> (local & 31)) & 1) != 0
        def bh(brick_idx, code_minus1, corner):
            pid = brick_idx // self.BPN
            words = self._nb_page_words(pid)
            w = words[code_minus1 + (corner >> 1)]
            h = (w >> 16) & 0xFFFF if (corner & 1) else w & 0xFFFF
            return decode_half_bits_scalar(h)
        proxy_words = self._nb_page_words(self.coarse_pid)
        def ch(index):
            w = proxy_words[index >> 1]
            h = (w >> 16) & 0xFFFF if (index & 1) else w & 0xFFFF
            return decode_half_bits_scalar(h)
        return eval_narrowband_from_accessor(
            p, self.nb_dim, self.h["grid_min"], self.h["grid_max"], self.band_width,
            self.nb_B, self.nb_axis, lookup, sign, bh, ch, self.coarse_dim)

    # wavelet
    def _build_wavelet_levels(self):
        pages = sorted(self.bundle.pages_of_format(FMT_WAVELET_LEVEL), key=lambda pg: pg.entry["extra0"])
        levels = []
        for pg in pages:
            words = pg.payload_words()
            l, cells, bwc, pwc, cb_len, scale_bits, _, _ = words[:8]
            bits = words[8:8 + bwc]
            pref = words[8 + bwc:8 + bwc + pwc]
            coeff_words = words[8 + bwc + pwc:]
            cb = bytes_from_u32_words(coeff_words)
            levels.append({"bits": bits, "prefix": pref, "coeff_bytes": cb, "scale": bitsf(scale_bits)})
        self.wave_levels = levels

    # block transform
    def _tr_page_and_local(self, bi: int):
        axis = self.tr_axis if self.kernel == K_TRANSFORM else self.tt_axis
        TBLK = self.TBLK
        bx = bi % axis; by = (bi // axis) % axis; bz = bi // (axis * axis)
        tx = bx // TBLK; ty = by // TBLK; tz = bz // TBLK
        pid = tx + self.tiles_axis * (ty + self.tiles_axis * tz)
        local = (bx % TBLK) + TBLK * ((by % TBLK) + TBLK * (bz % TBLK))
        return pid, local

    def _tr_block_layer(self, bi: int, layer: int) -> np.ndarray:
        key = (bi, layer)
        if key in self._tr_block_cache:
            return self._tr_block_cache[key]
        pid, local = self._tr_page_and_local(bi)
        pg = self.bundle.page(pid)
        e = pg.entry
        desc_off = e["desc_offset"] + local * e["desc_stride_words"] * 4
        w = list(struct.unpack_from("<8I", pg.data, desc_off))
        K = w[0]; K_w1 = w[1]; idx_off = w[2]; coeff_off = w[3]
        step = bitsf(w[4]); max_err = bitsf(w[5]); rms = bitsf(w[6])
        if K_w1 == 0xFFFFFFFF:
            cum = (0, 0, 0); allf = True
        else:
            cum = (K_w1 & 0x3FF, (K_w1 >> 10) & 0x3FF, (K_w1 >> 20) & 0x3FF); allf = False
        desc = {"K": K, "cum": cum, "cum_all_ffff": allf, "idx_off": idx_off,
                "coeff_off": coeff_off, "step": step, "maxErr": max_err, "rms": rms}
        payload_bytes = pg.payload_slice()
        vals = decode_sparse_transform_block(
            desc, payload_bytes, 0, self.tr_weights, self.tr_B, layer,
            self.tr_layers, self.tr_qb, self.tr_spec)
        self._tr_block_cache[key] = vals
        return vals

    def _tr_voxel(self, x, y, z, lod):
        B = self.tr_B
        bx = x // B; by = y // B; bz = z // B
        bi = bx + self.tr_axis * (by + self.tr_axis * bz)
        vals = self._tr_block_layer(bi, lod)
        return float(vals[z % B, y % B, x % B])

    # tensor train
    def _tt_layer_vals(self, bi: int, lod: int) -> np.ndarray:
        key = (bi, lod)
        if key in self._tt_block_cache:
            return self._tt_block_cache[key]
        pid, local = self._tr_page_and_local(bi)
        pg = self.bundle.page(pid)
        e = pg.entry
        desc_off = e["desc_offset"] + local * e["desc_stride_words"] * 4
        d = list(struct.unpack_from("<8I", pg.data, desc_off))
        r1 = d[0] & 0xFF; r2 = (d[0] >> 8) & 0xFF
        core_off = d[1]; scale = bitsf(d[2])
        B = self.tt_B
        payload_bytes = pg.payload_slice()
        g1, g2, g3 = unpack_tt_core_arrays(payload_bytes, core_off, B, r1, r2,
                                           self.tt_qb, self.tt_qb, scale)
        def ar(rmax):
            if self.tt_lods <= 1: return rmax
            l = int(clamp(lod, 0, self.tt_lods - 1))
            return int(clamp((rmax * (l + 1) + self.tt_lods - 1) // self.tt_lods, 1, rmax))
        vals = tt_block_values(g1, g2, g3, B, r1, r2, ar(r1), ar(r2))
        if self.tt_cache_mode:
            half = np.asarray([encode_half_bits_scalar(float(v)) for v in vals.reshape(-1)], dtype=np.uint16)
            vals = decode_half_array(half).astype(np.float32).reshape(vals.shape)
        self._tt_block_cache[key] = vals
        return vals

    def _tt_voxel(self, x, y, z, lod):
        B = self.tt_B
        bx = x // B; by = y // B; bz = z // B
        bi = bx + self.tt_axis * (by + self.tt_axis * bz)
        vals = self._tt_layer_vals(bi, lod)
        return float(vals[z % B, y % B, x % B])

    # BC4
    def _bc4_voxel(self, x, y, z):
        z = min(z, self.bc4_dim - 1)
        pg = self.bundle.page(z)
        words = pg.payload_words()
        bx = x >> 2; by = y >> 2; lx = x & 3; ly = y & 3
        idx = by * self.bc4_axis + bx
        tex = bc4_texel(words[2 * idx], words[2 * idx + 1], self.bc4_fmt, lx + 4 * ly)
        return self.bc4_offset + self.bc4_scale * tex

    def _bc4_field(self, p):
        return trilinear_from_sampler(p, self.bc4_dim, self.h["grid_min"], self.h["grid_max"], self._bc4_voxel)

    def eval_at(self, p, lod: int = 0) -> float:
        k = self.kernel
        h = self.h
        if k == K_DENSE:
            return trilinear_from_sampler(p, self.dim, h["grid_min"], h["grid_max"], self._dense_voxel)
        if k == K_NARROWBAND:
            return self._narrow_field(p)
        if k == K_WAVELET:
            cutoff = h["lod_depth"][lod] if lod < len(h["lod_depth"]) else h["lod_depth"][-1]
            return eval_wavelet_alg(p, cutoff, self.wave_dim, h["grid_min"], h["grid_max"],
                                    self.wave_max_level, self.wave_root, self.wave_levels)
        if k == K_TRANSFORM:
            return trilinear_from_sampler(p, self.dim_from_axis(), h["grid_min"], h["grid_max"],
                                          lambda x, y, z: self._tr_voxel(x, y, z, lod))
        if k == K_TENSOR_TRAIN:
            return trilinear_from_sampler(p, self.dim_from_axis(), h["grid_min"], h["grid_max"],
                                          lambda x, y, z: self._tt_voxel(x, y, z, lod))
        if k == K_BC4:
            return self._bc4_field(p)
        cutoff = h["lod_depth"][lod] if lod < len(h["lod_depth"]) else h["lod_depth"][-1]
        if k == K_RECURSIVE:
            return eval_recursive_field(self.rec_src, p, cutoff, 2, False)
        if k == K_ADAPTIVE:
            return eval_adaptive_field(self.ad_src, p, cutoff, 2, False)
        if k == K_NEURAL:
            return eval_neural_field(self.neu_src, p, cutoff, 2, False)
        raise NotImplementedError(f"CPSR kernel {k}")

    def dim_from_axis(self) -> int:
        return self.tr_B * self.tr_axis if self.kernel == K_TRANSFORM else self.tt_B * self.tt_axis
