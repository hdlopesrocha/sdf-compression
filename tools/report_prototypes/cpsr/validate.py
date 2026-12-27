"""CPSR equivalence validation: metadata exactness + field sample comparison."""
from __future__ import annotations

import struct
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from asset import Asset
from common import bitsf, bytes_from_u32_words, decode_half_bits_scalar, f32bits
from cpsr_eval import (
    CpsrAdaptiveSource, CpsrFieldEvaluator, CpsrNeuralSource, CpsrRecursiveSource,
    CpsrTreeData, load_cpsr_expr,
)
from cpsr_format import (
    CpsrBundle, FMT_BC4_PAGE, FMT_DENSE_FP16, FMT_DENSE_FP32, FMT_MISC,
    FMT_NARROW_PAGE, FMT_NARROW_PROXY, FMT_PROGRAM_PAGE, FMT_TRANSFORM_PAGE,
    FMT_TREE_PAGE, FMT_TT_PAGE, FMT_WAVELET_LEVEL,
    K_ADAPTIVE, K_BC4, K_DENSE, K_NEURAL, K_NARROWBAND, K_RECURSIVE,
    K_TENSOR_TRAIN, K_TRANSFORM, K_WAVELET, HEADER_BYTES,
)
from orig_eval import (
    OrigFieldEvaluator, OrigRecursiveSource, parse_asset_expr, prepare_gpu_expr,
    sparse_transform_spec_from_header,
)
from orig_eval import extract_disk_pool


def _assert(cond: bool, msg: str):
    if not cond:
        raise AssertionError(msg)


def _bits_eq(a_bits: int, b_bits: int) -> bool:
    return (a_bits & 0xFFFFFFFF) == (b_bits & 0xFFFFFFFF)


def _tree_mapping(asset: Asset, tree: CpsrTreeData) -> Dict[int, int]:
    """Traverse both trees from root and build original->CPSR node index map."""
    _assert(len(asset.nodes) == tree.node_count, "tree node count mismatch")
    orig2cpsr: Dict[int, int] = {0: tree.root_index}
    queue = [0]
    seen = {0}
    while queue:
        oi = queue.pop(0)
        gi = orig2cpsr[oi]
        on = asset.nodes[oi]
        cn = tree.nodes[gi]
        _assert(cn["coords"] == (on.ix, on.iy, on.iz), f"node {oi} coords mismatch")
        _assert(cn["depth"] == on.depth, f"node {oi} depth mismatch")
        _assert(cn["flags"] == on.flags, f"node {oi} flags mismatch {cn['flags']} vs {on.flags}")
        _assert(cn["max_lod"] == on.maxAvailableLod, f"node {oi} maxLod mismatch")
        _assert(cn["explanation"] == on.explanation, f"node {oi} explanation mismatch")
        _assert(cn["primitiveCount"] == on.primitiveCount, f"node {oi} primitiveCount mismatch")
        _assert(cn["residualIndex"] == on.residualIndex, f"node {oi} residualIndex mismatch")
        for i in range(3):
            _assert(f32bits(cn["center"][i]) == f32bits(on.center[i]), f"node {oi} center[{i}] mismatch")
        _assert(f32bits(cn["half"]) == f32bits(on.half), f"node {oi} half mismatch")
        if on.parent < 0:
            _assert(cn["parent"] == -1, f"node {oi} parent should be none")
        else:
            _assert(on.parent in orig2cpsr, f"parent not mapped for node {oi}")
            _assert(cn["parent"] == orig2cpsr[on.parent], f"node {oi} parent ref mismatch")
        if on.firstChild >= 0:
            _assert(cn["firstChild"] >= 0, f"node {oi} lost children")
            for oct_ in range(8):
                oc = on.firstChild + oct_
                cc = cn["firstChild"] + oct_
                _assert(cc < tree.node_count, "child index out of range")
                if oc in orig2cpsr:
                    _assert(orig2cpsr[oc] == cc, f"child {oc} mapped inconsistently")
                else:
                    orig2cpsr[oc] = cc
                if oc not in seen:
                    seen.add(oc); queue.append(oc)
        else:
            _assert(cn["firstChild"] == -1, f"leaf node {oi} has children")
        # Error bounds / rms exact
        _assert(len(cn["error_bounds"]) == asset.max_lods, f"node {oi} error bound count")
        for l in range(asset.max_lods):
            idx = oi * asset.max_lods + l
            _assert(f32bits(cn["error_bounds"][l]) == f32bits(asset.error_bounds[idx]),
                    f"node {oi} LOD {l} error bound mismatch")
            _assert(int(cn["rms_raw"][l]) == int(asset.rms_raw_half[idx]),
                    f"node {oi} LOD {l} rms half mismatch")
    _assert(len(orig2cpsr) == len(asset.nodes), "tree traversal did not cover all nodes")
    return orig2cpsr


def validate_header_and_bundle(asset: Asset, bundle: CpsrBundle) -> Dict[str, int]:
    h = bundle.header
    _assert(h["magic"] == b"CPSR0001", "bad magic")
    _assert(h["master_hash"] == asset.sha256, "master hash mismatch")
    _assert(h["source_size"] == asset.size_bytes, "source size mismatch")
    _assert(h["alg_id"] == asset.algorithm_id, "algorithm id mismatch")
    _assert(h["eval_type"] == asset.evaluator, "evaluator type mismatch")
    _assert(h["total_bytes"] == len(bundle.raw), "header total bytes mismatch")
    # Accounting identity.
    accounted = (h["header_bytes"] + h["dir_bytes"] + h["node_bytes"] + h["descriptor_bytes"] +
                 h["instruction_bytes"] + h["payload_bytes"] + h["error_bound_bytes"] +
                 h["cold_bytes"] + h["padding_bytes"])
    _assert(accounted == h["total_bytes"], f"byte accounting mismatch {accounted} vs {h['total_bytes']}")
    _assert(h["dir_bytes"] == h["page_count"] * h["dir_entry_bytes"], "dir bytes mismatch")
    # Recompute section accounting from the directory/pages and compare to header.
    node_bytes = desc_bytes = instr_bytes = payload_bytes = err_bytes = cold_bytes = 0
    for e in bundle.directory:
        _assert(e["file_offset"] % h["page_align"] == 0, "unaligned page")
        _assert(e["file_offset"] + e["logical_size"] <= h["total_bytes"], "page out of bounds")
        _assert(e["logical_size"] <= e["padded_size"], "bad padded size")
        node_bytes += e["node_count"] * 16
        desc_bytes += e["desc_count"] * e["desc_stride_words"] * 4
        page_payload_bytes = e["payload_words"] * 4
        err_bytes += e["node_count"] * h["lod_count"] * 6
        cold_bytes += e["cold_words"] * 4
        if e["format"] == FMT_PROGRAM_PAGE:
            desc_bytes += h["expr_defs"] * 32 + h["expr_insts"] * 72
            instr_bytes += h["expr_ops"] * 8
            payload_bytes += 0
        elif e["format"] == FMT_TREE_PAGE and h["kernel"] == K_NEURAL:
            instr_bytes += e["extra0"] * 8
            payload_bytes += page_payload_bytes - e["extra0"] * 8
        else:
            payload_bytes += page_payload_bytes
    _assert(node_bytes == h["node_bytes"], f"node byte sum mismatch {node_bytes} vs {h['node_bytes']}")
    _assert(desc_bytes == h["descriptor_bytes"], f"desc byte sum mismatch {desc_bytes} vs {h['descriptor_bytes']}")
    _assert(instr_bytes == h["instruction_bytes"], f"instr byte sum mismatch {instr_bytes} vs {h['instruction_bytes']}")
    _assert(payload_bytes == h["payload_bytes"], f"payload byte sum mismatch {payload_bytes} vs {h['payload_bytes']}")
    _assert(err_bytes == h["error_bound_bytes"], f"err byte sum mismatch {err_bytes} vs {h['error_bound_bytes']}")
    _assert(cold_bytes == h["cold_bytes"], f"cold byte sum mismatch {cold_bytes} vs {h['cold_bytes']}")
    return {"pages": len(bundle.directory), "node_count": sum(e["node_count"] for e in bundle.directory)}


def validate_metadata(asset: Asset, bundle: CpsrBundle) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    validate_header_and_bundle(asset, bundle)
    h = bundle.header
    k = h["kernel"]
    f = asset.field
    if k == K_DENSE:
        pages = {p.page_id: p for p in bundle.pages_of_format(FMT_DENSE_FP32) + bundle.pages_of_format(FMT_DENSE_FP16)}
        T = h["param_u32"][0]
        dim = h["param_u32"][1]
        nt = dim // T
        w = f.words
        if h["param_u32"][2] == 1:
            src = np.array(w[16:16 + dim ** 3], dtype=np.uint32).reshape((dim, dim, dim))
            sample_checked = 0
            for tz in range(nt):
                for ty in range(nt):
                    for tx in range(nt):
                        pid = tx + nt * (ty + nt * tz)
                        arr = np.frombuffer(pages[pid].data, dtype="<u4").reshape((T, T, T))
                        _assert(np.array_equal(arr, src[tz * T:(tz + 1) * T, ty * T:(ty + 1) * T, tx * T:(tx + 1) * T]),
                                f"dense FP32 tile {pid} mismatch")
                        sample_checked += T ** 3
        else:
            need_words = (dim ** 3 + 1) // 2
            rw = np.array(w[16:16 + need_words], dtype=np.uint32)
            lo = (rw & 0xFFFF).astype(np.uint16); hi = ((rw >> 16) & 0xFFFF).astype(np.uint16)
            half = np.empty(need_words * 2, dtype=np.uint16); half[0::2] = lo; half[1::2] = hi
            src = half[:dim ** 3].reshape((dim, dim, dim))
            sample_checked = 0
            for tz in range(nt):
                for ty in range(nt):
                    for tx in range(nt):
                        pid = tx + nt * (ty + nt * tz)
                        arr = np.frombuffer(pages[pid].data, dtype="<u2").reshape((T, T, T))
                        _assert(np.array_equal(arr, src[tz * T:(tz + 1) * T, ty * T:(ty + 1) * T, tx * T:(tx + 1) * T]),
                                f"dense FP16 tile {pid} mismatch")
                        sample_checked += T ** 3
        counts["samples_verified"] = sample_checked
        counts["descriptors_verified"] = 0
        counts["payload_words_verified"] = 0
        counts["instructions_verified"] = 0
        counts["nodes_verified"] = 0
        return counts
    if k == K_NARROWBAND:
        p = h["param_u32"]
        BPN = p[4]; total = p[3]; axis = p[1]
        w = f.words
        lookup_base = 16; sign_base = 16 + total
        brick_words = 0; bricks = 0; bits = 0; sign_checked = 0
        nb_pages = {pg.entry["extra0"]: pg for pg in bundle.pages_of_format(FMT_NARROW_PAGE)}
        for b in range(total):
            pidx = b // BPN; local = b % BPN
            pg = nb_pages[pidx * BPN]
            words = pg.payload_words()
            code = (words[local >> 1] >> (16 * (local & 1))) & 0xFFFF
            orig_code = w[lookup_base + b]
            if orig_code != 0:
                _assert(code != 0, f"narrow brick {b} missing")
                orig_off = orig_code - 1
                cs_off = code - 1
                _assert(words[cs_off:cs_off + 365] == w[orig_off:orig_off + 365], f"brick {b} data mismatch")
                brick_words += 365
            else:
                _assert(code == 0, f"narrow brick {b} should be absent")
                osb = (w[sign_base + (b >> 5)] >> (b & 31)) & 1
                csb = (words[64 + (local >> 5)] >> (local & 31)) & 1
                _assert(osb == csb, f"narrow brick {b} sign mismatch")
                sign_checked += 1
            bricks += 1
        proxy = bundle.page(p[6])
        cw = w[f_orig_coarse_base(f): f_orig_coarse_base(f) + (p[5] ** 3 + 1) // 2]
        _assert(proxy.payload_words() == cw, "coarse proxy words mismatch")
        counts = {"samples_verified": 0, "descriptors_verified": 0,
                  "payload_words_verified": brick_words + len(cw), "instructions_verified": 0,
                  "nodes_verified": 0, "bricks_verified": bricks, "brick_halfs_verified": brick_words * 2,
                  "sign_bits_verified": sign_checked}
        return counts
    if k == K_WAVELET:
        w = f.words
        max_level = h["param_u32"][0]
        pages = {pg.entry["extra0"]: pg for pg in bundle.pages_of_format(FMT_WAVELET_LEVEL)}
        levels_ok = 0; words_ok = 0; bytes_ok = 0; kept_cells = 0
        for l in range(1, max_level + 1):
            tb = 16 + (l - 1) * 4
            bit_off = w[tb]; pref_off = w[tb + 1]; coeff_byte_base = w[tb + 2]
            scale_bits = w[tb + 3]
            cells = (1 << (l - 1)) ** 3
            bwc = (cells + 31) // 32
            bit_words = w[bit_off:bit_off + bwc]
            pref_words = w[pref_off:pref_off + bwc]
            end_word = w[16 + l * 4] if l < max_level else len(w) - 2
            coeff_words = w[coeff_byte_base // 4:end_word]
            pg = pages[l]
            words = pg.payload_words()
            _assert(words[0] == l and words[1] == cells and words[2] == bwc and words[3] == bwc and
                    words[4] == len(coeff_words) * 4 and words[5] == scale_bits, f"wavelet level {l} header mismatch")
            _assert(words[8:8 + bwc] == bit_words, f"wavelet level {l} bits mismatch")
            _assert(words[8 + bwc:8 + 2 * bwc] == pref_words, f"wavelet level {l} prefix mismatch")
            _assert(words[8 + 2 * bwc:8 + 2 * bwc + len(coeff_words)] == coeff_words,
                    f"wavelet level {l} coeff mismatch")
            kept_cells += sum(x.bit_count() for x in bit_words)
            levels_ok += 1; words_ok += 8 + bwc * 2 + len(coeff_words); bytes_ok += len(coeff_words) * 4
        _assert(kept_cells == asset.field.kept_detail_cells, "wavelet kept cell count mismatch")
        return {"samples_verified": 0, "descriptors_verified": 0,
                "payload_words_verified": words_ok, "instructions_verified": 0,
                "nodes_verified": 0, "levels_verified": levels_ok,
                "detail_cells_verified": kept_cells}
    if k == K_TRANSFORM:
        p = h["param_u32"]
        B = p[0]; axis = p[1]; qb = p[2]; layers = p[3]; mode = p[4]; weight_pid = p[5]
        w = f.words; N = B ** 3
        pool, _ = extract_disk_pool(w)
        _assert(bundle.page(weight_pid).payload_words() == pool[:N], "transform weight table mismatch")
        desc_base = w[12]; desc_words = w[14]
        pages = {pg.page_id: pg for pg in bundle.pages_of_format(FMT_TRANSFORM_PAGE)}
        blocks_checked = 0; desc_fields = 0; idx_words = 0; coeff_words = 0
        for bi in range(axis ** 3):
            bx = bi % axis; by = (bi // axis) % axis; bz = bi // (axis * axis)
            TBLK = p[6]; tiles_axis = p[7]
            tx = bx // TBLK; ty = by // TBLK; tz = bz // TBLK
            pid = tx + tiles_axis * (ty + tiles_axis * tz)
            local = (bx % TBLK) + TBLK * ((by % TBLK) + TBLK * (bz % TBLK))
            pg = pages[pid]
            desc_off = pg.entry["desc_offset"] + local * pg.entry["desc_stride_words"] * 4
            d = struct.unpack_from("<8I", pg.data, desc_off)
            ob = desc_base + bi * desc_words
            o = w[ob:ob + 12]
            _assert(d[0] == o[0] and d[1] == o[1] and d[4] == o[4] and d[5] == o[5] and d[6] == o[6],
                    f"transform block {bi} desc fields mismatch")
            _assert(o[7] == 0 and o[8] == 0 and o[9] == 0 and o[10] == 0 and o[11] == 0, "unexpected unused desc")
            K = o[0]
            idx_w = (K + 1) // 2
            coeff_w = (K * qb + 31) // 32
            payload_words = np.frombuffer(pg.payload_slice(), dtype="<u4").tolist()
            _assert(payload_words[d[2]:d[2] + idx_w] == pool[o[2]:o[2] + idx_w],
                    f"transform block {bi} idx stream mismatch")
            _assert(payload_words[d[3]:d[3] + coeff_w] == pool[o[3]:o[3] + coeff_w],
                    f"transform block {bi} coeff stream mismatch")
            blocks_checked += 1; desc_fields += 6
            idx_words += idx_w; coeff_words += coeff_w
        return {"samples_verified": 0, "descriptors_verified": blocks_checked,
                "payload_words_verified": N + idx_words + coeff_words,
                "instructions_verified": 0, "nodes_verified": 0,
                "blocks_verified": blocks_checked, "descriptor_fields_verified": desc_fields,
                "index_words_verified": idx_words, "coefficient_words_verified": coeff_words}
    if k == K_TENSOR_TRAIN:
        p = h["param_u32"]
        B = p[0]; axis = p[1]; qb = p[2]; lods = p[3]; cache_mode = p[4] != 0
        TBLK = p[5]; tiles_axis = p[6]
        w = f.words; pool, _ = extract_disk_pool(w)
        desc_base = w[12]; desc_words = w[14]
        pages = {pg.page_id: pg for pg in bundle.pages_of_format(FMT_TT_PAGE)}
        blocks_checked = 0; desc_fields = 0; core_words = 0
        for bi in range(axis ** 3):
            bx = bi % axis; by = (bi // axis) % axis; bz = bi // (axis * axis)
            tx = bx // TBLK; ty = by // TBLK; tz = bz // TBLK
            pid = tx + tiles_axis * (ty + tiles_axis * tz)
            local = (bx % TBLK) + TBLK * ((by % TBLK) + TBLK * (bz % TBLK))
            pg = pages[pid]
            d = struct.unpack_from("<8I", pg.data, pg.entry["desc_offset"] + local * pg.entry["desc_stride_words"] * 4)
            ob = desc_base + bi * desc_words
            o = w[ob:ob + 12]
            _assert(d[0] == o[0] and d[2] == o[2] and d[3] == o[3] and d[4] == o[4],
                    f"TT block {bi} desc fields mismatch")
            _assert(all(x == 0 for x in o[5:12]), "unexpected unused TT desc words")
            _assert(all(x == 0 for x in d[5:8]), "unused TT CPSR desc not zero")
            r1 = o[0] & 0xFF; r2 = (o[0] >> 8) & 0xFF
            nvals = B * r1 + r1 * B * r2 + r2 * B
            cw = (nvals * qb + 31) // 32
            payload_words = np.frombuffer(pg.payload_slice(), dtype="<u4").tolist()
            _assert(payload_words[d[1]:d[1] + cw] == pool[o[1]:o[1] + cw],
                    f"TT block {bi} core stream mismatch")
            blocks_checked += 1; desc_fields += 5; core_words += cw
        return {"samples_verified": 0, "descriptors_verified": blocks_checked,
                "payload_words_verified": core_words, "instructions_verified": 0,
                "nodes_verified": 0, "blocks_verified": blocks_checked,
                "descriptor_fields_verified": desc_fields, "core_words_verified": core_words}
    if k == K_BC4:
        p = h["param_u32"]
        dim = p[1]; axis = p[2]
        w = f.words
        pages = {pg.page_id: pg for pg in bundle.pages_of_format(FMT_BC4_PAGE)}
        words_checked = 0; blocks_checked = 0
        bps = axis * axis
        for z in range(dim):
            start = 16 + z * bps * 2
            _assert(pages[z].payload_words() == w[start:start + bps * 2], f"BC4 slice {z} mismatch")
            words_checked += bps * 2; blocks_checked += bps
        return {"samples_verified": 0, "descriptors_verified": 0,
                "payload_words_verified": words_checked, "instructions_verified": 0,
                "nodes_verified": 0, "blocks_verified": blocks_checked}
    if k == K_RECURSIVE:
        tree = CpsrTreeData(bundle)
        orig2c = _tree_mapping(asset, tree)
        rec_src = CpsrRecursiveSource(bundle)
        orig_src = OrigRecursiveSource(asset)
        qbits = h["param_u32"][1]
        _assert(qbits == asset.field.words[5], "recursive quant bits mismatch")
        desc_checked = 0; coeff_checked = 0; nodes_checked = len(orig2c)
        for oi in range(len(asset.nodes)):
            gi = orig2c[oi]
            od = orig_src.desc(oi)
            cd = rec_src.desc(gi)
            _assert(od["type"] == cd["type"] and od["flags"] == cd["flags"] and
                    od["count"] == cd["count"] and od["mask"] == cd["mask"],
                    f"recursive node {oi} desc integer fields mismatch")
            for kf in ("step", "lip", "cert", "emp"):
                _assert(f32bits(od[kf]) == f32bits(cd[kf]), f"recursive node {oi} {kf} mismatch")
            oc = orig_src.coeffs(oi)
            cc = rec_src.coeffs(gi)
            _assert(len(oc) == len(cc), f"recursive node {oi} coeff count mismatch")
            for j, (a, b) in enumerate(zip(oc, cc)):
                _assert(f32bits(a) == f32bits(b), f"recursive node {oi} coeff {j} mismatch")
            coeff_checked += len(oc); desc_checked += 1
        expr_checked = _validate_expr_program(asset, bundle)
        counts = {"samples_verified": 0, "descriptors_verified": desc_checked,
                  "payload_words_verified": 0, "instructions_verified": expr_checked.get("ops", 0),
                  "nodes_verified": nodes_checked, "coefficients_verified": coeff_checked,
                  "expression_defs_verified": expr_checked.get("defs", 0),
                  "expression_insts_verified": expr_checked.get("insts", 0)}
        return counts
    if k == K_ADAPTIVE:
        tree = CpsrTreeData(bundle)
        orig2c = _tree_mapping(asset, tree)
        ad_src = CpsrAdaptiveSource(bundle)
        dw = asset.field.words
        disk_pool_base = dw[9]
        desc_checked = 0; payload_words_checked = 0; nodes_checked = len(orig2c)
        for oi in range(len(asset.nodes)):
            gi = orig2c[oi]
            base = 16 + oi * 16
            o = dw[base:base + 16]
            cd = ad_src.desc(gi)
            _assert(cd["codec"] == (o[0] & 0xFF) and cd["decision"] == ((o[0] >> 8) & 0xF) and
                    cd["boundType"] == ((o[0] >> 12) & 1) and cd["flags"] == ((o[0] >> 16) & 0xFFFF),
                    f"adaptive node {oi} w0 mismatch")
            for name, val in (("w3", o[3]), ("w12", o[12]), ("w13", o[13]), ("w14", o[14]), ("w15", o[15])):
                _assert(cd[name] == val, f"adaptive node {oi} {name} mismatch")
            _assert(cd["pA_bits"] == o[4] and cd["pB_bits"] == o[5], f"adaptive node {oi} pA/pB mismatch")
            _assert(f32bits(cd["lip"]) == o[6], f"adaptive node {oi} lip mismatch")
            cn = tree.nodes[gi]
            cold = cn["cold"]
            _assert(len(cold) == 7, "adaptive cold stride mismatch")
            _assert(cold[2] == o[7] and cold[3] == o[8] and cold[4] == o[9] and cold[5] == o[10] and cold[6] == o[11],
                    f"adaptive node {oi} cold metadata mismatch")
            # payload compact words exact
            pwords = o[2]
            abs_off = disk_pool_base + o[1]
            orig_payload = dw[abs_off:abs_off + pwords]
            cs_payload = ad_src._payload_words_slice(cd)
            _assert(cs_payload == orig_payload, f"adaptive node {oi} compact payload mismatch")
            payload_words_checked += pwords
            desc_checked += 1
        expr_checked = _validate_expr_program(asset, bundle)
        return {"samples_verified": 0, "descriptors_verified": desc_checked,
                "payload_words_verified": payload_words_checked,
                "instructions_verified": expr_checked.get("ops", 0),
                "nodes_verified": nodes_checked,
                "expression_defs_verified": expr_checked.get("defs", 0),
                "expression_insts_verified": expr_checked.get("insts", 0)}
    if k == K_NEURAL:
        tree = CpsrTreeData(bundle)
        orig2c = _tree_mapping(asset, tree)
        neu_src = CpsrNeuralSource(bundle)
        w = asset.field.words
        desc_base = w[1]; instr_base = w[2]; qbits = w[5]
        pool_base = w[11]; param_slots = w[12] * 2 if qbits == 16 else w[12]
        def orig_slot_bits(slot):
            if qbits == 32:
                return w[pool_base + slot] & 0xFFFFFFFF
            word = w[pool_base + (slot >> 1)]
            return (word >> 16) & 0xFFFF if (slot & 1) else word & 0xFFFF
        def cpsr_slot_bits(ctx, slot):
            base = ctx["param_base_word"]
            if qbits == 32:
                return ctx["payload_words"][base + slot] & 0xFFFFFFFF
            word = ctx["payload_words"][base + (slot >> 1)]
            return (word >> 16) & 0xFFFF if (slot & 1) else word & 0xFFFF
        desc_checked = 0; nodes_checked = len(orig2c); instr_checked = 0; params_checked = 0
        for oi in range(len(asset.nodes)):
            gi = orig2c[oi]
            base = desc_base + oi * 12
            o = w[base:base + 12]
            cd = neu_src.desc(gi)
            _assert(cd["kind"] == (o[0] & 0xFF) and cd["flags"] == ((o[0] >> 8) & 0xFF),
                    f"neural node {oi} kind/flags mismatch")
            for kf, bits in (("lip", o[3]), ("emp", o[4]), ("cert", o[5]), ("evalCost", o[6]), ("storage", o[10])):
                _assert(f32bits(cd[kf]) == bits, f"neural node {oi} {kf} mismatch")
            _assert(cd["primCount"] == o[7] and cd["dictRefCount"] == o[8] and cd["meta"] == o[9],
                    f"neural node {oi} counts/meta mismatch")
            _assert(o[11] == 0, "unexpected neural desc word 11")
            orig_count = o[2]; orig_start = o[1]
            _assert(cd["instrCount"] == orig_count, f"neural node {oi} instr count mismatch")
            if o[0] & 0xFF == 1:
                _assert(orig_count == 0 and cd["instrCount"] == 0, "inherit node has instructions")
            if orig_count > 0:
                start_idx = (orig_start - instr_base) // 4
                page_id = cd["page_id"]
                ctx = neu_src._page_context(page_id)
                pw = ctx["payload_words"]
                cs_start = cd["instrStart"]
                for j in range(orig_count):
                    ib = instr_base + (start_idx + j) * 4
                    oop = w[ib] & 0xFF; a = w[ib + 1]; b = w[ib + 2]; c = w[ib + 3]
                    w0 = pw[(cs_start + j) * 2]; w1 = pw[(cs_start + j) * 2 + 1]
                    op = w0 & 0xF
                    _assert(op == oop, f"neural node {oi} instr {j} opcode mismatch {op} vs {oop}")
                    if op == 0:
                        _assert(((w0 >> 4) & 0xF) == b and ((w0 >> 8) & 0xFF) == c,
                                f"neural node {oi} instr {j} primitive metadata mismatch")
                        p_orig = a; p_cs = w1
                        for s in range(24):
                            _assert(orig_slot_bits(p_orig + s) == cpsr_slot_bits(ctx, p_cs + s),
                                    f"neural node {oi} instr {j} param slot {s} mismatch")
                            params_checked += 1
                    elif op == 9:
                        _assert(((w0 >> 4) & 0xFF) == b, f"neural node {oi} instr {j} poly count mismatch")
                        p_orig = a; p_cs = w1
                        for s in range(b):
                            _assert(orig_slot_bits(p_orig + s) == cpsr_slot_bits(ctx, p_cs + s),
                                    f"neural node {oi} instr {j} poly param slot {s} mismatch")
                            params_checked += 1
                    elif 2 <= op <= 8:
                        _assert(w1 == a, f"neural node {oi} instr {j} k/immediate mismatch")
                    else:
                        raise AssertionError(f"unexpected stored neural opcode {op}")
                    instr_checked += 1
            desc_checked += 1
        return {"samples_verified": 0, "descriptors_verified": desc_checked,
                "payload_words_verified": 0, "instructions_verified": instr_checked,
                "nodes_verified": nodes_checked, "neural_params_verified": params_checked,
                "stored_instruction_records": sum(pg.entry["extra0"] for pg in bundle.pages_of_format(FMT_TREE_PAGE))}
    raise NotImplementedError(f"metadata validation for kernel {k}")


def f_orig_coarse_base(f) -> int:
    return f.words[15]


def _validate_expr_program(asset: Asset, bundle: CpsrBundle) -> Dict[str, int]:
    defs, insts, ops = prepare_gpu_expr(asset)
    if not ops:
        _assert(not bundle.pages_of_format(FMT_PROGRAM_PAGE), "unexpected program page")
        return {"defs": 0, "insts": 0, "ops": 0}
    pages = bundle.pages_of_format(FMT_PROGRAM_PAGE)
    _assert(len(pages) == 1, "expected one program page")
    pg = pages[0]
    _assert(bundle.header["expr_defs"] == len(defs) and bundle.header["expr_insts"] == len(insts) and
            bundle.header["expr_ops"] == len(ops), "expr counts mismatch")
    data = pg.data; off = 0
    for t, p in defs:
        ot, *op = struct.unpack_from("<I7f", data, off); off += 32
        _assert(ot == t, "expr def type mismatch")
        for i in range(7):
            _assert(f32bits(op[i]) == f32bits(p[i]), f"expr def p[{i}] mismatch")
        _assert(f32bits(p[7]) == 0, "unexpected nonzero p7")
    for it in insts:
        vals = struct.unpack_from("<I12f f 4f", data, off); off += 72
        w0 = vals[0]
        _assert((w0 & 0xFFFF) == it["primDef"] and ((w0 >> 16) & 0xFFFF) == it["foldFlags"], "expr inst header mismatch")
        for i in range(12):
            _assert(f32bits(vals[1 + i]) == f32bits(it["invM"][i]), f"expr inst invM[{i}] mismatch")
        _assert(f32bits(vals[13]) == f32bits(it["distScale"]), "expr inst distScale mismatch")
        for i in range(4):
            _assert(f32bits(vals[14 + i]) == f32bits(it["foldParams"][i]), f"expr inst foldParams mismatch")
    chain_flag = 1 if (len(ops) == 2 * sum(1 for o in ops if o[0] == 0) - 1) else 0
    for idx, (op, arg, k) in enumerate(ops):
        w0, kbits = struct.unpack_from("<2I", data, off); off += 8
        _assert((w0 & 0xF) == op and ((w0 >> 4) & 0xFFFF) == arg, "expr op/arg mismatch")
        _assert(f32bits(bitsf(kbits)) == f32bits(k), "expr k mismatch")
        padbit = (w0 >> 20) & 0xF
        _assert(padbit == (chain_flag if idx == 0 else 0), "expr chain flag mismatch")
    _assert(off == len(data), "program page trailing bytes")
    return {"defs": len(defs), "insts": len(insts), "ops": len(ops)}


def validate_field(asset: Asset, bundle: CpsrBundle, points: Sequence[Tuple[float, float, float]]) -> Dict[str, Any]:
    orig = OrigFieldEvaluator(asset)
    cpsr = CpsrFieldEvaluator(bundle)
    lods = range(max(asset.max_lods, 1)) if asset.evaluator in (4, 5, 9, 12, 13, 14) else range(1)
    max_abs = 0.0
    sum_abs = 0.0
    total = 0
    exact = 0
    within_1e6 = 0
    worst = None
    per_lod: Dict[str, Dict[str, float]] = {}
    for lod in lods:
        lmax = 0.0; lsum = 0.0; lcount = 0; lexact = 0
        for p in points:
            ov = orig.eval_at(p, lod)
            cv = cpsr.eval_at(p, lod)
            d = abs(ov - cv)
            lmax = max(lmax, d); lsum += d; lcount += 1
            if ov == cv or d == 0.0:
                lexact += 1
            if d > max_abs or worst is None:
                if d >= max_abs:
                    max_abs = max(max_abs, d); worst = {"lod": lod, "point": list(p), "orig": ov, "cpsr": cv, "diff": d}
            total += 1; sum_abs += d
            if ov == cv or d == 0.0:
                exact += 1
            if d <= 1e-6:
                within_1e6 += 1
        per_lod[str(lod)] = {"samples": lcount, "exact": lexact, "max_abs_diff": lmax, "mean_abs_diff": lsum / max(lcount, 1)}
    return {
        "samples_scored": total,
        "lods_tested": len(list(lods)),
        "exact_matches": exact,
        "within_1e-6": within_1e6,
        "max_abs_diff": max_abs,
        "mean_abs_diff": sum_abs / max(total, 1),
        "worst": worst,
        "per_lod": per_lod,
    }
