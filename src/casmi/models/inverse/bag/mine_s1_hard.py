from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from casmi.core.device import amp_dtype as device_amp_dtype
from casmi.nn import batchbuf
from casmi.pipeline.crossfit import ROOT, catalogue, folds

from . import hard
from .batch import Shape
from .model import BagModel
from .molecules import WORDS, WORDS_COUNT, Molecules, bit_words, bit_words_count
from .serve import load_bag_checkpoint
from .spectra import CROSS_PEAKS, MAX_SCANS, Spectra, UnitShape, units

SCHEMA = "s1_hard.v1"
DIR = ROOT / "data/tmp/inverse_base"
TOP_K = 64
EVAL_UNITS = 256
EVAL_ROWS = 144
CHUNK_ROWS = 16_384
QUERY_SUBCHUNK = 256


def path_of(held: int) -> Path:
    return DIR / f"s1_hard_f{held}"


def is_current(held: int, k: int = TOP_K, path: Path | None = None) -> bool:
    d = path_of(held) if path is None else Path(path)
    meta_p = d / "meta.json"
    if not (meta_p.is_file() and (d / "bags.npy").is_file() and (d / "hard.npy").is_file()):
        return False
    meta = json.loads(meta_p.read_text())
    store_build = json.loads((catalogue.DIR / "manifest.json").read_text())["store_build"]
    return (
        meta.get("schema") == SCHEMA
        and meta.get("held") == held
        and meta.get("k", 0) >= k
        and meta.get("fold_generation") == folds.generation()
        and meta.get("store_build") == store_build
    )


class S1HardBank:
    def __init__(self, held: int, min_k: int = 1, path: str | Path | None = None):
        d = path_of(held) if not path else Path(path)
        meta = json.loads((d / "meta.json").read_text())
        store_build = json.loads((catalogue.DIR / "manifest.json").read_text())["store_build"]
        assert meta.get("schema") == SCHEMA
        assert meta.get("held") == held
        assert meta.get("k", 0) >= min_k
        assert meta.get("fold_generation") == folds.generation()
        assert meta.get("store_build") == store_build
        self.bags = np.load(d / "bags.npy", mmap_mode="r")
        self.hard = np.load(d / "hard.npy", mmap_mode="r")

    def get(self, bag_id: int, limit: int = 0) -> np.ndarray:
        pos = int(np.searchsorted(self.bags, bag_id))
        if pos < len(self.bags) and int(self.bags[pos]) == bag_id:
            row = self.hard[pos, :limit] if limit > 0 else self.hard[pos]
            arr = np.asarray(row, np.int64)
            return arr[arr >= 0]
        return np.zeros(0, np.int64)


def _deterministic_scans(all_rows: list[np.ndarray]) -> np.ndarray:
    n = len(all_rows)
    out = np.full((n, MAX_SCANS), -1, np.int32)
    for i, r in enumerate(all_rows):
        if len(r) <= MAX_SCANS:
            out[i, : len(r)] = r
        else:
            idx = np.linspace(0, len(r) - 1, MAX_SCANS, dtype=np.int64)
            out[i] = r[idx]
    return out


def _weighted_bank_queries(model: BagModel, ev: torch.Tensor) -> torch.Tensor:
    ev_f = ev.float()
    use_bw = getattr(model.cfg, "bit_bank_weights", False) and not getattr(model.cfg, "bit_bank_gate", False)
    if use_bw:
        raw_w = 0.5 + 1.5 * torch.sigmoid(model.bank_logits.float())
        gw = raw_w / raw_w.mean()
    elif model.fixed_bank_w is not None:
        gw = model.fixed_bank_w.float()
    else:
        gw = None
    out = torch.empty_like(ev_f)
    if getattr(model.cfg, "bit_bank_norm", False):
        for bi, (a, e) in enumerate(model.banks):
            qb = F.normalize(ev_f[:, a:e], dim=-1)
            if gw is not None:
                qb = qb * gw[bi]
            out[:, a:e] = qb
    else:
        out.copy_(F.normalize(ev_f, dim=-1))
    return out


def _unpack_bits_fast(words: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    b = words.contiguous().view(torch.uint8)
    shift = torch.arange(8, device=words.device, dtype=torch.uint8)
    return ((b[..., None] >> shift) & 1).flatten(-2).to(dtype)


def _normalize_cand_bits(bits: torch.Tensor, banks: tuple[tuple[int, int], ...], bank_norm: bool) -> torch.Tensor:
    if bank_norm:
        for a, e in banks:
            bb = bits[:, a:e]
            nb = bb.sum(-1, dtype=torch.float32).clamp(min=1.0).rsqrt().to(bb.dtype)
            bb.mul_(nb[:, None])
    else:
        nb = bits.sum(-1, dtype=torch.float32).clamp(min=1.0).rsqrt().to(bits.dtype)
        bits.mul_(nb[:, None])
    return bits


@torch.no_grad()
def _encode_fit_queries(
    model: BagModel,
    spectra: Spectra,
    scans: np.ndarray,
    mass: np.ndarray,
    dev: torch.device,
) -> np.ndarray:
    amp_dt = device_amp_dtype(dev) if dev.type == "cuda" else torch.float32
    use_amp = dev.type == "cuda" and amp_dt in (torch.float16, torch.bfloat16)
    cp = int(getattr(model.cfg, "cross_peaks", CROSS_PEAKS))
    cb = bool(getattr(model.cfg, "count_bits", False))
    ws = WORDS_COUNT if cb else WORDS
    row_len = 512
    unit_shape = Shape(
        UnitShape(EVAL_UNITS, EVAL_ROWS, row_len, cross_peaks=cp),
        2, 64, 2, 0, 0, False, False, words=ws, cross_peaks=cp,
    )
    raw_iso = bool(getattr(model.cfg, "raw_iso", False))
    raw_iso_m2 = bool(getattr(model.cfg, "raw_iso_m2", False))
    bal_pool = bool(getattr(model.cfg, "balanced_cross_pool", False))
    n = len(scans)
    q_cpu = np.zeros((n, model.n_bits), dtype=np.float16)
    todo = np.arange(n, dtype=np.int64)
    while len(todo):
        take = todo[:EVAL_UNITS]
        buf = unit_shape.empty()
        v = unit_shape.views(buf)
        info = units(
            spectra, unit_shape.units, v, scans[take], mass[take], model.cfg.multi, 384,
            raw_iso=raw_iso, raw_iso_m2=raw_iso_m2, balanced_cross_pool=bal_pool,
        )
        ok = info["fit"]
        assert ok.any()
        d = batchbuf.views(torch.from_numpy(buf).to(dev, non_blocking=False), unit_shape.layout()[0])
        with torch.autocast(dev.type, dtype=amp_dt if use_amp else torch.float32, enabled=use_amp):
            u, _ = model.units(d)
        ev = u.get("bit_query", u["bits"])[: len(take)][torch.from_numpy(ok).to(dev)]
        q_w = _weighted_bank_queries(model, ev)
        q_cpu[take[ok]] = q_w.to(torch.float16).cpu().numpy()
        todo = np.r_[take[~ok], todo[EVAL_UNITS:]]
    return q_cpu


def _pack_chunk_words(
    mols: Molecules,
    cat: catalogue.Catalogue,
    group_ids: list[int],
    count_bits: bool,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, int]]]:
    row_parts: list[np.ndarray] = []
    spans: list[tuple[int, int, int]] = []
    off = 0
    for gi in group_ids:
        a, b = int(cat.group_off[gi]), int(cat.group_off[gi + 1])
        s_rows = np.arange(a, b, dtype=np.int64)
        canon = np.asarray(cat.ident[a:b], np.int64) == s_rows
        c_rows = s_rows[canon]
        nc = len(c_rows)
        if nc <= 1:
            continue
        row_parts.append(c_rows)
        spans.append((gi, off, off + nc))
        off += nc
    if off == 0:
        return np.zeros(0, np.int64), np.zeros((0, WORDS_COUNT if count_bits else WORDS), np.int64), []
    all_rows = np.concatenate(row_parts)
    mols.prefetch(all_rows, False, want_val=count_bits, threaded=False)
    if count_bits:
        foff, fidx, fval = mols.fingerprints(all_rows)
        words = np.zeros((len(all_rows), WORDS_COUNT), np.uint64)
        bit_words_count(mols.morgan(all_rows), foff, fidx, fval, words)
    else:
        foff, fidx = mols.fingerprint_indices(all_rows)
        words = np.zeros((len(all_rows), WORDS), np.uint64)
        bit_words(mols.morgan(all_rows), foff, fidx, words)
    return all_rows, words.view(np.int64), spans


def _pack_rows_words(mols: Molecules, c_rows: np.ndarray, count_bits: bool) -> np.ndarray:
    mols.prefetch(c_rows, False, want_val=count_bits, threaded=False)
    if count_bits:
        foff, fidx, fval = mols.fingerprints(c_rows)
        words = np.zeros((len(c_rows), WORDS_COUNT), np.uint64)
        bit_words_count(mols.morgan(c_rows), foff, fidx, fval, words)
    else:
        foff, fidx = mols.fingerprint_indices(c_rows)
        words = np.zeros((len(c_rows), WORDS), np.uint64)
        bit_words(mols.morgan(c_rows), foff, fidx, words)
    return words.view(np.int64)


@torch.no_grad()
def _score_group(
    q_cpu: np.ndarray,
    bag_idx: np.ndarray,
    truth_rows: np.ndarray,
    truth_idents: np.ndarray,
    c_rows_np: np.ndarray,
    b_dev: torch.Tensor,
    k: int,
    dev: torch.device,
    amp_dt: torch.dtype,
    hard_out: np.ndarray,
) -> None:
    c_rows_dev = torch.from_numpy(c_rows_np).to(dev)
    nc = len(c_rows_np)
    for st in range(0, len(bag_idx), QUERY_SUBCHUNK):
        bi = bag_idx[st : st + QUERY_SUBCHUNK]
        q_dev = torch.from_numpy(q_cpu[bi]).to(dev, dtype=amp_dt)
        scores = (q_dev @ b_dev.T).float()
        tr_dev = torch.from_numpy(truth_rows[bi]).to(dev)[:, None]
        ti_dev = torch.from_numpy(truth_idents[bi]).to(dev)[:, None]
        excl = (c_rows_dev[None, :] == tr_dev) | (c_rows_dev[None, :] == ti_dev)
        scores.masked_fill_(excl, -1e9)
        valid_cnt = (~excl).sum(dim=1)
        take = min(k, nc)
        vals, top_i = torch.topk(scores, take, dim=1)
        picked = c_rows_dev[top_i].cpu().numpy()
        vals_np = vals.cpu().numpy()
        vc_np = valid_cnt.cpu().numpy()
        for j in range(len(bi)):
            m = min(take, int(vc_np[j]))
            if m > 0:
                row_p = picked[j, :m]
                row_v = vals_np[j, :m]
                ok = row_v > -1e8
                nm = int(ok.sum())
                if nm > 0:
                    hard_out[bi[j], :nm] = row_p[ok]


@torch.no_grad()
def _score_large_group(
    mols: Molecules,
    q_cpu: np.ndarray,
    bag_idx: np.ndarray,
    truth_rows: np.ndarray,
    truth_idents: np.ndarray,
    c_rows_np: np.ndarray,
    k: int,
    count_bits: bool,
    banks: tuple[tuple[int, int], ...],
    bank_norm: bool,
    dev: torch.device,
    amp_dt: torch.dtype,
    hard_out: np.ndarray,
) -> None:
    nb = len(bag_idx)
    best_v = np.full((nb, k), -1e9, dtype=np.float32)
    best_r = np.full((nb, k), -1, dtype=np.int64)
    for a in range(0, len(c_rows_np), CHUNK_ROWS):
        sub_rows = c_rows_np[a : a + CHUNK_ROWS]
        words = _pack_rows_words(mols, sub_rows, count_bits)
        b_dev = _normalize_cand_bits(
            _unpack_bits_fast(torch.from_numpy(words).to(dev), amp_dt), banks, bank_norm
        )
        c_rows_dev = torch.from_numpy(sub_rows).to(dev)
        take = min(k, len(sub_rows))
        for st in range(0, nb, QUERY_SUBCHUNK):
            bi = bag_idx[st : st + QUERY_SUBCHUNK]
            q_dev = torch.from_numpy(q_cpu[bi]).to(dev, dtype=amp_dt)
            scores = (q_dev @ b_dev.T).float()
            tr_dev = torch.from_numpy(truth_rows[bi]).to(dev)[:, None]
            ti_dev = torch.from_numpy(truth_idents[bi]).to(dev)[:, None]
            excl = (c_rows_dev[None, :] == tr_dev) | (c_rows_dev[None, :] == ti_dev)
            scores.masked_fill_(excl, -1e9)
            vals, top_i = torch.topk(scores, take, dim=1)
            picked = c_rows_dev[top_i].cpu().numpy()
            vals_np = vals.cpu().numpy()
            for j in range(len(bi)):
                gi_loc = st + j
                cand_v = np.concatenate([best_v[gi_loc], vals_np[j]])
                cand_r = np.concatenate([best_r[gi_loc], picked[j]])
                ord_m = np.argsort(-cand_v)[:k]
                best_v[gi_loc] = cand_v[ord_m]
                best_r[gi_loc] = cand_r[ord_m]
        del b_dev
        mols.release_cache(evict=True)
    for j in range(nb):
        ok = best_v[j] > -1e8
        nm = int(ok.sum())
        if nm > 0:
            hard_out[bag_idx[j], :nm] = best_r[j, ok]


def build(
    held: int,
    ckpt_path: str | Path,
    k: int = TOP_K,
    out_dir: str | Path | None = None,
    workers: int = 4,
    dev_str: str = "cuda",
) -> dict:
    t0 = time.time()
    assert k >= 1
    ckpt_p = Path(ckpt_path)
    raw_ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    ckpt_held = int(raw_ckpt["config"]["held"])
    ckpt_fgen = raw_ckpt.get("info", {}).get("fold_generation")
    clean_scan_ppm = float(raw_ckpt["config"].get("recipe", {}).get("clean_scan_ppm", 0.0))
    fgen = folds.generation()
    assert ckpt_held == held, f"checkpoint held={ckpt_held} != requested held={held}"
    assert ckpt_fgen == fgen, f"checkpoint fold_generation={ckpt_fgen} != {fgen}"
    del raw_ckpt

    dev = torch.device(dev_str)
    amp_dt = device_amp_dtype(dev) if dev.type == "cuda" else torch.float32
    model, _, _, _ = load_bag_checkpoint(ckpt_p, dev)
    assert model.cfg.bits, "stage-1 mining requires a bits-enabled BagModel"
    assert not model.cfg.use_ret, "fast s1 miner requires use_ret=False"
    assert not getattr(model.cfg, "bit_joint_d", 0), "fast s1 miner requires bit_joint_d=0"
    assert not getattr(model.cfg, "bit_bank_gate", False), "bit_bank_gate is not supported in fast s1 miner"
    count_bits = bool(getattr(model.cfg, "count_bits", False))
    banks = model.banks
    bank_norm = bool(getattr(model.cfg, "bit_bank_norm", False))

    from .data import Fit

    fit = Fit(held, clean_scan_ppm=clean_scan_ppm)
    cat = catalogue.Catalogue()
    in_cat = (fit.truth_row >= 0) & (fit.truth_row < cat.n)
    keep = np.flatnonzero(in_cat)
    assert not np.any(fit.fold[keep] == held)

    bags = fit.bag[keep].astype(np.int64)
    truth_rows = fit.truth_row[keep].astype(np.int64)
    truth_idents = np.asarray(cat.ident[truth_rows], np.int64)
    true_mass = fit.true_mass[keep].astype(np.float64)
    scans = _deterministic_scans([fit.all_rows[i] for i in keep.tolist()])

    spectra = Spectra()
    if getattr(model.cfg, "raw_iso_m2", False):
        spectra.ensure_iso_sidecar()
    t_enc0 = time.time()
    q_cpu = _encode_fit_queries(model, spectra, scans, true_mass, dev)
    t_enc = time.time() - t_enc0
    print(f"encoded {len(bags):,} fit bags in {t_enc:.1f}s", flush=True)
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    groups = np.searchsorted(cat.group_off, truth_rows, "right") - 1
    g_order = np.argsort(groups, kind="stable")
    groups_s = groups[g_order]
    ug, g_start, g_cnt = np.unique(groups_s, return_index=True, return_counts=True)
    group_bags: dict[int, np.ndarray] = {
        int(gi): g_order[st : st + cnt]
        for gi, st, cnt in zip(ug.tolist(), g_start.tolist(), g_cnt.tolist(), strict=True)
    }

    chunks: list[list[int]] = []
    large_groups: list[int] = []
    cur: list[int] = []
    cur_rows = 0
    for gi in ug.tolist():
        sz = int(cat.group_off[gi + 1] - cat.group_off[gi])
        if sz <= 1:
            continue
        if sz > CHUNK_ROWS:
            large_groups.append(gi)
            continue
        if cur and cur_rows + sz > CHUNK_ROWS:
            chunks.append(cur)
            cur = []
            cur_rows = 0
        cur.append(gi)
        cur_rows += sz
    if cur:
        chunks.append(cur)

    hard_out = np.full((len(bags), k), -1, np.int64)
    mols = Molecules()
    t_mine0 = time.time()
    n_done = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        depth = max(2, workers * 2)
        pending = []
        it = iter(chunks)
        for _ in range(depth):
            try:
                ch = next(it)
            except StopIteration:
                break
            pending.append(pool.submit(_pack_chunk_words, mols, cat, ch, count_bits))
        while pending:
            fut = pending.pop(0)
            try:
                ch = next(it)
                pending.append(pool.submit(_pack_chunk_words, mols, cat, ch, count_bits))
            except StopIteration:
                pass
            all_rows, words, spans = fut.result()
            n_done += 1
            if len(all_rows) > 0:
                b_dev = _normalize_cand_bits(
                    _unpack_bits_fast(torch.from_numpy(words).to(dev), amp_dt), banks, bank_norm
                )
                for gi, lo, hi in spans:
                    _score_group(
                        q_cpu, group_bags[gi], truth_rows, truth_idents,
                        all_rows[lo:hi], b_dev[lo:hi], k, dev, amp_dt, hard_out,
                    )
                del b_dev
            if n_done % 100 == 0:
                mols.release_cache(evict=True)
            if n_done % 200 == 0 or n_done == len(chunks):
                print(
                    f"mined chunks {n_done}/{len(chunks)} ({time.time() - t_mine0:.1f}s)",
                    flush=True,
                )

    for gi in large_groups:
        a, b = int(cat.group_off[gi]), int(cat.group_off[gi + 1])
        s_rows = np.arange(a, b, dtype=np.int64)
        canon = np.asarray(cat.ident[a:b], np.int64) == s_rows
        c_rows = s_rows[canon]
        if len(c_rows) <= 1:
            continue
        _score_large_group(
            mols, q_cpu, group_bags[gi], truth_rows, truth_idents,
            c_rows, k, count_bits, banks, bank_norm, dev, amp_dt, hard_out,
        )

    b_ord = np.argsort(bags, kind="stable")
    bags_sorted = bags[b_ord]
    hard_sorted = hard_out[b_ord]
    truth_sorted = truth_rows[b_ord]
    assert np.all(np.diff(bags_sorted) > 0), "duplicate bag ids in Fit"

    overlap_32 = None
    if hard.is_current(held, 1):
        hb = hard.HardBank(held)
        rng = np.random.default_rng(0)
        sample_idx = rng.choice(len(bags_sorted), size=min(2000, len(bags_sorted)), replace=False)
        hits = 0
        tot = 0
        for si in sample_idx.tolist():
            s1_r = hard_sorted[si, :32]
            s1_r = s1_r[s1_r >= 0]
            if len(s1_r) == 0:
                continue
            hb_r = set(hb.get(int(truth_sorted[si])).tolist())
            if not hb_r:
                continue
            hits += sum(1 for r in s1_r.tolist() if r in hb_r)
            tot += len(s1_r)
        if tot > 0:
            overlap_32 = float(hits / tot)

    d = path_of(held) if out_dir is None else Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    meta_p = d / "meta.json"
    if meta_p.exists():
        meta_p.unlink()
    bags_tmp = d / f"bags.{pid}.tmp.npy"
    hard_tmp = d / f"hard.{pid}.tmp.npy"
    meta_tmp = d / f"meta.{pid}.tmp.json"
    np.save(bags_tmp, bags_sorted)
    np.save(hard_tmp, hard_sorted)
    os.replace(bags_tmp, d / "bags.npy")
    os.replace(hard_tmp, d / "hard.npy")
    meta = {
        "schema": SCHEMA,
        "held": held,
        "fold_generation": fgen,
        "store_build": cat.manifest["store_build"],
        "source_ckpt": str(ckpt_p.resolve()),
        "k": k,
        "bags": int(len(bags_sorted)),
        "non_empty": int((hard_sorted[:, 0] >= 0).sum()),
        "overlap_top32_with_hardbank": overlap_32,
        "encode_seconds": t_enc,
        "mine_seconds": time.time() - t_mine0,
        "seconds": time.time() - t0,
    }
    meta_tmp.write_text(json.dumps(meta, indent=2) + "\n")
    os.replace(meta_tmp, meta_p)
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--held", type=int, default=0)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--k", type=int, default=TOP_K)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    print(json.dumps(build(a.held, a.ckpt, a.k, a.out, a.workers, a.device), indent=2), flush=True)
