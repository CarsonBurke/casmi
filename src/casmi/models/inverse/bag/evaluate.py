"""Judge an arm on its held-out fold: every judged bag against its whole list (`casmi.pipeline.crossfit.lists`, the
library rows of the fit's molecules only), formula not supplied; and against the truth formula's rows of the same
list (supplied formula).

Stage 1 scores every listed row; the cross head re-scores each bag's `TOPK` best rows (and, supplied, its `TOPK` best
of the truth formula), which rank first. A truth outside them ranks below `TOPK` >= 25: reciprocal rank 0.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.core.device import amp_dtype as device_amp_dtype
from casmi.core.metric import TIE_RTOL
from casmi.nn import batchbuf
from casmi.nn.cuda_graph import use_expandable_segments
from casmi.pipeline.crossfit import folds, judge, lists, roster

from . import listpack, sparse
from .batch import FragmentCache, Shape, fill_molecules, fill_pairs
from .model import BagModel
from .molecules import WORDS, WORDS_COUNT, Molecules, bit_words, bit_words_count
from .spectra import CROSS_PEAKS, MAX_SCANS, Spectra, UnitShape, units

TOPK = 64
MOL_CHUNK = 4096
EVAL_UNITS = 256
EVAL_ROWS = 144
CROSS_UNITS = 32
CROSS_GRAPH_ROWS = 2500
ROW_CHUNK = 8192
MAX_ROWS = 500_000
MAX_BAGS = 1024


def _device(buf: np.ndarray, shape: Shape, dev) -> dict[str, torch.Tensor]:
    return batchbuf.views(torch.from_numpy(buf).to(dev, non_blocking=False), shape.layout()[0])


class Engine:
    def __init__(self, model: BagModel, cfg, dev: str = "cuda"):
        self.model, self.cfg, self.dev = model, cfg, torch.device(dev)
        self.amp_dtype = device_amp_dtype(self.dev)
        self.single = cfg.recipe.single_scan
        self.multi = cfg.recipe.multi
        self.total = cfg.recipe.total_peaks
        self.cuts = cfg.recipe.cuts
        self.raw_iso = bool(getattr(model.cfg, "raw_iso", False))
        self.raw_iso_m2 = bool(getattr(model.cfg, "raw_iso_m2", False))
        self.balanced_cross_pool = bool(getattr(model.cfg, "balanced_cross_pool", False))
        self.count_bits = bool(getattr(model.cfg, "count_bits", False))
        self.cross_peaks = int(getattr(model.cfg, "cross_peaks", CROSS_PEAKS))
        self.words = WORDS_COUNT if self.count_bits else WORDS
        self.cross = model.cross is not None
        self.sparse = cfg.structure
        self.frag_cache = FragmentCache(32768) if (self.cross and self.cuts) else None
        self.mols = Molecules()
        if listpack.is_current(cfg.held):
            self.mols.use_pack(listpack.ListPack(cfg.held))
        self.spectra = Spectra()
        if self.raw_iso_m2:
            self.spectra.ensure_iso_sidecar()
        self.mol_shape = Shape(UnitShape(1, 1, 8, cross_peaks=self.cross_peaks), MOL_CHUNK + 1, MOL_CHUNK * 420,
                               0 if self.sparse else 1500, 0, 0, False, words=self.words, cross_peaks=self.cross_peaks)
        self.unit_shape = Shape(UnitShape(EVAL_UNITS, EVAL_ROWS, cfg.row_len, cross_peaks=self.cross_peaks), 2, 64,
                                0 if self.sparse else 2, 0, 0, False, self.sparse,
                                words=self.words, cross_peaks=self.cross_peaks)
        cu = CROSS_UNITS * (MAX_SCANS if self.single else 1)
        self.cross_mols = CROSS_UNITS * (2 * TOPK + 1)
        self.cross_shape = Shape(UnitShape(cu, cu if self.single else CROSS_UNITS * 400 // cfg.row_len + 8,
                                           cfg.row_len, cross_peaks=self.cross_peaks),
                                 self.cross_mols + 1, (self.cross_mols + 1) * 420, CROSS_GRAPH_ROWS,
                                 self.cross_mols * (MAX_SCANS if self.single else 1), 0, True,
                                 words=self.words, cross_peaks=self.cross_peaks)
        self._enc = torch.compile(self._encode_mols, dynamic=False)
        self._units = torch.compile(self._encode_units, dynamic=False)
        self._cross = torch.compile(self._cross_logits, dynamic=False)
        self.pool = ThreadPoolExecutor(8)

    def _encode_mols(self, v):
        emb, _, _ = self.model.molecules(v)
        return emb

    def _encode_units(self, v):
        u, _ = self.model.units(v)
        return u

    def _cross_logits(self, v):
        u, x = self.model.units(v)
        _, states, valid = self.model.molecules(v)
        return self.model.cross_logits(x, v, states, valid, v["pair_unit"].long(), v["pair_mol"].long(), u=u).float()

    def mol_buffers(self, ids: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        out = []
        self.mols.prefetch(ids, not self.sparse)
        todo = np.arange(len(ids))
        while len(todo):
            take = todo[:MOL_CHUNK]
            buf = self.mol_shape.empty()
            v = self.mol_shape.views(buf)
            ok, graphs = fill_molecules(v, self.mols, ids[take], np.arange(len(take)), count_bits=self.count_bits)
            if ok.any():
                out.append((buf, take[ok], np.flatnonzero(ok)))
            retry = ~ok
            if graphs[0] is not None and graphs[1] is not None:
                g_data, g_off = graphs
                glens = np.diff(g_off)
                heads = (
                    np.asarray(g_data[np.minimum(g_off[:-1], max(len(g_data) - 1, 0))], np.int64)
                    if len(g_data)
                    else np.zeros(len(take), np.int64)
                )
                retry &= (glens > 0) & (heads > 0)
            assert ok.any() or not retry.any()
            todo = np.r_[take[retry], todo[MOL_CHUNK:]]
        return out

    def _words_chunk(self, ids: np.ndarray) -> np.ndarray:
        self.mols.prefetch(ids, False, want_val=self.count_bits, threaded=False)
        if self.count_bits:
            off, idx, val = self.mols.fingerprints(ids)
            words = np.zeros((len(ids), WORDS_COUNT), np.uint64)
            bit_words_count(self.mols.morgan(ids), off, idx, val, words)
        else:
            off, idx = self.mols.fingerprint_indices(ids)
            words = np.zeros((len(ids), WORDS), np.uint64)
            bit_words(self.mols.morgan(ids), off, idx, words)
        return words.view(np.int64)

    @torch.no_grad()
    def embed_rows(self, ids: np.ndarray) -> tuple[torch.Tensor | None, torch.Tensor]:
        n = len(ids)
        words = torch.zeros(n, self.mol_shape.fields()["words"][1][1], device=self.dev, dtype=torch.int64)
        if not getattr(self.model.cfg, "use_ret", True):
            chunk = 8 * MOL_CHUNK
            futures = [self.pool.submit(self._words_chunk, ids[a:a + chunk]) for a in range(0, n, chunk)]
            for a, f in zip(range(0, n, chunk), futures, strict=True):
                w = f.result()
                words[a:a + len(w)] = torch.from_numpy(w).to(self.dev)
            return None, words
        emb = torch.zeros(n, self.cfg.model.d_embed, device=self.dev, dtype=self.amp_dtype)
        futures = [self.pool.submit(self.mol_buffers, ids[a:a + 8 * MOL_CHUNK]) for a in range(0, n, 8 * MOL_CHUNK)]
        for a, f in zip(range(0, n, 8 * MOL_CHUNK), futures, strict=True):
            for buf, at, slot in f.result():
                v = _device(buf, self.mol_shape, self.dev)
                with torch.autocast(self.dev.type, dtype=self.amp_dtype, enabled=self.dev.type == "cuda"):
                    e = self._enc(v)
                pos = torch.from_numpy(a + at).to(self.dev)
                slot = torch.from_numpy(slot).to(self.dev)
                emb[pos] = e[slot].to(self.amp_dtype)
                words[pos] = v["words"][slot]
        return emb, words

    @torch.no_grad()
    def unit_outputs(self, scans: np.ndarray, mass: np.ndarray) -> dict[str, torch.Tensor]:
        """Per bag its unit outputs; a single-scan arm encodes each scan as a unit, as it was fitted, and a bag's
        outputs are the mean over its scans (`BagModel.units`)."""
        if not self.single:
            return self._unit_outputs(scans, mass)
        owner, col = np.nonzero(scans >= 0)
        one = np.full((len(owner), MAX_SCANS), -1, np.int32)
        one[:, 0] = scans[owner, col]
        out = self._unit_outputs(one, mass[owner])
        idx = torch.from_numpy(owner).to(self.dev)
        count = torch.bincount(idx, minlength=len(scans)).clamp(min=1)
        return {k: t.new_zeros((len(scans), *t.shape[1:])).index_add_(0, idx, t) / count.view(-1, *[1] * (t.dim() - 1))
                for k, t in out.items()}

    def _unit_outputs(self, scans: np.ndarray, mass: np.ndarray) -> dict[str, torch.Tensor]:
        n = len(scans)
        outs: dict[str, list] = {}
        order = []
        todo = np.arange(n)
        while len(todo):
            take = todo[:EVAL_UNITS]
            buf = self.unit_shape.empty()
            v = self.unit_shape.views(buf)
            if self.sparse:
                info = sparse.fill(self.spectra, v, scans[take])
            else:
                info = units(self.spectra, self.unit_shape.units, v, scans[take], mass[take], self.multi, self.total,
                             raw_iso=self.raw_iso, raw_iso_m2=self.raw_iso_m2,
                             balanced_cross_pool=self.balanced_cross_pool)
            ok = info["fit"]
            assert ok.any()
            d = _device(buf, self.unit_shape, self.dev)
            with torch.autocast(self.dev.type, dtype=self.amp_dtype, enabled=self.dev.type == "cuda"):
                u = self._units(d)
            for k, t in u.items():
                outs.setdefault(k, []).append(t[: len(take)][torch.from_numpy(ok).to(self.dev)].float())
            order.append(take[ok])
            todo = np.r_[take[~ok], todo[EVAL_UNITS:]]
        at = np.concatenate(order)
        inv = torch.from_numpy(np.argsort(at)).to(self.dev)
        return {k: torch.cat(v)[inv] for k, v in outs.items()}

    def cross_scores(self, scans: np.ndarray, mass: np.ndarray, cand: list[np.ndarray]) -> list[np.ndarray]:
        """Cross logits of each bag against its candidate ids (a single-scan arm: the mean over its scans)."""
        groups, at, size = [], 0, 0
        for i, c in enumerate(cand):
            if i > at and (i - at == CROSS_UNITS or size + len(c) > self.cross_mols):
                groups.append(np.arange(at, i))
                at, size = i, 0
            size += len(c)
        groups.append(np.arange(at, len(cand)))
        out: list[np.ndarray | None] = [None] * len(cand)
        todo = [(g, self.pool.submit(self._cross_buffer, scans[g], mass[g], [cand[i] for i in g])) for g in groups]
        while todo:
            g, f = todo.pop(0)
            got = f.result()
            if got is None:
                if len(g) > 1:
                    h = len(g) // 2
                    todo = [(p, self.pool.submit(self._cross_buffer, scans[p], mass[p], [cand[i] for i in p]))
                            for p in (g[:h], g[h:])] + todo
                    continue
                idx0 = int(g[0])
                c0 = cand[idx0]
                if len(c0) <= 1:
                    out[idx0] = np.zeros(len(c0), dtype=np.float64)
                    continue
                half = max(1, len(c0) // 2)
                sub_parts = self.cross_scores(
                    np.repeat(scans[idx0 : idx0 + 1], 2, axis=0),
                    np.repeat(mass[idx0 : idx0 + 1], 2, axis=0),
                    [c0[:half], c0[half:]],
                )
                out[idx0] = np.concatenate(sub_parts)
                continue
            buf, per_bag, P = got
            v = _device(buf, self.cross_shape, self.dev)
            with torch.no_grad(), torch.autocast(self.dev.type, dtype=self.amp_dtype, enabled=self.dev.type == "cuda"):
                logits = self._cross(v)[:P].float().cpu().numpy().astype(np.float64)
            for i, rows in zip(g.tolist(), per_bag, strict=True):
                out[i] = logits[rows].mean(0)
        return out

    def _cross_buffer(self, scans, mass, cand):
        """The cross batch of bags `scans` against their candidates `cand`, or None where it overflows a budget."""
        sh = self.cross_shape
        if sum(len(c) for c in cand) > self.cross_mols:
            return None
        buf = sh.empty()
        v = sh.views(buf)
        if self.single:
            unit_scans, unit_mass, owner = [], [], []
            for b in range(len(scans)):
                for r in scans[b][scans[b] >= 0]:
                    s = np.full(MAX_SCANS, -1, np.int32)
                    s[0] = r
                    unit_scans.append(s)
                    unit_mass.append(mass[b])
                    owner.append(b)
            unit_scans, unit_mass, owner = np.stack(unit_scans), np.array(unit_mass), np.array(owner)
        else:
            unit_scans, unit_mass, owner = scans, mass, np.arange(len(scans))
        info = units(self.spectra, sh.units, v, unit_scans, unit_mass, self.multi, self.total,
                     raw_iso=self.raw_iso, raw_iso_m2=self.raw_iso_m2,
                     balanced_cross_pool=self.balanced_cross_pool)
        if not info["fit"].all():
            return None
        ids = np.concatenate(cand)
        bag_of = np.repeat(np.arange(len(cand)), [len(c) for c in cand])
        ok, graphs = fill_molecules(
            v, self.mols, ids, np.arange(len(ids)),
            write_words=bool(getattr(self.model.cfg, "cross_bit_summary", False)),
            count_bits=self.count_bits,
        )
        if not ok.all():
            return None
        pair_unit, pair_mol = [], []
        for u in range(len(owner)):
            m = np.flatnonzero(bag_of == owner[u])
            pair_unit.append(np.full(len(m), u))
            pair_mol.append(m)
        pair_unit, pair_mol = np.concatenate(pair_unit), np.concatenate(pair_mol)
        formula = self.mols.formula(ids[pair_mol])
        fill_pairs(v, self.mols, graphs, pair_mol, pair_unit, pair_mol, formula, info, self.cuts,
                   mol_ids=ids, frag_cache=self.frag_cache)
        off = 0
        per_bag_pairs = [[] for _ in cand]
        for u in range(len(owner)):
            n = len(cand[owner[u]])
            per_bag_pairs[owner[u]].append(np.arange(off, off + n))
            off += n
        groups = [np.stack(p) for p in per_bag_pairs]
        return buf, groups, off


class ListMask:
    """`casmi.pipeline.crossfit.lists.Batch.seen` for columns of batch rows, on their device."""

    def __init__(self, b: lists.Batch, dev):
        def t(a):
            return torch.from_numpy(np.ascontiguousarray(a)).to(dev)

        self.lo, self.hi = t(b.lo), t(b.hi)
        self.valid = t(b.valid)
        self.bit = t(b.bit.astype(np.int64))
        self.skel = t(b.skel.astype(np.int64))
        self.withheld = t(b.withheld)

    def __call__(self, rows: torch.Tensor, bags: slice = slice(None)) -> torch.Tensor:
        lo, hi = self.lo[bags], self.hi[bags]
        inside = ((rows[None, None] >= lo[:, :, None]) & (rows[None, None] < hi[:, :, None])).any(1)
        bit = self.bit[bags, None]
        gone = torch.where(self.withheld[bags, None], self.skel[rows][None] & bit, 0)
        return inside & self.valid[rows][None] & (gone == 0)


def list_mask(b: lists.Batch, rows: torch.Tensor) -> torch.Tensor:
    return ListMask(b, rows.device)(rows)


def _place(s: torch.Tensor, st: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    tol = TIE_RTOL * st.abs().clamp(min=1.0)
    tied = (s - st).abs() <= tol
    return (s > st) & ~tied, tied


def _spans(b: lists.Batch, enc: np.ndarray, n_store: int) -> list[tuple[int, int, int, int]]:
    """Column chunks (positions a:z of `enc`, the batch rows scored) with the bags whose lists can hold them (i0:i1).
    Bags are in mass order, so a chunk of store rows (ids below `n_store`) meets a run of bags; extension and library
    rows are few and meet every bag."""
    store = int(np.searchsorted(enc, int((b.rows < n_store).sum())))
    lo, hi = b.lo[:, 0], b.hi[:, 0]
    assert (np.diff(lo) >= 0).all() and (np.diff(hi) >= 0).all(), "bags not in mass order"
    out = []
    for a in range(0, store, ROW_CHUNK):
        z = min(a + ROW_CHUNK, store)
        i0 = int(np.searchsorted(hi, enc[a], "right"))
        i1 = int(np.searchsorted(lo, enc[z - 1], "right"))
        if i0 < i1:
            out.append((a, z, i0, i1))
    for a in range(store, len(enc), ROW_CHUNK):
        out.append((a, min(a + ROW_CHUNK, len(enc)), 0, len(b.bag)))
    return out


@torch.no_grad()
def score_batch(engine: Engine, b: lists.Batch) -> dict[str, np.ndarray]:
    dev = engine.dev
    model = engine.model
    B = len(b.bag)
    rows = b.rows
    readable = b.valid
    enc = np.flatnonzero(readable)
    emb_r, words_r = engine.embed_rows(rows[enc])
    R = len(rows)
    pos = torch.full((R,), -1, dtype=torch.long, device=dev)
    pos[torch.from_numpy(enc).to(dev)] = torch.arange(len(enc), device=dev)
    u = engine.unit_outputs(b.scans, b.mass)
    amp_dtype = device_amp_dtype(dev)
    uniq_f, f_of = np.unique(b.formula[enc], axis=0, return_inverse=True)
    f_of = torch.from_numpy(f_of.ravel()).to(dev)
    row_mass = torch.from_numpy(b.row_mass[enc]).to(dev)
    mass = torch.from_numpy(b.mass).to(dev)
    seen = ListMask(b, dev)
    target = torch.from_numpy(b.target).to(dev)
    tpos = torch.where(target >= 0, pos[target.clamp(min=0)], torch.full_like(target, -1))
    listed = tpos >= 0
    truth_formula = torch.from_numpy(np.where(b.target[:, None] >= 0, b.formula[np.maximum(b.target, 0)], -1)).to(dev)
    formula_ll = None
    iso_ll = None
    if model.cfg.formula:
        uniq_f_t = torch.from_numpy(uniq_f).to(dev)
        formula_ll = model.formula.loglik(u["formula"][:, None], uniq_f_t[None]).float()
        if getattr(model.cfg, "iso_physics", False):
            iso_ll = model.iso_loglik(u["obs_iso"][:, None], uniq_f_t[None]).float()
    form_rows = torch.from_numpy(b.formula[enc]).to(dev)

    def stage1(cols: torch.Tensor, bags: slice | torch.Tensor = slice(None), pairs: bool = False) -> torch.Tensor:
        with torch.autocast(dev.type, dtype=amp_dtype, enabled=dev.type == "cuda"):
            terms = None
            if getattr(model.cfg, "use_ret", True):
                e = emb_r[cols].float()
                emb = u["emb"][bags].float()
                terms = model.scale() * ((emb * e).sum(-1) if pairs else emb @ e.T)
            if model.cfg.bits or getattr(model.cfg, "bit_joint_d", 0):
                bj = sum(model.stage1_bits_and_jcov(u, words_r[cols], bags=bags, pairs=pairs).values())
                terms = bj if terms is None else (terms + bj)
            if model.cfg.formula:
                m, rm = (mass[bags], row_mass[cols]) if pairs else (mass[bags][:, None], row_mass[cols][None])
                ll = formula_ll[bags, f_of[cols]] if pairs else formula_ll[bags][:, f_of[cols]]
                ppm = (m - rm) / rm.clamp(min=1) * 1e6
                fterm = model.formula_w() * ll + model.mass_term(ppm)
                if iso_ll is not None:
                    il = iso_ll[bags, f_of[cols]] if pairs else iso_ll[bags][:, f_of[cols]]
                    fterm = fterm + model.iso_w() * il
                terms = fterm if terms is None else (terms + fterm)
            return terms.float()

    st = torch.full((B,), -torch.inf, device=dev)
    have = listed.nonzero().squeeze(1)
    if len(have):
        st[have] = stage1(tpos[have], have, pairs=True)
    neg = -torch.inf
    top_s = torch.full((B, TOPK), neg, device=dev)
    top_i = torch.full((B, TOPK), -1, dtype=torch.long, device=dev)
    ftop_s = torch.full((B, TOPK), neg, device=dev)
    ftop_i = torch.full((B, TOPK), -1, dtype=torch.long, device=dev)
    better, tied, fbetter, ftied, listsize, fsize = (torch.zeros(B, dtype=torch.long, device=dev) for _ in range(6))
    enc_t = torch.from_numpy(enc).to(dev)
    for a, z, i0, i1 in _spans(b, enc, engine.mols.n):
        bags = slice(i0, i1)
        cols = torch.arange(a, z, device=dev)
        inside = seen(enc_t[cols], bags)
        s = stage1(cols, bags).masked_fill(~inside, neg)
        same = (form_rows[cols][None] == truth_formula[bags][:, None]).all(-1) & inside
        b_, t_ = _place(s, st[bags][:, None])
        other = inside & (cols[None] != tpos[bags][:, None])
        b_, t_ = b_ & other, t_ & other
        better[bags] += b_.sum(1)
        tied[bags] += t_.sum(1)
        fbetter[bags] += (b_ & same).sum(1)
        ftied[bags] += (t_ & same).sum(1)
        listsize[bags] += inside.sum(1)
        fsize[bags] += same.sum(1)
        idx = cols[None].expand(i1 - i0, -1)
        k_s, k = torch.cat([top_s[bags], s], 1).topk(TOPK, dim=1)
        top_i[bags] = torch.cat([top_i[bags], idx], 1).gather(1, k)
        top_s[bags] = k_s
        k_s, k = torch.cat([ftop_s[bags], s.masked_fill(~same, neg)], 1).topk(TOPK, dim=1)
        ftop_i[bags] = torch.cat([ftop_i[bags], idx], 1).gather(1, k)
        ftop_s[bags] = k_s
    out = {"bag": b.bag, "listed": listed.cpu().numpy(), "list_size": listsize.cpu().numpy(),
           "formula_size": fsize.cpu().numpy(), "s1_better": better.cpu().numpy(), "s1_tied": tied.cpu().numpy(),
           "s1f_better": fbetter.cpu().numpy(), "s1f_tied": ftied.cpu().numpy()}
    top_i, ftop_i = top_i.cpu().numpy(), ftop_i.cpu().numpy()
    top_ok = np.isfinite(top_s.cpu().numpy())
    ftop_ok = np.isfinite(ftop_s.cpu().numpy())
    tp = tpos.cpu().numpy()
    out["in_top"] = np.array([tp[i] >= 0 and (top_i[i][top_ok[i]] == tp[i]).any() for i in range(B)])
    out["in_ftop"] = np.array([tp[i] >= 0 and (ftop_i[i][ftop_ok[i]] == tp[i]).any() for i in range(B)])
    cand_pos = [np.unique(np.r_[top_i[i][top_ok[i]], ftop_i[i][ftop_ok[i]], [tp[i]] if tp[i] >= 0 else []]).astype(np.int64)
                for i in range(B)]
    pu = torch.from_numpy(np.repeat(np.arange(B), [len(c) for c in cand_pos])).to(dev)
    pc = torch.from_numpy(np.concatenate(cand_pos)).to(dev)
    flat_parts = [stage1(pc[a : a + ROW_CHUNK], pu[a : a + ROW_CHUNK], pairs=True).cpu().numpy().astype(np.float64)
                  for a in range(0, len(pc), ROW_CHUNK)]
    flat = np.concatenate(flat_parts) if flat_parts else np.zeros(0, np.float64)
    s1_c = np.split(flat, np.cumsum([len(c) for c in cand_pos])[:-1])
    if engine.cross:
        xs = engine.cross_scores(b.scans, b.mass, [rows[enc[c]] for c in cand_pos])
    else:
        xs = [np.zeros(len(c)) for c in cand_pos]
    jb, jt, fjb, fjt = (np.zeros(B, np.int64) for _ in range(4))
    slate_bag, slate_row, slate_s1, slate_x, slate_truth = [], [], [], [], []
    for i in range(B):
        c = cand_pos[i]
        in_all = np.isin(c, top_i[i][top_ok[i]])
        if in_all.any():
            sel = np.flatnonzero(in_all)
            ord_s = sel[np.argsort(-(s1_c[i][sel] + xs[i][sel]))]
            slate_bag.append(np.full(len(ord_s), b.bag[i], np.int32))
            slate_row.append(rows[enc[c[ord_s]]].astype(np.int64))
            slate_s1.append(s1_c[i][ord_s].astype(np.float32))
            slate_x.append(xs[i][ord_s].astype(np.float32))
            slate_truth.append(c[ord_s] == tp[i])
        if tp[i] < 0:
            continue
        joint = s1_c[i] + xs[i]
        t = int(np.flatnonzero(c == tp[i])[0])
        jt_ = joint[t]
        tol = TIE_RTOL * max(1.0, abs(jt_))
        in_f = np.isin(c, ftop_i[i][ftop_ok[i]])
        above = (joint > jt_) & (np.abs(joint - jt_) > tol)
        level = np.abs(joint - jt_) <= tol
        level[t] = False
        jb[i], jt[i] = (above & in_all).sum(), (level & in_all).sum()
        fjb[i], fjt[i] = (above & in_f).sum(), (level & in_f).sum()
    out |= {"j_better": jb, "j_tied": jt, "jf_better": fjb, "jf_tied": fjt}
    slates = pl.DataFrame({
        "bag": np.concatenate(slate_bag) if slate_bag else np.zeros(0, np.int32),
        "row": np.concatenate(slate_row) if slate_row else np.zeros(0, np.int64),
        "s1": np.concatenate(slate_s1) if slate_s1 else np.zeros(0, np.float32),
        "cross": np.concatenate(slate_x) if slate_x else np.zeros(0, np.float32),
        "is_truth": np.concatenate(slate_truth) if slate_truth else np.zeros(0, np.bool_),
    })
    return out, slates


def evaluate(model: BagModel, cfg, run_dir: Path, limit: int = 0) -> pl.DataFrame:
    """`limit`: judge only that many of the fold's bags, adjacent in mass from a random start, to time and check the
    judge."""
    start = time.time()
    torch.set_float32_matmul_precision("highest")
    model.eval()
    f = folds.load().sort("mol_id")
    fit_mask = folds.fit_mask(f["fold"].to_numpy(), f["buffer"].to_numpy(), (cfg.held,))
    table = roster.load()
    fit_bags = np.flatnonzero(fit_mask[table["mol_id"].to_numpy()])
    L = lists.Lists(lists.instrument_ppm(table, fit_bags), table)
    t = roster.judged(L.table.filter(pl.Series(L.usable))).filter(pl.col("fold") == cfg.held)
    bags = t["bag"].to_numpy()
    scans, mass = L.view(bags, None)
    if limit:
        order = np.argsort(mass, kind="stable")
        at = int(np.random.default_rng(0).integers(len(bags) - limit))
        keep = np.sort(order[at:at + limit])
        bags, scans, mass = bags[keep], scans[keep], mass[keep]
    plan = L.plan(bags, mass, MAX_BAGS, MAX_ROWS)
    engine = Engine(model, cfg)
    parts = []
    slate_parts = []

    def make(idx):
        return L.batch(bags[idx], scans[idx], mass[idx])

    rows = 0
    for k, b in enumerate(lists.prefetch(make, plan, workers=2, depth=3)):
        scored, slates = score_batch(engine, b)
        parts.append(pl.DataFrame(scored))
        slate_parts.append(slates)
        rows += len(b.rows)
        if k % 20 == 0 or k + 1 == len(plan):
            print(json.dumps({"eval_batch": k + 1, "of": len(plan), "rows": rows, "seconds": time.time() - start}), flush=True)
    res = pl.concat(parts).sort("bag")
    for p in ("s1", "s1f", "j", "jf"):
        better, tied = res[f"{p}_better"].to_numpy(), res[f"{p}_tied"].to_numpy()
        listed = res["listed"].to_numpy()
        if p in ("j",):
            listed = listed & res["in_top"].to_numpy()
        if p in ("jf",):
            listed = listed & res["in_ftop"].to_numpy()
        res = res.with_columns(pl.Series(f"rr_{p}", judge.rr_of(better, tied, listed)))
    res.write_parquet(run_dir / f"judged_f{cfg.held}.parquet")
    pl.concat(slate_parts).write_parquet(run_dir / f"slates_f{cfg.held}.parquet")
    t_cells = t.select("bag").with_columns(roster.cell(t))
    joined = res.join(t_cells, on="bag", how="left")
    cells = {
        r["cell"]: {
            "bags": int(r["n"]),
            "rr_s1": float(r["rr_s1"]),
            "rr_s1f": float(r["rr_s1f"]),
            "rr_j": float(r["rr_j"]),
            "rr_jf": float(r["rr_jf"]),
            "recall_top": float(r["recall_top"]) if r["recall_top"] is not None else 0.0,
        }
        for r in joined.group_by("cell").agg(
            pl.len().alias("n"),
            pl.col("rr_s1").mean(),
            pl.col("rr_s1f").mean(),
            pl.col("rr_j").mean(),
            pl.col("rr_jf").mean(),
            pl.col("in_top").filter(pl.col("listed")).mean().alias("recall_top"),
        ).sort("cell").to_dicts()
    }
    recall = res.filter(pl.col("listed"))["in_top"].mean()
    summary = {"fold_generation": folds.generation(), "seconds": time.time() - start, "bags": res.height,
               **{f"mean_rr_{p}": float(res[f"rr_{p}"].mean()) for p in ("s1", "s1f", "j", "jf")},
               "recall_top": 0.0 if recall is None else float(recall),
               "cells": cells}
    (run_dir / f"judged_f{cfg.held}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    return res


def main() -> None:
    import argparse
    from dataclasses import replace

    from casmi.nn.training import EMA

    from .data import Recipe
    from .model import BagConfig
    from .structure import StructureConfig, StructureModel
    from .train import RUNS, arm_config

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    use_expandable_segments()
    run_dir = RUNS / a.run
    ckpt = torch.load(run_dir / "last.pt", map_location="cuda", weights_only=False)
    gen = ckpt.get("info", {}).get("fold_generation")
    assert gen is None or gen == folds.generation(), f"{a.run} generation {gen!r} != {folds.generation()!r}"
    rec = ckpt["config"]
    cfg = arm_config(rec["arm"], rec["held"])
    m_cls = StructureConfig if cfg.structure else BagConfig
    m_rec = rec.get("model", {})
    r_rec = rec.get("recipe", {})
    cfg = replace(
        cfg,
        model=m_cls(**{k: v for k, v in m_rec.items() if k in m_cls.__dataclass_fields__}),
        recipe=Recipe(**{k: v for k, v in r_rec.items() if k in Recipe.__dataclass_fields__}),
    )
    model = (StructureModel if cfg.structure else BagModel)(cfg.model).to("cuda")
    model.load_state_dict(ckpt["model"])
    ema = EMA([p for p in model.parameters() if p.requires_grad], 0.999)
    ema.load_state_dict(ckpt["ema"])
    with ema.applied():
        evaluate(model, cfg, run_dir, a.limit)


if __name__ == "__main__":
    main()
