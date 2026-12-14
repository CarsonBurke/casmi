from __future__ import annotations

import queue
import threading
from dataclasses import dataclass

import numpy as np
import polars as pl

from casmi.pipeline.crossfit import catalogue, folds, pack, roster

WINDOW_PPM = roster.WINDOW_PPM
MAX_SCANS = max(roster.TEST_SPECTRA_COUNTS)
DOMAINS = ("timstof", "orbitrap", "qtof", "itft")
VIEW_MODES = ("default", "single_scan", "single_adduct", "full")


@dataclass
class Batch:
    bag: np.ndarray
    scans: np.ndarray
    mass: np.ndarray
    domain: np.ndarray
    bit: np.ndarray
    withheld: np.ndarray
    fp: np.ndarray
    prior: np.ndarray
    formula: np.ndarray
    row_mass: np.ndarray
    valid: np.ndarray
    skel: np.ndarray
    rows: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    target: np.ndarray
    truth_fp: np.ndarray
    truth_formula: np.ndarray
    truth_prior: np.ndarray
    truth_mass: np.ndarray

    def seen(self) -> np.ndarray:
        at = np.arange(len(self.rows))
        inside = ((at >= self.lo[:, :, None]) & (at < self.hi[:, :, None])).any(axis=1)
        gone = np.where(self.withheld[:, None], self.skel & self.bit[:, None], 0)
        return inside & self.valid & (gone == 0)


def _merge(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if not len(lo):
        return lo[:0], hi[:0]
    reach = np.maximum.accumulate(hi)
    start = np.r_[True, lo[1:] > reach[:-1]]
    return lo[start], reach[np.r_[start[1:], True]]


def _locate(x: np.ndarray, m_lo: np.ndarray, m_hi: np.ndarray, base: int) -> np.ndarray:
    offset = base + np.r_[0, np.cumsum(m_hi - m_lo)[:-1]]
    i = np.clip(np.searchsorted(m_lo, x, "right") - 1, 0, max(len(m_lo) - 1, 0))
    return offset[i] + (x - m_lo[i]) if len(m_lo) else np.full(len(x), base)


def _ranges(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.concatenate([np.arange(a, b) for a, b in zip(lo, hi, strict=True)]) if len(lo) else np.zeros(0, np.int64)


def ext_skeletons(cat: catalogue.Catalogue) -> np.ndarray:
    path = cat._dir / "ext_skel.npy"
    if path.exists():
        arr = np.load(path)
        if len(arr) == cat.x:
            return arr
    from casmi.core.structure.digests import skeletons

    arr = skeletons([s or "" for s in cat.ext["smiles"].to_list()], 4, extend=False) if cat.x else np.zeros(0, dtype=np.uint64)
    catalogue._atomic_save_npy(path, arr)
    return arr


def formula_vectors(formulas: list[str]) -> tuple[np.ndarray, np.ndarray]:
    from casmi.core.chem import formula_vector, parse_formula

    out, ok = np.zeros((len(formulas), 16), np.int16), np.ones(len(formulas), bool)
    known: dict[str, np.ndarray | None] = {}
    for i, text in enumerate(formulas):
        if text not in known:
            try:
                known[text] = formula_vector(parse_formula(text.split("+")[0].split("-")[0]))
            except Exception:
                known[text] = None
        if known[text] is None:
            ok[i] = False
        else:
            out[i] = known[text]
    return out, ok


def instrument_ppm(table: pl.DataFrame, bags: np.ndarray) -> np.ndarray:
    t = table[bags].filter(pl.col("domain") == DOMAINS[0])
    return ((t["query_mass"] - t["mass"]) / t["mass"] * 1e6).to_numpy()


def _structure_db_ext_ok(cat: catalogue.Catalogue) -> np.ndarray:
    ok = np.asarray(cat.ext_ok, dtype=bool).copy()
    if cat.x > 0 and "primary_source" in cat.ext.columns:
        srcs = cat.ext["primary_source"].to_list()
        for ei, src in enumerate(srcs):
            if ei < len(ok) and catalogue.is_spectral_lib_ext_source(src):
                ok[ei] = False
    return ok


class Lists:
    def __init__(self, test_instrument_ppm: np.ndarray, table: pl.DataFrame | None = None):
        self.test_instrument_ppm = np.asarray(test_instrument_ppm, np.float64)
        self.cat = c = catalogue.Catalogue()
        self.ext_ok = _structure_db_ext_ok(c)
        self.table = t = roster.load() if table is None else table
        p = pack.load()
        self.row_of, self.neutral = np.asarray(p["row_of"]), np.asarray(p["neutral"])
        self.adduct = np.asarray(p["adduct"])
        clean = ~np.asarray(p["shared"])
        assert t["bag"].to_numpy().tolist() == list(range(t.height))

        def rows_of(column: str) -> list[np.ndarray]:
            return [r[clean[r]] for r in (self.row_of[np.asarray(s)] for s in t[column].to_list())]

        self.judged_scans, self.all_scans = rows_of("scans"), rows_of("all_scans")
        self.usable = np.array([len(s) > 0 for s in self.judged_scans]) & ~t["store_dropped"].to_numpy()
        self.true_mass = t["mass"].to_numpy()
        self.truth_row = t["truth_row"].to_numpy().copy()
        self.domain = np.array([DOMAINS.index(d) for d in t["domain"].to_list()])
        self.fold = t["fold"].to_numpy().astype(np.int64)
        self.mol_id = t["mol_id"].to_numpy()
        self.take = np.repeat(list(roster.TEST_SPECTRA_COUNTS), list(roster.TEST_SPECTRA_COUNTS.values()))
        rel = folds.relations()
        self.mol_fp = rel["bits"]
        self.truth_formula, _ = formula_vectors(t["formula"].to_list())
        self.atoms = c.manifest["prior"].index("atoms")
        self.heavy = t["n_heavy"].to_numpy() / 32.0
        f = folds.load().sort("mol_id")
        has = rel["skeleton"] != 0
        self.skel_key, first = np.unique(rel["skeleton"][has], return_index=True)
        self.skel_fold = f["fold"].to_numpy()[has][first].astype(np.int64)
        assert (self.skel_fold[np.searchsorted(self.skel_key, rel["skeleton"][has])] == f["fold"].to_numpy()[has]).all()
        self.store_skel = np.load(catalogue.STORE / "skel.npy", mmap_mode="r")
        self.ext_skel = ext_skeletons(c)
        self.ext_skel_bit = self._skel_bit(self.ext_skel)

    def _skel_bit(self, skel: np.ndarray) -> np.ndarray:
        at = np.minimum(np.searchsorted(self.skel_key, skel), len(self.skel_key) - 1)
        return np.where(self.skel_key[at] == skel, 1 << self.skel_fold[at], 0).astype(np.uint8)

    def _hash_order(self, b: int, rows: np.ndarray) -> np.ndarray:
        key = ((rows.astype(np.uint64) + np.uint64(b * 0x9E3779B1 + 1)) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(16)
        return rows[np.argsort(key, kind="stable")]

    def _primary_adduct_rows(self, b: int, rows: np.ndarray) -> np.ndarray:
        if not len(rows):
            return rows
        adds = self.adduct[rows]
        uniq, counts = np.unique(adds, return_counts=True)
        tie = ((uniq.astype(np.uint64) + np.uint64(b * 0x517CC1B7 + 3)) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(16)
        order = np.lexsort((tie, -counts))
        primary = uniq[order[0]]
        return rows[adds == primary]

    def _pick_rows(self, b: int, rng: np.random.Generator | None, mode: str) -> np.ndarray:
        if mode not in VIEW_MODES:
            raise ValueError(f"unsupported view mode {mode!r}, expected one of {VIEW_MODES}")
        if rng is None:
            judged = self.judged_scans[b]
            if mode == "default":
                return judged
            if mode == "single_scan":
                prim = self._primary_adduct_rows(b, judged)
                return self._hash_order(b, prim)[:1]
            if mode == "single_adduct":
                prim = self._primary_adduct_rows(b, self.all_scans[b])
                return self._hash_order(b, prim)[:MAX_SCANS]
            return self._hash_order(b, self.all_scans[b])[:MAX_SCANS]
        all_r = self.all_scans[b]
        if not len(all_r):
            return all_r
        take = int(self.take[rng.integers(len(self.take))])
        if mode == "single_scan" or len(all_r) == 1:
            return all_r[rng.integers(len(all_r)) :][:1]
        if mode == "single_adduct":
            adds = self.adduct[all_r]
            chosen = adds[rng.integers(len(adds))]
            pool = all_r[adds == chosen]
            return rng.permutation(pool)[: min(take, MAX_SCANS)]
        if mode == "full":
            return rng.permutation(all_r)[: min(take, MAX_SCANS)]
        draw = rng.random()
        if draw < 0.25:
            return all_r[rng.integers(len(all_r)) :][:1]
        if draw < 0.75:
            adds = self.adduct[all_r]
            chosen = adds[rng.integers(len(adds))]
            pool = all_r[adds == chosen]
            return rng.permutation(pool)[: min(take, MAX_SCANS)]
        return rng.permutation(all_r)[: min(take, MAX_SCANS)]

    def view(self, bags: np.ndarray, rng: np.random.Generator | None, mode: str = "default") -> tuple[np.ndarray, np.ndarray]:
        scans = np.full((len(bags), MAX_SCANS), -1, np.int32)
        mass = np.empty(len(bags))
        pool = self.test_instrument_ppm
        for i, b in enumerate(bags.tolist()):
            rows = self._pick_rows(b, rng, mode)
            scans[i, : len(rows)] = rows
            mass[i] = np.median(self.neutral[rows])
            if self.domain[b] != 0:
                draw = (b * 0x9E3779B1) % len(pool) if rng is None else rng.integers(len(pool))
                mass[i] = self.true_mass[b] * (1 + pool[draw] * 1e-6)
        return scans, mass

    def batch(self, bags: np.ndarray, scans: np.ndarray, mass: np.ndarray, withheld: np.ndarray | None = None) -> Batch:
        order = np.argsort(mass, kind="stable")
        bags, scans, mass = bags[order], scans[order], mass[order]
        withheld = np.zeros(len(bags), bool) if withheld is None else withheld[order]
        c = self.cat
        s_lo, s_hi, e_lo, e_hi = c.window(mass, WINDOW_PPM)
        merged = [_merge(s_lo, s_hi), _merge(e_lo, e_hi)]
        store, ext = (_ranges(a, b) for a, b in merged)
        spans = list(zip(*merged[0], strict=True))
        group = np.searchsorted(c.group_off, store, "right") - 1

        def read(array, dtype):
            return np.concatenate([np.asarray(array[a:b]) for a, b in spans]) if spans else np.zeros((0, *array.shape[1:]), dtype)

        fp = np.concatenate([read(c.fp, np.uint64), c.ext_fp[ext]])
        prior = np.concatenate([read(c.prior, np.float16), np.asarray(c.prior[c.n + ext])])
        formula = np.concatenate([c.group_formula[group], c.ext_formula[ext]])
        row_mass = np.concatenate([c.group_mass[group], c.ext_mass[ext]])
        valid = np.concatenate([read(c.ident, np.uint32) == store, self.ext_ok[ext]])
        skel = np.concatenate([self._skel_bit(read(self.store_skel, np.uint64)), self.ext_skel_bit[ext]])
        rows = np.concatenate([store, c.n + ext])
        lo = np.stack([_locate(s_lo, *merged[0], 0), _locate(e_lo, *merged[1], len(store))], axis=1)
        hi = lo + np.stack([s_hi - s_lo, e_hi - e_lo], axis=1)
        bit = (1 << self.fold[bags]).astype(np.uint8)
        truth = self.truth_row[bags]
        start = np.stack([s_lo, c.n + e_lo], axis=1)
        inside = (truth[:, None] >= start) & (truth[:, None] < start + (hi - lo))
        target = np.where(inside.any(axis=1), (lo + truth[:, None] - start)[np.arange(len(bags)), inside.argmax(axis=1)], -1)
        at = np.maximum(target, 0)
        target = np.where((target >= 0) & valid[at] & ~(withheld & ((skel[at] & bit) != 0)), target, -1)
        truth_prior = np.zeros((len(bags), prior.shape[1]), np.float16)
        truth_prior[:, self.atoms] = self.heavy[bags]
        listed = np.flatnonzero(truth >= 0)
        if len(listed):
            by_row = np.argsort(truth[listed])
            truth_prior[listed[by_row]] = np.asarray(c.prior[truth[listed][by_row]])
        truth_fp = self.mol_fp[self.mol_id[bags]].copy()
        if len(listed):
            stored = truth[listed] < c.n
            truth_fp[listed[by_row][stored[by_row]]] = np.asarray(c.fp[truth[listed][by_row][stored[by_row]]])
            truth_fp[listed[~stored]] = c.ext_fp[truth[listed][~stored] - c.n]
        return Batch(bags, scans, mass, self.domain[bags], bit, withheld, fp, prior, formula, row_mass, valid, skel, rows, lo, hi,
                     target, truth_fp, self.truth_formula[bags], truth_prior, self.true_mass[bags])

    def plan(self, bags: np.ndarray, mass: np.ndarray, max_bags: int, max_rows: int) -> list[np.ndarray]:
        order = np.argsort(mass, kind="stable")
        s_lo, s_hi, _, _ = self.cat.window(mass[order], WINDOW_PPM)
        out, start = [], 0
        while start < len(order):
            stop = min(start + max_bags, len(order))
            reach = np.maximum.accumulate(s_hi[start:stop])
            gap = np.r_[0, np.maximum(s_lo[start + 1:stop] - reach[:-1], 0)]
            size = reach - s_lo[start] - np.cumsum(gap)
            stop = start + max(1, int(np.searchsorted(size, max_rows, "right")))
            out.append(order[start:stop])
            start = stop
        return out


def prefetch(make, items, workers: int = 3, depth: int = 6):
    slots: queue.Queue = queue.Queue(depth)

    def work(item, box):
        try:
            box.append(make(item))
        except BaseException as e:
            box.append(e)

    def feed():
        sem = threading.Semaphore(workers)
        for item in items:
            box: list = []
            sem.acquire()
            t = threading.Thread(target=lambda item=item, box=box: (work(item, box), sem.release()), daemon=True)
            t.start()
            slots.put((t, box))
        slots.put(None)

    threading.Thread(target=feed, daemon=True).start()
    while (got := slots.get()) is not None:
        t, box = got
        t.join()
        if isinstance(box[0], BaseException):
            raise box[0]
        yield box[0]
