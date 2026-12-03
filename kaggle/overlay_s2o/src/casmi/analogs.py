"""Spectral analogs: library spectra that resemble a query at any precursor mass, and the structural
evidence they carry about the candidates.

A molecule without public spectra (class 2 or 3) usually has studied relatives: congeners that
fragment alike, so their spectra share the query's fragment ions or, shifted by the mass difference,
its neutral losses. Flash entropy hybrid search (Li & Fiehn, Nat. Methods 2023) scores every
high-resolution library spectrum of the query's polarity on both at once. Per query, the best
`K_ANALOGS` library structures (by their best spectrum) become analogs, and each candidate is scored
by its Morgan Tanimoto similarity to them, weighted by their spectral similarity:

    ana_max    max over analogs of sim x Tanimoto
    ana_wmean  sum of sim^4 x Tanimoto / sum of sim^4 (dominated by the closest spectra)
    ana_t1     Tanimoto to the best analog;  ana_tmax5  best Tanimoto among the top five
    ana_s1     the best analog's spectral similarity (how much the others can be trusted)

A candidate that is itself one of its query's analogs (a measured structure) scores its own reference spectra,
which an unmeasured candidate never does. With `withhold_own`, `analog_features` also scores every candidate against
its query's analogs other than its own structure, as `WITHHELD` (anb_*: S2o-nbL's stage 2 reads these in place of
ana_*). anb_s1 stays the query's: withheld, it would mark the candidate that is the top analog.

The index is built per library (eval: see `main`; test: everything), written to disk with a digest
of the library mask, and memory-mapped by the search workers.

    uv run python -m casmi.analogs   # eval pool -> data/eval/scores/analogs.parquet
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import cache, cached_property
from pathlib import Path
from threading import local

import numpy as np
import polars as pl
from ms_entropy import clean_spectrum
from ms_entropy.entropy_search.flash_entropy_search_core import FlashEntropySearchCore

from casmi.cache import FingerprintCache
from casmi.chem import (
    heavy_skeleton,
    morgan_cache,
    morgan_fingerprints,
    own_key,
    pack_morgan,
    tanimoto,
)
from casmi.eval.library import eval_library
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore
from casmi.structure.composition import composition_rings

ROOT = Path(__file__).resolve().parents[2]
MODES = ("positive", "negative")
TOL_DA = 0.02  # fragment / neutral-loss match tolerance
MAX_TOL_DA = 0.024  # index build parameter; cleaned peaks are >= 0.05 Da apart, as the index requires
K_SPECTRA = 2000  # best library spectra per query spectrum reduced to structures (~7.5 spectra each)
K_ANALOGS = 25  # analog structures kept per query
FEATURES = ("ana_max", "ana_wmean", "ana_t1", "ana_tmax5", "ana_s1")
WITHHELD = tuple(f"anb_{f.removeprefix('ana_')}" for f in FEATURES)  # FEATURES, own structure withheld


def _clean(mz: np.ndarray, intensity: np.ndarray, precursor_mz: float) -> np.ndarray:
    """Centroided, denoised, sum-normalised (n, 2) float32 peaks below the precursor region."""
    peaks = np.stack([mz, intensity], 1).astype(np.float32)
    return clean_spectrum(peaks, max_mz=precursor_mz - 1.6, noise_threshold=0.01, min_ms2_difference_in_da=0.05,
                          normalize_intensity=True)


def _clean_chunk(store_path: Path, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cleaned peaks of store rows, concatenated, with per-row peak counts."""
    store = _store(store_path)
    parts = [_clean(*store.peaks(int(i)), float(store.precursor_mz[i])) for i in rows]
    lens = np.array([len(p) for p in parts], np.int64)
    return lens, np.concatenate(parts) if parts else np.zeros((0, 2), np.float32)


@cache
def _store(path: Path) -> SpectrumStore:
    return SpectrumStore(path)


def _pool(workers: int) -> ProcessPoolExecutor:
    # Workers only touch numpy and memory-mapped files; forkserver avoids forking polars' thread pool.
    return ProcessPoolExecutor(workers, mp_context=mp.get_context("forkserver"))


def _cleaned(store: SpectrumStore, rows: np.ndarray, workers: int) -> list[np.ndarray]:
    chunks = np.array_split(rows, max(1, len(rows) // 4096))
    out: list[np.ndarray] = []
    with _pool(workers) as ex:
        for lens, peaks in ex.map(_clean_chunk, [store.path] * len(chunks), chunks):
            out.extend(np.split(peaks, np.cumsum(lens)[:-1]))
    return out



def _skeleton_chunk(smiles: list[str]) -> list[str | None]:
    return [heavy_skeleton(s) for s in smiles]


def _key_chunk(smiles: list[str]) -> list[str | None]:
    return [own_key(s) for s in smiles]


def _map(ex: ProcessPoolExecutor, fn, smiles: list[str], workers: int) -> list:
    """`fn` over `smiles` in order, in chunks of at most 10,000 and at least eight a worker, so a short list of costly
    items (the keys: about 10k structures at about 25 ms each) still spreads over every worker."""
    size = max(1, min(10_000, -(-len(smiles) // (8 * workers))))
    return [v for part in ex.map(fn, [smiles[i:i + size] for i in range(0, len(smiles), size)]) for v in part]


def _tag(ex: ProcessPoolExecutor, fn, smiles: list[str], name: str, workers: int) -> pl.DataFrame:
    return pl.DataFrame({"smiles": smiles, name: _map(ex, fn, smiles, workers)}, schema={"smiles": pl.String, name: pl.String})


def own_keys(qid: pl.Series, smiles: pl.Series, a_qid: pl.Series, a_smiles: pl.Series, workers: int) -> np.ndarray:
    """Per row (`qid`, `smiles`): its metric key (`casmi.chem.own_key`) where some analog structure of its query
    (`a_qid`, `a_smiles`) has its heavy-atom skeleton (`casmi.chem.heavy_skeleton`), None elsewhere. Only such a row
    can share a metric key with one of its query's analogs, so withholding by these keys is withholding by every row's
    key (omni-full d343f66, where this reproduces the fully keyed table exactly). Rows are narrowed first by heavy-atom
    composition and skeleton ring count, read from the SMILES text (`casmi.structure.composition`, main's gate: a
    numba scan; a composition or ring count the text leaves unknown matches any), then by skeleton, and only the
    survivors are keyed: on 400 dev queries' full pools (6.4M rows), 0.84M of 6.0M unique structures reach the
    skeleton and 10k the key (the key's tautomer canonicalisation is about 25 ms a structure). The cheap first stage
    is what makes the narrowing affordable at the kernel's pool size: an RDKit parse for composition alone cost about
    as much as the skeletons."""
    rows = pl.DataFrame({"qid": qid, "smiles": smiles}, schema={"qid": qid.dtype, "smiles": pl.String})
    analogs = pl.DataFrame({"qid": a_qid, "smiles": a_smiles}, schema={"qid": qid.dtype, "smiles": pl.String})
    with _pool(workers) as ex:
        u = pl.concat([rows["smiles"], analogs["smiles"]]).unique().drop_nulls()
        comp, rings = composition_rings(u)  # comp 0, rings -1: unknown, matching any
        tag = pl.DataFrame({"smiles": u, "comp": comp, "rings": rings})
        match = analogs.join(tag, on="smiles").select("qid", "comp", a_rings="rings").unique()
        rows = rows.join(tag, on="smiles")
        rows = pl.concat([
            rows.filter(pl.col("comp") == 0),
            rows.join(match.filter(pl.col("comp") == 0), on="qid", how="semi"),
            rows.join(match.filter(pl.col("comp") != 0), on=["qid", "comp"])
            .filter((pl.col("rings") < 0) | (pl.col("a_rings") < 0) | (pl.col("rings") == pl.col("a_rings"))),
        ], how="diagonal").select("qid", "smiles").unique()
        skel = _tag(ex, _skeleton_chunk, pl.concat([rows["smiles"], analogs["smiles"]]).unique().drop_nulls().to_list(),
                    "skel", workers)
        match = analogs.join(skel, on="smiles").select("qid", "skel").drop_nulls().unique()
        rows = rows.join(skel, on="smiles").join(match, on=["qid", "skel"], how="semi").select("qid", "smiles")
        keyed = _tag(ex, _key_chunk, rows["smiles"].unique().to_list(), "key", workers)
    return smiles.to_frame("smiles").join(keyed, on="smiles", how="left", maintain_order="left")["key"].to_numpy()


def mask_digest(usable: np.ndarray) -> str:
    return hashlib.sha256(np.packbits(usable).tobytes()).hexdigest()


def index_ready(out: Path, usable: np.ndarray) -> bool:
    """Whether `out` holds a complete index built from exactly this mask (a stale one would leak)."""
    marker = out / "usable.sha256"
    return marker.exists() and marker.read_text() == mask_digest(usable)


def build_index(store: SpectrumStore, usable: np.ndarray, out: Path, workers: int = 16) -> None:
    """Hybrid-search index per polarity over the usable high-resolution spectra of `store`."""
    (out / "usable.sha256").unlink(missing_ok=True)
    mode = store.meta["mode"].to_numpy()
    for m in MODES:
        rows = np.flatnonzero(usable & store.high_res & (mode == m))
        if len(rows) == 0:
            continue
        peaks = _cleaned(store, rows, workers)
        keep = np.array([len(p) > 0 for p in peaks], bool)
        rows = rows[keep]
        core = FlashEntropySearchCore(max_ms2_tolerance_in_da=MAX_TOL_DA)
        core.build_index([{"precursor_mz": float(store.precursor_mz[i]), "peaks": p}
                          for i, p in zip(rows, (p for p, k in zip(peaks, keep, strict=True) if k), strict=True)])
        core.write(out / m)
        np.save(out / m / "mols.npy", store.mol_id[rows])
        np.save(out / m / "rows.npy", rows)
        print(f"analog index {m}: {len(rows)} spectra, {core.total_peaks_num} peaks", flush=True)
        del core, peaks
    (out / "usable.sha256").write_text(mask_digest(usable))


class _IndexedEntropySearch(FlashEntropySearchCore):
    """Reuse spectrum stamps on index ranges with unique postings in each match window."""

    _thread = local()

    @cached_property
    def _stamp_safe(self) -> bool:
        # The pinned builder requires same-spectrum ion gaps > 0.048 Da. Within this
        # range, float32 loss storage and query boundaries cannot close the gap to 0.04 Da.
        if self.max_ms2_tolerance_in_da != MAX_TOL_DA:
            return False
        for name in ("all_ions_mz", "all_nl_mass"):
            masses = self.index[self.index_names.index(name)]
            if not len(masses) or not -8192 <= masses[0] <= masses[-1] <= 8192:
                return False
        return True

    def search_hybrid(self, target="cpu", precursor_mz=None, peaks=None, ms2_tolerance_in_da=0.02):
        self._thread.enabled = bool(self.index) and ms2_tolerance_in_da <= TOL_DA and self._stamp_safe
        try:
            return super().search_hybrid(target, precursor_mz, peaks, ms2_tolerance_in_da)
        finally:
            self._thread.enabled = False

    def _remove_duplicate_with_cpu(self, array_1, array_2, max_element):
        if not getattr(self._thread, "enabled", False):
            return super()._remove_duplicate_with_cpu(array_1, array_2, max_element)
        stamp = getattr(self._thread, "stamp", None)
        epoch = getattr(self._thread, "epoch", 0)
        if stamp is None or len(stamp) != max_element:
            stamp = self._thread.stamp = np.zeros(max_element, np.uint32)
            epoch = 0
        elif epoch == 0xFFFFFFFF:
            stamp.fill(0)
            epoch = 0
        self._thread.epoch = epoch + 1
        stamp[array_1] = epoch + 1
        return np.flatnonzero(stamp[array_2] == epoch + 1)


@cache
def _index(path: Path) -> tuple[FlashEntropySearchCore, np.ndarray]:
    """A memory-mapped index (shared through the page cache by all workers) and its spectra's structures."""
    core = _IndexedEntropySearch()
    info = json.loads((path / "information.json").read_text())
    core.index = [np.memmap(path / f"{n}.npy", dtype=core.index_dtypes[n], mode="r") for n in core.index_names]
    core.total_spectra_num = info["total_spectra_num"]
    core.total_peaks_num = info["total_peaks_num"]
    core.mz_index_step = info["mz_index_step"]
    core.max_ms2_tolerance_in_da = info["max_ms2_tolerance_in_da"]
    return core, np.load(path / "mols.npy")


def _search_chunk(path: Path, precursors: list[float], peaks: list[np.ndarray], exclude: np.ndarray,
                  k_spectra: int, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per query spectrum, the top-k structures (mol_id, best hybrid similarity, that spectrum's place in the
    index; -1 / 0 / -1 padded) among its `k_spectra` most similar library spectra, skipping structure
    `exclude[i]` and zero similarity."""
    core, mols = _index(path)
    out_mol = np.full((len(peaks), k), -1, np.int64)
    out_sim = np.zeros((len(peaks), k), np.float32)
    out_pos = np.full((len(peaks), k), -1, np.int64)
    for i, (p, pk) in enumerate(zip(precursors, peaks, strict=True)):
        if len(pk) == 0:
            continue
        sim = core.search_hybrid(precursor_mz=p, peaks=pk, ms2_tolerance_in_da=TOL_DA)
        top = np.flatnonzero(sim > 0)  # nearly all library spectra share nothing with the query
        if len(top) > k_spectra:  # keep everything tied with the k-th so the cut below is deterministic
            top = top[sim[top] >= -np.partition(-sim[top], k_spectra - 1)[k_spectra - 1]]
        top = top[np.lexsort((top, -sim[top]))][:k_spectra]  # by similarity, ties by library order
        m, s = mols[top], sim[top]
        keep = m != exclude[i]
        m, s, top = m[keep], s[keep], top[keep]
        _, first = np.unique(m, return_index=True)  # best spectrum per structure (sorted by similarity)
        first = np.sort(first)[:k]
        out_mol[i, : len(first)], out_sim[i, : len(first)], out_pos[i, : len(first)] = m[first], s[first], top[first]
    return out_mol, out_sim, out_pos


def search_analogs(queries: pl.DataFrame, qstore: SpectrumStore, index: Path, workers: int = 16,
                   k_spectra: int = K_SPECTRA, k_analogs: int = K_ANALOGS, rows: bool = False) -> pl.DataFrame:
    """(qid, mol_id, sim): per query, the `k_analogs` library structures whose best spectrum (over the
    query's spectra and the structure's library spectra) is most similar. With `rows`, also `lib_row`:
    that spectrum, as a row of the indexed store (for per-peak evidence, `casmi.peaks.analog_evidence`).

    `queries` has qid, spectra (indices into `qstore`) and optionally `exclude_mol`, a structure
    never returned for that query (the eval's leave-one-out: the query's own withheld structure).
    """
    if "exclude_mol" not in queries.columns:
        queries = queries.with_columns(exclude_mol=pl.lit(-1, pl.Int64))
    qs = (queries.select("qid", "spectra", "exclude_mol").explode("spectra", empty_as_null=False).drop_nulls("spectra")
          .rename({"spectra": "qidx"}).join(qstore.meta.with_row_index("qidx").select("qidx", "mode"), on="qidx"))
    hits = [pl.DataFrame(schema={"qid": queries.schema["qid"], "mol_id": pl.Int64, "sim": pl.Float32, "lib_row": pl.Int64})]
    with _pool(workers) as ex:
        for m in MODES:
            sub = qs.filter(pl.col("mode") == m)
            if sub.height == 0 or not (index / m / "mols.npy").exists():
                continue
            qidx = sub["qidx"].to_numpy()
            excl = sub["exclude_mol"].fill_null(-1).to_numpy()
            prec = qstore.precursor_mz[qidx].astype(float).tolist()
            peaks = [_clean(*qstore.peaks(int(i)), p) for i, p in zip(qidx, prec, strict=True)]
            chunks = [slice(a, a + 32) for a in range(0, len(qidx), 32)]
            results = ex.map(_search_chunk, [index / m] * len(chunks), [prec[c] for c in chunks], [peaks[c] for c in chunks],
                             [excl[c] for c in chunks], [k_spectra] * len(chunks), [k_analogs] * len(chunks))
            mol, sim, pos = (np.concatenate(x) for x in zip(*results, strict=True))
            lib_row = np.load(index / m / "rows.npy")[pos.ravel()]  # padding (-1) reads any row; dropped below
            hits.append(pl.DataFrame({"qid": np.repeat(sub["qid"].to_numpy(), mol.shape[1]), "mol_id": mol.ravel(),
                                      "sim": sim.ravel(), "lib_row": lib_row.astype(np.int64)}).cast({"qid": queries.schema["qid"]}))
    hits = pl.concat(hits).filter(pl.col("mol_id") >= 0)
    best = (hits.group_by("qid", "mol_id")
            .agg(pl.col("lib_row").sort_by(["sim", "lib_row"], descending=[True, False]).first(), pl.col("sim").max())
            .sort(["qid", "sim", "mol_id"], descending=[False, True, False])
            .group_by("qid", maintain_order=True).head(k_analogs))
    return best.select("qid", "mol_id", "sim", *(["lib_row"] if rows else []))


def _direct_isomer_rows(smiles: pl.Series) -> tuple[Path | None, np.ndarray | None]:
    """Resolve `smiles` against local `isomers/fp.npy` via the inverse catalogue's `KeyIndex` when available.

    Returns `(isomers_path, iso_row_per_entry)` where `iso_row >= 0` indexes directly into `isomers/fp.npy`
    (already packed `(N, 32) uint64`!) and `-1` falls back to `morgan_cache()`.
    """
    import os

    from casmi.cache import wait_inverse_catalogue

    cat_root = wait_inverse_catalogue()
    if cat_root is None:
        return None, None
    try:
        from casmi.inverse.catalogue import PIN, _isomer_arrays, isomer_store, open_catalogue

        digest = os.environ.get(PIN)
        if not digest:
            return None, None
        manifest, index, arrays, _ = open_catalogue(cat_root, digest)
        iso_path = isomer_store(manifest)
        if iso_path is None:
            return None, None
        _, db_to_row = _isomer_arrays(iso_path)
        want = smiles.drop_nulls().unique()
        want_list = want.to_list()
        db_rows = np.full(len(want_list), -1, np.int64)
        lookup_chunk = 1 << 20
        for start in range(0, len(want_list), lookup_chunk):
            pos, records = index.lookup(arrays, want_list[start : start + lookup_chunk])
            if ((records < 0) | (records >= len(db_to_row))).any():
                return None, None
            db_rows[start + pos] = records
        iso_uniq = np.full(len(want_list), -1, np.int64)
        hits = np.flatnonzero(db_rows >= 0)
        if len(hits):
            order = hits[np.argsort(db_rows[hits])]
            iso_uniq[order] = db_to_row[db_rows[order]]
        mapping = pl.DataFrame({"smiles": want, "_iso": iso_uniq})
        per_row = smiles.to_frame("smiles").join(mapping, on="smiles", how="left", maintain_order="left")["_iso"]
        return iso_path, per_row.fill_null(-1).to_numpy().astype(np.int64)
    except Exception:  # noqa: BLE001 - safe fallback to morgan_cache
        return None, None


@cache
def _isomer_fp(path: Path) -> np.ndarray:
    return np.load(path / "fp.npy", mmap_mode="r")


def _feature_chunk(qid: np.ndarray, fps: FingerprintCache | None, fp_rows: np.ndarray, a_qid: np.ndarray, a_fp: np.ndarray,
                   a_sim: np.ndarray, block: int = 8192, keys: np.ndarray | None = None,
                   a_key: np.ndarray | None = None, iso_path: Path | None = None,
                   iso_rows: np.ndarray | None = None) -> np.ndarray:
    """(len(qid), len(FEATURES)) analog features of rows whose structures are `fp_rows` of the Morgan
    cache `fps` (or `iso_rows` directly into packed `isomers/fp.npy` when `iso_path` is provided);
    rows and analogs are grouped by qid, analogs by descending similarity (all > 0). With `keys` and
    `a_key` (the rows' and analogs' structure keys), `WITHHELD` follow as len(FEATURES) more columns: the same
    features with the analog of the row's own key left out (anb_s1 stays the query's)."""
    if iso_path is not None and iso_rows is not None:
        iso_fp = _isomer_fp(iso_path)
        fp = np.empty((len(qid), iso_fp.shape[1]), np.uint64)
        direct = iso_rows >= 0
        if direct.any():
            fp[direct] = iso_fp[iso_rows[direct]]
        if not direct.all():
            assert fps is not None
            idx, _, off = fps.arrays()
            fp[~direct] = pack_morgan(idx, off, fp_rows[~direct])
    else:
        assert fps is not None
        idx, _, off = fps.arrays()
        fp = pack_morgan(idx, off, fp_rows)
    n = len(FEATURES)
    out = np.full((len(qid), n if keys is None else 2 * n), np.nan, np.float32)
    starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]])
    for a, b in zip(starts, np.r_[starts[1:], len(qid)], strict=True):
        lo, hi = np.searchsorted(a_qid, qid[a], "left"), np.searchsorted(a_qid, qid[a], "right")
        if lo == hi:
            continue
        s = a_sim[lo:hi].astype(np.float64)
        w = s**4 / (s**4).sum()
        for c in range(a, b, block):  # bounds the (rows, analogs, words) intermediate
            e = min(c + block, b)
            t = tanimoto(fp[c:e], a_fp[lo:hi])
            out[c:e, 0] = (t * s).max(1)
            out[c:e, 1] = t @ w
            out[c:e, 2] = t[:, 0]
            out[c:e, 3] = t[:, :5].max(1)
            out[c:e, 4] = s[0]
            if keys is None:
                continue
            out[c:e, n:] = out[c:e, :n]  # a row that is none of its query's analogs loses nothing
            for r in np.flatnonzero(np.isin(keys[c:e], a_key[lo:hi])):  # rows that are one of the analogs
                other = a_key[lo:hi] != keys[c + r]
                out[c + r, n:] = np.nan
                if other.any():
                    to, so = t[r, other], s[other]
                    out[c + r, n] = (to * so).max()
                    out[c + r, n + 1] = to @ (so**4 / (so**4).sum())
                    out[c + r, n + 2] = to[0]
                    out[c + r, n + 3] = to[:5].max()
                out[c + r, n + 4] = s[0]
    return out


def analog_features(cands: pl.DataFrame | pl.LazyFrame, analogs: pl.DataFrame, mol_smiles: pl.DataFrame,
                    workers: int = 16, rows_per_task: int = 100_000, *, withhold_own: bool = False) -> pl.DataFrame:
    """(qid, ik14, *FEATURES) for every (qid, ik14, smiles) row of `cands`, which must be sorted by qid. With
    `withhold_own`, `mol_smiles` also carries each structure's `key` (the corpus's metric key) and `WITHHELD` follow:
    each row scored against its query's analogs whose key differs from the row's own metric key, as an unmeasured
    candidate would be (omni-full 17e8d11: comparing the row's standard ik14 kept the self-match of a reference spelt
    as another tautomer). Only rows that could share a key with one of their query's analogs are keyed (`own_keys`);
    a row RDKit cannot key withholds nothing."""
    a = analogs.join(mol_smiles, on="mol_id").sort(["qid", "sim"], descending=[False, True])
    a_qid, a_sim = a["qid"].to_numpy(), a["sim"].to_numpy()
    a_key = a["key"].to_numpy() if withhold_own else None
    schema = [*FEATURES, *WITHHELD] if withhold_own else list(FEATURES)
    a_fp = morgan_fingerprints(a["smiles"].to_list())
    lf = cands.lazy().select("qid", "ik14", "smiles")
    qid = lf.select("qid").collect()["qid"]
    assert qid.is_sorted()
    fps = morgan_cache()
    smiles = lf.select("smiles").collect()["smiles"]
    iso_path, iso_rows = _direct_isomer_rows(smiles)
    if iso_path is not None and iso_rows is not None:
        fp_rows = np.full(len(smiles), -1, np.int64)
        miss = np.flatnonzero(iso_rows < 0)
        if len(miss):
            fp_rows[miss] = fps.rows(smiles.gather(miss), workers)
    else:
        fp_rows = fps.rows(smiles, workers)
    row_key = own_keys(qid, smiles, a["qid"], a["smiles"], workers) if withhold_own else None
    # Tasks are runs of whole queries of about `rows_per_task` rows.
    starts = np.flatnonzero(np.r_[True, qid.to_numpy()[1:] != qid.to_numpy()[:-1]])
    cuts = np.unique(starts[np.minimum(np.searchsorted(starts, np.arange(0, len(qid), rows_per_task)), len(starts) - 1)])
    spans = list(zip(cuts, np.r_[cuts[1:], len(qid)], strict=True))
    out: list[pl.DataFrame] = []
    with _pool(workers) as ex:
        pending: deque = deque()
        for lo, hi in spans:
            part = lf.select("qid", "ik14").slice(int(lo), int(hi - lo)).collect()
            q = part["qid"].to_numpy()
            sel = slice(np.searchsorted(a_qid, q[0], "left"), np.searchsorted(a_qid, q[-1], "right"))
            own = {"keys": row_key[lo:hi], "a_key": a_key[sel]} if withhold_own else {}
            iso_kw = {"iso_path": iso_path, "iso_rows": iso_rows[lo:hi]} if (iso_path is not None and iso_rows is not None) else {}
            pending.append((part.select("qid", "ik14"),
                            ex.submit(_feature_chunk, q, fps, fp_rows[lo:hi], a_qid[sel], a_fp[sel], a_sim[sel], **own, **iso_kw)))
            while len(pending) > 2 * workers:  # bound what is held in memory
                keys, f = pending.popleft()
                out.append(keys.with_columns(pl.DataFrame(f.result(), schema=schema).fill_nan(None)))
        for keys, f in pending:
            out.append(keys.with_columns(pl.DataFrame(f.result(), schema=schema).fill_nan(None)))
    return pl.concat(out)


def main() -> None:
    """Analog features for the eval pool.

    The library is the eval library (`casmi.eval.library.eval_library`: withheld query spectra and
    mirrors of C1 query spectra removed) with every structure kept, and each query excludes only
    its own structure when it is unseen (C2/C3): leave-one-out, so other eval structures, notably the
    Enveda congeners of the np pool, remain analogs as they will at test time.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=Path, default=ROOT / "data/eval/pool.parquet")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--index", type=Path, default=ROOT / "data/eval/analog_index")
    ap.add_argument("--analogs", type=Path, default=ROOT / "data/eval/analogs.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "data/eval/scores/analogs.parquet")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--reuse-analogs", action="store_true",
                    help="read --analogs instead of searching (features for more rows of the same queries)")
    args = ap.parse_args()

    mol_smiles = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["mol_id", "smiles"])
    if args.reuse_analogs:
        analogs = pl.read_parquet(args.analogs)
        feats = analog_features(pl.scan_parquet(args.pool), analogs, mol_smiles.cast({"mol_id": pl.Int64}), args.workers)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        feats.write_parquet(args.out)
        print(f"analog features: {feats.height} candidate rows", flush=True)
        return

    corpus = SpectrumStore()
    queries = read_queries(args.queries)
    usable = eval_library(corpus, queries, np.load(ROOT / "data/splits/train_excluded_spectra.npy"), None)
    if not index_ready(args.index, usable):
        build_index(corpus, usable, args.index, args.workers)
    queries = queries.with_columns(
        exclude_mol=pl.when(pl.col("cls") != "C1").then(pl.col("mol_id").cast(pl.Int64)).otherwise(-1))
    # With each analog's best spectrum (`lib_row`), which the per-peak analog evidence reads (`casmi.peaks`).
    analogs = search_analogs(queries.select("qid", "spectra", "exclude_mol"), corpus, args.index, args.workers, rows=True)
    args.analogs.parent.mkdir(parents=True, exist_ok=True)
    analogs.write_parquet(args.analogs)
    print(f"analogs: {analogs.height} for {analogs['qid'].n_unique()} queries", flush=True)

    feats = analog_features(pl.scan_parquet(args.pool), analogs, mol_smiles.cast({"mol_id": pl.Int64}), args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    feats.write_parquet(args.out)
    print(f"analog features: {feats.height} candidate rows", flush=True)


if __name__ == "__main__":
    main()
