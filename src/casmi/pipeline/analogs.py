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

A measured candidate is usually one of its query's analogs itself (Tanimoto 1 at its own reference's similarity),
which an unmeasured one never is: `analog_features(withhold_own=True)` scores every row as if it were unmeasured,
against its query's analogs other than its own structure, so measured and unmeasured candidates compete on the same
footing and the difference (the self-match) is left to the evidence that reads a candidate's own references.

The index is built per library (eval: see `main`; test: everything), with a content receipt for the
corpus, library mask and producer. Immutable generations are memory-mapped by the search workers.

    uv run python -m casmi.analogs   # eval pool -> data/eval/scores/analogs.parquet
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import multiprocessing as mp
import tempfile
import uuid
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from threading import local

import numpy as np
import polars as pl
from ms_entropy import clean_spectrum
from ms_entropy.entropy_search.flash_entropy_search_core import FlashEntropySearchCore

from casmi.cache import FingerprintCache, locked
from casmi.chem import keys_sharing, morgan_cache, morgan_fingerprints, pack_morgan, tanimoto
from casmi.data.library import reference_store, reference_structures
from casmi.eval.library import eval_library
from casmi.queries import read_queries
from casmi.receipt import file_digest, write
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[3]
MODES = ("positive", "negative")
TOL_DA = 0.02  # fragment / neutral-loss match tolerance
MAX_TOL_DA = 0.024  # index build parameter; cleaned peaks are >= 0.05 Da apart, as the index requires
K_SPECTRA = 2000  # best library spectra per query spectrum reduced to structures (~7.5 spectra each)
K_ANALOGS = 25  # analog structures kept per query
FEATURES = ("ana_max", "ana_wmean", "ana_t1", "ana_tmax5", "ana_s1")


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


def _pool(workers: int, *, initializer=None, initargs=()) -> ProcessPoolExecutor:
    # Workers only touch numpy and memory-mapped files; forkserver avoids forking polars' thread pool.
    return ProcessPoolExecutor(workers, mp_context=mp.get_context("forkserver"), initializer=initializer,
                               initargs=initargs)


def _cleaned(store: SpectrumStore, rows: np.ndarray, workers: int) -> list[np.ndarray]:
    chunks = np.array_split(rows, max(1, len(rows) // 4096))
    out: list[np.ndarray] = []
    with _pool(workers) as ex:
        for lens, peaks in ex.map(_clean_chunk, [store.path] * len(chunks), chunks):
            out.extend(np.split(peaks, np.cumsum(lens)[:-1]))
    return out


def own_keys(qid: pl.Series, smiles: pl.Series, a_qid: pl.Series, a_smiles: pl.Series, workers: int) -> np.ndarray:
    """Per row (`qid`, `smiles`): its metric key wherever withholding by key needs it, None elsewhere: keys the
    project's store holds, and of the rest only those that could equal the key of some analog structure of the row's
    query (`a_qid`, `a_smiles`), by skeleton (`casmi.chem.keys_sharing`). Withholding by these keys is withholding by
    every row's key. On bench v3 dev's shortlist the store holds all 1.25M unique structures (about 3 CPU-s to read);
    against an empty store, about 20k of them need a key, against about 14,600 CPU-s to key them all (the key's
    tautomer canonicalisation is about 12 ms a structure)."""
    keys = keys_sharing(smiles, a_smiles, workers, groups=qid.to_numpy(), target_groups=a_qid.to_numpy())
    return pl.Series(keys, dtype=pl.Binary).cast(pl.String).replace("", None).to_numpy()


def mask_digest(usable: np.ndarray) -> str:
    usable = np.asarray(usable, dtype=bool)
    return hashlib.sha256(len(usable).to_bytes(8, "little") + np.packbits(usable).tobytes()).hexdigest()


@cache
def _file_identity(path: Path, stat: tuple[int, ...]) -> dict:
    """Content hash once per unchanged file in this process; ctime also catches restored mtimes."""
    return file_digest(path)


def _definition(store: SpectrumStore, usable: np.ndarray) -> dict:
    if np.asarray(usable).shape != (len(store),):
        raise ValueError("analog library mask must have one entry per spectrum")
    inputs = {}
    for name in ("meta.parquet", "peak_off.npy", "mz.npy", "intensity.npy"):
        path = (store.path / name).resolve()
        st = path.stat()
        identity = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        inputs[name] = _file_identity(path, identity)
    source = "\n".join(inspect.getsource(fn) for fn in (_clean, _clean_chunk, _cleaned, build_index, SpectrumStore))
    return {"format": 1, "mask": mask_digest(usable), "spectra": len(store), "inputs": inputs,
            "source": hashlib.sha256(source.encode()).hexdigest(), "modes": MODES,
            "max_tolerance_da": MAX_TOL_DA,
            "versions": {name: importlib.metadata.version(name) for name in ("ms-entropy", "numpy")}}


@dataclass(frozen=True)
class AnalogIndex:
    """One immutable library generation, retained even when another writer publishes a new mask."""

    path: Path
    files: tuple[tuple[str, int], ...]

    @classmethod
    def published(cls, out: Path) -> AnalogIndex:
        """The generation published at `out`, with the file receipt `build_index` stored with it (`index.json`)."""
        return _published(out)[1]

    def validate(self) -> None:
        """Sizes detect missing/truncated payloads, not arbitrary same-size corruption. The receipt must be a
        published generation's (it names the completion marker `build_index` writes last): one made from the files'
        sizes as they are now could never fail."""
        if not self.files:
            raise ValueError("empty analog index file receipt")
        if "complete" not in dict(self.files):
            raise ValueError("analog index receipt is no published generation's: open one with AnalogIndex.published")
        for name, size in self.files:
            if (self.path / name).stat().st_size != size:
                raise ValueError(f"incomplete analog index file: {name}")


def _published(out: Path) -> tuple[dict, AnalogIndex]:
    """Resolve the published immutable generation; previous generations remain for active readers."""
    manifest = json.loads((out / "index.json").read_text())
    generation = manifest["generation"]
    if not isinstance(generation, str) or Path(generation).name != generation:
        raise ValueError("invalid analog index generation")
    index = AnalogIndex(out / "versions" / generation, tuple(manifest["files"].items()))
    index.validate()
    return manifest, index


def index_ready(out: Path, usable: np.ndarray, store: SpectrumStore) -> bool:
    """Whether a complete published generation matches the exact corpus, mask and producer."""
    try:
        manifest, _ = _published(out)
    except (OSError, ValueError, KeyError, TypeError):
        return False
    # JSON represents mode tuples as lists.
    expected = json.loads(json.dumps(_definition(store, usable)))
    return manifest.get("definition") == expected


def build_index(store: SpectrumStore, usable: np.ndarray, out: Path, workers: int = 16) -> AnalogIndex:
    """Build in isolation, then atomically publish a content-bound hybrid-search generation."""
    definition = _definition(store, usable)
    with locked(out / "lock"):
        if index_ready(out, usable, store):
            return _published(out)[1]
        versions = out / "versions"
        versions.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".building-", dir=versions) as scratch:
            staging = Path(scratch)
            mode = store.meta["mode"].to_numpy()
            for m in MODES:
                rows = np.flatnonzero(usable & store.high_res & (mode == m))
                if len(rows) == 0:
                    continue
                peaks = _cleaned(store, rows, workers)
                keep = np.array([len(p) > 0 for p in peaks], bool)
                rows = rows[keep]
                if len(rows) == 0:
                    continue
                core = FlashEntropySearchCore(max_ms2_tolerance_in_da=MAX_TOL_DA)
                core.build_index([{"precursor_mz": float(store.precursor_mz[i]), "peaks": p}
                                  for i, p in zip(rows, (p for p, k in zip(peaks, keep, strict=True) if k), strict=True)])
                core.write(staging / m)
                np.save(staging / m / "mols.npy", store.mol_id[rows])
                np.save(staging / m / "rows.npy", rows)
                print(f"analog index {m}: {len(rows)} spectra, {core.total_peaks_num} peaks", flush=True)
                del core, peaks
            files = {str(p.relative_to(staging)): p.stat().st_size for p in sorted(staging.rglob("*")) if p.is_file()}
            # An empty library has no polarity files but is still a completed, reusable generation.
            (staging / "complete").write_text("1\n")
            files["complete"] = 2
            generation = uuid.uuid4().hex
            staging.rename(versions / generation)
            write(out / "index.json", {"definition": definition, "generation": generation, "files": files})
            return AnalogIndex(versions / generation, tuple(files.items()))


class _IndexedEntropySearch(FlashEntropySearchCore):
    """Use a reusable spectrum stamp to reject duplicate direct/loss matches."""

    _thread = local()

    def _remove_duplicate_with_cpu(self, array_1, array_2, max_element):
        # Cleaned index peaks are farther apart than the two-sided match window,
        # so each set contains any spectrum ID at most once.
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
    return core, np.load(path / "mols.npy", mmap_mode="r")


def _shared_values(values: np.ndarray) -> tuple:
    """One read-only input shared across forkserver workers."""
    buffer = mp.RawArray("B", values.nbytes)
    np.frombuffer(buffer, dtype=values.dtype)[:] = values
    return buffer, values.dtype


_MOLECULE_GROUPS: np.ndarray | None = None
_EXCLUDED_POS: dict[Path, np.ndarray] = {}


def _init_search(molecule_groups: tuple | None, excluded_pos: dict[Path, tuple]) -> None:
    global _MOLECULE_GROUPS, _EXCLUDED_POS
    _MOLECULE_GROUPS = None if molecule_groups is None else np.frombuffer(molecule_groups[0], dtype=molecule_groups[1])
    _EXCLUDED_POS = {path: np.frombuffer(buffer, dtype=dtype) for path, (buffer, dtype) in excluded_pos.items()}


def _rank_spectra(top: np.ndarray, sim: np.ndarray, mols: np.ndarray, exclude_mols: np.ndarray,
                  k_spectra: int, k: int) -> np.ndarray:
    if len(top) > k_spectra:  # retain ties through the partition so the sort breaks them by library order
        scores = sim[top]
        top = top[scores >= -np.partition(-scores, k_spectra - 1)[k_spectra - 1]]
    top = top[np.lexsort((top, -sim[top]))][:k_spectra]
    if len(exclude_mols):
        top = top[~np.isin(mols[top], exclude_mols)]
    _, first = np.unique(mols[top], return_index=True)
    return top[np.sort(first)[:k]]


def _search_chunk(path: Path, precursors: list[float], peaks: list[np.ndarray], exclude_mols: list[np.ndarray],
                  exclude_rows: list[np.ndarray], k_spectra: int, k: int,
                  exclude_pos: np.ndarray | None = None,
                  allowed_groups: list[np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per query spectrum, the top-k structures (mol_id, best hybrid similarity, that spectrum's place in the
    index; -1 / 0 / -1 padded) among its `k_spectra` most similar library spectra, skipping structures
    `exclude_mols[i]` and zero similarity. Library spectra `exclude_rows[i]` (store rows) are never among
    them, as if the index had been built without them. The optional second channel also filters by molecule
    group and moves its structure exclusions before its own spectrum cutoff."""
    core, mols = _index(path)
    rows = np.load(path / "rows.npy", mmap_mode="r") if any(len(r) for r in exclude_rows) else None
    blocked = _EXCLUDED_POS.get(path)
    shape = (len(peaks), 1 if allowed_groups is None else 2, k)
    out_mol = np.full(shape, -1, np.int64)
    out_sim = np.zeros(shape, np.float32)
    out_pos = np.full(shape, -1, np.int64)
    for i, (p, pk) in enumerate(zip(precursors, peaks, strict=True)):
        if len(pk) == 0:
            continue
        sim = core.search_hybrid(precursor_mz=p, peaks=pk, ms2_tolerance_in_da=TOL_DA)
        if blocked is not None:
            sim[blocked] = 0
        if exclude_pos is not None and len(exclude_pos):
            sim[exclude_pos] = 0
        top = np.flatnonzero(sim > 0)  # nearly all library spectra share nothing with the query
        if len(exclude_rows[i]):
            top = top[~np.isin(rows[top], exclude_rows[i])]
        channels = [_rank_spectra(top, sim, mols, exclude_mols[i], k_spectra, k)]
        if allowed_groups is not None and len(allowed_groups[i]):
            groups = allowed_groups[i]
            found = _MOLECULE_GROUPS[mols[top]]
            at = np.searchsorted(groups, found).clip(max=len(groups) - 1)
            preferred = top[groups[at] == found]
            if len(exclude_mols[i]):
                preferred = preferred[~np.isin(mols[preferred], exclude_mols[i])]
            channels.append(_rank_spectra(preferred, sim, mols, exclude_mols[i][:0], k_spectra, k))
        for channel, selected in enumerate(channels):
            n = len(selected)
            out_mol[i, channel, :n] = mols[selected]
            out_sim[i, channel, :n] = sim[selected]
            out_pos[i, channel, :n] = selected
    if allowed_groups is None:
        return out_mol[:, 0], out_sim[:, 0], out_pos[:, 0]
    return out_mol, out_sim, out_pos


def search_analogs(queries: pl.DataFrame, qstore: SpectrumStore, index: AnalogIndex, workers: int = 16,
                   k_spectra: int = K_SPECTRA, k_analogs: int = K_ANALOGS, rows: bool = False, *,
                   query_rows: bool = False, exclude_index_rows: np.ndarray | None = None,
                   molecule_groups: np.ndarray | None = None,
                   preferred_groups: dict[int, np.ndarray] | None = None) -> pl.DataFrame:
    """(qid, mol_id, sim): per query, the `k_analogs` library structures whose best spectrum (over the
    query's spectra and the structure's library spectra) is most similar. With `rows`, also `lib_row`:
    that spectrum, as a row of the indexed store. With `query_rows`, also `query_row`, the acquisition
    that produced the hit, with ties broken by ascending library then query row.

    `queries` has qid, spectra (indices into `qstore`) and optionally what that query never sees (the eval's
    leave-one-out): `exclude_mol`, its own withheld structure, or lists of structures `exclude_mols` and of
    library spectra (rows of the indexed store) `exclude_spectra` (`casmi.exclusions`).
    `exclude_index_rows` withholds library-store rows globally before the spectrum cutoff.

    With both `molecule_groups` (integer group ID per library mol_id) and `preferred_groups` (allowed group
    IDs per qid), reuse the hybrid scan and return both the unrestricted list (`preferred=False`) and a
    list limited to preferred groups (`preferred=True`). Only allowed groups and structures compete for
    the preferred list's spectrum cutoff. A query without preferred groups emits its unrestricted hits.
    """
    if (molecule_groups is None) != (preferred_groups is None):
        raise ValueError("molecule_groups and preferred_groups must be supplied together")
    grouped = preferred_groups is not None
    if grouped:
        molecule_groups = np.asarray(molecule_groups)
        if molecule_groups.ndim != 1 or molecule_groups.dtype.kind not in "iu":
            raise ValueError("molecule_groups must be a vector of integer IDs")
        preferred_groups = {qid: np.unique(groups) for qid, groups in preferred_groups.items()}
    index.validate()
    index = index.path
    empty = pl.lit([], pl.List(pl.Int64))
    if "exclude_mol" in queries.columns:
        if "exclude_mols" in queries.columns:
            raise ValueError("give a query's excluded structures as exclude_mol or exclude_mols, not both")
        own = pl.col("exclude_mol").fill_null(-1).cast(pl.Int64)
        queries = queries.with_columns(exclude_mols=pl.when(own >= 0).then(pl.concat_list(own)).otherwise(empty))
    queries = queries.with_columns(**{c: pl.col(c).fill_null(empty).cast(pl.List(pl.Int64)) if c in queries.columns
                                      else empty for c in ("exclude_mols", "exclude_spectra")})
    qs = (queries.select("qid", "spectra", "exclude_mols", "exclude_spectra").explode("spectra", empty_as_null=False)
          .drop_nulls("spectra").rename({"spectra": "qidx"})
          .join(qstore.meta.with_row_index("qidx").select("qidx", "mode"), on="qidx"))
    hits = [pl.DataFrame(schema={"qid": queries.schema["qid"], "mol_id": pl.Int64, "sim": pl.Float32, "lib_row": pl.Int64,
                                "query_row": pl.Int64, "preferred": pl.Boolean})]
    modes = {index / m: qs.filter(pl.col("mode") == m) for m in MODES if (index / m / "mols.npy").exists()}
    mode_rows, excluded = {}, {}
    for path, sub in modes.items():
        if not sub.height:
            continue
        if grouped and np.load(path / "mols.npy", mmap_mode="r").max() >= len(molecule_groups):
            raise ValueError("molecule_groups does not cover every indexed library molecule")
        index_rows = np.load(path / "rows.npy", mmap_mode="r")
        mode_rows[path] = index_rows
        if exclude_index_rows is not None and len(exclude_index_rows):
            excluded[path] = _shared_values(np.isin(index_rows, exclude_index_rows))
    shared_groups = _shared_values(molecule_groups) if grouped else None
    with _pool(workers, initializer=_init_search, initargs=(shared_groups, excluded)) as ex:
        for path, index_rows in mode_rows.items():
            sub = modes[path]
            qidx = sub["qidx"].to_numpy()
            qids = sub["qid"].to_numpy()
            excluded_mols = [np.asarray(x, np.int64) for x in sub["exclude_mols"].to_list()]
            excluded_rows = [np.asarray(x, np.int64) for x in sub["exclude_spectra"].to_list()]
            no_groups = np.empty(0, dtype=np.int64)
            allowed = [preferred_groups.get(qid, no_groups) for qid in qids] if grouped else None
            prec = qstore.precursor_mz[qidx].astype(float).tolist()
            peaks = [_clean(*qstore.peaks(int(i)), p) for i, p in zip(qidx, prec, strict=True)]
            chunks = [slice(a, a + 32) for a in range(0, len(qidx), 32)]
            results = ex.map(_search_chunk, [path] * len(chunks), [prec[c] for c in chunks], [peaks[c] for c in chunks],
                             [excluded_mols[c] for c in chunks], [excluded_rows[c] for c in chunks], [k_spectra] * len(chunks),
                             [k_analogs] * len(chunks), [None] * len(chunks),
                             [None if allowed is None else allowed[c] for c in chunks])
            mol, sim, pos = (np.concatenate(x) for x in zip(*results, strict=True))
            lib_row = index_rows[pos.ravel()]  # padding (-1) reads any row; dropped below
            channels = 2 if grouped else 1
            per_query = channels * k_analogs
            flags = np.repeat(np.arange(channels, dtype=bool), k_analogs)
            hits.append(pl.DataFrame({"qid": np.repeat(qids, per_query), "mol_id": mol.ravel(),
                                      "sim": sim.ravel(), "lib_row": lib_row.astype(np.int64),
                                      "query_row": np.repeat(qidx.astype(np.int64), per_query),
                                      "preferred": np.tile(flags, len(qidx))}
                                     ).cast({"qid": queries.schema["qid"]}))
    hits = pl.concat(hits).filter(pl.col("mol_id") >= 0)
    best = (hits.group_by("qid", "preferred", "mol_id")
            .agg(pl.struct("lib_row", "query_row").sort_by(["sim", "lib_row", "query_row"],
                                                         descending=[True, False, False]).first().alias("match"),
                 pl.col("sim").max()).unnest("match")
            .sort(["qid", "preferred", "sim", "mol_id"], descending=[False, False, True, False])
            .group_by("qid", "preferred", maintain_order=True).head(k_analogs))
    return best.select("qid", "mol_id", "sim", *(["lib_row"] if rows else []), *(["query_row"] if query_rows else []),
                       *(["preferred"] if grouped else []))


def _block_features(t: np.ndarray, s: np.ndarray) -> np.ndarray:
    """`FEATURES` of rows with Tanimoto `t` (rows, analogs) to analogs of descending similarity `s` (all > 0)."""
    w = s**4 / (s**4).sum()
    return np.stack([(t * s).max(1), t @ w, t[:, 0], t[:, :5].max(1), np.full(len(t), s[0])], axis=1)


def _feature_chunk(qid: np.ndarray, fps: FingerprintCache, fp_rows: np.ndarray, a_qid: np.ndarray, a_fp: np.ndarray,
                   a_sim: np.ndarray, block: int = 8192, keys: np.ndarray | None = None,
                   a_key: np.ndarray | None = None) -> np.ndarray:
    """(len(qid), len(FEATURES)) analog features of rows whose structures are `fp_rows` of the Morgan
    cache `fps`; rows and analogs are grouped by qid, analogs by descending similarity (all > 0). With `keys` and
    `a_key` (the rows' and analogs' structure keys), a row is scored without the analog of its own key (ana_s1, how
    far the query's analogs can be trusted, stays the query's)."""
    idx, _, off = fps.arrays()
    fp = pack_morgan(idx, off, fp_rows)
    out = np.full((len(qid), len(FEATURES)), np.nan, np.float32)
    starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1]])
    for a, b in zip(starts, np.r_[starts[1:], len(qid)], strict=True):
        lo, hi = np.searchsorted(a_qid, qid[a], "left"), np.searchsorted(a_qid, qid[a], "right")
        if lo == hi:
            continue
        s = a_sim[lo:hi].astype(np.float64)
        for c in range(a, b, block):  # bounds the (rows, analogs, words) intermediate
            e = min(c + block, b)
            t = tanimoto(fp[c:e], a_fp[lo:hi])
            out[c:e] = _block_features(t, s)
            if keys is None:
                continue
            for r in np.flatnonzero(np.isin(keys[c:e], a_key[lo:hi])):  # rows that are one of the analogs
                other = a_key[lo:hi] != keys[c + r]
                out[c + r] = _block_features(t[r : r + 1, other], s[other])[0] if other.any() else np.nan
                out[c + r, 4] = s[0]  # ana_s1 stays the query's: withheld, it would mark the row that is the top analog
    return out


def analog_features(cands: pl.DataFrame | pl.LazyFrame, analogs: pl.DataFrame, mol_smiles: pl.DataFrame,
                    workers: int = 16, rows_per_task: int = 100_000, *, withhold_own: bool = False) -> pl.DataFrame:
    """(qid, ik14, *FEATURES) for every (qid, ik14, smiles) row of `cands`, which must be sorted by qid. With
    `withhold_own`, `mol_smiles` also carries each structure's `key` (the corpus's metric key, tautomer-canonical)
    and a row is scored against its query's analogs whose key differs from the row's own metric key (from its smiles,
    `casmi.eval.candidates.metric_keys`): as an unmeasured candidate would be. Comparing metric keys, not the row's
    standard ik14, also withholds a reference spelt as another tautomer (57 of 1,117 self-analog shortlist rows on
    bench v3 dev kept their self-match under the ik14 comparison). A row RDKit cannot key withholds nothing. A `key`
    column in `cands` gives the rows' metric keys already computed (the served stage 1 carries them; null withholds
    nothing), so they are not computed a second time; without it, keys come from the project's key store, and rows it
    does not hold are keyed only where they could share a key with one of their query's analogs (`own_keys`)."""
    a = analogs.join(mol_smiles, on="mol_id").sort(["qid", "sim"], descending=[False, True])
    a_qid, a_sim = a["qid"].to_numpy(), a["sim"].to_numpy()
    a_key = a["key"].to_numpy() if withhold_own else None
    a_fp = morgan_fingerprints(a["smiles"].to_list())
    given_keys = withhold_own and "key" in cands.collect_schema().names()
    lf = cands.lazy().select("qid", "ik14", "smiles", *(["key"] if given_keys else []))
    qid = lf.select("qid").collect()["qid"]
    assert qid.is_sorted()
    fps = morgan_cache()
    smiles = lf.select("smiles").collect()["smiles"]
    fp_rows = fps.rows(smiles, workers)
    if given_keys:
        row_key = lf.select("key").collect()["key"].to_numpy()
    elif withhold_own:
        row_key = own_keys(qid, smiles, a["qid"], a["smiles"], workers)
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
            pending.append((part.select("qid", "ik14"),
                            ex.submit(_feature_chunk, q, fps, fp_rows[lo:hi], a_qid[sel], a_fp[sel], a_sim[sel], **own)))
            while len(pending) > 2 * workers:  # bound what is held in memory
                keys, f = pending.popleft()
                out.append(keys.with_columns(pl.DataFrame(f.result(), schema=list(FEATURES)).fill_nan(None)))
        for keys, f in pending:
            out.append(keys.with_columns(pl.DataFrame(f.result(), schema=list(FEATURES)).fill_nan(None)))
    return pl.concat(out)


def main() -> None:
    """Analog features for the eval pool.

    The library is the eval library over the reference library (`casmi.eval.library.eval_library`: withheld
    query spectra and mirrors of C1 query spectra removed) with every structure kept, and each query excludes
    only its own structure, with all its spectra, when it is unseen (C2/C3): leave-one-out, so other eval structures, notably the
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

    mol_smiles = reference_structures(["mol_id", "smiles"])
    if args.reuse_analogs:
        analogs = pl.read_parquet(args.analogs)
        feats = analog_features(pl.scan_parquet(args.pool), analogs, mol_smiles.cast({"mol_id": pl.Int64}), args.workers)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        feats.write_parquet(args.out)
        print(f"analog features: {feats.height} candidate rows", flush=True)
        return

    reference = reference_store()  # query spectra index its first rows, the corpus
    queries = read_queries(args.queries)
    usable = eval_library(reference, queries, np.load(ROOT / "data/splits/train_excluded_spectra.npy"), None)
    index = build_index(reference, usable, args.index, args.workers)
    queries = queries.with_columns(
        exclude_mol=pl.when(pl.col("cls") != "C1").then(pl.col("mol_id").cast(pl.Int64)).otherwise(-1))
    # With each analog's best spectrum (`lib_row`), which the per-peak analog evidence reads (`casmi.peaks`).
    analogs = search_analogs(queries.select("qid", "spectra", "exclude_mol"), reference, index, args.workers, rows=True)
    args.analogs.parent.mkdir(parents=True, exist_ok=True)
    analogs.write_parquet(args.analogs)
    print(f"analogs: {analogs.height} for {analogs['qid'].n_unique()} queries", flush=True)

    feats = analog_features(pl.scan_parquet(args.pool), analogs, mol_smiles.cast({"mol_id": pl.Int64}), args.workers)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    feats.write_parquet(args.out)
    print(f"analog features: {feats.height} candidate rows", flush=True)


if __name__ == "__main__":
    main()
