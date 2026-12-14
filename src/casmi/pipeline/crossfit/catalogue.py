from __future__ import annotations

import gzip
import json
import math
import multiprocessing as mp
import os
import pickle
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from casmi.core.cache import random_access, write_durable, write_part
from casmi.pipeline.crossfit import OUT, ROOT

SCHEMA = "catalogue-v2"

STORE = ROOT / "data/e2s/isomers"
DB = ROOT / "data/db/structures.parquet"
CURATED = ROOT / "data/cache/curated_missing_structures_v2.parquet"
CURATED_PRIOR = ROOT / "data/cache/curated_prior_v2.parquet"
CATALOGUE_SOURCES = (
    "hmdb",
    "coconut_2026",
    "chebi",
    "lipidmaps_2026",
    "npatlas",
    "lotus",
    "massbank_2026",
    "massspecgym_15",
)
STRUCTURE_DB_EXT_SOURCES: frozenset[str] = frozenset(
    {
        "hmdb",
        "coconut_2026",
        "coconut_2026_11",
        "chebi",
        "lipidmaps_2026",
        "npatlas",
        "lotus",
        "pubchem_charged",
    }
)
DIR = OUT / "catalogue"
VERSIONED_DIR = OUT / "catalogue_v2"

COUNTS = (
    "pc_n_cids",
    "pc_literature",
    "pc_patents",
    "pc_synonyms",
    "coconut_organisms",
    "coconut_collections",
    "lotus_organisms",
)
SUM_COUNTS = frozenset(("pc_n_cids", "pc_literature", "pc_patents"))
MAX_COUNTS = frozenset(("pc_synonyms", "coconut_organisms", "coconut_collections", "lotus_organisms"))
FLAGS = ("in_pubchem", "in_coconut", "in_lotus")
CURATED_FLAGS = ("in_chebi", "in_hmdb", "in_lipidmaps", "in_npatlas")
PRIOR = (*[f"log1p_{c}" for c in COUNTS], *FLAGS, *CURATED_FLAGS, "np_likeness", "has_np_likeness", "atoms")

_EXT_SCHEMA = {
    "metric_key": pl.String,
    "ik14": pl.String,
    "smiles": pl.String,
    "formula": pl.String,
    "charge": pl.Int32,
    "charge_adj_mass": pl.Float64,
    "primary_source": pl.String,
    "in_coconut": pl.Boolean,
    "in_lotus": pl.Boolean,
    "in_chebi": pl.Boolean,
    "in_hmdb": pl.Boolean,
    "in_lipidmaps": pl.Boolean,
    "in_npatlas": pl.Boolean,
}


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as fh:
            np.save(fh, arr)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


@lru_cache(maxsize=1)
def _load_np_model() -> dict[int, float]:
    from rdkit import RDConfig

    model_path = Path(RDConfig.RDContribDir) / "NP_Score" / "publicnp.model.gz"
    with gzip.open(model_path, "rb") as fh:
        return pickle.load(fh)


def _score_np_chunk(smiles: list[str | None]) -> np.ndarray:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    fscore = _load_np_model()
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = np.full(len(smiles), np.nan, dtype=np.float32)
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s) if s else None
        if mol is None:
            continue
        n_atoms = mol.GetNumAtoms()
        if n_atoms <= 0:
            continue
        bits = gen.GetSparseCountFingerprint(mol).GetNonzeroElements()
        if not bits:
            continue
        score = 0.0
        for bit in bits:
            val = fscore.get(bit)
            if val is not None:
                score += val
        score /= float(n_atoms)
        if score > 4.0:
            score = 4.0 + math.log10(score - 4.0 + 1.0)
        elif score < -4.0:
            score = -4.0 - math.log10(-4.0 - score + 1.0)
        out[i] = score
    return out


def compute_np_likeness(smiles: Sequence[str | None], workers: int = 1, chunk: int = 4096) -> np.ndarray:
    items = list(smiles)
    if not items:
        return np.zeros(0, dtype=np.float32)
    if workers <= 1 or len(items) <= chunk:
        return _score_np_chunk(items)
    parts = [items[i : i + chunk] for i in range(0, len(items), chunk)]
    with ProcessPoolExecutor(workers, mp.get_context("forkserver")) as ex:
        return np.concatenate(list(ex.map(_score_np_chunk, parts)))


def _ident_groups(ident: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(ident)
    resolved = np.asarray(ident, dtype=np.int64)
    dup = np.flatnonzero(resolved != np.arange(n, dtype=np.int64))
    if not len(dup):
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, empty
    if not np.array_equal(resolved[resolved[dup]], resolved[dup]):
        resolved = resolved.copy()
        while not np.array_equal(resolved[resolved[dup]], resolved[dup]):
            resolved[dup] = resolved[resolved[dup]]
    reps = resolved[dup]
    u_reps, rep_inv = np.unique(reps, return_inverse=True)
    return dup, u_reps, rep_inv


def _aggregate_by_ident(
    values: np.ndarray,
    dup: np.ndarray,
    u_reps: np.ndarray,
    rep_inv: np.ndarray,
    mode: str,
) -> np.ndarray:
    if not len(dup):
        return values
    if mode == "sum":
        r = values[u_reps].copy()
        np.add.at(r, rep_inv, values[dup])
        values[u_reps] = r
        values[dup] = r[rep_inv]
    elif mode == "max":
        r = values[u_reps].copy()
        np.maximum.at(r, rep_inv, values[dup])
        values[u_reps] = r
        values[dup] = r[rep_inv]
    elif mode == "or":
        r = values[u_reps].copy()
        np.bitwise_or.at(r, rep_inv, values[dup])
        values[u_reps] = r
        values[dup] = r[rep_inv]
    elif mode == "nanmax":
        r = np.where(np.isfinite(values[u_reps]), values[u_reps], -np.inf)
        d = np.where(np.isfinite(values[dup]), values[dup], -np.inf)
        np.maximum.at(r, rep_inv, d)
        out_r = np.where(np.isfinite(r), r, np.nan)
        values[u_reps] = out_r
        values[dup] = out_r[rep_inv]
    else:
        raise ValueError(f"unsupported aggregation mode: {mode}")
    return values


def _extension(curated_path: Path | None = None) -> pl.DataFrame:
    path = CURATED if curated_path is None else Path(curated_path)
    if not path.is_file():
        return pl.DataFrame(schema=_EXT_SCHEMA)
    raw = pl.read_parquet(path)
    if raw.is_empty():
        return pl.DataFrame(schema=_EXT_SCHEMA)
    filtered = raw.filter(pl.col("primary_source").is_in(CATALOGUE_SOURCES) & pl.col("metric_key").is_not_null())
    if filtered.is_empty():
        return pl.DataFrame(schema=_EXT_SCHEMA)
    flag_cols = ("in_coconut", "in_lotus", *CURATED_FLAGS)
    return (
        filtered.group_by("metric_key", maintain_order=True)
        .agg(
            pl.col("ik14").first(),
            pl.col("smiles").first(),
            pl.col("formula").first(),
            pl.col("charge").first(),
            pl.col("charge_adj_mass").first(),
            pl.col("primary_source").first(),
            *[
                (pl.col(c).fill_null(False).any() if c in filtered.columns else pl.lit(False).alias(c))
                for c in flag_cols
            ],
        )
        .sort("charge_adj_mass", "metric_key")
    )


def _curated_bits_for_keys(
    table: pl.DataFrame,
    key_col: str,
    target_keys: np.ndarray,
    flag_cols: list[str],
) -> np.ndarray:
    non_null = table.filter(pl.col(key_col).is_not_null())
    if non_null.is_empty() or not flag_cols or not len(target_keys):
        return np.zeros(len(target_keys), dtype=np.uint8)
    grouped = non_null.group_by(key_col).agg([pl.col(c).fill_null(False).any() for c in flag_cols])
    if grouped.is_empty():
        return np.zeros(len(target_keys), dtype=np.uint8)
    keys = np.asarray(grouped[key_col].to_numpy().astype("S14"))
    order = np.argsort(keys)
    keys = keys[order]
    packed = np.zeros(len(keys), dtype=np.uint8)
    for name in flag_cols:
        bit = CURATED_FLAGS.index(name)
        packed |= grouped[name].to_numpy()[order].astype(np.uint8) << bit
    out = np.zeros(len(target_keys), dtype=np.uint8)
    for lo in range(0, len(target_keys), 1 << 24):
        part = np.asarray(target_keys[lo : lo + (1 << 24)])
        at = np.minimum(np.searchsorted(keys, part), len(keys) - 1)
        hit = (part != b"") & (keys[at] == part)
        out[lo : lo + len(part)] = np.where(hit, packed[at], np.uint8(0))
    return out


def _curated_store_bits(store_dir: Path, curated_prior_path: Path, n: int) -> np.ndarray:
    cur_bits = np.zeros(n, dtype=np.uint8)
    if not curated_prior_path.is_file():
        return cur_bits
    schema = pl.read_parquet_schema(curated_prior_path)
    flag_cols = [c for c in CURATED_FLAGS if c in schema]
    key_cols = [c for c in ("ik14", "metric_key") if c in schema]
    if not flag_cols or not key_cols:
        return cur_bits
    cur = pl.read_parquet(curated_prior_path, columns=[*key_cols, *flag_cols])
    if cur.is_empty():
        return cur_bits
    ik14_path = store_dir / "ik14.npy"
    if ik14_path.is_file():
        ik14 = np.load(ik14_path, mmap_mode="r")
        if "ik14" in cur.columns:
            cur_bits |= _curated_bits_for_keys(cur, "ik14", ik14, flag_cols)
        if "metric_key" in cur.columns:
            cur_bits |= _curated_bits_for_keys(cur, "metric_key", ik14, flag_cols)
    key_path = store_dir / "key.npy"
    key_rows_path = store_dir / "key_rows.npy"
    if "metric_key" in cur.columns and key_path.is_file() and key_rows_path.is_file():
        store_keys = np.load(key_path, mmap_mode="r")
        key_rows = np.asarray(np.load(key_rows_path, mmap_mode="r")[:], dtype=np.int64)
        mk_bits = _curated_bits_for_keys(cur, "metric_key", store_keys, flag_cols)
        if len(key_rows):
            np.bitwise_or.at(cur_bits, key_rows, mk_bits)
    return cur_bits


def build(
    workers: int = 4,
    *,
    out_dir: Path | None = None,
    store_dir: Path | None = None,
    db_path: Path | None = None,
    curated_path: Path | None = None,
    curated_prior_path: Path | None = None,
) -> dict:
    from numpy.lib.format import open_memmap
    from rdkit import Chem

    from casmi.core.chem import formula_vector, morgan_fingerprints, parse_formula

    target_dir = VERSIONED_DIR if out_dir is None else Path(out_dir)
    s_dir = STORE if store_dir is None else Path(store_dir)
    d_path = DB if db_path is None else Path(db_path)
    c_path = CURATED if curated_path is None else Path(curated_path)
    cp_path = CURATED_PRIOR if curated_prior_path is None else Path(curated_prior_path)

    target_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((s_dir / "meta.json").read_text())
    n = meta["rows"]
    ext = _extension(c_path)
    x = ext.height

    ident = np.load(s_dir / "ident.npy", mmap_mode="r")[:]
    dup, u_reps, rep_inv = _ident_groups(ident)
    del ident

    prior_path = target_dir / "prior.npy"
    prior_tmp = prior_path.with_name(f".{prior_path.name}.{os.getpid()}.tmp")
    col = {name: i for i, name in enumerate(PRIOR)}
    try:
        prior = open_memmap(prior_tmp, mode="w+", dtype=np.float16, shape=(n + x, len(PRIOR)))
        db_row = np.load(s_dir / "db_row.npy", mmap_mode="r")[:]
        for c in COUNTS:
            v = pl.read_parquet(d_path, columns=[c])[c].fill_null(0).cast(pl.Float64).to_numpy()
            vals = np.maximum(v[db_row], 0.0)
            del v
            mode = "sum" if c in SUM_COUNTS else "max"
            _aggregate_by_ident(vals, dup, u_reps, rep_inv, mode)
            prior[:n, col[f"log1p_{c}"]] = np.log1p(vals)
            del vals
        flags = np.load(s_dir / "flags.npy", mmap_mode="r")[:].copy()
        _aggregate_by_ident(flags, dup, u_reps, rep_inv, "or")
        for bit, name in enumerate(FLAGS):
            prior[:n, col[name]] = (flags >> bit) & 1
        del flags
        npl = np.load(s_dir / "np_likeness.npy", mmap_mode="r")[:].astype(np.float32, copy=True)
        _aggregate_by_ident(npl, dup, u_reps, rep_inv, "nanmax")
        prior[:n, col["np_likeness"]] = np.nan_to_num(npl, nan=0.0)
        prior[:n, col["has_np_likeness"]] = np.isfinite(npl)
        del npl
        prior[:n, col["atoms"]] = np.load(s_dir / "atoms.npy", mmap_mode="r")[:] / 32.0

        cur_bits = _curated_store_bits(s_dir, cp_path, n)
        _aggregate_by_ident(cur_bits, dup, u_reps, rep_inv, "or")
        for bit, name in enumerate(CURATED_FLAGS):
            prior[:n, col[name]] = (cur_bits >> bit) & 1
        del cur_bits

        smiles = ext["smiles"].to_list()
        bits = morgan_fingerprints(smiles, workers) if x else np.zeros((0, 32), dtype=np.uint64)
        ok = bits.any(axis=1)
        formula = np.zeros((x, 16), np.int16)
        for i, f in enumerate(ext["formula"].to_list()):
            if not f:
                ok[i] = False
                continue
            try:
                formula[i] = formula_vector(parse_formula(f.split("+")[0].split("-")[0]))
            except Exception:
                ok[i] = False
        ext_in_coconut = ext["in_coconut"].to_numpy().astype(bool) if x else np.zeros(0, dtype=bool)
        ext_npl = np.full(x, np.nan, dtype=np.float32)
        coc_idx = np.flatnonzero(ext_in_coconut & ok)
        if len(coc_idx):
            ext_npl[coc_idx] = compute_np_likeness([smiles[i] for i in coc_idx.tolist()], workers)
        ext_has_npl = ext_in_coconut & np.isfinite(ext_npl) & ok

        e = prior[n:]
        e[:] = 0
        if x:
            for name in ("in_coconut", "in_lotus", *CURATED_FLAGS):
                e[:, col[name]] = ext[name].to_numpy()
            e[:, col["np_likeness"]] = np.where(ext_has_npl, ext_npl, 0.0)
            e[:, col["has_np_likeness"]] = ext_has_npl
            e[:, col["atoms"]] = (
                np.array([m.GetNumHeavyAtoms() if (s and (m := Chem.MolFromSmiles(s))) else 0 for s in smiles]) / 32.0
            )
        prior.flush()
        del prior
        with open(prior_tmp, "rb") as fh:
            os.fsync(fh.fileno())
        os.replace(prior_tmp, prior_path)
        _fsync_dir(target_dir)
    except BaseException:
        prior_tmp.unlink(missing_ok=True)
        raise

    _atomic_save_npy(target_dir / "ext_fp.npy", bits)
    _atomic_save_npy(target_dir / "ext_formula.npy", formula)
    _atomic_save_npy(target_dir / "ext_mass.npy", ext["charge_adj_mass"].to_numpy().astype(np.float64, copy=False))
    _atomic_save_npy(target_dir / "ext_ok.npy", ok)
    write_part(
        ext.select("metric_key", "ik14", "smiles", "formula", "charge", "primary_source"),
        target_dir / "ext.parquet",
    )
    manifest = {
        "schema": SCHEMA,
        "store_build": meta["build"],
        "store_rows": n,
        "extension_rows": x,
        "extension_unreadable": int((~ok).sum()),
        "prior": list(PRIOR),
        "sources": list(CATALOGUE_SOURCES),
    }
    write_durable(json.dumps(manifest, indent=2) + "\n", target_dir / "manifest.json")
    return manifest


def rebuild_catalogue(
    workers: int = 4,
    *,
    out_dir: Path | None = None,
    store_dir: Path | None = None,
    db_path: Path | None = None,
    curated_path: Path | None = None,
    curated_prior_path: Path | None = None,
) -> dict:
    return build(
        workers,
        out_dir=VERSIONED_DIR if out_dir is None else Path(out_dir),
        store_dir=store_dir,
        db_path=db_path,
        curated_path=curated_path,
        curated_prior_path=curated_prior_path,
    )


class Catalogue:

    def __init__(
        self,
        store: Path | None = None,
        directory: Path | None = None,
        fp_path: Path | None = None,
        ident_path: Path | None = None,
    ):
        store_dir = STORE if store is None else Path(store)
        cat_dir = DIR if directory is None else Path(directory)
        self._dir = cat_dir
        self._store = store_dir
        self.manifest = json.loads((cat_dir / "manifest.json").read_text())
        self.n, self.x = self.manifest["store_rows"], self.manifest["extension_rows"]
        store_meta = json.loads((store_dir / "meta.json").read_text())
        assert store_meta["build"] == self.manifest["store_build"], "catalogue priors index another build of the store"
        fp_file = (store_dir / "fp.npy") if fp_path is None else Path(fp_path)
        self.fp = np.load(fp_file, mmap_mode="r")
        if ident_path is not None:
            ident_file = Path(ident_path)
        else:
            ident_file = (store_dir / "ident.npy") if (store_dir / "ident.npy").is_file() else (cat_dir / "ident.npy")
        self.ident = np.load(ident_file, mmap_mode="r")
        if self.ident.ndim != 1 or len(self.ident) != self.n:
            raise ValueError(f"ident.npy shape {self.ident.shape} incompatible with store_rows {self.n}: {ident_file}")
        self.group_off = np.load(store_dir / "group_off.npy")
        self.group_mass = np.load(store_dir / "group_mass.npy")
        self.group_formula = np.load(store_dir / "group_formula.npy")
        self.prior = np.load(cat_dir / "prior.npy", mmap_mode="r")
        for arr in (self.fp, self.ident, self.prior):
            random_access(arr)
        self.ext_fp = np.load(cat_dir / "ext_fp.npy", mmap_mode="r")
        random_access(self.ext_fp)
        self.ext_formula = np.load(cat_dir / "ext_formula.npy")
        self.ext_mass = np.load(cat_dir / "ext_mass.npy")
        self.ext_ok = np.load(cat_dir / "ext_ok.npy")

    @cached_property
    def ext(self) -> pl.DataFrame:
        return pl.read_parquet(self._dir / "ext.parquet")

    def window(self, mass: np.ndarray, ppm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        mass = np.asarray(mass, np.float64)
        lo, hi = mass * (1 - ppm * 1e-6), mass * (1 + ppm * 1e-6)
        g_lo, g_hi = np.searchsorted(self.group_mass, lo, "left"), np.searchsorted(self.group_mass, hi, "right")
        return (
            self.group_off[g_lo],
            self.group_off[g_hi],
            np.searchsorted(self.ext_mass, lo, "left"),
            np.searchsorted(self.ext_mass, hi, "right"),
        )

    def ext_row_of(self, metric_keys: list[str]) -> np.ndarray:
        index = {k: i for i, k in enumerate(self.ext["metric_key"].to_list())}
        return np.array([index.get(k, -1) for k in metric_keys], np.int64)


def is_spectral_lib_ext_source(source: object) -> bool:
    return str(source or "").strip() not in STRUCTURE_DB_EXT_SOURCES


def spectral_lib_ext_keys(cat_dir: Path | None = None) -> set[str]:
    targets = (
        [Path(cat_dir)]
        if cat_dir is not None
        else [VERSIONED_DIR, OUT / "catalogue_v3", OUT / "catalogue_v4"]
    )
    out: set[str] = set()
    struct_srcs = sorted(STRUCTURE_DB_EXT_SOURCES)
    for target in targets:
        ext_path = target / "ext.parquet"
        if not ext_path.is_file():
            continue
        df = pl.read_parquet(ext_path, columns=["metric_key", "primary_source"])
        sub = df.filter(~pl.col("primary_source").fill_null("").str.strip_chars().is_in(struct_srcs))
        if sub.is_empty():
            continue
        out.update(str(mk) for mk in sub["metric_key"].drop_nulls().to_list() if mk)
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=int(os.environ.get("CASMI_THREADS", "4")))
    ap.add_argument("--out-dir", type=Path, default=VERSIONED_DIR)
    args = ap.parse_args()
    print(json.dumps(rebuild_catalogue(args.workers, out_dir=args.out_dir), indent=2))
