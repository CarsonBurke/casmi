"""Query bags with their candidates' reference rows, in one CSR layout for training and evaluation.

A list is a query bag (store rows of its scans) and its candidates, the metric keys that keep at least one reference
spectrum, each with up to `R_STORE` reference store rows; `label` is the truth's candidate index, -1 when the truth
has no reference in the list (the null outcome). Every row index addresses the reference library store
(`casmi.data.library.reference_store`; corpus rows first), whose arrays `casmi.libmatch.store` holds.

Reference rules, the same for training and evaluation lists:
- the query's collections serve references under one of three provenance conditions (`PROVENANCE`): none, all, or
  rivals only. Training mixes them so that provenance cannot stand in for the label (inside one collection a lab's
  other compounds match by provenance: 10/24 beaten pub C1 queries);
- copies of a query scan (`casmi.data.mirrors` groups) are never references, and neither is a processed copy (every
  peak of the smaller spectrum, at least 8, within 1 mDa of the larger's; `processed_copy`);
- every polarity and both precisions are kept: the model reads them through its alignment channels.

Training lists (`training_lists`): one per (key, collection) anchor of the library outside `excluded_keys`,
`embargoed_formulas` and the series guard (whole keys: anchors, candidates and references). The truth is referenced
when it keeps a reference under the list's condition (a C1 list) and not otherwise (a C2 list); the trainer also
turns C1 lists into C2 lists by dropping the truth's references (its "twin").

Layout (`Lists`): q_off/q_rows (scans), c_off (candidates per list), c_key (key id), r_off/r_rows (references per
candidate), label, plus per-list `meta` (a polars frame: list id and whatever identifies the source query).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange

from casmi.data.mirrors import Mirrors
from casmi.spectra import LIBRARY, ROOT

R_STORE = 16
Q_STORE = 12
C_MAX = 48
OUT = ROOT / "data/libmatch/lists"


@dataclass
class Lists:
    q_off: np.ndarray
    q_rows: np.ndarray
    c_off: np.ndarray
    c_key: np.ndarray
    r_off: np.ndarray
    r_rows: np.ndarray
    label: np.ndarray
    meta: pl.DataFrame

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        for name in ("q_off", "q_rows", "c_off", "c_key", "r_off", "r_rows", "label"):
            np.save(path / f"{name}.npy", getattr(self, name))
        self.meta.write_parquet(path / "meta.parquet")

    @classmethod
    def load(cls, path: Path) -> Lists:
        arrays = {n: np.load(path / f"{n}.npy") for n in ("q_off", "q_rows", "c_off", "c_key", "r_off", "r_rows", "label")}
        return cls(**arrays, meta=pl.read_parquet(path / "meta.parquet"))

    def __len__(self) -> int:
        return len(self.label)


@njit(cache=True)
def _subset_copy(ma, mb, tol):
    """Every peak of the smaller of two m/z-sorted spectra (>= 8 peaks; below that the test matches independent
    acquisitions, mirror audit) lies within `tol` of a peak of the other."""
    if len(ma) > len(mb):
        ma, mb = mb, ma
    if len(ma) < 8:
        return False
    j = 0
    for x in ma:
        while j < len(mb) and mb[j] < x - tol:
            j += 1
        if j == len(mb) or mb[j] > x + tol:
            return False
    return True


@njit(parallel=True, cache=True)
def processed_copy(a, b, mz, off):
    """Per pair (a[t], b[t]) of store rows: is one a processed copy of the other (`_subset_copy` at 1 mDa)."""
    out = np.zeros(len(a), np.bool_)
    for t in prange(len(a)):
        out[t] = _subset_copy(mz[off[a[t]]:off[a[t] + 1]], mz[off[b[t]]:off[b[t] + 1]], 1e-3)
    return out


def structures() -> pl.DataFrame:
    """Library mol id -> metric key, formula, neutral monoisotopic mass, and a dense key id."""
    st = pl.read_parquet(LIBRARY / "structures.parquet", columns=["mol_id", "key", "formula", "mass"])
    keys = st["key"].unique().sort()
    return st.with_columns(key_id=pl.col("key").replace_strict(keys, pl.Series(np.arange(len(keys), dtype=np.int32))))


def store_rows() -> pl.DataFrame:
    """Store row -> mol id, lib, n peaks."""
    meta = pl.read_parquet(LIBRARY / "spectra_store/meta.parquet", columns=["mol_id", "lib", "n_peaks"])
    return meta.with_row_index("row").with_columns(pl.col("row").cast(pl.Int64))


def assemble(bags: pl.DataFrame, refs: pl.DataFrame, store, seed: int = 0, c_max: int | None = C_MAX) -> Lists:
    """`bags` (list_id, row): the scans of each list; `refs` (list_id, key_id, row, truth): candidate references,
    already restricted by the caller's rules except copies of the bag, which are removed here. Candidates keep at most
    `R_STORE` references (random, seeded) and lists at most `c_max` candidates (the truth always kept; None: all)."""
    rng = np.random.default_rng(seed)
    group = Mirrors.open().group
    bags = bags.sort("list_id", "row")
    # mirror copies of each bag's scans, under any structure
    bag_groups = bags.with_columns(g=pl.Series(group[bags["row"].to_numpy()])).select("list_id", "g").unique()
    refs = refs.with_columns(g=pl.Series(group[refs["row"].to_numpy()])).join(bag_groups, on=["list_id", "g"], how="anti").drop("g")
    # cap references per candidate, then test the truth's kept ones for processed copies of the bag (a rival's
    # copy would be a mislabelled record: 25 such pairs in the whole library, mirror audit)
    refs = refs.with_columns(u=pl.Series(rng.random(refs.height))).sort("list_id", "key_id", "u")
    refs = refs.filter(pl.int_range(pl.len()).over("list_id", "key_id") < R_STORE + 4).drop("u")
    pairs = refs.with_row_index("i").filter(pl.col("truth")).select("i", "list_id", pl.col("row").alias("r")).join(
        bags.select("list_id", pl.col("row").alias("q")), on="list_id")
    pc = processed_copy(pairs["q"].to_numpy(), pairs["r"].to_numpy(), store.mz, store.peak_off)
    bad = pairs.filter(pl.Series(pc, dtype=pl.Boolean))["i"].unique()
    refs = refs.with_row_index("i").filter(~pl.col("i").is_in(bad.implode())).drop("i")
    refs = refs.filter(pl.int_range(pl.len()).over("list_id", "key_id") < R_STORE)
    # cap candidates per list (truth first, then random)
    cands = refs.group_by("list_id", "key_id").agg(pl.col("truth").first()).with_columns(
        u=pl.Series(rng.random(refs.select("list_id", "key_id").n_unique())))
    cands = cands.sort("list_id", pl.col("truth").not_(), "u")
    if c_max is not None:
        cands = cands.filter(pl.int_range(pl.len()).over("list_id") < c_max)
    cands = cands.sort("list_id", "key_id").with_row_index("c")
    refs = refs.join(cands.select("list_id", "key_id", "c"), on=["list_id", "key_id"]).sort("c", "row")
    lists = bags.select("list_id").unique().sort("list_id")
    n = lists.height
    lid = lists["list_id"].to_numpy()
    pos = {v: i for i, v in enumerate(lid.tolist())}

    def offsets(ids: np.ndarray, n_groups: int) -> np.ndarray:
        return np.concatenate([[0], np.cumsum(np.bincount(ids, minlength=n_groups))]).astype(np.int64)

    q_list = np.array([pos[v] for v in bags["list_id"].to_list()], np.int64)
    c_list = np.array([pos[v] for v in cands["list_id"].to_list()], np.int64)
    label = np.full(n, -1, np.int64)
    c_off = offsets(c_list, n)
    truth = cands["truth"].to_numpy()
    for c in np.flatnonzero(truth):
        label[c_list[c]] = c - c_off[c_list[c]]
    return Lists(q_off=offsets(q_list, n), q_rows=bags["row"].to_numpy().astype(np.int32), c_off=c_off,
                 c_key=cands["key_id"].to_numpy().astype(np.int32),
                 r_off=offsets(refs["c"].to_numpy(), cands.height), r_rows=refs["row"].to_numpy().astype(np.int32),
                 label=label, meta=lists)


def excluded_keys(bench_dev: Path = ROOT / "data/bench/v3/dev") -> set[str]:
    """Keys no training list may contain: bench v3 dev truths (own-key holdout of the dev read), the series guard v2,
    and the outer embargoes (Enveda Zenodo panel keys and formulas' keys, bench fresh v1, CASMI 2022, GNPS fresh)."""
    from casmi.data.held_panels import exclusion

    keys = set(pl.read_parquet(bench_dev / "queries.parquet")["truth_key"].drop_nulls().to_list())
    keys |= set(exclusion().keys.to_list())
    d = ROOT / "data"
    for f in ("bench/fresh/v1/fresh-enveda.parquet", "bench/fresh/v1/fresh-massbank.parquet",
              "splits/panel_enveda_ext_frozen.parquet", "splits/panel_policy_fresh.parquet",
              "splits/panel_gnps_fresh.parquet"):
        keys |= set(pl.read_parquet(d / f, columns=["key"])["key"].drop_nulls().to_list())
    return keys


def embargoed_formulas() -> set[str]:
    d = ROOT / "data"
    out = set()
    for f in ("splits/panel_enveda_ext_frozen.parquet", "bench/fresh/v1/fresh-enveda.parquet",
              "bench/fresh/v1/fresh-massbank.parquet"):
        out |= set(pl.read_parquet(d / f, columns=["formula"])["formula"].drop_nulls().to_list())
    return out


# Provenance conditions of a list's query collection L (`PROVENANCE`): every one occurs for a hidden query, whose lab
# (Enveda) also contributed a collection we hold (enveda-180): L serves no reference ("drop"), L serves every
# candidate including the truth's other spectra ("keep"), or L serves the rivals only ("rivals": the truth is not in
# the lab's collection, a rival is, on the same instrument and CE grid; the served bench condition too).
PROVENANCE = ("drop", "keep", "rivals")
# Rival keys of another formula: within ISOBAR Da of the truth's neutral mass or of it +- one hydrogen, the
# offsets of the bench v3 dev rosters' referenced other-formula rivals (30% of referenced rivals; 98% within 10 mDa,
# the rest at +-1.008). At most OTHER_SHARE of a list's rivals.
ISOBAR = 0.012
H_MASS = 1.007825
OTHER_SHARE = 0.3


def _mass_neighbours(formulas: pl.DataFrame) -> pl.DataFrame:
    """(formula, other): formula pairs whose neutral masses differ by at most `ISOBAR`, or by one hydrogen +- it."""
    f = formulas.sort("mass")
    m = f["mass"].to_numpy()
    name = f["formula"].to_numpy()
    out_a, out_b = [], []
    for shift in (0.0, H_MASS, -H_MASS):
        lo = np.searchsorted(m, m + shift - ISOBAR)
        hi = np.searchsorted(m, m + shift + ISOBAR, side="right")
        n = hi - lo
        a = np.repeat(np.arange(len(m)), n)
        b = np.concatenate([np.arange(x, y) for x, y in zip(lo, hi)]) if n.sum() else np.zeros(0, np.int64)
        keep = a != b
        out_a.append(name[a[keep]])
        out_b.append(name[b[keep]])
    return pl.DataFrame({"formula": np.concatenate(out_a), "other": np.concatenate(out_b)}).unique()


def training_lists(c2_per_c1: float = 1.0, seed: int = 0) -> Lists:
    """Lists from the library outside `excluded_keys`, `embargoed_formulas` and the series guard's spectra.

    An anchor is a (key, collection L) with a scan of >= 3 peaks; its bag is up to `Q_STORE` such scans. C1 anchors
    (key measured in >= 2 collections) all, C2 anchors sampled to `c2_per_c1` of them. Candidates: the anchor, every
    other key of its formula (random, up to `C_MAX` in all) and other-formula rivals near its mass (`ISOBAR`), each
    with references capped per (key, collection) before the list's provenance condition (uniform over `PROVENANCE`)
    is applied; the bag's own scans and their copies are never references."""
    from casmi.data.held_panels import exclusion
    from casmi.data.library import reference_store

    rng = np.random.default_rng(seed)
    store = reference_store()
    st = structures()
    rows = store_rows().join(st.select("mol_id", "key", "formula", "key_id"), on="mol_id")
    ex = exclusion()
    held = np.zeros(len(store), bool)
    held[: len(ex.spectra)] = ex.spectra
    bad_keys = excluded_keys()
    bad_formulas = embargoed_formulas()
    rows = rows.filter(~pl.Series(held[rows["row"].to_numpy()]) & ~pl.col("key").is_in(list(bad_keys))
                       & ~pl.col("formula").is_in(list(bad_formulas)) & (pl.col("n_peaks") >= 1))
    anchors = rows.filter(pl.col("n_peaks") >= 3).group_by("key_id", "formula", "lib").len()
    key_libs = rows.group_by("key_id").agg(pl.col("lib").n_unique().alias("nlib"))
    anchors = anchors.join(key_libs, on="key_id").with_columns(c1=pl.col("nlib") >= 2)
    c1 = anchors.filter(pl.col("c1"))
    c2 = anchors.filter(~pl.col("c1"))
    c2 = c2.sample(min(c2.height, int(c2_per_c1 * c1.height)), seed=seed)
    anchors = pl.concat([c1, c2]).sort("key_id", "lib").with_row_index("list_id").with_columns(
        pl.col("list_id").cast(pl.Int64), provenance=pl.Series(rng.integers(0, len(PROVENANCE), c1.height + c2.height)).cast(pl.Int8))
    scans = rows.filter(pl.col("n_peaks") >= 3).select("key_id", "lib", "row")
    bags = (anchors.select("list_id", "key_id", "lib").join(scans, on=["key_id", "lib"])
            .select("list_id", "row"))
    bags = bags.with_columns(u=pl.Series(rng.random(bags.height))).sort("list_id", "u").filter(
        pl.int_range(pl.len()).over("list_id") < Q_STORE).drop("u")
    capped = rows.select("key_id", "lib", "row").with_columns(u=pl.Series(rng.random(rows.height))).sort("key_id", "lib", "u")
    capped = capped.filter(pl.int_range(pl.len()).over("key_id", "lib") < R_STORE + 4).drop("u")
    fkeys = rows.select("formula", "key_id").unique()
    near = _mass_neighbours(st.filter(pl.col("formula").is_in(fkeys["formula"].implode())).select("formula", "mass").unique("formula"))
    a = anchors.select("list_id", pl.col("key_id").alias("anchor"), "formula", pl.col("lib").alias("qlib"), "provenance")
    same = a.join(fkeys, on="formula").with_columns(truth=pl.col("key_id") == pl.col("anchor"))
    same = same.with_columns(u=pl.Series(rng.random(same.height))).sort("list_id", pl.col("truth").not_(), "u").filter(
        pl.int_range(pl.len()).over("list_id") < C_MAX).drop("u")
    n_same = same.group_by("list_id").agg((pl.len() - 1).alias("ns"))
    other = (a.join(near, on="formula").join(fkeys.rename({"formula": "other"}), on="other")
             .with_columns(truth=pl.lit(False)))
    other = other.with_columns(u=pl.Series(rng.random(other.height))).sort("list_id", "u").join(n_same, on="list_id", how="left")
    # other-formula rivals: OTHER_SHARE of the list's rivals (at least one when the formula has no other key)
    cap = (pl.col("ns").fill_null(0) * OTHER_SHARE / (1 - OTHER_SHARE)).ceil().clip(1, C_MAX // 2)
    other = other.filter(pl.int_range(pl.len()).over("list_id") < cap).drop("u", "ns", "other")
    cand = pl.concat([same, other.select(same.columns)])
    refs = cand.join(capped, on="key_id")
    is_q = pl.col("lib") == pl.col("qlib")
    prov = pl.col("provenance")
    refs = refs.filter(pl.when(prov == 0).then(~is_q).when(prov == 2).then(~(is_q & pl.col("truth"))).otherwise(True))
    refs = refs.join(bags, on=["list_id", "row"], how="anti").select("list_id", "key_id", "row", "truth")
    lists = assemble(bags, refs, store, seed=int(rng.integers(1 << 31)))
    lists.meta = lists.meta.join(anchors.select("list_id", "key_id", "lib", "formula", "c1", "provenance"), on="list_id", how="left")
    return lists


def _library_refs(rows: pl.DataFrame, bag_libs: pl.DataFrame, cands: pl.DataFrame, provenance: str) -> pl.DataFrame:
    """References of `cands` (list_id, key_id, truth) among `rows` (row, key_id, lib) under a `PROVENANCE` condition
    for the lists' collections (`bag_libs`: list_id, lib)."""
    refs = cands.join(rows.select("key_id", "lib", "row"), on="key_id")
    if provenance == "keep":
        return refs.select("list_id", "key_id", "row", "truth")
    q = refs.join(bag_libs.with_columns(q=pl.lit(True)), on=["list_id", "lib"], how="left").with_columns(pl.col("q").fill_null(False))
    drop = pl.col("q") if provenance == "drop" else pl.col("q") & pl.col("truth")
    return q.filter(~drop).select("list_id", "key_id", "row", "truth")


def bench_lists(bench_dev: Path = ROOT / "data/bench/v3/dev", usable: np.ndarray | None = None,
                provenance: str = "rivals", seed: int = 0) -> Lists:
    """One list per bench v3 dev query: its scans, and every roster key with a reference under the served library
    mask `usable` (the split's withheld spectra and C2/C3 structures and the C1 mirrors removed:
    `casmi.eval.library.eval_library`), under a `PROVENANCE` condition for the query's collections: "rivals" is the
    served condition (the split withholds the truth's spectra in the query's collection, not its rivals'; the truth's
    non-high-res spectra there, which the split leaves, are dropped too), "drop" removes the collection for all."""
    from casmi.data.library import reference_store

    store = reference_store()
    st = structures()
    q = pl.read_parquet(bench_dev / "queries.parquet").with_row_index("list_id").with_columns(pl.col("list_id").cast(pl.Int64))
    scans = pl.read_parquet(bench_dev / "scans.parquet")
    off = np.load(bench_dev / "scan_off.npy")
    qi = np.repeat(np.arange(q.height), np.diff(off))
    bags = pl.DataFrame({"list_id": qi.astype(np.int64), "row": scans["spectrum_row"].to_numpy().astype(np.int64)})
    keys = np.load(bench_dev / "key.npy", mmap_mode="r")
    qoff = np.load(bench_dev / "query_off.npy")
    rq = np.repeat(np.arange(q.height), np.diff(qoff))
    roster = pl.DataFrame({"list_id": rq.astype(np.int64), "key": np.asarray(keys).astype(str)}).filter(pl.col("key") != "").unique()
    roster = roster.join(st.select("key", "key_id").unique(), on="key").join(
        q.select("list_id", pl.col("truth_key")), on="list_id").with_columns(truth=pl.col("key") == pl.col("truth_key"))
    rows = store_rows().join(st.select("mol_id", "key_id"), on="mol_id")
    if usable is not None:
        rows = rows.filter(pl.Series(usable[rows["row"].to_numpy()]))
    lib = store_rows().select("row", "lib")
    bag_libs = bags.join(lib, on="row").select("list_id", "lib").unique()
    refs = _library_refs(rows, bag_libs, roster.select("list_id", "key_id", "truth"), provenance)
    lists = assemble(bags, refs, store, seed=seed, c_max=None)
    lists.meta = lists.meta.join(q.select("list_id", "query_id", "qid", "pool", "cls", "stratum"), on="list_id")
    return lists


def series_lists(panel: str, provenance: str = "drop", served: bool = False, seed: int = 0) -> Lists:
    """One list per series-panel query (`data/bench/<panel>/v1`): its scans, and every library key of its formula
    with a reference outside the bag's copies, under a `PROVENANCE` condition for the bag's collections.

    `served` withholds the series guard's spectra (`casmi.data.held_panels`), as serving does: no panel truth keeps
    a reference (effective C1 = 0) and close analogues lose theirs. Without it the truth's own library references
    stay: an own-key holdout C1 population (the guard's keys never enter training), not the served condition."""
    from casmi.data.library import reference_store

    store = reference_store()
    st = structures()
    d = ROOT / "data/bench" / panel / "v1"
    q = pl.read_parquet(d / "queries.parquet").sort("qid").with_row_index("list_id").with_columns(pl.col("list_id").cast(pl.Int64))
    scans = pl.read_parquet(d / "scans.parquet").join(q.select("qid", "list_id"), on="qid")
    bags = scans.select("list_id", pl.col("spectrum_row").cast(pl.Int64).alias("row"))
    rows = store_rows().join(st.select("mol_id", "key_id", "formula"), on="mol_id")
    rows = rows.join(bags.select("row"), on="row", how="anti")
    if served:
        from casmi.data.held_panels import exclusion

        ex = exclusion()
        held = np.zeros(len(store), bool)
        held[: len(ex.spectra)] = ex.spectra
        # the guard's listed spectra cover corpus rows; its keys cover the library extension rows too
        guard_keys = st.filter(pl.col("key").is_in(ex.keys.implode()))["key_id"]
        rows = rows.filter(~pl.Series(held[rows["row"].to_numpy()]) & ~pl.col("key_id").is_in(guard_keys.implode()))
    cands = (q.select("list_id", "formula", pl.col("key").alias("truth_key"))
             .join(st.select("formula", "key", "key_id").unique(), on="formula")
             .with_columns(truth=pl.col("key") == pl.col("truth_key")))
    bag_libs = bags.join(store_rows().select("row", "lib"), on="row").select("list_id", "lib").unique()
    refs = _library_refs(rows, bag_libs, cands.select("list_id", "key_id", "truth"), provenance)
    lists = assemble(bags, refs, store, seed=seed, c_max=None)
    lists.meta = lists.meta.join(q.select("list_id", "qid", "key", "formula"), on="list_id")
    return lists


def main() -> None:
    import argparse
    import json

    from casmi import usage

    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("train", "bench", "np-series", "enveda-series"))
    ap.add_argument("--provenance", choices=PROVENANCE, default="rivals")
    ap.add_argument("--served", action="store_true", help="series panels: withhold the guard's spectra")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    tag = "_served" if args.served else ""
    out = args.out or OUT / (f"{args.what}_v2" if args.what == "train" else f"{args.what}_{args.provenance}{tag}_v2")
    with usage.Scope() as scope:
        if args.what == "train":
            lists = training_lists()
        elif args.what.startswith("bench"):
            usable = np.load(ROOT / "data/libmatch/usable_served.npy")
            lists = bench_lists(usable=usable, provenance=args.provenance)
        else:
            lists = series_lists(args.what, provenance=args.provenance, served=args.served)
    args.out = out
    lists.save(args.out)
    nc = np.diff(lists.c_off)
    report = {"lists": len(lists), "c1_lists": int((lists.label >= 0).sum()), "candidates": int(nc.sum()),
              "median_candidates": float(np.median(nc)), "references": int(len(lists.r_rows)),
              "scans": int(len(lists.q_rows)), "usage": scope.report()}
    (args.out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
