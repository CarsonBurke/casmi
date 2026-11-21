"""Build the served roster (`casmi.roster`): queries and windows for every population, role bits, library-only
structures, writer tables. Each stage reads registered stores only; per-row chemistry runs on the few rows that
need it (writes, library-only structures), through the shared caches.

    nice -n $((19 - $(nice))) uv run python -m casmi.roster.build core --out data/roster/v1 --workers 4
    nice -n $((19 - $(nice))) uv run python -m casmi.roster.build writes --out data/roster/v1 --workers 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange

from casmi import receipt, usage
from casmi.cache import locked
from casmi.data.held_panels import SERIES, exclusion
from casmi.e2s.isomers import KEPT, IsomerStore, _vector, describe_many
from casmi.eval.candidates import query_masses
from casmi.fingerprint_bits import _popcount
from casmi.roster import (
    C2_PRIOR,
    C3_ABSENT,
    EMBARGO,
    GUARD,
    LEGACY,
    LIBRARY,
    LIBRARY_EVAL,
    LIBRARY_TRAIN,
    MEASURED,
    MEASURED_LIBS,
    PANEL_TRUTH,
    POPULATIONS,
    PPM,
    ROLE_NAMES,
    ROOT,
    window_masses,
    windows,
)

DATA = ROOT / "data"
CORPUS = DATA / "corpus"
META = CORPUS / "spectra_store/meta.parquet"
OWNERS = CORPUS / "structures.parquet"
EXTERNAL = DATA / "splits/panel_enveda_ext_frozen.parquet"
LEGACY_MOLS = DATA / "splits/train_excluded_mols.npy"
LEGACY_SPECTRA = DATA / "splits/train_excluded_spectra.npy"
LIBRARY_STORE_META = DATA / "library/spectra_store/meta.parquet"
PANELS = {"enveda": DATA / "bench/enveda-series", "np": DATA / "bench/np-series"}
EVAL = DATA / "eval_lists/v1"
EVAL_POOL = DATA / "eval_v2g/pool.parquet"
TEST = DATA / "raw/competition/test.parquet"
TEST_TRUTHS = DATA / "tmp/kaggle_20261120/rehearsal/truths.parquet"
WPACK = DATA / "aligned/wpack2"
SERVED_C2 = ROOT / "runs/aligned/c2/best.pt"
C2_OWN = DATA / "aligned/hardneg/c2_own/v1"
PILOT = DATA / "tmp/bench_20261120/incumbent/enveda-series/00000-00128"
STATUS = ("catalogued", "formula_absent", "not_catalogued", "unstorable", "withheld_c3")
EXPOSURE = ("scan", "spectra", "structure", "analogue", "unseen")
ANALOGUE = 0.70  # the series guard's analogue threshold (Morgan r2 2,048-bit Tanimoto)


def _stable_ids(local: pl.Series) -> np.ndarray:
    """A uint64 per id string that no library version changes (polars' hash may)."""
    return np.fromiter((int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")
                        for s in local.to_list()), np.uint64, len(local))


def _lists(frame: pl.DataFrame, column: str) -> pl.DataFrame:
    return frame.with_columns(pl.col(column).cast(pl.List(pl.UInt32)))


def eval_removed(meta: pl.DataFrame, legacy_mols: np.ndarray) -> tuple[np.ndarray, dict]:
    """Corpus scans no training bag keeps while the internal eval is read: its C1 query scans and the mirror copies
    (`casmi.data.mirrors`) of every scan it holds (C1 query scans, every scan of its C2/C3 truths and validation
    structures), under any owner except those held structures themselves, whose bags stay whole and are flagged
    `legacy_heldout` instead."""
    from casmi.data.mirrors import Mirrors

    legacy = np.isin(meta["mol_id"].to_numpy(), legacy_mols)
    c1 = np.zeros(meta.height, bool)
    c1[np.load(LEGACY_SPECTRA)] = True
    copies = Mirrors.open().copies(np.flatnonzero(legacy | c1))[:meta.height]
    removed = (c1 | copies) & ~legacy
    return removed, {"c1_query_and_listed_scans": int(c1.sum()), "mirror_copies": int((copies & ~legacy & ~c1).sum()),
                     "removed": int(removed.sum())}


def train_bags(meta: pl.DataFrame, owners: pl.DataFrame, held_spectra: np.ndarray, external: pl.DataFrame,
               removed: np.ndarray) -> pl.DataFrame:
    """Training bags: owner x lib x domain over high-resolution corpus scans, both polarities together as a test
    molecule's are (`casmi.data.test_set`: one molecule_id, every adduct and mode), minus scans the series guard
    holds, scans the internal eval holds (`eval_removed`), and every scan of an owner whose key or formula is the
    Enveda external panel's."""
    forbidden = owners.filter(pl.col("key").is_in(external["key"].unique().implode())
                              | pl.col("formula").is_in(external["formula"].unique().implode()))["mol_id"]
    keep = pl.Series(~held_spectra & ~removed) & meta["high_res"] & ~meta["mol_id"].is_in(forbidden.implode())
    return (meta.with_row_index("row").filter(keep)
            .group_by("mol_id", "lib", "domain").agg(pl.col("row").sort().alias("scans"))
            .sort("mol_id", "lib", "domain")
            .with_columns(local=pl.format("{}/{}/{}", "mol_id", "lib", "domain")))


def panel_bags(arm: str, meta: pl.DataFrame) -> pl.DataFrame:
    root = PANELS[arm] / "v1"
    queries = pl.read_parquet(root / "queries.parquet", columns=["qid", "mol_id"])
    scans = pl.read_parquet(root / "scans.parquet", columns=["qid", "spectrum_row", "spec_id", "mol_id"])
    at = meta[scans["spectrum_row"].cast(pl.Int64).to_numpy()]
    if (at["spec_id"] != scans["spec_id"]).any() or (at["mol_id"] != scans["mol_id"]).any():
        raise ValueError(f"{arm}: a panel scan's spectrum_row is another scan of the store")
    bags = scans.group_by("qid", maintain_order=True).agg(pl.col("spectrum_row").alias("scans"))
    return queries.join(bags, on="qid", validate="1:1").sort("qid").with_columns(
        local=pl.col("qid").cast(pl.String))


def eval_bags() -> pl.DataFrame:
    """The internal eval's 2,750 bags with the window mass of the served pool (`data/eval_v2g/pool.parquet`), so
    both describe one retrieval. That mass is `eval_masses` for pub; for 24% of e180 and 54% of np queries it is
    not today's `query_masses` of the same scans (median 0.5 ppm apart), so it is copied, not recomputed."""
    q = pl.read_parquet(EVAL / "queries.parquet", columns=["qid", "mol_id", "cls", "pool", "spectra"])
    served = pl.scan_parquet(EVAL_POOL).select("qid", "query_mass").unique("qid").collect()
    return q.join(served.rename({"query_mass": "served_mass"}), on="qid", how="left").with_columns(
        local=pl.col("qid").cast(pl.String), scans=pl.col("spectra").cast(pl.List(pl.UInt32)))


def test_bags(out: Path, owners: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The local Kaggle rehearsal through the served conversion (`casmi.data.test_set.convert`), with its truth
    keys and the corpus owner of each key (its scans copy Enveda-180 training records)."""
    from casmi.data.test_set import convert

    convert(TEST, out / "test")
    q = pl.read_parquet(out / "test/queries.parquet")
    truths = pl.read_parquet(TEST_TRUTHS).rename({"truth_key": "key"})
    owner = owners.select("mol_id", "key").unique("key", keep="first")
    q = (q.rename({"mol_id": "test_mol"}).join(truths, on="molecule_id", how="left")
         .join(owner, on="key", how="left")
         .with_columns(local=pl.col("molecule_id"), scans=pl.col("spectra").cast(pl.List(pl.UInt32))))
    meta = pl.read_parquet(out / "test/spectra_store/meta.parquet", columns=["adduct", "precursor_mz", "mode"])
    return q, meta


def test_copies(out: Path) -> pl.DataFrame:
    """Per rehearsal scan, the reference-library rows that copy it (`casmi.data.mirrors.copies_in`'s rule, run per
    scan's pairs): the Enveda-180 records the rehearsal was cut from."""
    from casmi.data.mirrors import LIBRARY_STORE, is_copy, pairs_with
    from casmi.spectra import SpectrumStore

    lib, t = SpectrumStore(LIBRARY_STORE), SpectrumStore(out / "test/spectra_store")
    pairs = pairs_with(lib, np.asarray(t.mz, np.float64), np.asarray(t.intensity, np.float32), t.peak_off,
                       t.precursor_mz, t.meta["mode"].to_numpy())
    copy = is_copy(pairs) & (pairs["a"] < len(lib)) & (pairs["b"] >= len(lib))
    return pl.DataFrame({"scan": (pairs["b"][copy] - len(lib)).astype(np.uint32),
                         "lib_row": pairs["a"][copy].astype(np.uint32)}).unique()


def _masses(bags: pl.DataFrame, meta: pl.DataFrame) -> np.ndarray:
    m = query_masses(bags.select(pl.col("qid"), pl.col("scans").alias("spectra")), meta)
    return bags.select("qid").join(m, on="qid", how="left", maintain_order="left")["query_mass"].to_numpy()


def _per_bag(bags: pl.DataFrame, meta: pl.DataFrame, agg: list[pl.Expr]) -> pl.DataFrame:
    """Aggregates of each bag's scans' meta columns, in bag order."""
    rows = meta.with_row_index("row")
    per = (bags.select("qid", "scans").explode("scans").join(rows, left_on="scans", right_on="row", how="left")
           .group_by("qid").agg(agg))
    return bags.select("qid").join(per, on="qid", how="left", maintain_order="left")


def library_presence(q: pl.DataFrame, trainable_lib: np.ndarray, eval_lib: np.ndarray, copies: pl.DataFrame
                     ) -> np.ndarray:
    """Per bag, its owner's reference-library scans outside the bag: not its scans, not a mirror copy of one
    (`Mirrors.group`), for a training bag only scans training may read (`trainable_lib`), for an eval bag only those
    served eval's library kept (`eval_lib`: `eval.library.eval_library` drops every scan of a C2/C3 truth), for the
    rehearsal not the records its scans copy. Nonzero means serving would find the truth in the library (C1)."""
    from casmi.data.mirrors import LIBRARY_STORE, Mirrors

    group = Mirrors.open().group
    lib = pl.read_parquet(LIBRARY_STORE / "meta.parquet", columns=["mol_id"]).with_row_index("lib_row").with_columns(
        group=pl.Series(group), trainable=pl.Series(trainable_lib), eval_ok=pl.Series(eval_lib))
    test = q["pop"] == "test"
    own = q.filter(~test).select("qid", "pop", pl.col("scans").alias("lib_row")).explode("lib_row")
    tq = q.filter(test).select("qid", "pop", pl.col("scans").alias("scan")).explode("scan").join(
        copies, on="scan").select("qid", "pop", "lib_row")
    own = pl.concat([own, tq]).join(lib.select("lib_row", "group"), on="lib_row").select("qid", "group").unique()
    cand = q.select("qid", "pop", "mol_id").drop_nulls("mol_id").join(lib, on="mol_id")
    cand = cand.filter(pl.when(pl.col("pop") == "train").then(pl.col("trainable"))
                       .when(pl.col("pop") == "eval").then(pl.col("eval_ok")).otherwise(True))
    cand = cand.join(own, on=["qid", "group"], how="anti")
    n = cand.group_by("qid").len()
    return q.select("qid").join(n, on="qid", how="left", maintain_order="left")["len"].fill_null(0).to_numpy()


def build_queries(out: Path) -> tuple[pl.DataFrame, dict]:
    store = IsomerStore.open(unmasked=True)
    anchors = store.anchors
    meta = pl.read_parquet(META, columns=["spec_id", "mol_id", "lib", "domain", "mode", "high_res", "adduct",
                                          "precursor_mz", "ppm"])
    owners = pl.read_parquet(OWNERS, columns=["mol_id", "key", "formula", "mass"])
    if not (owners["mol_id"].to_numpy() == np.arange(owners.height)).all():
        raise ValueError("corpus structures must be indexed by mol id")
    held = exclusion((SERIES,))
    external = pl.read_parquet(EXTERNAL, columns=["key", "formula"])
    legacy_mols = np.load(LEGACY_MOLS)
    removed, report_removed = eval_removed(meta, legacy_mols)

    parts = []
    train = train_bags(meta, owners, held.spectra, external, removed)
    parts.append(train.select("mol_id", "local", "scans", pop=pl.lit("train")))
    for arm in ("enveda", "np"):
        parts.append(panel_bags(arm, meta).select("mol_id", "local", "scans", pop=pl.lit(arm)))
    ev = eval_bags()
    parts.append(ev.select(pl.col("mol_id").cast(pl.UInt32), "local", "scans", pop=pl.lit("eval")))
    test, test_meta = test_bags(out, owners)
    parts.append(test.select("mol_id", "local", "scans", pop=pl.lit("test")))
    q = pl.concat([_lists(p, "scans") for p in parts], how="vertical_relaxed").with_row_index("qid")
    q = q.with_columns(pl.col("pop").cast(pl.Enum(POPULATIONS)), n_scans=pl.col("scans").list.len().cast(pl.UInt32))
    corpus_pop = (q["pop"] != "test").to_numpy()
    is_test = ~corpus_pop

    # Acquisition: one lib and domain per bag (else the first scan's, counted), the polarity or "mixed".
    acq = [pl.col("lib").first(), pl.col("domain").first(), pl.col("lib").n_unique().alias("n_libs"),
           pl.when(pl.col("mode").n_unique() > 1).then(pl.lit("mixed")).otherwise(pl.col("mode").first()).alias("mode")]
    a = pl.concat([_per_bag(q.filter(pl.Series(corpus_pop)), meta, acq + [pl.col("ppm").abs().median().alias("ppm")]),
                   _per_bag(q.filter(pl.Series(is_test)), test_meta.with_columns(
                       lib=pl.lit("enveda-np-examples"), domain=pl.lit("timstof"), ppm=pl.lit(None, pl.Float32)),
                       acq + [pl.col("ppm").first()])], how="vertical_relaxed").sort("qid")
    q = q.join(a.select("qid", "lib", "domain", "mode", "n_libs"), on="qid", how="left").sort("qid")

    # Masses: the served function over each bag's own store; a bag of a computed-precursor library gets truth x
    # (1 + e); eval copies its served pool's mass.
    query_mass = np.full(q.height, np.nan)
    query_mass[corpus_pop] = _masses(q.filter(pl.Series(corpus_pop)), meta)
    query_mass[is_test] = _masses(q.filter(pl.Series(is_test)), test_meta)
    mol = q["mol_id"].fill_null(0).to_numpy().astype(np.int64)
    has_mol = q["mol_id"].is_not_null().to_numpy()
    truth_mass = np.where(has_mol, owners["mass"].to_numpy()[mol], np.nan)
    err = (query_mass - truth_mass) / truth_mass * 1e6
    measured = ((q["pop"] == "train") & (q["lib"] == "enveda-180")).to_numpy() & np.isfinite(err)
    errors = err[measured]
    replace = corpus_pop & ~q["lib"].is_in(MEASURED_LIBS).to_numpy()
    mass, swapped = window_masses(query_mass, truth_mass, replace, _stable_ids(q["local"]), errors)
    is_eval = (q["pop"] == "eval").to_numpy()
    eval_mass = q.select("local").join(ev.select("local", "served_mass"), on="local", how="left",
                                       maintain_order="left")["served_mass"].to_numpy()
    pooled = is_eval & np.isfinite(eval_mass)  # a query the served pool lacks keeps its own mass
    mass = np.where(pooled, eval_mass, mass)
    swapped = np.where(pooled, ~np.isclose(eval_mass, query_mass, rtol=1e-12, atol=0), swapped)

    lo, hi = windows(store.group_mass, mass)
    group = np.where(has_mol, anchors.group[mol], -1).astype(np.int64)
    own = np.where(has_mol, anchors.own[mol], -1).astype(np.int64)
    status = np.where(has_mol, anchors.status[mol].astype(np.int16), -1)

    # Panels bind their truth's catalogue row; it must be the anchor's.
    for arm in ("enveda", "np"):
        panel = pl.read_parquet(PANELS[arm] / "v1/queries.parquet", columns=["qid", "catalogue_row"]).sort("qid")
        at = (q["pop"] == arm).to_numpy()
        witness = panel["catalogue_row"].to_numpy()
        if (store.ident[witness] != own[at]).any():
            raise ValueError(f"{arm}: a panel truth's catalogue row is not its corpus anchor's identity")
    status_name = np.select(
        [own >= 0, (status == KEPT) & (group < 0), status == KEPT, has_mol],
        ["catalogued", "formula_absent", "not_catalogued", "unstorable"], "not_catalogued")
    cls = q.select("local").join(ev.select("local", "cls"), on="local", how="left", maintain_order="left")["cls"]
    cls = pl.Series(np.where(is_eval, cls.fill_null("").to_numpy(), "")).replace("", None)
    c3 = is_eval & (cls == "C3").fill_null(False).to_numpy()
    status_name = np.where(c3 & (own >= 0), "withheld_c3", status_name)

    # Library presence: serving's C1, per bag.
    lib_meta = pl.read_parquet(LIBRARY_STORE_META, columns=["mol_id"])
    n_lib = lib_meta.height
    blocked = np.zeros(n_lib, bool)
    blocked[:meta.height] = held.spectra | removed
    blocked |= lib_meta["mol_id"].is_in(np.concatenate([held.mols, legacy_mols])).to_numpy()
    copies = test_copies(out)
    eval_blocked = np.zeros(n_lib, bool)
    eval_blocked[:meta.height] = removed
    eval_blocked |= lib_meta["mol_id"].is_in(legacy_mols).to_numpy()
    lib_other = library_presence(q, ~blocked, ~eval_blocked, copies)

    # kgroups (omni's lists): the owner's group, and whether kgroups holds it out (S2).
    from casmi.e2s.ktrain import GROUPS, held_groups

    members = pl.read_parquet(GROUPS / "members.parquet", columns=["mol_id", "group"]).rename({"group": "kgroup"})
    s2 = held_groups()

    safe = np.maximum(group, 0)
    f_start = np.where(group >= 0, store.group_off[safe], -1)
    f_stop = np.where(group >= 0, store.group_off[safe + 1], -1)
    f_reps = np.where(group >= 0, store.group_rep[safe], 0)
    owners_k = owners.select("mol_id", "key", "formula")
    test_mols = q.filter(pl.col("pop") == "test")["mol_id"].drop_nulls().unique()
    q = q.with_columns(
        cls=cls, query_mass=pl.Series(query_mass), mass=pl.Series(mass), mass_shift=pl.Series(mass - query_mass),
        mass_perturbed=pl.Series(swapped),
        win_lo=pl.Series(lo, dtype=pl.Int32), win_hi=pl.Series(hi, dtype=pl.Int32),
        w_start=pl.Series(store.group_off[lo], dtype=pl.Int64), w_stop=pl.Series(store.group_off[hi], dtype=pl.Int64),
        tgroup=pl.Series(group, dtype=pl.Int32), f_start=pl.Series(f_start, dtype=pl.Int64),
        f_stop=pl.Series(f_stop, dtype=pl.Int64), f_reps=pl.Series(f_reps, dtype=pl.Int32),
        truth_row=pl.Series(own, dtype=pl.Int64),
        truth_status=pl.Series(status_name).cast(pl.Enum(STATUS)),
        truth_in_window=pl.Series((group >= lo) & (group < hi) & (group >= 0)),
        lib_other=pl.Series(lib_other, dtype=pl.UInt32), truth_in_library=pl.Series(lib_other > 0),
        legacy_heldout=pl.Series(has_mol & np.isin(mol, legacy_mols) & ~is_eval),
        rehearsal_copy=pl.Series(has_mol & np.isin(mol, test_mols.to_numpy()) & ~is_test),
    ).join(owners_k, on="mol_id", how="left", maintain_order="left").join(
        members, on="mol_id", how="left", maintain_order="left").with_columns(
        kgroup=pl.col("kgroup").fill_null(-1).cast(pl.Int32)).with_columns(
        kgroup_held=pl.col("kgroup").is_in(s2.tolist()))
    # The test's truth key where no corpus owner carries it.
    tkeys = test.select(pl.col("local"), pl.col("key").alias("test_key"))
    q = q.join(tkeys, on="local", how="left", maintain_order="left").with_columns(
        key=pl.when(pl.col("pop") == "test").then(pl.coalesce("key", "test_key")).otherwise("key")).drop("test_key")
    q = q.select("qid", "pop", "local", "mol_id", "key", "formula", "cls", "scans", "lib", "domain", "mode", "n_libs",
                 "n_scans", "query_mass", "mass", "mass_shift", "mass_perturbed", "win_lo", "win_hi", "w_start",
                 "w_stop", "tgroup", "f_start", "f_stop", "f_reps", "truth_row", "truth_status", "truth_in_window",
                 "lib_other", "truth_in_library", "legacy_heldout", "rehearsal_copy", "kgroup", "kgroup_held")
    copies.write_parquet(out / "test/copies.parquet")

    lib_of = pl.read_parquet(LIBRARY_STORE_META, columns=["mol_id"]).with_row_index("lib_row")
    tc = copies.join(lib_of, on="lib_row").join(
        q.filter(pl.col("pop") == "test").select(pl.col("scans").alias("scan"), "mol_id").explode("scan")
        .rename({"mol_id": "owner"}), on="scan", how="left")
    report = {"populations": {}, "eval_removed": report_removed,
              "errors": {"enveda180_train_bags": int(measured.sum()),
                         "median_abs_ppm": float(np.median(np.abs(errors)))},
              "test_copies": {"scans": q.filter(pl.col("pop") == "test")["n_scans"].sum(),
                              "scans_with_copy": copies["scan"].n_unique(), "copy_rows": copies["lib_row"].n_unique(),
                              "copy_rows_of_another_owner": int((tc["mol_id"] != tc["owner"]).sum())}}
    for pop in POPULATIONS:
        p = q.filter(pl.col("pop") == pop)
        w = (p["w_stop"] - p["w_start"]).to_numpy()
        f = p["f_reps"].to_numpy()
        report["populations"][pop] = {
            "bags": p.height, "owners": int(p["mol_id"].n_unique()), "scans": int(p["n_scans"].sum()),
            "mixed_mode": int((p["mode"] == "mixed").sum()), "multi_lib": int((p["n_libs"] > 1).sum()),
            "mass_perturbed": int(p["mass_perturbed"].sum()),
            "truth_status": dict(p["truth_status"].cast(pl.String).value_counts().iter_rows()),
            "truth_in_window": int(p["truth_in_window"].sum()),
            "truth_in_library": int(p["truth_in_library"].sum()),
            "formula_identities": {"sum": int(f.sum()), "median": float(np.median(f)) if len(f) else None,
                                   "p90": float(np.quantile(f, .9)) if len(f) else None},
            "window_rows": {"sum": int(w.sum()), "median": float(np.median(w)) if len(w) else None,
                            "p90": float(np.quantile(w, .9)) if len(w) else None},
            "legacy_heldout": int(p["legacy_heldout"].sum()), "rehearsal_copy": int(p["rehearsal_copy"].sum()),
            "kgroup_member": int((p["kgroup"] >= 0).sum()), "kgroup_held": int(p["kgroup_held"].sum()),
        }
    e = q.filter(pl.col("pop") == "eval")
    report["eval_truth_in_library_by_cls"] = {c: int(n) for c, n in e.group_by("cls").agg(
        pl.col("truth_in_library").sum()).iter_rows()}
    gm = store.group_mass[np.maximum(group, 0)]
    ok = (group >= 0) & np.isfinite(truth_mass)
    report["truth_mass_vs_group_mass_max_ppm"] = float(np.max(np.abs(truth_mass[ok] - gm[ok]) / gm[ok] * 1e6))
    report["guard"] = {"held_scans": int(held.spectra.sum()), "held_mols": int(len(held.mols)),
                       "held_keys": int(held.keys.len())}
    return q, report, ~blocked, ~eval_blocked


def _identity_fill(roles: np.ndarray, ident: np.ndarray, chunk: int = 1 << 24) -> None:
    """Every row of an identity carries its representative's bits and the representative its duplicates'."""
    for lo in range(0, len(ident), chunk):
        r = np.arange(lo, min(lo + chunk, len(ident)))
        rep = ident[r].astype(np.int64)
        dup = r[rep != r]
        np.bitwise_or.at(roles, ident[dup].astype(np.int64), roles[dup])
    for lo in range(0, len(ident), chunk):
        r = np.arange(lo, min(lo + chunk, len(ident)))
        rep = ident[r].astype(np.int64)
        dup = rep != r
        roles[r[dup]] |= roles[rep[dup]]


def _prior_mask(ik14: np.ndarray, prior: np.ndarray, chunk: int = 1 << 23) -> np.ndarray:
    """Rows whose InChIKey14 is one of `prior`'s key ids (`aligned.pack.key_ids`, sorted), in chunks."""
    out = np.zeros(len(ik14), bool)
    for lo in range(0, len(ik14), chunk):
        part = np.asarray(ik14[lo:lo + chunk], "S14")
        digits = np.frombuffer(part.tobytes(), np.uint8).reshape(-1, 14)
        ok = ((digits >= 65) & (digits <= 90)).all(axis=1)
        kid = np.zeros(len(part), np.uint64)
        for column in digits.T:
            kid = kid * np.uint64(26) + (column.astype(np.uint64) - np.uint64(65))
        at = np.minimum(np.searchsorted(prior, kid), len(prior) - 1)
        out[lo:lo + len(part)] = ok & (prior[at] == kid)
    return out


def build_roles(q: pl.DataFrame, trainable_lib: np.ndarray, eval_lib: np.ndarray, workers: int
                ) -> tuple[np.ndarray, dict]:
    store = IsomerStore.open(unmasked=True)
    anchors = store.anchors
    roles = np.zeros(len(store), np.uint16)
    report = {}

    def mark(rows: np.ndarray, bit: int, name: str) -> None:
        rows = np.unique(rows[rows >= 0])
        roles[rows] |= bit
        report[name] = int(len(rows))

    held = exclusion((SERIES,))
    mark(anchors.own[held.mols], GUARD, "guard_identities")
    owners = pl.read_parquet(OWNERS, columns=["mol_id", "key"])
    covered = owners.filter(pl.col("mol_id").is_in(held.mols)).select("key").unique()
    report["guard_keys_without_corpus_row"] = int(held.keys.len() - held.keys.is_in(covered["key"].implode()).sum())
    external = pl.read_parquet(EXTERNAL, columns=["key", "formula"])
    groups = store.groups_of(np.stack([_vector(f) for f in external["formula"].unique().to_list()]))
    groups = groups[groups >= 0]
    rows = np.concatenate([np.arange(store.group_off[g], store.group_off[g + 1]) for g in groups])
    ext_mols = owners.filter(pl.col("key").is_in(external["key"].implode()))["mol_id"].to_numpy()
    mark(np.concatenate([rows, anchors.own[ext_mols]]), EMBARGO, "embargo_rows")
    report["embargo_formulas_in_store"] = int(len(groups))
    train = q.filter(pl.col("pop") == "train")
    mark(train["truth_row"].to_numpy(), MEASURED, "measured_identities")
    mark(q.filter(pl.col("pop") != "train")["truth_row"].to_numpy(), PANEL_TRUTH, "panel_truth_identities")
    held_out = np.load(store.path / "masks/splits/held_out.npy", mmap_mode="r")
    for lo in range(0, len(store), 1 << 24):
        part = np.asarray(held_out[lo:lo + (1 << 24)])
        roles[lo:lo + len(part)] |= np.where(part, LEGACY, 0).astype(np.uint8)
    report["legacy_rows"] = int(np.count_nonzero(roles & LEGACY))
    c3 = q.filter((pl.col("pop") == "eval") & (pl.col("truth_status") == "withheld_c3"))
    mark(c3["truth_row"].to_numpy(), C3_ABSENT, "c3_absent_identities")
    # The reference library's structures: corpus owners by anchor, the structures it adds by metric identity.
    lib = pl.read_parquet(LIBRARY_STORE_META, columns=["mol_id"]).with_columns(
        trainable=pl.Series(trainable_lib), eval_ok=pl.Series(eval_lib))
    per = lib.group_by("mol_id").agg(pl.col("trainable").any(), pl.col("eval_ok").any()).sort("mol_id")
    mid = per["mol_id"].to_numpy().astype(np.int64)
    rows = np.full(len(mid), -1, np.int64)
    corpus = mid < len(anchors.own)
    rows[corpus] = anchors.own[mid[corpus]]
    if (~corpus).any():
        from casmi.data.library import reference_structures

        added = reference_structures(["mol_id", "smiles"]).filter(pl.col("mol_id").is_in(mid[~corpus]))
        added = pl.DataFrame({"mol_id": mid[~corpus]}).join(added, on="mol_id", how="left", maintain_order="left")
        i, row = store.matches(added["smiles"].fill_null("").to_list(), workers)
        found = np.full(added.height, -1, np.int64)
        found[i] = row
        rows[~corpus] = found
    mark(rows, LIBRARY, "library_identities")
    mark(rows[per["trainable"].to_numpy()], LIBRARY_TRAIN, "library_train_identities")
    mark(rows[per["eval_ok"].to_numpy()], LIBRARY_EVAL, "library_eval_identities")
    report["library_structures_uncatalogued"] = int((rows < 0).sum())
    prior = np.unique(np.load(WPACK / "prior_key.npy"))
    in_prior = _prior_mask(store.ik14, prior)
    roles[in_prior] |= C2_PRIOR
    report["c2_prior_rows_by_ik14"] = int(in_prior.sum())
    report["c2_prior_keys"] = int(len(prior))
    _identity_fill(roles, store.ident)
    report["rows_by_role"] = {n: int(np.count_nonzero(roles & b)) for n, b in ROLE_NAMES.items()}
    return roles, report


def build_library(q: pl.DataFrame, workers: int) -> tuple[pl.DataFrame, dict]:
    """Library structures no database row shares an InChIKey14 with (served `build_candidates`' library-only rows),
    sorted by mass, each with its isomer identity under the metric where one exists (a tautomer the database draws
    under another InChIKey) and its sid."""
    import duckdb

    from casmi.data.library import reference_structures
    from casmi.structure.digests import sids

    lib = reference_structures(["mol_id", "key", "smiles", "formula", "mass", "train_ik14s"])
    keys = lib.select("mol_id", "train_ik14s").explode("train_ik14s").drop_nulls()
    con = duckdb.connect()
    con.execute("SET threads=4")
    con.execute("SET memory_limit='2GB'")
    con.register("k", keys.to_arrow())
    found = con.execute(f"SELECT DISTINCT k.mol_id FROM k JOIN read_parquet('{DATA / 'db/structures.parquet'}') d "
                        "ON d.ik14 = k.train_ik14s").pl()
    only = lib.filter(~pl.col("mol_id").is_in(found["mol_id"].implode()) & pl.col("mass").is_not_null()
                      & pl.col("smiles").is_not_null())
    store = IsomerStore.open(unmasked=True)
    smiles = only["smiles"].to_list()
    d = describe_many(smiles, workers)
    i, row = store.matches(smiles, workers, described=d)
    ident = np.full(len(smiles), -1, np.int64)
    ident[i] = row
    group = np.where(d["status"] == KEPT, store.groups_of(d["formula"]), -1)
    held = exclusion((SERIES,))
    legacy_keys = pl.read_parquet(OWNERS, columns=["mol_id", "key"]).filter(
        pl.col("mol_id").is_in(np.load(LEGACY_MOLS)))["key"]
    only = only.with_columns(
        group=pl.Series(group, dtype=pl.Int32), ident_row=pl.Series(ident),
        sid=pl.Series(sids(smiles, workers), dtype=pl.Int64),
        guard=pl.col("key").is_in(held.keys.implode()), legacy=pl.col("key").is_in(legacy_keys.implode()),
        in_prior=pl.Series(_prior_mask(only["key"].fill_null("").to_numpy().astype("S14"),
                                       np.unique(np.load(WPACK / "prior_key.npy")))),
    ).rename({"mol_id": "lib_mol_id", "mass": "mono"}).drop("train_ik14s").sort("mono")
    per = []
    mono = only["mono"].to_numpy()
    m = q["mass"].to_numpy()
    lo = np.searchsorted(mono, m * (1 - PPM * 1e-6), side="left")
    hi = np.searchsorted(mono, m * (1 + PPM * 1e-6), side="right")
    for pop in POPULATIONS:
        at = (q["pop"] == pop).to_numpy()
        per.append((pop, int((hi[at] - lo[at]).sum()), float(np.mean(hi[at] > lo[at])) if at.any() else None))
    return only, {"library_structures": lib.height, "library_only": only.height,
                  "catalogued_by_metric": int((ident >= 0).sum()),
                  "per_population": {p: {"rows": r, "share_with_any": s} for p, r, s in per}}


def build_core(out: Path, workers: int) -> dict:
    q, report, trainable_lib, eval_lib = build_queries(out)
    q.write_parquet(out / "queries.parquet")
    roles, report["roles"] = build_roles(q, trainable_lib, eval_lib, workers)
    np.save(out / "roles.npy", roles)
    lib, report["library"] = build_library(q, workers)
    lib.write_parquet(out / "library.parquet")
    return report


# --- writers ---------------------------------------------------------------------------------------------------


def _key_ids(keys: pl.Series) -> np.ndarray:
    from casmi.aligned.pack import key_ids

    return key_ids(keys.filter(keys.str.len_bytes() == 14))


def c2_exposure(q: pl.DataFrame, out: Path) -> pl.DataFrame:
    """Per query, what the served c2 (`runs/aligned/c2/best.pt`, trained on all of `data/aligned/wpack2`'s training
    spectra with no hold-out) saw of its truth, the strongest of: `scan` (one of the bag's own scans, or a mirror
    copy of one, trained it: never so in serving), `spectra` (another acquisition of the truth's key trained it: a
    served C1 truth's normal state), `structure` (the truth in its structure prior, `C2_PRIOR`), `analogue` (a
    training molecule at Morgan r2 Tanimoto >= .70), `unseen`; `scans_trained`, how many of the bag's scans (the
    rehearsal: the library records they copy) trained it; and `nn`, the truth's largest Tanimoto to a training
    molecule of another key."""
    from casmi.aligned.pack import key_ids
    from casmi.chem import morgan_fingerprints
    from casmi.data.mirrors import Mirrors

    mols = pl.read_parquet(WPACK / "molecules.parquet", columns=["mol_id", "key", "train"])
    spectra = pl.read_parquet(WPACK / "spectra.parquet", columns=["spec_id", "mol", "role"])
    trained_rows = spectra.filter((pl.col("role") & 1) == 1)
    owner = pl.read_parquet(META, columns=["mol_id"])["mol_id"].to_numpy()
    if (owner[trained_rows["spec_id"].to_numpy()] != mols["mol_id"].to_numpy()[trained_rows["mol"].to_numpy()]).any():
        raise ValueError("wpack2's spec_id is not the corpus store row of its molecule's scan")
    seen = Mirrors.open().copies(trained_rows["spec_id"].to_numpy())
    train_mols = mols.filter("train")
    trained = set(train_mols["key"].to_list())
    prior = np.unique(np.load(WPACK / "prior_key.npy"))

    keyed = q.filter(pl.col("key").is_not_null())
    rows = keyed.select("qid", "pop", pl.col("scans").alias("row")).explode("row")
    test_rows = rows.filter(pl.col("pop") == "test").rename({"row": "scan"}).join(
        pl.read_parquet(out / "test/copies.parquet"), on="scan").select("qid", pl.col("lib_row").alias("row"))
    rows = pl.concat([rows.filter(pl.col("pop") != "test").select("qid", "row"), test_rows])
    rows = rows.with_columns(hit=pl.Series(seen[rows["row"].to_numpy()]))
    n_trained = keyed.select("qid").join(rows.group_by("qid").agg(pl.col("hit").sum()), on="qid", how="left",
                                         maintain_order="left")["hit"].fill_null(0).to_numpy()
    kid = np.zeros(keyed.height, np.uint64)
    ok = (keyed["key"].str.len_bytes() == 14).to_numpy()
    kid[ok] = key_ids(keyed["key"].filter(pl.Series(ok)))
    in_prior = ok & np.isin(kid, prior)
    saw = keyed["key"].is_in(list(trained)).to_numpy()
    # Nearest training molecule of another key, for the queries whose truth's own spectra did not train c2.
    owners = pl.read_parquet(OWNERS, columns=["mol_id", "key", "smiles"])
    anchors = IsomerStore.open(unmasked=True).anchors
    train_fp = np.asarray(anchors.fp[train_mols["mol_id"].to_numpy()])
    need = keyed.filter(pl.Series(~saw))
    smiles = need.join(owners.select("key", "smiles").unique("key"), on="key", how="left",
                       maintain_order="left")["smiles"]
    fp = np.zeros((need.height, train_fp.shape[1]), np.uint64)
    has = smiles.is_not_null().to_numpy()
    if has.any():
        fp[has] = morgan_fingerprints(smiles.filter(pl.Series(has)).to_list())
    nn = np.full(keyed.height, np.nan, np.float32)
    nn[~saw] = np.where(has, _max_tanimoto(fp, train_fp), np.nan)
    nn[saw] = 1.0
    exposure = np.select([n_trained > 0, saw, in_prior, nn >= ANALOGUE], ["scan", "spectra", "structure", "analogue"],
                         "unseen")
    return keyed.select("qid").with_columns(exposure=pl.Series(exposure).cast(pl.Enum(EXPOSURE)),
                                            scans_trained=pl.Series(n_trained, dtype=pl.UInt32), nn=pl.Series(nn))


@njit(parallel=True, cache=True)
def _max_tanimoto_kernel(a, b, out):
    pa = np.zeros(len(a), np.int64)
    pb = np.zeros(len(b), np.int64)
    for i in range(len(a)):
        for w in range(a.shape[1]):
            pa[i] += _popcount(a[i, w])
    for j in range(len(b)):
        for w in range(b.shape[1]):
            pb[j] += _popcount(b[j, w])
    for i in prange(len(a)):
        best = 0.0
        for j in range(len(b)):
            inter = 0
            for w in range(a.shape[1]):
                inter += _popcount(a[i, w] & b[j, w])
            union = pa[i] + pb[j] - inter
            if union > 0:  # an identical fingerprint is another key here (a stereoisomer): count it
                s = inter / union
                if s > best:
                    best = s
        out[i] = best


def _max_tanimoto(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per row of `a`, its largest Morgan Tanimoto to a row of `b`."""
    out = np.zeros(len(a), np.float32)
    _max_tanimoto_kernel(np.ascontiguousarray(a, np.uint64), np.ascontiguousarray(b, np.uint64), out)
    return out


def write_sources(q: pl.DataFrame) -> list[tuple[str, pl.DataFrame, dict]]:
    """The served c2's writes that exist, as (source, rows (qid, smiles, metric_key, sampled (log-probability), rank,
    sid?),
    description). `qid` is the roster's. A hardneg bag pools one owner's scans across up to four acquisitions; its
    writes go to the roster bag of the first of its scans a roster bag holds, and `cond_scans` keeps the scans the
    writer read (null: the roster bag's own scans)."""
    local = q.select("qid", "pop", "local")
    sources = []
    ev = (pl.read_parquet(EVAL / "rows.parquet", columns=["qid", "source", "issued_smiles", "issued_sid", "metric_key",
                                                          "sampled", "w_rank", "listed"])
          .filter(pl.col("source") == "written")
          .select(pl.col("qid").cast(pl.String).alias("local"), pl.col("issued_smiles").alias("smiles"),
                  pl.col("issued_sid").alias("sid"), "metric_key", "sampled", pl.col("w_rank").alias("rank"),
                  "listed")
          .join(local.filter(pl.col("pop") == "eval"), on="local").drop("pop", "local"))
    sources.append(("eval_lists_v1", ev, {"population": "eval", "formula_source": "served_top1", "draws": 512,
                                          "path": str(EVAL / "rows.parquet")}))
    by_scan = (q.filter(pl.col("pop") == "train").select("qid", pl.col("scans").alias("row")).explode("row"))
    for part in ("first128", "add_0128_1024"):
        d = C2_OWN / part
        attempted = pl.read_parquet(d / "attempted.parquet", columns=["bag_id", "spectra"]).with_columns(
            cond_scans=pl.col("spectra").cast(pl.List(pl.UInt32)))
        # The roster bag holding the first of its scans that a roster bag holds (guard or eval may remove some).
        home = (attempted.select("bag_id", pl.col("cond_scans").alias("row")).explode("row").with_row_index("i")
                .join(by_scan, on="row").sort("i").unique("bag_id", keep="first").select("bag_id", "qid"))
        rows = (pl.read_parquet(d / "emitted.parquet", columns=["bag_id", "smiles", "metric_key", "sampled", "rank"])
                .join(home, on="bag_id").join(attempted.select("bag_id", "cond_scans"), on="bag_id").drop("bag_id"))
        sources.append((f"c2_own_{part}", rows.with_columns(sid=pl.lit(None, pl.Int64)),
                        {"population": "train", "formula_source": "truth", "draws": 512, "path": str(d),
                         "bags": attempted.height, "bags_placed": home.height}))
    pilot = pl.read_parquet(PILOT / "writer/written.parquet", columns=["qid", "smiles", "ik14", "sampled", "place"])
    qmap = pl.read_parquet(DATA / "bench/enveda-series/incumbent-pilot-v1/query-map.parquet",
                           columns=["qid", "panel_qid"])
    rows = (pilot.join(qmap, on="qid").select(pl.col("panel_qid").cast(pl.String).alias("local"), "smiles",
                                              "sampled", pl.col("place").alias("rank"))
            .join(local.filter(pl.col("pop") == "enveda"), on="local").drop("pop", "local"))
    sources.append(("bench_enveda_pilot", rows.with_columns(metric_key=pl.lit(None, pl.String),
                                                            sid=pl.lit(None, pl.Int64)),
                    {"population": "enveda", "formula_source": "served_top1", "draws": 512,
                     "path": str(PILOT / "writer/written.parquet")}))
    return sources


def build_writes(out: Path, workers: int) -> dict:
    """The served c2's existing writes on every population, one table, joined to the catalogue by metric
    identity (`IsomerStore.matches`: same formula and skeleton, then metric key)."""
    from casmi.aligned.pack import key_ids
    from casmi.e2s.isomers import metric_keys_of
    from casmi.structure.digests import sids

    q = pl.read_parquet(out / "queries.parquet")
    store = IsomerStore.open(unmasked=True)
    frames, found = [], write_sources(q)
    for name, rows, _ in found:
        # `sampled` is the writer's log-probability of the written drawing in every source; `rank` its place.
        frames.append(rows.with_columns(source=pl.lit(name), write_logp=pl.col("sampled").cast(pl.Float32),
                                        rank=pl.col("rank").cast(pl.UInt32))
                      .with_columns(cond_scans=pl.col("cond_scans") if "cond_scans" in rows.columns
                                    else pl.lit(None, pl.List(pl.UInt32)),
                                    listed=pl.col("listed") if "listed" in rows.columns else pl.lit(None, pl.Boolean))
                      .select("qid", "source", "smiles", "sid", "metric_key", "write_logp", "rank", "cond_scans",
                              "listed"))
    rows = pl.concat(frames).filter(pl.col("smiles").is_not_null())
    smiles = rows["smiles"].unique(maintain_order=True)
    d = describe_many(smiles.to_list(), workers)
    i, row = store.matches(smiles.to_list(), workers, described=d)
    ident = np.full(len(smiles), -1, np.int64)
    ident[i] = row
    group = np.where(d["status"] == KEPT, store.groups_of(d["formula"]), -1)
    per = pl.DataFrame({"smiles": smiles, "ident_row": ident, "group": pl.Series(group, dtype=pl.Int32),
                        "key_now": metric_keys_of(smiles.to_list(), workers).astype(str)})
    need = rows.filter(pl.col("sid").is_null())["smiles"].unique()
    sid = pl.DataFrame({"smiles": need, "sid_now": sids(need.to_list(), workers)})
    # The truth's metric key (the corpus key is a standard InChIKey14, which the metric's tautomer rule can merge).
    owners = pl.read_parquet(OWNERS, columns=["mol_id", "smiles"])
    tq = q.filter(pl.col("qid").is_in(rows["qid"].unique().implode())).select(
        "qid", "mol_id", pl.col("key").alias("truth_key"), "truth_row", "win_lo", "win_hi", "tgroup").join(
        owners, on="mol_id", how="left", maintain_order="left")
    tkey = np.full(tq.height, "", "U14")
    has = tq["smiles"].is_not_null().to_numpy()
    tkey[has] = metric_keys_of(tq["smiles"].filter(pl.Series(has)).to_list(), workers).astype(str)
    tq = tq.with_columns(truth_metric=pl.Series(tkey)).with_columns(
        truth_metric=pl.when(pl.col("truth_metric") != "").then("truth_metric").otherwise("truth_key")).drop(
        "mol_id", "smiles", "truth_key")
    prior = np.unique(np.load(WPACK / "prior_key.npy"))
    roles = np.load(out / "roles.npy", mmap_mode="r")
    rows = (rows.join(per, on="smiles", how="left").join(sid, on="smiles", how="left")
            .with_columns(sid=pl.coalesce("sid", "sid_now"),
                          metric_key=pl.when(pl.col("key_now") != "").then("key_now").otherwise("metric_key"))
            .drop("sid_now", "key_now").join(tq, on="qid", how="left")
            .with_columns(in_window=(pl.col("group") >= pl.col("win_lo")) & (pl.col("group") < pl.col("win_hi")),
                          in_truth_formula=(pl.col("group") == pl.col("tgroup")) & (pl.col("tgroup") >= 0),
                          is_truth=((pl.col("ident_row") == pl.col("truth_row")) & (pl.col("truth_row") >= 0))
                          | (pl.col("metric_key") == pl.col("truth_metric")))
            .drop("truth_metric", "truth_row", "win_lo", "win_hi", "tgroup").sort("qid", "source", "rank"))
    ident_row = rows["ident_row"].to_numpy()
    by_row = (np.asarray(roles[np.maximum(ident_row, 0)]) & C2_PRIOR) != 0
    mk = rows["metric_key"].fill_null("")
    ok = (mk.str.len_bytes() == 14) & mk.str.contains("^[A-Z]{14}$")
    kid = np.zeros(rows.height, np.uint64)
    kid[ok.to_numpy()] = key_ids(mk.filter(ok))
    by_key = ok.to_numpy() & np.isin(kid, prior)
    rows = rows.with_columns(in_prior=pl.Series(np.where(ident_row >= 0, by_row | by_key, by_key)))
    writer = out / "writes/c2-served"
    writer.mkdir(parents=True, exist_ok=True)
    rows.write_parquet(writer / "rows.parquet")
    exposure = c2_exposure(q.filter(pl.col("qid").is_in(rows["qid"].unique().implode())), out)
    exposure.write_parquet(writer / "exposure.parquet")
    sources = {name: desc for name, _, desc in found}
    report = {"checkpoint": receipt.file_digest(SERVED_C2), "pack": receipt.file_digest(WPACK / "build.json"),
              "hold_out": None, "sources": sources, "rows": rows.height,
              "per_source": {}, "exposure": dict(exposure["exposure"].cast(pl.String).value_counts().iter_rows())}
    for (name,), part in rows.group_by("source", maintain_order=True):
        cat = part.filter(pl.col("ident_row") >= 0)
        report["per_source"][name] = {
            "queries": part["qid"].n_unique(), "rows": part.height, "distinct": part.select("qid", "smiles").n_unique(),
            "catalogued": cat.height, "catalogued_in_window": int(cat["in_window"].sum()),
            "catalogued_in_truth_formula": int(cat["in_truth_formula"].sum()),
            "not_catalogued_in_window": int(part.filter((pl.col("ident_row") < 0) & pl.col("in_window")).height),
            "outside_window": int(part.filter(~pl.col("in_window").fill_null(False)).height),
            "listed": int(part["listed"].sum()) if part["listed"].null_count() < part.height else None,
            "in_prior": int(part["in_prior"].sum()),
            "queries_with_truth": int(part.filter("is_truth")["qid"].n_unique()),
        }
    receipt.write(writer / "writer.json", report)
    return report


def publish(out: Path, stage: str, report: dict, scope: dict) -> None:
    """Record a stage and rewrite the manifest whole."""
    stages = out / "stages"
    stages.mkdir(exist_ok=True)
    receipt.write(stages / f"{stage}.json", report | {"scope": scope, "source": receipt.source_digests()})
    store = IsomerStore.open(unmasked=True)
    inputs = {p: receipt.file_digest(DATA / p) for p in (
        "corpus/spectra_store/meta.parquet", "corpus/structures.parquet", "splits/panel_enveda_ext_frozen.parquet",
        "splits/train_excluded_mols.npy", "bench/enveda-series/v1/manifest.json", "bench/np-series/v1/manifest.json",
        "eval_lists/v1/build.json", "raw/competition/test.parquet")}
    manifest = {"isomer_build": store.meta["build"], "ppm": PPM, "measured_libs": MEASURED_LIBS,
                "guard": SERIES, "inputs": inputs, "roles": ROLE_NAMES,
                "stages": sorted(p.stem for p in stages.glob("*.json")),
                "outputs": {p.name: receipt.file_digest(p) for p in sorted(out.glob("*.parquet")) + [out / "roles.npy"]
                            if p.exists()}}
    receipt.write(out / "manifest.json", manifest)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("core", "writes"))
    ap.add_argument("--out", type=Path, default=DATA / "roster/v1")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with locked(out.with_name(f".{out.name}.lock")), usage.Scope(whole=False, interval=0.5) as scope:
        report = build_core(out, args.workers) if args.stage == "core" else build_writes(out, args.workers)
        report["main"] = usage.process()
    publish(out, args.stage, report, scope.report())
    print(json.dumps(report, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
