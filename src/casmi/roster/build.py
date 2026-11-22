"""Build the served roster (`casmi.roster`): queries and windows for every population, role bits, library-only
structures, writer tables, one-edit products. Each stage reads registered stores only; per-row chemistry runs on the
rows that need it (writes, library-only structures, edit products), through the shared caches.

    nice -n $((19 - $(nice))) uv run python -m casmi.roster.build core --out data/roster/v2 --workers 4
    nice -n $((19 - $(nice))) uv run python -m casmi.roster.build writes --out data/roster/v2 --workers 4
    nice -n $((19 - $(nice))) uv run python -m casmi.roster.build edits --out data/roster/v2 --workers 4
    nice -n $((19 - $(nice))) uv run python -m casmi.roster.build truths --out data/roster/v2 --workers 4
    nice -n $((19 - $(nice))) uv run python -m casmi.roster.build provenance --out data/roster/v2 --workers 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
from numba import njit, prange

from casmi import receipt, usage
from casmi.cache import locked, write_part
from casmi.data.held_panels import CLEAN_SERIES, exclusion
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
    LIBRARY_PANEL,
    LIBRARY_TRAIN,
    MEASURED,
    MEASURED_LIBS,
    PANEL_TRUTH,
    POPULATIONS,
    PPM,
    ROLE_NAMES,
    ROOT,
    seed_ranges,
    window_masses,
    windows,
)

DATA = ROOT / "data"
CORPUS = DATA / "corpus"
META = CORPUS / "spectra_store/meta.parquet"
OWNERS = CORPUS / "structures.parquet"
# Bench's confirmation embargo (`casmi.bench.build.CONFIRMATION`): the Enveda-180 Zenodo panel and H1, keys and
# formulas, from all training including as negatives.
CONFIRMATION = (DATA / "splits/panel_enveda_ext_frozen.parquet", DATA / "splits/panel_policy_fresh.parquet")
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
# The served c2's writes on the local rehearsal (mlq 22433): the Kaggle writer release (`kaggle/casmi-writer-c2-insert`
# src and run, c2 step 3000) over the W1 ranking of the visible test (`kaggle/casmi-writer-check-pipefast`), at its
# served top-1 formula, policy interleave, 512 draws; `written.parquet` qid is the row of `test/queries.parquet`.
TEST_C2 = DATA / "roster/sources/test-c2-served-v1"
# Bench's panel serving reference (`scripts/bench/refit_reference.py prepare_serving`): the W1 corpus store's scans
# served to a panel query (`usable.npy`, corpus store rows: the frozen W1 mask less CLEAN_SERIES and the Zenodo
# embargo) and the owners left with none (`exclude-mols.npy`, dropped from served library structures). The W1
# release serves the corpus store only, so the library store's massbank_ext rows are not a panel's library.
SERVING_REFERENCE = DATA / "tmp/bench_20261120/refit/whole-source-v2/serving-reference"
STATUS = ("catalogued", "formula_absent", "not_catalogued", "unstorable", "withheld_c3")
EXPOSURE = ("scan", "spectra", "structure", "analogue", "unseen")
ANALOGUE = 0.70  # the series guard's analogue threshold (Morgan r2 2,048-bit Tanimoto)


def serving_reference() -> tuple[np.ndarray, np.ndarray]:
    """Bench's panel serving reference: (usable corpus store rows, withheld owners), checked against its manifest."""
    manifest = json.loads((SERVING_REFERENCE / "manifest.json").read_text())
    for name, digest in manifest["outputs"].items():
        if receipt.file_digest(SERVING_REFERENCE / name)["sha256"] != digest["sha256"]:
            raise ValueError(f"bench's serving reference {name} differs from its manifest")
    usable = np.load(SERVING_REFERENCE / "usable.npy")
    if len(usable) != pl.scan_parquet(META).select(pl.len()).collect().item():
        raise ValueError("bench's serving reference does not address the corpus store")
    return usable, np.load(SERVING_REFERENCE / "exclude-mols.npy")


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


def confirmation() -> pl.DataFrame:
    """The confirmation panels' keys and formulas (`CONFIRMATION`)."""
    return pl.concat([pl.read_parquet(p, columns=["key", "formula"]) for p in CONFIRMATION]).drop_nulls().unique()


def train_bags(meta: pl.DataFrame, owners: pl.DataFrame, held_spectra: np.ndarray, external: pl.DataFrame,
               removed: np.ndarray) -> pl.DataFrame:
    """Training bags: owner x lib x domain over high-resolution corpus scans, both polarities together as a test
    molecule's are (`casmi.data.test_set`: one molecule_id, every adduct and mode), minus scans the series guard
    holds, scans the internal eval holds (`eval_removed`), and every scan of an owner whose key or formula is the
    confirmation panels' (`CONFIRMATION`)."""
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


def library_presence(q: pl.DataFrame, served: dict[str, np.ndarray], copies: pl.DataFrame
                     ) -> tuple[np.ndarray, np.ndarray]:
    """Per bag, its owner's reference-library scans outside the bag: not its scans, not a mirror copy of one
    (`Mirrors.group`), for the rehearsal not the records its scans copy. Returns (served, any): `served` counts only
    the library rows its population's serving reads (`served[pop]`, a library store row mask; a population without
    one reads the whole library), nonzero meaning serving finds the truth in the library (C1); `any` counts every
    library row, the exposure the population's own masks remove."""
    from casmi.data.mirrors import LIBRARY_STORE, Mirrors

    group = Mirrors.open().group
    lib = pl.read_parquet(LIBRARY_STORE / "meta.parquet", columns=["mol_id"]).with_row_index("lib_row").with_columns(
        group=pl.Series(group))
    test = q["pop"] == "test"
    own = q.filter(~test).select("qid", "pop", pl.col("scans").alias("lib_row")).explode("lib_row")
    tq = q.filter(test).select("qid", "pop", pl.col("scans").alias("scan")).explode("scan").join(
        copies, on="scan").select("qid", "pop", "lib_row")
    own = pl.concat([own, tq]).join(lib.select("lib_row", "group"), on="lib_row").select("qid", "group").unique()
    cand = q.select("qid", "pop", "mol_id").drop_nulls("mol_id").join(lib, on="mol_id").join(
        own, on=["qid", "group"], how="anti")
    ok = np.ones((len(POPULATIONS), lib.height), bool)
    for pop, mask in served.items():
        ok[POPULATIONS.index(pop)] = mask
    pop = cand["pop"].to_physical().to_numpy()
    cand = cand.with_columns(served=pl.Series(ok[pop, cand["lib_row"].to_numpy()]))
    n = cand.group_by("qid").agg(pl.col("served").sum().alias("served"), pl.len().alias("any"))
    n = q.select("qid").join(n, on="qid", how="left", maintain_order="left")
    return n["served"].fill_null(0).to_numpy(), n["any"].fill_null(0).to_numpy()


def build_queries(out: Path) -> tuple[pl.DataFrame, dict]:
    store = IsomerStore.open(unmasked=True)
    anchors = store.anchors
    meta = pl.read_parquet(META, columns=["spec_id", "mol_id", "lib", "domain", "mode", "high_res", "adduct",
                                          "precursor_mz", "ppm"])
    owners = pl.read_parquet(OWNERS, columns=["mol_id", "key", "formula", "mass"])
    if not (owners["mol_id"].to_numpy() == np.arange(owners.height)).all():
        raise ValueError("corpus structures must be indexed by mol id")
    held = exclusion(CLEAN_SERIES)
    external = confirmation()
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

    # Masses: the served function over each bag's own store; a training bag of a computed-precursor library gets
    # truth x (1 + e); eval copies its served pool's mass.
    query_mass = np.full(q.height, np.nan)
    query_mass[corpus_pop] = _masses(q.filter(pl.Series(corpus_pop)), meta)
    query_mass[is_test] = _masses(q.filter(pl.Series(is_test)), test_meta)
    mol = q["mol_id"].fill_null(0).to_numpy().astype(np.int64)
    has_mol = q["mol_id"].is_not_null().to_numpy()
    truth_mass = np.where(has_mol, owners["mass"].to_numpy()[mol], np.nan)
    err = (query_mass - truth_mass) / truth_mass * 1e6
    measured = ((q["pop"] == "train") & (q["lib"] == "enveda-180")).to_numpy() & np.isfinite(err)
    errors = err[measured]
    # Only a training bag is re-centred: a panel is served as the Kaggle notebook serves the test, on its recorded
    # precursors (bench's serving, agreed 2026-11-20), and eval keeps its served pool's mass.
    replace = (q["pop"] == "train").to_numpy() & ~q["lib"].is_in(MEASURED_LIBS).to_numpy()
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
    usable, _ = serving_reference()
    panel_lib = np.zeros(n_lib, bool)
    panel_lib[:meta.height] = usable
    lib_other, lib_any = library_presence(
        q, {"train": ~blocked, "eval": ~eval_blocked, "enveda": panel_lib, "np": panel_lib}, copies)
    # Panels and the rehearsal carry no class of their own: C1 the truth in the served library, C2 catalogued, else
    # C3. Eval keeps its pool's.
    derived = np.select([lib_other > 0, own >= 0], ["C1", "C2"], "C3")
    cls = pl.Series(np.where(is_eval, cls.fill_null("").to_numpy(),
                             np.where((q["pop"] == "train").to_numpy(), "", derived))).replace("", None)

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
        lib_other_any=pl.Series(lib_any, dtype=pl.UInt32),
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
                 "lib_other", "truth_in_library", "lib_other_any", "legacy_heldout", "rehearsal_copy", "kgroup", "kgroup_held")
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
            "owner_elsewhere_in_library": int((p["lib_other_any"] > 0).sum()),
            "cls": dict(p["cls"].fill_null("").value_counts().iter_rows()),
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
    return q, report, {"train": ~blocked, "eval": ~eval_blocked, "panel": panel_lib}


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


def build_roles(q: pl.DataFrame, served: dict[str, np.ndarray], workers: int) -> tuple[np.ndarray, dict]:
    store = IsomerStore.open(unmasked=True)
    anchors = store.anchors
    roles = np.zeros(len(store), np.uint16)
    report = {}

    def mark(rows: np.ndarray, bit: int, name: str) -> None:
        rows = np.unique(rows[rows >= 0])
        roles[rows] |= bit
        report[name] = int(len(rows))

    held = exclusion(CLEAN_SERIES)
    mark(anchors.own[held.mols], GUARD, "guard_identities")
    owners = pl.read_parquet(OWNERS, columns=["mol_id", "key"])
    covered = owners.filter(pl.col("mol_id").is_in(held.mols)).select("key").unique()
    report["guard_keys_without_corpus_row"] = int(held.keys.len() - held.keys.is_in(covered["key"].implode()).sum())
    external = confirmation()
    vectors = [v for v in (_vector(f) for f in external["formula"].unique().to_list()) if v is not None]
    groups = store.groups_of(np.stack(vectors))
    groups = groups[groups >= 0]
    rows = np.concatenate([np.arange(store.group_off[g], store.group_off[g + 1]) for g in groups])
    ext_mols = owners.filter(pl.col("key").is_in(external["key"].implode()))["mol_id"].to_numpy()
    mark(np.concatenate([rows, anchors.own[ext_mols]]), EMBARGO, "embargo_rows")
    report["embargo_formulas_in_store"] = int(len(groups))
    report["embargo_formulas_unparsed"] = int(external["formula"].n_unique() - len(vectors))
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
        trainable=pl.Series(served["train"]), eval_ok=pl.Series(served["eval"]), panel_ok=pl.Series(served["panel"]))
    per = lib.group_by("mol_id").agg(pl.col("trainable").any(), pl.col("eval_ok").any(),
                                     pl.col("panel_ok").any()).sort("mol_id")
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
    mark(rows[per["panel_ok"].to_numpy()], LIBRARY_PANEL, "library_panel_identities")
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
    held = exclusion(CLEAN_SERIES)
    _, withheld = serving_reference()
    n_owners = pl.scan_parquet(OWNERS).select(pl.len()).collect().item()
    legacy_keys = pl.read_parquet(OWNERS, columns=["mol_id", "key"]).filter(
        pl.col("mol_id").is_in(np.load(LEGACY_MOLS)))["key"]
    only = only.with_columns(
        group=pl.Series(group, dtype=pl.Int32), ident_row=pl.Series(ident),
        sid=pl.Series(sids(smiles, workers), dtype=pl.Int64),
        guard=pl.col("key").is_in(held.keys.implode()), legacy=pl.col("key").is_in(legacy_keys.implode()),
        # Not a panel's library: an owner bench's serving reference withholds, or a structure only massbank_ext adds.
        panel_withheld=pl.col("mol_id").is_in(withheld) | (pl.col("mol_id") >= n_owners),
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
    q, report, served = build_queries(out)
    q.write_parquet(out / "queries.parquet")
    roles, report["roles"] = build_roles(q, served, workers)
    np.save(out / "roles.npy", roles)
    lib, report["library"] = build_library(q, workers)
    lib.write_parquet(out / "library.parquet")
    return report


# --- edits (stage E) -------------------------------------------------------------------------------------------


def edit_seeds() -> pl.DataFrame:
    """Served generation's seeds (`generate.pipeline.find_seeds`): COCONUT/LOTUS database rows, with their provenance
    and catalogue identity (`IsomerStore.rows_by_key`), sorted by mass; `seed` is the row index."""
    import duckdb

    con = duckdb.connect()
    con.execute("SET threads=4")
    seeds = con.execute(f"""
        SELECT ik14 AS seed_ik14, smiles AS seed_smiles, mono, formula, in_coconut AS seed_coconut,
               in_lotus AS seed_lotus, np_likeness AS seed_np_likeness,
               greatest(coalesce(coconut_organisms, 0), coalesce(lotus_organisms, 0)) AS seed_organisms,
               coalesce(pc_literature, 0) AS seed_literature
        FROM read_parquet('{DATA / "db/structures.parquet"}')
        WHERE (in_coconut OR in_lotus) AND mono IS NOT NULL ORDER BY mono, ik14""").pl()
    store = IsomerStore.open(unmasked=True)
    row = store.rows_by_key(seeds["seed_ik14"].to_list(), seeds["formula"].to_list())
    return seeds.drop("formula").with_row_index("seed").with_columns(seed_row=pl.Series(row))


EDIT_SLICE = 50_000  # tasks per cache part: a crash loses at most this much
PRODUCT_CHUNK = 2_000_000  # product identities per part


def _stamp(directory: Path, inputs: dict) -> None:
    """Make `directory` hold work of `inputs` only: emptied (its parts are another input's) when its stamp differs."""
    stamp = directory / "inputs.json"
    if directory.exists() and (not stamp.exists() or json.loads(stamp.read_text()) != inputs):
        for f in directory.iterdir():
            f.unlink()
    directory.mkdir(parents=True, exist_ok=True)
    stamp.write_text(json.dumps(inputs, sort_keys=True))


def _heap(strings: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """UTF-8 bytes of `strings` end to end and each one's end offset."""
    data = [x.encode() for x in strings]
    return np.frombuffer(b"".join(data), np.uint8), np.cumsum([len(x) for x in data], dtype=np.int64)


def build_edits(out: Path, workers: int) -> dict:
    """Every one-edit product any bag's served generation makes, as a route table over seeds: a bag's products are
    those of the seeds `seed_ranges` gives it, per edit, so nothing per bag is stored. Tasks are the distinct
    (seed SMILES, edit) pairs some bag reaches, through the cross-run `EDIT_CACHE`; products' identities through
    `IDENTITY_CACHE`. A product's catalogue identity is its database key's (served `merge_generated` joins
    products to the database's candidates by ik14), read with the formula the database records for that key.

    Outputs (edits/): seeds.parquet; route_off.npy + route_product.npy (the route table, CSR over (edit, seed));
    per product, memory-mapped and indexed by product id: product_ik14 (S14, empty: RDKit gives none),
    product_mono, product_group (its formula's isomer group, -1 none), product_cat_row (-1: no database row of
    the key in the store), product_in_db, and product_smiles (UTF-8 heap) + product_smiles_end; c3_excluded.parquet.
    Resumable: route parts per edit and identity parts per product range, each stamped with its inputs."""
    import duckdb
    from numpy.lib.format import open_memmap

    from casmi.cache import cached_values
    from casmi.generate.edits import EDITS
    from casmi.generate.pipeline import EDIT_CACHE, IDENTITY_CACHE, _identities, _products

    d = out / "edits"
    d.mkdir(parents=True, exist_ok=True)
    seeds = edit_seeds()
    seeds.write_parquet(d / "seeds.parquet")
    seed_mass = seeds["mono"].to_numpy()
    mass = pl.read_parquet(out / "queries.parquet", columns=["mass"])["mass"].to_numpy()
    inputs = {"mass": hashlib.sha256(mass.tobytes()).hexdigest(),
              "seeds": hashlib.sha256(seeds.select("seed_smiles", "mono").write_csv().encode()).hexdigest(),
              "edit_cache": EDIT_CACHE.name}
    tmp, ident_parts = d / "routes.parts", d / "products.parts"
    _stamp(tmp, inputs)
    report = {"seeds": seeds.height, "seeds_catalogued": int((seeds["seed_row"] >= 0).sum()), "edits": {},
              "edit_cache": EDIT_CACHE.name, "database": receipt.file_digest(DATA / "db/structures.parquet")}
    routes_total = 0
    for e, edit in enumerate(EDITS):
        part = tmp / f"edit_{e:02d}.parquet"
        lo, hi = seed_ranges(seed_mass, mass, edit.mass)
        cover = np.zeros(len(seed_mass) + 1, np.int64)
        np.add.at(cover, lo, 1)
        np.add.at(cover, hi, -1)
        used = np.flatnonzero(np.cumsum(cover)[:-1] > 0)
        routes_total += int((hi - lo).sum())
        if not part.exists():  # a part is whole (written by rename): a rerun resumes at the first missing edit
            reached = seeds[used].select("seed", "seed_smiles")
            tasks = reached.select("seed_smiles").unique().sort("seed_smiles").with_columns(
                task=pl.concat_str(pl.lit(str(e)), pl.col("seed_smiles"), separator="\t"))
            # One slice's products in memory at a time (a move edit's whole output is several GB of strings): each
            # slice's routes go to their own file, streamed into the edit's part at the end.
            slices = tmp / f"edit_{e:02d}.slices"
            slices.mkdir(exist_ok=True)
            for i in range(0, max(tasks.height, 1), EDIT_SLICE):  # an edit no bag reaches: one empty call
                piece = slices / f"{i:09d}.parquet"
                if piece.exists():
                    continue
                t = tasks.slice(i, EDIT_SLICE)
                done = cached_values(EDIT_CACHE, t["task"].to_list(), _products, {"products": pl.List(pl.String)},
                                     workers, chunk=64, key="task")
                prod = (t.join(done, on="task").select("seed_smiles", pl.col("products").alias("smiles"))
                        .explode("smiles", empty_as_null=True))
                write_part(reached.join(prod, on="seed_smiles").select(
                    pl.col("seed").cast(pl.UInt32), pl.lit(e, pl.UInt8).alias("edit"), "smiles"), piece)
                del done, prod
            staging = part.with_name(f".{part.name}.tmp")
            pl.scan_parquet(sorted(slices.glob("*.parquet"))).sink_parquet(staging)
            staging.rename(part)
            for f in slices.iterdir():
                f.unlink()
            slices.rmdir()
        n = pl.scan_parquet(part).select(pl.len(), pl.col("smiles").null_count()).collect().row(0)
        report["edits"][edit.name] = {"seeds_reached": int(len(used)), "route_rows": n[0], "unproductive": n[1]}
        print(f"edit {e} {edit.name}: {len(used)} seeds, {n[0]} rows", flush=True)
    report["bag_seed_edit_routes"] = routes_total

    # Products: distinct SMILES in order (the row number is the product id); duckdb sorts and joins on disk, so no
    # step holds every product's SMILES.
    con = duckdb.connect()
    con.execute(f"SET threads={workers}")
    con.execute("SET memory_limit='3GB'")
    con.execute(f"SET temp_directory='{d / 'duckdb.tmp'}'")
    parts, names = str(tmp / "edit_*.parquet"), tmp / "products.smiles.parquet"
    if not names.exists():
        con.execute(f"""COPY (SELECT (row_number() OVER (ORDER BY smiles) - 1)::UINTEGER AS product, smiles
                     FROM (SELECT DISTINCT smiles FROM read_parquet('{parts}') WHERE smiles IS NOT NULL)
                     ORDER BY product) TO '{names}.tmp' (FORMAT parquet)""")
        Path(f"{names}.tmp").rename(names)
    n_products = pq.ParquetFile(names).metadata.num_rows
    _stamp(ident_parts, inputs | {"products": n_products})
    store = IsomerStore.open(unmasked=True)
    db = DATA / "db/structures.parquet"
    for lo in range(0, n_products, PRODUCT_CHUNK):
        part = ident_parts / f"{lo:010d}.parquet"
        if part.exists():
            continue
        chunk = con.execute(f"SELECT product, smiles FROM read_parquet('{names}') WHERE product >= {lo} AND "
                            f"product < {lo + PRODUCT_CHUNK} ORDER BY product").pl()
        got = cached_values(IDENTITY_CACHE, chunk["smiles"].to_list(), _identities,
                            {"ik14": pl.String, "formula": pl.String, "mono": pl.Float64}, workers, chunk=256)
        chunk = chunk.join(got, on="smiles", how="left", maintain_order="left")
        con.register("c", chunk.select("product", "ik14").to_arrow())
        in_db = con.execute(f"SELECT c.product, any_value(d.formula) AS db_formula FROM c JOIN read_parquet('{db}') d "
                            "ON d.ik14 = c.ik14 GROUP BY c.product").pl()
        con.unregister("c")
        chunk = chunk.join(in_db, on="product", how="left", maintain_order="left")
        row = np.full(chunk.height, -1, np.int64)
        known = chunk["db_formula"].is_not_null().to_numpy()
        row[known] = store.rows_by_key(chunk.filter(known)["ik14"].to_list(), chunk.filter(known)["db_formula"].to_list())
        vectors = [_vector(f) if f is not None else None for f in chunk["formula"].to_list()]
        ok = np.array([v is not None for v in vectors])
        group = np.full(chunk.height, -1, np.int64)
        if ok.any():
            group[ok] = store.groups_of(np.stack([v for v in vectors if v is not None]))
        write_part(chunk.select("product", "smiles", "ik14", "mono").with_columns(
            group=pl.Series(group, dtype=pl.Int32), cat_row=pl.Series(row), in_db=pl.Series(known)), part)
        print(f"product identities: {min(lo + PRODUCT_CHUNK, n_products)} of {n_products}", flush=True)

    # Assemble the per-product arrays, one part at a time.
    arrays = {"product_ik14": ("S14", ""), "product_mono": (np.float64, np.nan), "product_group": (np.int32, -1),
              "product_cat_row": (np.int64, -1), "product_in_db": (np.bool_, False)}
    mm = {k: open_memmap(d / f"{k}.npy", "w+", dtype, (n_products,)) for k, (dtype, _) in arrays.items()}
    ends = open_memmap(d / "product_smiles_end.npy", "w+", np.int64, (n_products,))
    base = 0
    with open(d / "product_smiles.u8", "wb") as heap:
        for lo in range(0, n_products, PRODUCT_CHUNK):
            c = pl.read_parquet(ident_parts / f"{lo:010d}.parquet")
            if not (c["product"].to_numpy() == np.arange(lo, lo + c.height)).all():
                raise ValueError(f"product identities part {lo} is not the products {lo}..")
            at = slice(lo, lo + c.height)
            for k, col in (("product_ik14", "ik14"), ("product_mono", "mono"), ("product_group", "group"),
                           ("product_cat_row", "cat_row"), ("product_in_db", "in_db")):
                mm[k][at] = c[col].fill_null(arrays[k][1]).to_numpy().astype(arrays[k][0])
            data, end = _heap(c["smiles"].to_list())
            heap.write(data.tobytes())
            ends[at] = base + end
            base += int(end[-1]) if len(end) else 0
    for a in [*mm.values(), ends]:
        a.flush()
    con.execute(f"""COPY (SELECT r.edit, r.seed, p.product FROM read_parquet('{parts}') r
                 JOIN read_parquet('{names}') p USING (smiles) ORDER BY r.edit, r.seed, p.product)
                 TO '{tmp / "routes.parquet"}' (FORMAT parquet)""")
    # The route table as CSR over (edit, seed): seed s's products under edit e are
    # route_product[off[e * n_seeds + s] : off[e * n_seeds + s + 1]]. Offsets from per-(edit, seed) counts, products
    # copied a record batch at a time: no step holds the table.
    counts = con.execute(f"SELECT edit, seed, count(*) AS n FROM read_parquet('{tmp / 'routes.parquet'}') "
                         "GROUP BY edit, seed").pl()
    flat = counts["edit"].to_numpy().astype(np.int64) * seeds.height + counts["seed"].to_numpy().astype(np.int64)
    off = np.zeros(len(EDITS) * seeds.height + 1, np.int64)
    np.add.at(off, flat + 1, counts["n"].to_numpy())
    np.cumsum(off, out=off)
    np.save(d / "route_off.npy", off)
    n_routes = int(off[-1])
    del counts, flat
    product = open_memmap(d / "route_product.npy", "w+", np.uint32, (n_routes,))
    at = 0
    for batch in pq.ParquetFile(tmp / "routes.parquet").iter_batches(columns=["product"], batch_size=1 << 22):
        product[at:at + batch.num_rows] = batch.column(0).to_numpy()
        at += batch.num_rows
    if at != n_routes:
        raise ValueError(f"routes.parquet holds {at} routes, its counts {n_routes}")
    product.flush()
    del product
    report["c3_seed_exclusions"] = c3_exclusions(out, seeds, workers)
    ik14 = np.load(d / "product_ik14.npy", mmap_mode="r")
    cat = np.load(d / "product_cat_row.npy", mmap_mode="r")
    report |= {"routes": n_routes, "products": n_products,
               "products_without_identity": int((np.asarray(ik14) == b"").sum()),
               "products_in_db": int(np.load(d / "product_in_db.npy", mmap_mode="r").sum()),
               "products_catalogued": int((np.asarray(cat) >= 0).sum())}
    for directory in (tmp, ident_parts, d / "duckdb.tmp"):
        if directory.exists():
            for f in directory.iterdir():
                f.unlink()
            directory.rmdir()
    return report


def c3_exclusions(out: Path, seeds: pl.DataFrame, workers: int) -> int:
    """Eval's C3 simulation (`generate.pipeline.c3_seed_exclusions`): per eval C3 bag, the seeds that exist only
    because its truth is known (its own records under another key, its derivatives by a detach edit), which served
    generation dropped. Written as edits/c3_excluded.parquet (qid, seed)."""
    from casmi.generate.edits import EDITS
    from casmi.generate.pipeline import c3_seed_exclusions

    q = pl.read_parquet(out / "queries.parquet", columns=["qid", "pop", "cls", "mol_id", "mass"]).filter(
        (pl.col("pop") == "eval") & (pl.col("cls") == "C3"))
    truth = q.join(pl.read_parquet(OWNERS, columns=["mol_id", "key", "smiles"]), on="mol_id").select(
        "qid", "key", "smiles")
    seed_mass, mass = seeds["mono"].to_numpy(), q["mass"].to_numpy()
    frames = []
    for e, edit in enumerate(EDITS):
        lo, hi = seed_ranges(seed_mass, mass, edit.mass)
        n = hi - lo
        idx = np.repeat(lo, n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
        frames.append(pl.DataFrame({"qid": np.repeat(q["qid"].to_numpy(), n), "edit": e, "seed": idx}))
    reached = pl.concat(frames).join(seeds.select("seed", "seed_ik14", "seed_smiles"), on="seed")
    gone = c3_seed_exclusions(reached, truth, workers)
    excluded = reached.join(gone, on=["qid", "seed_ik14"]).select("qid", "seed").unique().sort("qid", "seed")
    excluded.write_parquet(out / "edits/c3_excluded.parquet")
    return excluded.height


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


def write_sources(q: pl.DataFrame, out: Path) -> list[tuple[str, pl.DataFrame, dict]]:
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
    test = pl.read_parquet(TEST_C2 / "written.parquet", columns=["qid", "smiles", "sampled", "place", "listed"])
    order = pl.read_parquet(out / "test/queries.parquet", columns=["molecule_id"]).with_row_index("qid")
    rows = (test.join(order, on="qid").select(pl.col("molecule_id").alias("local"), "smiles", "sampled",
                                              pl.col("place").alias("rank"), "listed")
            .join(local.filter(pl.col("pop") == "test"), on="local").drop("pop", "local"))
    sources.append(("test_rehearsal", rows.with_columns(metric_key=pl.lit(None, pl.String), sid=pl.lit(None, pl.Int64)),
                    {"population": "test", "formula_source": "served_top1", "draws": 512, "path": str(TEST_C2),
                     "report": json.loads((TEST_C2 / "report.json").read_text())["written"]}))
    return sources


def build_writes(out: Path, workers: int) -> dict:
    """The served c2's existing writes on every population, one table, joined to the catalogue by metric
    identity (`IsomerStore.matches`: same formula and skeleton, then metric key)."""
    from casmi.aligned.pack import key_ids
    from casmi.e2s.isomers import metric_keys_of
    from casmi.structure.digests import sids

    q = pl.read_parquet(out / "queries.parquet")
    store = IsomerStore.open(unmasked=True)
    frames, found = [], write_sources(q, out)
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


# --- edit truths (stage T) -------------------------------------------------------------------------------------

TRUTH_BAGS = 2_000  # bags per same-formula pairs part
SKELETON_CHUNK = 1_000_000  # products per skeleton part


def same_formula_pairs(r, qids) -> pl.DataFrame:
    """(qid, product): the edit products in each bag's truth formula that its window's seeds reach (any seed: a pair
    is a label lookup, so an eval C3 bag's dropped seeds may stay), products RDKit gives no InChIKey left out. Every
    product that is the truth under the metric is among them: a tautomer keeps its formula."""
    x = r._edits
    qids = np.asarray(qids, np.int64)
    q = r.table[qids]
    n = x.seeds.height
    seed_mass, mass, tgroup = x.seeds["mono"].to_numpy(), q["mass"].to_numpy(), q["tgroup"].to_numpy()
    b_parts, i_parts = [], []
    for e in range(len(x.edit_mass)):
        lo, hi = seed_ranges(seed_mass, mass, x.edit_mass[e])
        start, stop = np.asarray(x.route_off[e * n + lo]), np.asarray(x.route_off[e * n + hi])
        k = stop - start
        b_parts.append(np.repeat(np.arange(len(q)), k))
        i_parts.append(np.repeat(start, k) + (np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k)))
    bag, idx = np.concatenate(b_parts), np.concatenate(i_parts).astype(np.int64)
    order = np.argsort(idx, kind="stable")
    bag = bag[order]
    product, inv = np.unique(np.asarray(x.route_product[idx[order]]).astype(np.int64), return_inverse=True)
    same = (np.asarray(x.product_group[product])[inv] == tgroup[bag]) & (tgroup[bag] >= 0)
    has_key = np.asarray(x.product_ik14[product]) != b""
    same &= has_key[inv]
    return pl.DataFrame({"qid": pl.Series(qids[bag[same]], dtype=pl.UInt32),
                         "product": pl.Series(product[inv[same]], dtype=pl.UInt32)}).unique().sort("qid", "product")


def build_truths(out: Path, workers: int) -> dict:
    """Which edit products are their bag's truth under the metric (`edits/truth_products.parquet`, (qid, product)),
    as served `eval.candidates.label_truth` reads a generated row: the stereo-free tautomer-canonical InChIKey14
    (`casmi.chem.metric_key`) of the product equal to the truth's. Only products of the truth's formula and skeleton
    (stereo-free element graph, `casmi.structure.digests.skeletons`) can be, so only those are canonicalised. Catches
    what the catalogue row misses: a tautomer under another InChIKey14, and the truth's own key where the database
    lacks it (`product_cat_row` -1). Resumable: pairs per bag range, skeletons per product range, each stamped."""
    import duckdb

    from casmi.e2s.isomers import metric_keys_of
    from casmi.roster import Roster
    from casmi.structure.digests import skeletons

    r = Roster(out)
    if "edits/route_off.npy" not in r.manifest["outputs"]:
        raise RuntimeError("the edits stage has not published")
    d = out / "edits"
    inputs = {p: r.manifest["outputs"][p]["sha256"] for p in (
        "edits/route_off.npy", "edits/route_product.npy", "edits/product_group.npy", "queries.parquet")}
    pairs_dir, skel_dir = d / "truths.pairs", d / "truths.skel"
    _stamp(pairs_dir, inputs)
    _stamp(skel_dir, inputs)
    bags = r.table.filter((pl.col("tgroup") >= 0) & pl.col("key").is_not_null())["qid"].to_numpy()
    for lo in range(0, len(bags), TRUTH_BAGS):
        part = pairs_dir / f"{lo:09d}.parquet"
        if not part.exists():
            write_part(same_formula_pairs(r, bags[lo:lo + TRUTH_BAGS]), part)
    con = duckdb.connect()
    con.execute(f"SET threads={workers}")
    con.execute("SET memory_limit='2GB'")
    con.execute(f"SET temp_directory='{d / 'duckdb.tmp'}'")
    pairs = str(pairs_dir / "*.parquet")
    n_pairs = con.execute(f"SELECT count(*) FROM read_parquet('{pairs}')").fetchone()[0]
    products = con.execute(f"SELECT DISTINCT product FROM read_parquet('{pairs}') ORDER BY product").fetchnumpy()[
        "product"].astype(np.int64)
    for lo in range(0, len(products), SKELETON_CHUNK):
        part = skel_dir / f"{lo:010d}.parquet"
        if not part.exists():
            chunk = r.product_smiles(products[lo:lo + SKELETON_CHUNK])
            write_part(chunk.select(pl.col("product").cast(pl.UInt32), skel=pl.Series(
                skeletons(chunk["smiles"].to_list(), workers, extend=False), dtype=pl.UInt64)), part)
            print(f"truth skeletons: {min(lo + SKELETON_CHUNK, len(products))} of {len(products)}", flush=True)
    owners = pl.read_parquet(OWNERS, columns=["mol_id", "smiles"])
    truth = r.table.filter(pl.col("qid").is_in(pl.Series(bags))).select(pl.col("qid").cast(pl.UInt32), "mol_id").join(
        owners, on="mol_id", how="left", maintain_order="left")
    has = truth["smiles"].is_not_null()
    tskel = np.zeros(truth.height, np.uint64)
    tskel[has.to_numpy()] = skeletons(truth["smiles"].filter(has).to_list(), workers, extend=False)
    metric = _truth_metric_keys(r.table.filter(pl.col("qid").is_in(pl.Series(bags))), workers)
    con.register("t", truth.select("qid", true_skel=pl.Series(tskel, dtype=pl.UInt64)).to_arrow())
    near = con.execute(f"""SELECT p.qid, p.product FROM read_parquet('{pairs}') p
                           JOIN read_parquet('{skel_dir / "*.parquet"}') s USING (product)
                           JOIN t USING (qid) WHERE s.skel = t.true_skel AND s.skel <> 0""").pl()
    con.unregister("t")
    uniq = np.unique(near["product"].to_numpy()).astype(np.int64)
    keyed = r.product_smiles(uniq)
    keyed = keyed.with_columns(key=pl.Series(metric_keys_of(keyed["smiles"].to_list(), workers).astype(str)))
    truth_key = pl.DataFrame({"qid": pl.Series(list(metric), dtype=pl.UInt32), "true_key": list(metric.values())})
    hit = (near.join(keyed.select(pl.col("product").cast(pl.UInt32), "key"), on="product")
           .join(truth_key, on="qid").filter((pl.col("key") == pl.col("true_key")) & (pl.col("key") != ""))
           .select("qid", "product").sort("qid", "product"))
    hit.write_parquet(d / "truth_products.parquet")
    # What the catalogue row alone missed: products that are the truth but not its catalogue identity.
    x = r._edits
    cat = np.asarray(x.product_cat_row[hit["product"].to_numpy().astype(np.int64)])
    new = hit.with_columns(cat_row=pl.Series(cat)).join(
        r.table.select(pl.col("qid").cast(pl.UInt32), "pop", "truth_row", "key"), on="qid").filter(
        (pl.col("truth_row") < 0) | (pl.col("cat_row") != pl.col("truth_row")))
    report = {"bags": int(len(bags)), "same_formula_pairs": int(n_pairs), "same_formula_products": int(len(products)),
              "same_skeleton_pairs": near.height, "canonicalised": int(len(uniq)), "truth_pairs": hit.height,
              "truth_bags": hit["qid"].n_unique(), "missed_by_catalogue_row": {
                  "pairs": new.height, "bags": new["qid"].n_unique(),
                  "by_pop": dict(new.group_by("pop").agg(pl.col("qid").n_unique()).select(
                      pl.col("pop").cast(pl.String), "qid").iter_rows())}}
    for directory in (pairs_dir, skel_dir, d / "duckdb.tmp"):
        if directory.exists():
            for f in directory.iterdir():
                f.unlink()
            directory.rmdir()
    return report


# --- provenance (stage P) --------------------------------------------------------------------------------------

PANEL_POPS = ("enveda", "np")
# `origins` bits: what puts an identity among a bag's served candidates. LIBRARY marks an identity the served library
# holds (a catalogue row with a served library scan, or a library-only structure); `origin` names the first origin by
# precedence, "library_only" where the library is the only one.
ORIGIN_CATALOGUE, ORIGIN_EDIT, ORIGIN_WRITE, ORIGIN_LIBRARY = 1, 2, 4, 8
ORIGIN_BITS = {"catalogue": ORIGIN_CATALOGUE, "edit": ORIGIN_EDIT, "write": ORIGIN_WRITE, "library": ORIGIN_LIBRARY}
ORIGINS = ("catalogue", "edit_product", "served_write", "library_only")
CLEAN_EXPOSURE = ("structure", "analogue", "unseen")  # a writer that never trained on the bag's truth's spectra
PROVENANCE_SWEEP = 250  # bags per sweep of the edit products' memory maps
PROVENANCE_BATCH = 50  # bags per row group
PROVENANCE_SCHEMA = {
    "qid": pl.UInt32, "local": pl.String, "cat_row": pl.Int64, "ik14": pl.String, "metric_key": pl.String,
    "sid": pl.Int64, "smiles": pl.String, "group": pl.Int32, "origins": pl.UInt8, "edit_name": pl.String,
    "seed_ik14": pl.String, "n_routes": pl.UInt32, "edit_generator": pl.String, "write_source": pl.String,
    "write_rank": pl.UInt32, "write_logp": pl.Float32, "write_generator": pl.String, "is_truth": pl.Boolean}
EDIT_FIELDS = ("edit_name", "seed_ik14", "n_routes", "edit_generator")
WRITE_FIELDS = ("write_source", "write_rank", "write_logp", "write_generator")


def _ik14(smiles: list[str]) -> list[str | None]:
    """Standard InChIKey14: served generation's and the library-only rule's identity outside the catalogue."""
    from rdkit import Chem

    out = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s) if s else None
        out.append((Chem.MolToInchiKey(mol)[:14] or None) if mol is not None else None)
    return out


def _stored_keys(store: IsomerStore, rows: np.ndarray) -> np.ndarray:
    """The store's stored metric key per row (S14), empty where it stores none: a row sharing formula and skeleton
    with no other row, whose catalogue row alone is its identity."""
    out = np.zeros(len(rows), "S14")
    if len(store.key_rows) == 0:
        return out
    at = np.minimum(np.searchsorted(store.key_rows, rows), len(store.key_rows) - 1)
    hit = store.key_rows[at] == rows
    out[hit] = store.key[at[hit]]
    return out


def bag_provenance(r, qid: int, library: pl.DataFrame, writes: pl.DataFrame | None, generated: pl.DataFrame | None,
                   edits: str | None) -> pl.DataFrame:
    """One panel bag's candidates as serving assembles them, one row per identity, with every origin that puts it
    there (`origins`, ORIGIN_* bits) and the provenance of each. A catalogue identity is its representative row; any
    other is its standard InChIKey14, as served generation and the library-only rule dedupe (a write RDKit gives no
    key, its SMILES). An edit product carries its best route (`generated`, this bag's `Roster.generated_many` rows)
    and `edit_generator` (`edits`, the edits stage's code key); a write the best-ranked write of it and `write_generator`. `library` is
    `Roster.library()` with `ik14` added; `writes` this bag's guard-clean writes (None: none); `edits` None leaves
    the edit columns null. `metric_key`: a library entry's and a write's (an edit product's is not computed).
    `is_truth`: each origin's own label (an edit product's from `Roster.generated_many`, by metric key)."""
    q = r.table.row(qid, named=True)
    store = r.store
    cat = r.catalogue(qid, "window")
    rows = cat.rows.astype(np.int64)
    parts = [pl.DataFrame({
        "cat_row": rows, "ik14": pl.Series(np.asarray(store.ik14[rows]).astype(str), dtype=pl.String),
        "metric_key": pl.Series(_stored_keys(store, rows).astype(str), dtype=pl.String).replace("", None),
        "group": pl.Series(store.group_of(rows), dtype=pl.Int32),
        "origins": pl.Series(np.where(cat.in_library, ORIGIN_CATALOGUE | ORIGIN_LIBRARY, ORIGIN_CATALOGUE),
                             dtype=pl.UInt8),
        "is_truth": pl.Series(cat.is_truth, dtype=pl.Boolean)})]
    held = pl.Series(rows).implode()
    in_held = pl.col("ident_row").is_in(held) & (pl.col("ident_row") >= 0)
    lib = r.library_rows(qid, library)
    if lib.height:
        parts.append(lib.select(
            cat_row=pl.when(in_held).then("ident_row").otherwise(-1), ik14="ik14", metric_key="key", sid="sid",
            smiles="smiles", group="group", origins=pl.lit(ORIGIN_LIBRARY, pl.UInt8),
            is_truth=(pl.col("ident_row") == q["truth_row"]) & (q["truth_row"] >= 0)))
    if edits is not None and generated is not None and generated.height:
        parts.append(generated.select(
            cat_row=pl.when("in_catalogue").then("cat_row").otherwise(-1), ik14="ik14", smiles="smiles",
            group="group", origins=pl.lit(ORIGIN_EDIT, pl.UInt8), edit_name="edit_name", seed_ik14="seed_ik14",
            n_routes=pl.col("n_routes").cast(pl.UInt32), edit_generator=pl.lit(f"edits@{edits}"),
            is_truth="is_truth"))
    if writes is not None and writes.height:
        w = writes.with_columns(ik14=pl.Series(_ik14(writes["smiles"].to_list()), dtype=pl.String))
        parts.append(w.select(
            cat_row=pl.when(in_held).then("ident_row").otherwise(-1), ik14="ik14", metric_key="metric_key",
            sid="sid", smiles="smiles", group="group", origins=pl.lit(ORIGIN_WRITE, pl.UInt8),
            write_source="source", write_rank="rank", write_logp="write_logp", write_generator="generator",
            is_truth="is_truth"))
    full = pl.concat([p.select([pl.col(c).cast(t) if c in p.columns else pl.lit(None, t).alias(c)
                                for c, t in PROVENANCE_SCHEMA.items() if c not in ("qid", "local")])
                      for p in parts])
    ident = (pl.when(pl.col("cat_row") >= 0).then(pl.format("r{}", "cat_row"))
             .when(pl.col("ik14").is_not_null()).then(pl.format("k{}", "ik14"))
             .otherwise(pl.format("s{}", "smiles")))
    # Rows run catalogue, library, edits, writes: a catalogue row's key and group win, a library entry's drawing
    # before an edit product's. Each origin's fields come together from its own (best) row.
    edit_row = pl.col("edit_generator").is_not_null()
    write_row = pl.col("write_generator").is_not_null()
    out = full.filter(pl.col("ik14").is_not_null() | pl.col("smiles").is_not_null() | (pl.col("cat_row") >= 0)).group_by(
        ident.alias("ident"), maintain_order=True).agg(
        pl.col("cat_row").max(), pl.col("ik14").drop_nulls().first(), pl.col("metric_key").drop_nulls().first(),
        pl.col("sid").drop_nulls().first(), pl.col("smiles").drop_nulls().first(), pl.col("group").first(),
        pl.col("origins").bitwise_or(), pl.col("is_truth").any(),
        *[pl.col(c).filter(edit_row).first() for c in EDIT_FIELDS],
        *[pl.col(c).filter(write_row).sort_by(pl.col("write_rank").filter(write_row), nulls_last=True).first()
          for c in WRITE_FIELDS]).drop("ident")
    o = pl.col("origins")
    return out.with_columns(
        qid=pl.lit(qid, pl.UInt32), local=pl.lit(q["local"], pl.String),
        # A catalogue row's structure is the store's: no drawing of another source stands for it.
        smiles=pl.when(pl.col("cat_row") >= 0).then(None).otherwise("smiles"),
        sid=pl.when(pl.col("cat_row") >= 0).then(None).otherwise("sid"),
    ).select(*PROVENANCE_SCHEMA).with_columns(
        origin=pl.when((o & ORIGIN_CATALOGUE) > 0).then(pl.lit("catalogue"))
        .when((o & ORIGIN_EDIT) > 0).then(pl.lit("edit_product"))
        .when((o & ORIGIN_WRITE) > 0).then(pl.lit("served_write"))
        .otherwise(pl.lit("library_only")).cast(pl.Enum(ORIGINS)),
        # Served lists library-only structures and edit products by mass, whether or not the store has their formula.
        in_window=((pl.col("group") >= q["win_lo"]) & (pl.col("group") < q["win_hi"]))
        | ((pl.col("group") < 0) & ((o & (ORIGIN_LIBRARY | ORIGIN_EDIT)) > 0)),
        in_truth_formula=(pl.col("group") == q["tgroup"]) & (q["tgroup"] >= 0))


def panel_writes(r) -> tuple[dict[int, pl.DataFrame], dict[str, dict]]:
    """Every writer's guard-clean writes on the panels, per bag (with `generator`, writer@checkpoint sha), and per
    writer what was dropped: writes on a bag whose exposure is not in `CLEAN_EXPOSURE` (unknown counts as exposed)."""
    kept, dropped = [], {}
    for name, desc in r.writers().items():
        w = r.writes(name).join(r.table.select("qid", "pop"), on="qid").filter(pl.col("pop").is_in(PANEL_POPS))
        clean = pl.col("exposure").cast(pl.String).is_in(CLEAN_EXPOSURE).fill_null(False)
        dropped[name] = {"rows": w.filter(~clean).height, "bags": w.filter(~clean)["qid"].n_unique()}
        kept.append(w.filter(clean).with_columns(generator=pl.lit(f"{name}@{desc['checkpoint']['sha256'][:12]}")))
    writes = pl.concat(kept, how="diagonal_relaxed") if kept else pl.DataFrame()
    return ({k[0]: v for k, v in writes.partition_by("qid", as_dict=True).items()} if writes.height else {}), dropped


def _truth_metric_keys(q: pl.DataFrame, workers: int) -> dict[int, str]:
    """Per bag, its truth's metric key (the corpus key is a standard InChIKey14, which the metric's tautomer rule
    can merge), falling back to the corpus key."""
    from casmi.e2s.isomers import metric_keys_of

    owners = pl.read_parquet(OWNERS, columns=["mol_id", "smiles"])
    t = q.select("qid", "mol_id", "key").join(owners, on="mol_id", how="left", maintain_order="left")
    has = t["smiles"].is_not_null()
    keys = np.full(t.height, "", "U14")
    keys[has.to_numpy()] = metric_keys_of(t["smiles"].filter(has).to_list(), workers).astype(str)
    return {qid: (k or key) for qid, k, key in zip(t["qid"].to_list(), keys.tolist(), t["key"].to_list(), strict=True)}


def build_provenance(out: Path, workers: int) -> dict:
    """Frozen per-candidate provenance for the held panels' bags (`provenance/{enveda,np}.parquet`, one row per
    (bag, identity); `provenance/queries.parquet`, per bag), for a recall@K read by origin. Edit columns are filled
    once the edits stage has published (else null, and the manifest's `complete` is false), under the edits lock so
    no edits run rewrites them mid-read; writes are kept only from a writer whose exposure on the bag is guard-clean
    (`CLEAN_EXPOSURE`): a write of a model that trained on the bag's own scans says nothing about guarded recall.
    `provenance/manifest.json` hashes every input read and every output."""
    import contextlib

    from casmi.roster import Roster

    r = Roster(out)
    published = (out / "stages/edits.json").is_file() and "edits/route_off.npy" in r.manifest["outputs"]
    with locked(out.with_name(f".{out.name}.edits.lock")) if published else contextlib.nullcontext():
        return _build_provenance(r, out, workers, published)


def _build_provenance(r, out: Path, workers: int, published: bool) -> dict:
    edits = json.loads((out / "stages/edits.json").read_text())["edit_cache"].removeprefix("edit_products_") \
        if published else None
    library = r.library()
    library = library.with_columns(ik14=pl.Series(_ik14(library["smiles"].to_list()), dtype=pl.String))
    by_qid, dropped = panel_writes(r)
    writer_inputs = [f"writes/{n}/{f}" for n in r.writers() for f in ("rows.parquet", "exposure.parquet", "writer.json")]
    panels = r.table.filter(pl.col("pop").is_in(PANEL_POPS))
    truth_metric = _truth_metric_keys(panels, workers)
    d = out / "provenance"
    d.mkdir(exist_ok=True)
    report = {"edits": edits, "writes_kept": sum(w.height for w in by_qid.values()),
              "writes_dropped_exposed": dropped, "populations": {}}
    for pop in PANEL_POPS:
        qids = r.queries(pop)["qid"].to_list()
        tmp = d / f"{pop}.parquet.tmp"
        writer, counts = None, []
        try:
            batches = [qids[i:i + PROVENANCE_BATCH] for i in range(0, max(len(qids), 1), PROVENANCE_BATCH)]
            gen = {}
            for i, batch in enumerate(batches):
                if edits is not None and i % (PROVENANCE_SWEEP // PROVENANCE_BATCH) == 0:
                    sweep = qids[i * PROVENANCE_BATCH:i * PROVENANCE_BATCH + PROVENANCE_SWEEP]
                    gen = ({k[0]: v for k, v in r.generated_many(sweep, exclude=0).partition_by(
                        "qid", as_dict=True).items()} if sweep else {})
                part = pl.concat([bag_provenance(r, qid, library, by_qid.get(qid), gen.pop(qid, None), edits)
                                  for qid in batch]
                                 or [bag_provenance_empty()])
                table = part.to_arrow()
                writer = writer or pq.ParquetWriter(tmp, table.schema, compression="zstd")
                writer.write_table(table)
                counts.append(part.group_by("qid").agg(
                    pl.len().alias("n"), *[((pl.col("origins") & b) > 0).sum().alias(n) for n, b in ORIGIN_BITS.items()],
                    *[(pl.col("origin") == n).sum().alias(f"origin_{n}") for n in ORIGINS],
                    pl.col("is_truth").any().alias("truth_present"),
                    pl.col("is_truth").filter(pl.col("origin") == "edit_product").any().alias("truth_new_by_edit"),
                    pl.col("is_truth").filter(pl.col("origin") == "library_only").any().alias("truth_library_only")))
        finally:
            if writer is not None:
                writer.close()
        tmp.rename(d / f"{pop}.parquet")
        c = pl.concat(counts)
        report["populations"][pop] = {
            "bags": len(qids), "rows": int(c["n"].sum()), "rows_by_origin_bit": {n: int(c[n].sum()) for n in ORIGIN_BITS},
            "rows_by_origin": {n: int(c[f"origin_{n}"].sum()) for n in ORIGINS},
            **{k: int(c[k].fill_null(False).sum()) for k in ("truth_present", "truth_new_by_edit", "truth_library_only")}}
    exposure = c2_exposure(panels, out)
    panels.select("qid", "pop", "local", "cls", "lib_other_any", "truth_row", "truth_in_window", "query_mass", "mass",
                  "win_lo", "win_hi", "tgroup").with_columns(
        truth_metric=pl.Series([truth_metric[q] for q in panels["qid"].to_list()], dtype=pl.String)).join(
        exposure, on="qid", how="left", maintain_order="left").write_parquet(d / "queries.parquet")
    edit_inputs = sorted(str(p.relative_to(out)) for p in (out / "edits").glob("*") if p.is_file()) if edits else []
    receipt.write(d / "manifest.json", {
        "edits": edits, "complete": edits is not None, "isomer_build": r.manifest["isomer_build"],
        "inputs": {p: receipt.file_digest(out / p) for p in (
            "queries.parquet", "roles.npy", "library.parquet", *writer_inputs,
            *(["stages/edits.json", *edit_inputs] if edits else []))}
        | {"served_c2": receipt.file_digest(SERVED_C2), "wpack2": receipt.file_digest(WPACK / "build.json"),
           "corpus_structures": receipt.file_digest(OWNERS)},
        "outputs": {p.name: receipt.file_digest(p) for p in sorted(d.glob("*.parquet"))},
        "origin_bits": ORIGIN_BITS, "origins": ORIGINS, "clean_exposure": CLEAN_EXPOSURE, "report": report})
    return report


def bag_provenance_empty() -> pl.DataFrame:
    """An empty frame of `bag_provenance`'s schema (a population with no bags)."""
    return pl.DataFrame(schema=PROVENANCE_SCHEMA).with_columns(
        origin=pl.lit(None, pl.Enum(ORIGINS)), in_window=pl.lit(None, pl.Boolean),
        in_truth_formula=pl.lit(None, pl.Boolean))


def publish(out: Path, stage: str, report: dict, scope: dict) -> None:
    """Record a stage and rewrite the manifest whole."""
    stages = out / "stages"
    stages.mkdir(exist_ok=True)
    receipt.write(stages / f"{stage}.json", report | {"scope": scope, "source": receipt.source_digests()})
    store = IsomerStore.open(unmasked=True)
    inputs = {p: receipt.file_digest(DATA / p) for p in (
        "corpus/spectra_store/meta.parquet", "corpus/structures.parquet", "splits/panel_enveda_ext_frozen.parquet",
        "splits/panel_policy_fresh.parquet", "bench/series-guard/wfsr-tuebingen-v2/manifest.json",
        "splits/train_excluded_mols.npy", "bench/enveda-series/v1/manifest.json", "bench/np-series/v1/manifest.json",
        "eval_lists/v1/build.json", "raw/competition/test.parquet",
        str((SERVING_REFERENCE / "manifest.json").relative_to(DATA)))}
    manifest = {"isomer_build": store.meta["build"], "ppm": PPM, "measured_libs": MEASURED_LIBS,
                "guard": list(CLEAN_SERIES), "embargo": [str(p.relative_to(DATA)) for p in CONFIRMATION], "inputs": inputs, "roles": ROLE_NAMES,
                "stages": sorted(p.stem for p in stages.glob("*.json")),
                "outputs": {str(p.relative_to(out)): receipt.file_digest(p) for p in
                            [*sorted(out.glob("*.parquet")), out / "roles.npy", *sorted((out / "edits").glob("*")),
                             *sorted((out / "provenance").glob("*.parquet")),
                             out / "provenance/manifest.json"]
                            if p.is_file()}}
    receipt.write(out / "manifest.json", manifest)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("core", "writes", "edits", "truths", "provenance"))
    ap.add_argument("--out", type=Path, default=DATA / "roster/v2")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # One run per stage at a time; stages write disjoint files, so writes and edits may run together, and only the
    # manifest's rewrite is serialised across them.
    with locked(out.with_name(f".{out.name}.{args.stage}.lock")), usage.Scope(whole=False, interval=0.5) as scope:
        report = {"core": build_core, "writes": build_writes, "edits": build_edits,
                  "truths": build_truths, "provenance": build_provenance}[args.stage](out, args.workers)
        report["main"] = usage.process()
    with locked(out.with_name(f".{out.name}.lock")):
        publish(out, args.stage, report, scope.report())
    print(json.dumps(report, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
