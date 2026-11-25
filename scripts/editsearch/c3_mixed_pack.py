"""Freeze guarded measured and direct-catalogue parent slots for mixed writer fit."""

from __future__ import annotations

import argparse
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import read_json, require_digest
from casmi.aligned.pack import ROLE_TRAIN
from casmi.chem import ELEMENTS
from casmi.compile_cache import grant
from casmi.denovo.tokens import Vocab
from casmi.e2s.isomers import COCONUT, LOTUS, IsomerStore
from casmi.inverse.annotate import formula_counts
from scripts.editsearch.c3_parent_pmi_inputs import read_ranks
from scripts.editsearch.c3_preference_pack import (
    RAG,
    _encode_drawing,
    analog_sources,
    c3_key_scan_inputs,
    fit_role_counts,
    load_array,
    native_inputs,
    output_path,
    split_fit,
    wpack_scans,
)

FORMAT = "c3-mixed-fit-pack-v2"
WIDTH = 4
MEASURED, DB = 1, 2
ANALOG_ARMS = ("measured", "db", "mixed")
CATALOGUE = Path("tmp/simdata_20261124/pool-v2/manifest.json")
ISOMERS = Path("e2s/isomers")
LIB_META = Path("library/spectra_store/meta.parquet")
SLOT_FIELDS = {"pack_mol": pl.UInt32, "slot": pl.UInt8, "parent": pl.Int32, "metric_key": pl.String}


def copy_guard(data: Path, c3: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Bind complete physical copy closure, including W1 source and C3 held acquisitions."""
    from scripts.omni_np.reclose_v3 import registered_copy_components

    components, w1, _, reserve, reserve_source, used = registered_copy_components(data)
    v3 = data / "tmp/omni_np_v3_20261125/fit"
    parent = read_json(v3 / "manifest.json")
    proof_path = require_digest(v3 / "copy-closure.json", parent["new_acquisition_components"])
    proof = read_json(proof_path)
    expected = {Path(p).resolve(): stamp for p, stamp in proof["inputs"].items()}
    for path in used:
        require_digest(path, expected[path.resolve()])
    signed_roots = require_digest(v3 / "copy-components.npz", proof["components"])
    with np.load(signed_roots, allow_pickle=False) as replay:
        scan = replay["scan"]
        if (scan < 0).any() or (scan >= len(components)).any() or not np.array_equal(components[scan], replay["root"]):
            raise ValueError("Full copy roots differ from the independently sealed fit projection")
    c3_rows = require_digest(c3.with_name("guard_rows.npy"), c3_key_scan_inputs(c3)["guard_rows"])
    q_stamp = read_json(c3)["outputs"]["queries.parquet"]
    q_path = require_digest(c3.with_name("queries.parquet"), {k: q_stamp[k] for k in ("bytes", "sha256")})
    # Only clean-z lives in the corpus prefix. NP500 uses its own spectrum ordinals.
    clean = (pl.scan_parquet(q_path).filter(panel="clean_z").select("spectra")
             .collect()["spectra"].explode(empty_as_null=False).to_numpy())
    protected = np.concatenate([w1["spectrum"].to_numpy(), reserve, reserve_source, load_array(c3_rows), clean])
    if not len(protected) or protected.min() < 0 or protected.max() >= len(components):
        raise ValueError("Held copy roots point outside the full serving library")
    return components, np.unique(components[protected]), {
        "v3_proof": receipt.file_digest(proof_path), "c3_guard_rows": receipt.file_digest(c3_rows),
        "c3_queries": receipt.file_digest(q_path),
        "root_count": len(components), "w1_source_scans": len(w1),
    }


def fit_queries(queries: pl.DataFrame, copies: np.ndarray) -> pl.DataFrame:
    """Keep one signed measured bag per resolved molecular identity."""
    q = (queries.with_columns(n_scans=pl.col("spectra").list.len())
         .sort(["metric_key", "n_scans", "bag_id"], descending=[False, True, False])
         .unique("metric_key", keep="first", maintain_order=True).drop("n_scans"))
    if any(q[col].n_unique() != len(q) for col in ("qid", "mol_id", "pack_mol")):
        raise ValueError("Fit bags reuse a guarded molecular owner")
    return split_fit(q, copies)


def query_rows(queries: pl.DataFrame, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ordered = queries.sort("pack_mol")
    mols = ordered["pack_mol"].to_numpy()
    if (mols >= count).any() or not len(mols) or (mols < 0).any() or len(np.unique(mols)) != len(mols):
        raise ValueError("Fit queries do not address unique guarded writer ordinals")
    role = np.zeros(count, np.uint8)
    role[mols] = 1 + ordered["fit_dev"].to_numpy().astype(np.uint8)
    length = np.zeros(count, np.int64)
    length[mols] = ordered["wpack_rows"].list.len().to_numpy()
    if not np.all(length[mols] == ordered["spectra"].list.len().to_numpy()) or not (length[mols] > 0).all():
        raise ValueError("A fit query lacks its complete set of guarded acquisitions")
    rows = ordered["wpack_rows"].explode(empty_as_null=False).cast(pl.Int64).to_numpy()
    return role, np.r_[0, np.cumsum(length)], rows


def assemble_slots(count: int, measured: pl.DataFrame, catalogue: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Retain archived positions and clear the DB copy of a mixed duplicate."""
    slots = np.full((count, len(ANALOG_ARMS), WIDTH), -1, np.int32)
    kinds = np.zeros(slots.shape, np.uint8)
    for arm, lane, kind, start in ((0, measured, MEASURED, 0), (1, catalogue, DB, 2)):
        if (lane.select("pack_mol", "slot").is_duplicated().any()
                or lane.select("pack_mol", "metric_key").is_duplicated().any()
                or lane.filter((pl.col("pack_mol") >= count) | (pl.col("slot") >= WIDTH)
                               | (pl.col("parent") < 0)).height):
            raise ValueError("A lane contains an invalid slot or repeats a competition key")
        mol, pos, parent = (lane[col].to_numpy() for col in ("pack_mol", "slot", "parent"))
        slots[mol, arm, pos], kinds[mol, arm, pos] = parent, kind
        mixed = lane.filter(pl.col("slot") < 2)
        if kind == DB:
            active_measured = measured.filter(pl.col("slot") < 2).select("pack_mol", "metric_key")
            mixed = mixed.join(active_measured, on=["pack_mol", "metric_key"], how="anti")
        mol, pos, parent = (mixed[col].to_numpy() for col in ("pack_mol", "slot", "parent"))
        slots[mol, 2, start + pos], kinds[mol, 2, start + pos] = parent, kind
    return slots, kinds


def measured_slots(data: Path, pack: Path, bank: Path, native, queries: pl.DataFrame,
                   blocked: pl.Series, selection_roots: np.ndarray, max_tokens: int) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    source = data / RAG / "fit-input/input.json"
    info = read_json(require_digest(source, native.inputs["iso_rag_input"]))
    refs_path = output_path(source, info, "reference_structures.parquet")
    donors_path = output_path(source, info, "donors.parquet")
    ref_meta_path = require_digest(data / LIB_META, info["stores"]["reference_store"]["files"]["meta.parquet"])
    if info["stores"]["query_store"]["files"]["meta.parquet"] != receipt.file_digest(native.meta_path):
        raise ValueError("The Iso-RAG pivot and writer query identify different corpus generations")
    physical_owners = pl.read_parquet(ref_meta_path, columns=["mol_id"])["mol_id"].cast(pl.Int64)
    if len(physical_owners) != len(native.copies) or not physical_owners.head(len(native.meta)).equals(native.meta.cast(pl.Int64)):
        raise ValueError("The writer and Iso-RAG physical rows do not share their registered corpus prefix")
    pool = pl.read_parquet(refs_path).with_columns(pl.col("mol_id").cast(pl.Int64))
    donors = (pl.read_parquet(donors_path).join(queries.select("bag_id", "qid", "pack_mol", "spectra",
                                                              qkey="metric_key"), on="bag_id", validate="m:1")
              .rename({"rank": "slot", "key": "metric_key", "pack_mol": "query_mol"}))
    refs = donors["lib_row"].to_numpy()
    if (any(donors.null_count().row(0)) or (refs < 0).any() or (refs >= len(physical_owners)).any()
            or (donors["slot"] >= WIDTH).any() or donors.select("bag_id", "slot").is_duplicated().any()
            or donors.select("bag_id", "metric_key").is_duplicated().any()
            or not donors["metric_key"].str.contains(r"^[A-Z]{14}$").all()
            or not donors["sim"].is_finite().all()
            or not donors.select(pl.col("spectra").list.contains(pl.col("query_row")).all()).item()):
        raise ValueError("A signed measured rank, key or acquisition cannot be resolved")
    donors = (donors.with_columns(physical_owners.gather(refs))
              .join(pool, on=["mol_id", "metric_key", "formula"], how="left", validate="m:1"))
    if donors["smiles"].null_count():
        raise ValueError("The Iso-RAG reference row addresses another owner, formula or drawing")
    fit = native.fit[np.isin(native.copies[native.fit], selection_roots, invert=True, kind="table")]
    donors = donors.filter(~pl.col("exact_eligible") & (pl.col("metric_key") != pl.col("qkey"))
                           & ~pl.col("metric_key").is_in(blocked.implode())
                           & pl.col("lib_row").is_in(pl.Series(fit).implode())
                           & ~pl.col("mol_id").is_in(pl.Series(native.blocked_owners).implode()))
    owners = (pl.scan_parquet(native.mols).with_row_index("pack_mol").select("pack_mol", "mol_id", "train", "canonical", "formula")
              .filter(pl.col("train") & pl.col("canonical")).collect().with_columns(pl.col("mol_id").cast(pl.Int64))
              .join(native.atlas.select(pl.col("mol_id").cast(pl.Int64), "metric_key"), on="mol_id", validate="1:1"))
    donors = donors.join(owners, on=["mol_id", "metric_key", "formula"], validate="m:1").drop("train", "canonical")
    ordinal = donors["pack_mol"].to_numpy()
    clean, sizes = (load_array(bank / f"{name}.npy") for name in ("clean_lib", "m_canon_len"))
    if len(clean) != len(sizes) or (ordinal >= len(clean)).any():
        raise ValueError("The measured carrier bank addresses another writer owner table")
    donors = donors.filter(pl.Series(clean[ordinal] & (sizes[ordinal] > 0) & (sizes[ordinal] <= max_tokens)))
    scans = (wpack_scans(pack, native.roles, "pack_mol", donors["pack_mol"].unique())
             .filter((pl.col("role") & ROLE_TRAIN) != 0)
             .join(owners.select("pack_mol", "mol_id"), on="pack_mol", validate="m:1"))
    rows = scans["spectra"].to_numpy()
    if ((rows < 0).any() or (rows >= len(native.meta)).any()
            or not np.array_equal(native.meta.gather(rows), scans["mol_id"])):
        raise ValueError("A carrier spectrum addresses another physical writer owner")
    checked = (scans.with_columns(within_fit=pl.Series(np.isin(rows, fit, kind="table")), root=pl.Series(native.copies[rows]))
               .group_by("pack_mol").agg(pl.col("within_fit").all(), pl.col("root").unique()))
    active = donors.join(checked.filter("within_fit"), on="pack_mol", validate="m:1")
    eligible = []
    for acquisitions, carrier_roots, ref in active.select("spectra", "root", "lib_row").iter_rows():
        query_roots = set(native.copies[acquisitions])
        eligible.append(query_roots.isdisjoint(carrier_roots) and native.copies[ref] not in query_roots)
    active = active.filter(pl.Series(eligible, dtype=pl.Boolean))
    # Materialize selected carrier contributors for the guard audit. Similarity and physical IDs stay off the model inputs.
    scans = scans.join(active.select("pack_mol").unique(), on="pack_mol", how="semi").sort("pack_mol", "pack_row")
    active = active.select("qid", pl.col("query_mol").alias("pack_mol"), pl.col("slot").cast(pl.UInt8),
                           pl.col("pack_mol").cast(pl.Int32).alias("parent"), "metric_key", "formula", "smiles",
                           "mol_id", "query_row", "lib_row", "sim").sort("qid", "slot")
    return active, scans, {"receipt": receipt.file_digest(source), "donors": receipt.file_digest(donors_path),
                           "reference_structures": receipt.file_digest(refs_path),
                           "reference_meta": receipt.file_digest(ref_meta_path)}


def frozen_catalogue_lane(pool: pl.DataFrame, queries: pl.DataFrame, blocked: pl.Series) -> pl.DataFrame:
    """Freeze ranks by physical catalogue order, then withhold guarded and self identities."""
    keys = queries.select("qid", "pack_mol", "formula", qkey="metric_key")
    frozen = (pool.join(keys.select("formula").unique(), on="formula", how="semi").sort("formula", "isomer_row")
              .group_by("formula", maintain_order=True).head(WIDTH)
              .with_columns(slot=pl.int_range(pl.len(), dtype=pl.UInt8).over("formula")))
    return (keys.join(frozen, on="formula", validate="m:m")
            .filter((pl.col("metric_key") != pl.col("qkey")) & ~pl.col("metric_key").is_in(blocked.implode()))
            .drop("qkey").sort("qid", "slot"))


def native_pmi_lane(pool: pl.DataFrame, queries: pl.DataFrame, blocked: pl.Series,
                    ranks: pl.DataFrame) -> pl.DataFrame:
    """Join an admitted rank onto the same direct physical catalogue as the control."""
    fields = ["isomer_row", "formula", "metric_key", "smiles"]
    matched = (ranks.join(queries.select("qid", "pack_mol", "formula", qkey="metric_key"),
                          on=["qid", "formula"], validate="m:1")
               .join(pool, on=fields, validate="m:1"))
    if (len(matched) != len(ranks) or (matched["slot"] >= WIDTH).any()
            or matched.select("qid", "slot").is_duplicated().any()
            or matched.select("qid", "metric_key").is_duplicated().any()
            or (matched["metric_key"] == matched["qkey"]).any()
            or matched["metric_key"].is_in(blocked.implode()).any()):
        raise ValueError("a native PMI parent crosses the query, catalogue or exact-key guard")
    return matched.drop("qkey").sort("qid", "slot")


def catalogue_slots(data: Path, guard: dict, queries: pl.DataFrame, blocked: pl.Series,
                    vocab: Vocab, max_tokens: int, workers: int, *, ranks: pl.DataFrame | None = None) -> tuple[pl.DataFrame, dict, dict]:
    source = data / CATALOGUE
    signed = read_json(source)
    if signed["format"] != 2 or signed["inputs"]["guard"] != guard:
        raise ValueError("The catalogue admission proof uses a different joint fit guard")
    path = output_path(source, signed, "np-catalogue.parquet")
    pool = pl.read_parquet(path, columns=["isomer_row", "formula", "metric_key", "smiles", "flags"])
    lane = frozen_catalogue_lane(pool, queries, blocked) if ranks is None else native_pmi_lane(pool, queries, blocked, ranks)
    physical = lane.select(pool.columns).unique().sort("isomer_row")
    store = IsomerStore.open(data / ISOMERS, unmasked=True)
    rows = physical["isomer_row"].to_numpy().astype(np.int64)
    if (store.meta["build"] != signed["catalogue"] or (rows < 0).any() or (rows >= len(store)).any()
            or not np.all(store.ident[rows] == rows) or not np.array_equal(store.flags[rows], physical["flags"])
            or not np.all((store.flags[rows] & (COCONUT | LOTUS)) != 0)
            or not np.array_equal(store.smiles(rows), physical["smiles"])
            or not np.array_equal(store.group_formula[store.group_of(rows)], formula_counts(physical["formula"].to_list()))
            or not physical["metric_key"].str.contains(r"^[A-Z]{14}$").all()):
        raise ValueError("A signed DB slot addresses a different physical source row, drawing or formula")
    encode = partial(_encode_drawing, vocab=vocab, max_len=max_tokens)
    drawings = physical["smiles"]
    if workers > 1 and len(drawings) >= 256:
        with get_context("forkserver").Pool(workers) as pool_workers:
            encoded = list(pool_workers.imap(encode, drawings, chunksize=128))
    else:
        encoded = list(map(encode, drawings))
    physical = (physical.with_row_index("token_row")
                .with_columns(pl.Series("graph_formula", [formula for _, formula, _ in encoded], dtype=pl.String))
                .filter(pl.col("formula") == pl.col("graph_formula")).with_row_index("parent"))
    sequences = [encoded[i][2] for i in physical["token_row"]]
    if any(seq.max() > np.iinfo(np.uint8).max for seq in sequences):
        raise ValueError("Catalogue tokens exceed the guarded writer spelling byte representation")
    arrays = {"db_off": np.r_[0, np.cumsum([len(seq) for seq in sequences], dtype=np.int64)],
              "db_tok": np.concatenate(sequences).astype(np.uint8) if sequences else np.empty(0, np.uint8),
              "db_formula": formula_counts(physical["formula"].to_list()).reshape(-1, len(ELEMENTS)),
              "db_catalogue_row": physical["isomer_row"].to_numpy().astype(np.int64)}
    lane = (lane.join(physical.select("isomer_row", pl.col("parent").cast(pl.Int32)), on="isomer_row", validate="m:1")
            .drop("flags").sort("qid", "slot"))
    return lane, arrays, {"receipt": receipt.file_digest(source), "physical_rows": receipt.file_digest(path),
                          "isomer_store": receipt.file_digest(store.path / "meta.json"), "scope": "COCONUT/LOTUS guarded representatives"}


def stage(data: Path, pack: Path, c3: Path, analog: Path, out: Path, db_source: str,
          max_scans: int, max_tokens: int, workers: int, rank_archive: Path | None = None) -> dict:
    if db_source not in ("catalogue-order", "pmi") or (db_source == "pmi") != (rank_archive is not None):
        raise ValueError("PMI requires a signed, owner-disjoint out-of-fold score archive over guarded physical catalogue rows")
    guard_path = pack / "fit_guard.json"
    cohort = read_json(guard_path)["cohort_sha256"]
    vocab_file = pack / "vocab.json"
    vocab = Vocab(tuple(read_json(vocab_file)["tokens"]))
    native = native_inputs(data, pack, c3, guard_path, max_scans)
    native.copies, held_roots, copy_binding = copy_guard(data, c3)
    eligible = ~np.isin(native.copies, held_roots, kind="table")
    native.fit = native.fit[eligible[native.fit]]
    before_outer_copy_guard = len(native.queries)
    native.queries = native.queries.filter(pl.Series([eligible[rows].all() for rows in native.queries["spectra"]]))
    outer_copies = before_outer_copy_guard - len(native.queries)
    bank, analog_binding = analog_sources(analog, pack, native.inputs, cohort)
    queries = fit_queries(native.queries, native.copies)
    dev_keys = queries.filter("fit_dev")["metric_key"]
    blocked = pl.concat([native.blocked, dev_keys]).unique()
    dev_owners = native.atlas.filter(pl.col("metric_key").is_in(dev_keys.implode()))["mol_id"]
    dev_rows = np.flatnonzero(native.meta.is_in(dev_owners.implode()))
    selection_roots = np.unique(native.copies[dev_rows])
    before_selection_guard = len(queries)
    overlap = np.isin(native.copies, selection_roots, kind="table")
    queries = queries.filter(pl.Series([dev or not overlap[rows].any() for dev, rows in
                                       queries.select("fit_dev", "spectra").iter_rows()]))
    counts = fit_role_counts(queries) | {"fit_bags_withheld_for_outer_copies": outer_copies,
                                         "fit_bags_withheld_for_selection_owner_copies": before_selection_guard - len(queries)}
    measured, scans, measured_binding = measured_slots(data, pack, bank, native, queries, blocked, selection_roots, max_tokens)
    ranks, pmi = (read_ranks(rank_archive, c3.with_name("manifest.json"), "fit", queries)
                  if rank_archive is not None else (None, None))
    db, arrays, db_binding = catalogue_slots(data, native.inputs["joint_guard"], queries, blocked,
                                             vocab, max_tokens, workers, ranks=ranks)
    if pmi is not None:
        db_binding["pmi"] = pmi
    n_mols = len(load_array(pack / "m_formula.npy"))
    role, off, rows = query_rows(queries, n_mols)
    slots, kinds = assemble_slots(n_mols, measured.select(*SLOT_FIELDS), db.select(*SLOT_FIELDS))
    arrays |= {"slots": slots, "slot_kind": kinds, "role": role, "query_scan_off": off, "query_scan_rows": rows}
    for name, array in arrays.items():
        np.save(out / f"{name}.npy", array, allow_pickle=False)
    for name, table in (("queries", queries), ("measured", measured), ("measured_scans", scans), ("catalogue", db)):
        table.write_parquet(out / f"{name}.parquet")
    counts.update(measured_slots=len(measured), db_slots=len(db), selection_keys=len(dev_keys),
                  selection_copy_components=len(selection_roots), distinct_db_rows=len(arrays["db_catalogue_row"]),
                  query_scans=len(rows), measured_carrier_scans=len(scans),
                  counts_by_role={str(r): dict(zip(ANALOG_ARMS, (kinds[role == r] != 0).sum(axis=(0, 2)).tolist(), strict=True))
                                  for r in (1, 2)},
                  covered_by_role={str(r): dict(zip(ANALOG_ARMS, (kinds[role == r] != 0).any(axis=2).sum(axis=0).tolist(),
                                                   strict=True)) for r in (1, 2)})
    return {"format": FORMAT, "config": {"scope": "fit-selection", "db_source": db_source,
             "writer_pack_cohort_sha256": cohort, "max_scans": max_scans, "max_parent_tokens": max_tokens,
             "measured_source": "signed Iso-RAG fit pivot ranks + guarded writer carrier consensus", "arms": list(ANALOG_ARMS),
              "width": WIDTH, "roles": {"fit": 1, "selection": 2},
             "catalogue_rank": ("fresh measured writer PMI, physical row tie break" if pmi is not None
                                else "physical IsomerStore row ascending")},
            "inputs": native.inputs | {"c3": receipt.file_digest(c3), "fit_guard": receipt.file_digest(guard_path),
                       "analog_source": analog_binding, "copy_closure": copy_binding, "pack_molecules": receipt.file_digest(native.mols),
                       "pack_spectra": receipt.file_digest(native.scans), "roles": receipt.file_digest(native.roles_file),
                       "vocab": receipt.file_digest(vocab_file), "measured": measured_binding, "db": db_binding},
            "outputs": {path.name: receipt.file_digest(path) for path in sorted(out.iterdir())},
            "counts": counts, "sources": receipt.source_digests() | {"c3_preference_pack.py":
                receipt.file_digest(Path(__file__).with_name("c3_preference_pack.py"))["sha256"]}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "pack", "c3", "analog", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--db-source", choices=("catalogue-order", "pmi"), required=True)
    parser.add_argument("--rank-archive", type=Path)
    parser.add_argument("--max-scans", type=int, default=9)
    parser.add_argument("--max-parent-tokens", type=int, default=128)
    args = parser.parse_args()
    if args.max_scans < 1 or not 1 <= args.max_parent_tokens <= 128:
        parser.error("invalid lossless query or parent capacity")
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as resources, TemporaryDirectory(dir=args.out.parent, prefix=f".{args.out.name}-") as temp:
        tmp = Path(temp)
        meta = stage(args.data.resolve(), args.pack.resolve(), args.c3, args.analog, tmp, args.db_source,
                     args.max_scans, args.max_parent_tokens, min(8, grant()), args.rank_archive)
        receipt.write(tmp / "meta.json", meta | {"usage": resources.report()})
        tmp.rename(args.out)
    print(meta["counts"])


if __name__ == "__main__":
    main()
