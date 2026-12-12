"""Select live Stage 3 reference slots from the incumbent hybrid-entropy search."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.data.library import STORE_FILES
from casmi.isoformer.library_copy import quarantine_donors
from casmi.omni.startup import file_identity
from casmi.spectra import LIB_ALIASES, SpectrumStore

LIVE_LIBRARY_FORMAT = "casmi.isoformer.live-frozen-corpus.v1"
DONOR_WIDTH = 4
MAX_DONOR_WIDTH = 25


def live_donor_width(binding: dict) -> int:
    width = binding.get("live_donor_width", DONOR_WIDTH)
    if type(width) is not int or not DONOR_WIDTH <= width <= MAX_DONOR_WIDTH:
        raise ValueError("live library donor width must be an integer from 4 to 25")
    if width > DONOR_WIDTH and not binding.get("requires_library"):
        raise ValueError("wide live donors require a library-enabled release")
    return width

PRECURSOR_DA = 0.02


def expand_exclusions_via_structures(
    structures: pl.DataFrame | None,
    *,
    exclude_keys: set[str] | frozenset[str] | None = None,
    per_qid_exclude_keys: Mapping[int, set[str] | frozenset[str]] | None = None,
) -> tuple[set[str], dict[int, set[str]], set[int], dict[int, set[int]]]:
    """Expand raw global and per-query exclusion keys through reference owners' canonical keys & `train_ik14s`.

    If ANY key belonging to a reference owner (canonical `metric_key`/`key`, `ik14`, or any entry
    in `train_ik14s`) intersects the global or per-query exclusion set, that owner's canonical key
    AND `mol_id` are added to the expanded exclusion masks so raw tautomer keys (e.g. an enol
    `ik14` listed in `train_ik14s`) NEVER leak past canonical keto `metric_key` matching.
    """
    raw_g_keys: frozenset[str] = frozenset(
        str(k).strip()[:14] for k in (exclude_keys or ()) if k and str(k).strip()
    )
    raw_pq_keys: dict[int, frozenset[str]] = {}
    if per_qid_exclude_keys:
        for q, ks in per_qid_exclude_keys.items():
            norm = frozenset(str(k).strip()[:14] for k in ks if k and str(k).strip())
            if norm:
                raw_pq_keys[int(q)] = norm

    exp_g_keys: set[str] = set(raw_g_keys)
    exp_pq_keys: dict[int, set[str]] = {q: set(ks) for q, ks in raw_pq_keys.items()}
    exp_g_mols: set[int] = set()
    exp_pq_mols: dict[int, set[int]] = {}

    all_raw: set[str] = set(raw_g_keys)
    key_to_qids: dict[str, list[int]] = {}
    for q, ks in raw_pq_keys.items():
        all_raw.update(ks)
        for k in ks:
            key_to_qids.setdefault(k, []).append(q)
    raw_key_to_qids: dict[str, tuple[int, ...]] = {k: tuple(qs) for k, qs in key_to_qids.items()}

    if structures is None or structures.is_empty() or not all_raw:
        return exp_g_keys, exp_pq_keys, exp_g_mols, exp_pq_mols

    cols = set(structures.columns)
    canon_col = "metric_key" if "metric_key" in cols else ("key" if "key" in cols else None)
    has_mol_id = "mol_id" in cols
    has_ik14 = "ik14" in cols
    has_train_ik14s = "train_ik14s" in cols
    if canon_col is None and not has_mol_id:
        return exp_g_keys, exp_pq_keys, exp_g_mols, exp_pq_mols

    mid_expr = pl.col("mol_id").cast(pl.Int64).alias("__mid") if has_mol_id else pl.lit(None, dtype=pl.Int64).alias("__mid")
    ck_expr = (
        pl.col(canon_col).cast(pl.String).str.strip_chars().str.slice(0, 14).alias("__ck")
        if canon_col is not None
        else pl.lit(None, dtype=pl.String).alias("__ck")
    )
    raw_imploded = pl.Series(sorted(all_raw), dtype=pl.String).implode()

    match_parts: list[pl.DataFrame] = []
    if canon_col is not None:
        part = (
            structures.select(mid_expr, ck_expr)
            .filter(pl.col("__ck").is_not_null() & pl.col("__ck").is_in(raw_imploded))
            .with_columns(pl.col("__ck").alias("__ak"))
        )
        if not part.is_empty():
            match_parts.append(part)
    if has_ik14:
        part = (
            structures.select(
                mid_expr,
                ck_expr,
                pl.col("ik14").cast(pl.String).str.strip_chars().str.slice(0, 14).alias("__ak"),
            )
            .filter(pl.col("__ak").is_not_null() & pl.col("__ak").is_in(raw_imploded))
        )
        if not part.is_empty():
            match_parts.append(part)
    if has_train_ik14s:
        tik_dtype = structures.schema["train_ik14s"]
        if isinstance(tik_dtype, pl.List):
            part = (
                structures.select(mid_expr, ck_expr, "train_ik14s")
                .explode("train_ik14s", empty_as_null=False)
                .filter(pl.col("train_ik14s").is_not_null())
                .with_columns(
                    pl.col("train_ik14s").cast(pl.String).str.strip_chars().str.slice(0, 14).alias("__ak")
                )
                .filter(pl.col("__ak").is_in(raw_imploded))
                .select("__mid", "__ck", "__ak")
            )
        else:
            part = (
                structures.select(
                    mid_expr,
                    ck_expr,
                    pl.col("train_ik14s").cast(pl.String).str.strip_chars().str.slice(0, 14).alias("__ak"),
                )
                .filter(pl.col("__ak").is_not_null() & pl.col("__ak").is_in(raw_imploded))
            )
        if not part.is_empty():
            match_parts.append(part)

    if not match_parts:
        return exp_g_keys, exp_pq_keys, exp_g_mols, exp_pq_mols

    matched = pl.concat(match_parts, how="vertical").unique()
    for mid, ck, ak in matched.iter_rows():
        if ak is None:
            continue
        ak_s = str(ak)
        if ak_s in raw_g_keys:
            if ck:
                exp_g_keys.add(str(ck))
            if mid is not None:
                exp_g_mols.add(int(mid))
        qids = raw_key_to_qids.get(ak_s)
        if qids:
            for q in qids:
                if ck:
                    exp_pq_keys.setdefault(q, set()).add(str(ck))
                if mid is not None:
                    exp_pq_mols.setdefault(q, set()).add(int(mid))

    return exp_g_keys, exp_pq_keys, exp_g_mols, exp_pq_mols


def _live_queries(rows: pl.DataFrame, query_store: SpectrumStore) -> pl.DataFrame:
    queries = rows.select(pl.col("qid").cast(pl.Int64), pl.col("spectra").cast(pl.List(pl.Int64)))
    scans = queries["spectra"].explode(empty_as_null=False)
    if (queries["qid"].null_count() or queries["qid"].is_duplicated().any()
            or queries["spectra"].null_count() or scans.null_count()
            or queries["spectra"].list.eval(pl.element().is_duplicated()).list.any().any()
            or (len(scans) and (scans.min() < 0 or scans.max() >= len(query_store)))):
        raise ValueError("live query roster must address distinct physical spectra within each bag")
    return queries


def _same_ion(donors: pl.DataFrame, query_store: SpectrumStore, library: SpectrumStore) -> np.ndarray:
    """Authorize the exact-key feature only for a same-ion acquisition from another collection."""
    eligible = np.zeros(donors.height, dtype=bool)
    qnames = np.asarray(query_store.adducts.names)
    rnames = np.asarray(library.adducts.names)
    query_lib = np.asarray(query_store.meta["lib"].replace(LIB_ALIASES))
    reference_lib = library.meta["lib"].gather(donors["lib_row"]).replace(LIB_ALIASES).to_numpy()
    for group in donors.with_row_index("_donor").partition_by("qid"):
        query = np.asarray(group["spectra"][0], dtype=np.int64)
        ref = group["lib_row"].to_numpy()
        qad, rad = query_store.adduct_id[query], library.adduct_id[ref]
        good = qad >= 0
        query, qad = query[good], qad[good]
        same_adduct = qnames[qad, None] == rnames[rad][None, :]
        same_precursor = np.abs(query_store.precursor_mz[query, None] - library.precursor_mz[ref]) <= PRECURSOR_DA
        ix = group["_donor"].to_numpy()
        qlib, rlib = query_lib[query, None], reference_lib[ix]
        independent = (qlib != rlib) & (qlib != None) & (rlib != None)  # noqa: E711
        eligible[ix] = (same_adduct & same_precursor & independent).any(0)
    return eligible


def live_donors(
    active: pl.DataFrame,
    searched: pl.DataFrame,
    hits: pl.DataFrame,
    query_store: SpectrumStore,
    library: SpectrumStore,
    structures: pl.DataFrame,
    *,
    donor_width: int = DONOR_WIDTH,
    quarantine: bool = True,
    c1_confirmed_keys: set[tuple[int, str]] | None = None,
    require_c1_gate: bool = False,
    exclude_keys: set[str] | frozenset[str] | None = None,
    per_qid_exclude_keys: Mapping[int, set[str] | frozenset[str]] | None = None,
) -> tuple[pl.DataFrame, dict]:
    """Copy-quarantine the prospective donor rows before making any Iso-RAG slots.

    The entire hidden store participates in the veto, including queries without
    nominees. The hybrid search and the veto see no candidate drawings or labels.
    """
    from casmi.omni.serve import readable_queries

    live_donor_width({"live_donor_width": donor_width, "requires_library": True})
    active, searched = (_live_queries(frame, query_store) for frame in (active, searched))
    readable = readable_queries(searched, query_store, pl.Int64).select("qid", "spectra")
    selected = active.join(readable.rename({"spectra": "searched"}), on="qid", how="left", validate="1:1")
    if selected.filter(pl.col("searched").is_null() | (pl.col("spectra").list.len() == 0)
                       | (pl.col("spectra").list.sort() != pl.col("searched").list.sort())).height:
        raise ValueError("live counted scans are absent from the hybrid search roster")

    hits = hits.select(pl.col("qid", "mol_id", "lib_row").cast(pl.Int64), pl.col("sim").cast(pl.Float64))
    if (hits.select("qid", "mol_id").is_duplicated().any() or any(hits.null_count().row(0))
            or hits.join(searched.select("qid"), on="qid", how="anti").height):
        raise ValueError("live hybrid ledger repeats or misbinds a query and public owner")
    physical = hits["lib_row"].to_numpy()
    if (len(physical) and (physical.min() < 0 or physical.max() >= len(library))
            or not np.array_equal(library.mol_id[physical], hits["mol_id"].to_numpy())
            or not hits["sim"].is_finite().all() or (hits["sim"] <= 0).any()):
        raise ValueError("live hybrid ledger has an invalid physical donor or spectral score")
    if query_store.path.resolve() == library.path.resolve():
        raise ValueError("live queries must use an acquisition store separate from public donors")
    proposed = np.unique(physical)
    veto = (
        quarantine_donors(query_store, library, np.arange(len(query_store), dtype=np.int64), proposed)
        if quarantine
        else np.zeros(0, dtype=np.int64)
    )
    candidate = (
        hits.filter(~pl.col("lib_row").is_in(pl.Series(veto, dtype=pl.Int64).implode())) if len(veto) else hits
    ).join(active, on="qid", how="inner", validate="m:1")
    raw_rows = candidate["lib_row"].to_numpy()
    valid = library.high_res[raw_rows] & (library.adduct_id[raw_rows] >= 0)
    valid &= np.isfinite(library.precursor_mz[raw_rows]) & (library.precursor_mz[raw_rows] > 0)
    key_col = "metric_key" if "metric_key" in structures.columns else "key"
    owners = structures.select(pl.col("mol_id").cast(pl.Int64), "formula", pl.col(key_col).alias("key"))
    eligible_donors = (
        candidate.filter(pl.Series(valid))
        .join(owners, on="mol_id", how="left", validate="m:1")
        .filter((pl.col("key").str.len_bytes() == 14) & (pl.col("formula").str.len_bytes() > 0))
    )
    # Expand raw global + per-query exclusion sets through reference owners' canonical keys & `train_ik14s`,
    # then filter strictly BEFORE RAG donor ranking & selection!
    n_excluded_donors = 0
    if (exclude_keys or per_qid_exclude_keys) and not eligible_donors.is_empty():
        exp_g_keys, exp_pq_keys, exp_g_mols, exp_pq_mols = expand_exclusions_via_structures(
            structures,
            exclude_keys=exclude_keys,
            per_qid_exclude_keys=per_qid_exclude_keys,
        )
        if exp_g_keys or exp_g_mols:
            n_prev = eligible_donors.height
            mask = pl.lit(True)
            if exp_g_keys:
                mask = mask & ~pl.col("key").str.slice(0, 14).is_in(
                    pl.Series(sorted(exp_g_keys), dtype=pl.String).implode()
                )
            if exp_g_mols:
                mask = mask & ~pl.col("mol_id").cast(pl.Int64).is_in(
                    pl.Series(sorted(exp_g_mols), dtype=pl.Int64).implode()
                )
            eligible_donors = eligible_donors.filter(mask)
            n_excluded_donors += n_prev - eligible_donors.height
        if exp_pq_keys and not eligible_donors.is_empty():
            pq_rows = [(int(q), k) for q, ks in exp_pq_keys.items() for k in ks if k]
            if pq_rows:
                pq_df = pl.DataFrame(
                    pq_rows,
                    schema={"__pq_qid": pl.Int64, "__pq_key": pl.String},
                    orient="row",
                ).unique()
                n_prev = eligible_donors.height
                eligible_donors = (
                    eligible_donors.with_columns(
                        pl.col("qid").cast(pl.Int64).alias("__pq_qid"),
                        pl.col("key").str.slice(0, 14).alias("__pq_key"),
                    )
                    .join(pq_df, on=["__pq_qid", "__pq_key"], how="anti")
                    .drop("__pq_qid", "__pq_key")
                )
                n_excluded_donors += n_prev - eligible_donors.height
        if exp_pq_mols and not eligible_donors.is_empty():
            pq_mol_rows = [(int(q), int(m)) for q, ms in exp_pq_mols.items() for m in ms]
            if pq_mol_rows:
                pq_mdf = pl.DataFrame(
                    pq_mol_rows,
                    schema={"__pq_qid": pl.Int64, "__pq_mid": pl.Int64},
                    orient="row",
                ).unique()
                n_prev = eligible_donors.height
                eligible_donors = (
                    eligible_donors.with_columns(
                        pl.col("qid").cast(pl.Int64).alias("__pq_qid"),
                        pl.col("mol_id").cast(pl.Int64).alias("__pq_mid"),
                    )
                    .join(pq_mdf, on=["__pq_qid", "__pq_mid"], how="anti")
                    .drop("__pq_qid", "__pq_mid")
                )
                n_excluded_donors += n_prev - eligible_donors.height

    ranked = (
        eligible_donors.sort("qid", "sim", "lib_row", descending=[False, True, False])
        .unique(["qid", "key"], keep="first", maintain_order=True)
        .group_by("qid", maintain_order=True)
        .head(donor_width)
        .with_columns(rank=pl.col("lib_row").cum_count().over("qid") - 1)
    )
    aligned = ranked["rank"] < DONOR_WIDTH
    exact = np.zeros(ranked.height, dtype=bool)
    exact[aligned.to_numpy()] = _same_ion(ranked.filter(aligned), query_store, library)
    raw_exact_count = int(exact.sum())
    if require_c1_gate and c1_confirmed_keys is None:
        # Fail closed when C1 exact-donor gating is required but no confirmation set was supplied.
        c1_confirmed_keys = set()
    c1_rejected_unconfirmed = 0
    if c1_confirmed_keys is not None and raw_exact_count > 0:
        # Permanently eliminate unconfirmed same-formula library decoys (e.g. Kaggle `enveda-np-examples`
        # vs `enveda-180` proxy-lib flood): authorize `exact_eligible` ONLY for C1-confirmed matches!
        qids_arr = ranked["qid"].to_numpy()
        keys_list = ranked["key"].to_list()
        for idx_i in np.flatnonzero(exact):
            if (int(qids_arr[idx_i]), str(keys_list[idx_i])) not in c1_confirmed_keys:
                exact[idx_i] = False
                c1_rejected_unconfirmed += 1
    donors = ranked.with_columns(exact_eligible=pl.Series(exact)).select(
        bag_id="qid", lib_row="lib_row", key="key", formula="formula", rank="rank",
        exact_eligible="exact_eligible", sim="sim",
    )
    return donors, {
        "format": LIVE_LIBRARY_FORMAT, "queried_scans": len(query_store),
        "prospective_rows": len(proposed), "vetoed_rows": len(veto),
        "excluded_donor_rows": n_excluded_donors,
        "donor_width": donor_width, "peak_width": DONOR_WIDTH,
        "tail_slots": int((~aligned).sum()), "tail_bags": donors.filter(~aligned)["bag_id"].n_unique(),
        "donor_slots": donors.height, "donor_bags": donors["bag_id"].n_unique(),
        "exact_eligible_slots": int(donors["exact_eligible"].sum()),
        "exact_eligible_raw_same_ion": raw_exact_count,
        "exact_eligible_rejected_unconfirmed": c1_rejected_unconfirmed,
        "exact_eligible_c1_gated": c1_confirmed_keys is not None,
    }



def hybrid_binding(query: Path, reference: Path, hits: Path, queries: Path) -> dict:
    """Identify the two mounted physical generations and the exact search outputs."""
    return {
        "format": LIVE_LIBRARY_FORMAT,
        "query": {name: file_identity(query / name) for name in STORE_FILES},
        "reference": {name: file_identity(reference / name) for name in STORE_FILES},
        "hits": receipt.file_digest(hits),
        "queries": receipt.file_digest(queries),
    }


def _counted_projection(query: SpectrumStore, counted: Path | None) -> SpectrumStore:
    if counted is None or counted.resolve() == query.path.resolve():
        return query
    if any(not (query.path / name).samefile(counted / name) for name in STORE_FILES if name != "meta.parquet"):
        raise ValueError("the counted spectrum projection points to different raw inputs")
    view = SpectrumStore(counted)
    if not query.meta.drop("domain", "domain_id").equals(view.meta.drop("domain", "domain_id")):
        raise ValueError("the counted spectrum projection changes physical acquisition metadata")
    return view


def build_live_library(
    table: Path,
    slate: Path,
    proposals: pl.DataFrame,
    query_path: Path,
    reference_root: Path,
    hybrid_hits: Path,
    hybrid_queries: Path,
    output: Path,
    workers: int,
    *,
    hybrid_manifest: Path,
    counted_query_path: Path | None = None,
    donor_width: int = DONOR_WIDTH,
    quarantine: bool = True,
    c1_confirmed_keys: set[tuple[int, str]] | None = None,
    require_c1_gate: bool = False,
    exclude_keys: set[str] | frozenset[str] | None = None,
    per_qid_exclude_keys: Mapping[int, set[str] | frozenset[str]] | None = None,
) -> tuple[dict, dict]:
    """Build an ephemeral signed sidecar from the live stage-1 and counted stage-2 inputs."""
    from casmi.isoformer.library_pack import pack_live_library

    physical = reference_root / "spectra_store"
    expected = hybrid_binding(query_path, physical, hybrid_hits, hybrid_queries)
    if json.loads(hybrid_manifest.read_text()) != expected:
        raise ValueError("hybrid search receipt does not bind current physical spectra and ledger")
    query_store = SpectrumStore(query_path)
    reference_store = SpectrumStore(physical)
    structures_path = reference_root / "structures.parquet"
    avail_s_cols = set(pl.scan_parquet(structures_path).collect_schema().names())
    read_s_cols = ["mol_id", "smiles", "formula", "key"]
    for extra_col in ("train_ik14s", "ik14"):
        if extra_col in avail_s_cols:
            read_s_cols.append(extra_col)
    structures = pl.read_parquet(structures_path, columns=read_s_cols).rename(
        {"key": "metric_key"},
    )
    queries = pl.read_parquet(table / "queries.parquet", columns=["qid", "spectra"])
    selected = pl.read_parquet(slate, columns=["qid"])["qid"].cast(queries.schema["qid"]).unique()
    active = queries.filter(pl.col("qid").is_in(selected.implode()))
    donors, report = live_donors(active, pl.read_parquet(hybrid_queries, columns=["qid", "spectra"]),
                                pl.read_parquet(hybrid_hits, columns=["qid", "mol_id", "lib_row", "sim"]),
                                query_store, reference_store, structures, donor_width=donor_width,
                                quarantine=quarantine, c1_confirmed_keys=c1_confirmed_keys,
                                require_c1_gate=require_c1_gate, exclude_keys=exclude_keys,
                                per_qid_exclude_keys=per_qid_exclude_keys)
    binding = report | {name: receipt.file_digest(path) for name, path in (
        ("hybrid_manifest", hybrid_manifest), ("reference_structures", structures_path),
    )}
    if hybrid_binding(query_path, physical, hybrid_hits, hybrid_queries) != expected:
        raise ValueError("physical spectra or the hybrid ledger changed while screening donors")
    options = pack_live_library(
        table, slate, proposals, _counted_projection(query_store, counted_query_path),
        reference_store, structures, donors, output, workers,
        retrieval_receipt=binding, donor_width=donor_width,
    )
    return options, report
