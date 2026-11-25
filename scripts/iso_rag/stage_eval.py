"""Bind blind donor ledgers to native Stage 3 eval bags and graph rows."""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numba
import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import parse_adduct
from casmi.compile_cache import grant
from casmi.data.mirrors import PREC
from casmi.eval.library import _pair_sims
from casmi.forward.resident_data import sealed_stamp
from casmi.isoformer.library_data import SPECTRA_INPUTS
from casmi.queries import read_queries
from casmi.spectra import LIB_ALIASES, SpectrumStore
from scripts.bench.series_copies import Reference, _scan, audit
from scripts.iso_rag.c1_census import (
    ANALOG,
    GUARD,
    HISTORICAL_PROCESSED,
    LIBRARY,
    LIBRARY_STRUCTURES,
    UNIFIED,
    W1,
    checked,
    metadata,
    output,
    read,
    replay_candidates,
    source_snapshots,
    w1_roles,
)
from scripts.iso_rag.pack import FORMAT, MAX_DONORS, STORE_FILES, TABLES
from scripts.iso_rag.reference_guard import ACQUISITION, copy_components, eligible_reference_rows
from scripts.iso_rag.retrieve import donor_width_fields, extend_donors
from scripts.setrank.current_w1 import SOURCES

PANELS = ("w1", "np500-k128", "h1-k128")
ANALOG_DATA = ANALOG.parent.parent
SIMDATA = Path("tmp/simdata_20261124")
CANDIDATE_BINDING = ("bag_id", "qid", "ik14", "formula")
PAIR_CHUNK = 1 << 17


def _snapshot(table: Path, evidence: dict) -> None:
    stamps = evidence["table_files"]
    required = ("build.json", "table.parquet", "queries.parquet", "edges.npz", "packed/packed.json",
                *(f"spectra/{file}" for file in SPECTRA_INPUTS))
    if not set(required) <= stamps.keys():
        raise ValueError("native scorer receipt does not cover its graph, spectra and table files")
    for name, stamp in stamps.items():
        if sealed_stamp(table / name) != stamp:
            raise ValueError(f"native evidence file changed after score staging: {table / name}")
    if receipt.file_digest(table / "edges.npz") != evidence["edges"]:
        raise ValueError("native edge payload changed after score staging")


def _read_native(data: Path, lane: str):
    native = data / UNIFIED / "scorer-input-v2" / lane
    release = data / UNIFIED / "eval" / lane
    evidence_path = native / "evidence.json"
    evidence = read(evidence_path)
    table = Path(evidence["table"])
    _snapshot(table, evidence)
    meta_path = checked(release / "eval.json", evidence["slate"])
    meta = read(meta_path)
    bags = pl.read_parquet(output(native, evidence, "bags.parquet"))
    frozen = pl.read_parquet(output(release, meta, "bags.parquet"))
    reference = frozen.select("bag_id", "spectra").sort("bag_id")
    if not bags.sort("bag_id").equals(reference):
        raise ValueError("native and registered bag acquisition order changed")
    rows = pl.read_parquet(output(native, evidence, "lists_s3.parquet"))
    keys = pl.read_parquet(output(release, meta, "lists_s3.parquet"), columns=[*CANDIDATE_BINDING, "key"])
    rows = rows.join(keys, on=CANDIDATE_BINDING, how="left", validate="1:1", maintain_order="left")
    if rows["key"].null_count() or (rows["key"].str.len_bytes() != 14).any():
        raise ValueError("native nominee has no corrected key on its sealed slate")
    oracle = pl.read_parquet(table / "table.parquet", columns=["row", "qid", "ik14", "mkey"]).rename({"mkey": "key"})
    physical = ["row", "qid", "ik14", "key"]
    if rows.select(physical).unique().join(oracle, on=physical, how="anti").height:
        raise ValueError("native candidate key does not address its signed graph row")
    if bags.height != evidence["bags"] or rows.height != evidence["rows"]:
        raise ValueError("native scorer evidence counts differ from the registered roster")
    build = read(table / "build.json")
    store = Path(build["store"])
    if not store.is_absolute():
        store = data / store.relative_to("data")
    checked(store / "meta.parquet", meta["inputs"]["spectrum_metadata"])
    return native, frozen, rows, meta, evidence, table, store


def _view(table: Path, spectra_source: Path, evidence: dict, out: Path) -> Path:
    header = read(table / "packed" / "packed.json")
    native_id = header.get("rows_id")
    build = read(table / "build.json")
    if native_id and build.get("rows_id") == native_id and Path(build["store"]).is_absolute():
        return table
    if build.get("rows_id") != native_id:
        raise ValueError("native read table and graph descriptor disagree")
    graph_stamps = {name: stamp for name, stamp in evidence["table_files"].items() if name.startswith("packed/")}
    semantic = {"graph": graph_stamps, "rows": receipt.file_digest(table / "table.parquet")}
    native_id = native_id or hashlib.sha256(json.dumps(semantic, sort_keys=True).encode()).hexdigest()
    view = out / "read-table"
    (view / "packed").mkdir(parents=True)
    for name in ("queries.parquet", "table.parquet", "edges.npz", "spectra", "raw_peaks.npy"):
        if (table / name).exists():
            (view / name).symlink_to(table / name)
    for name in graph_stamps:
        if name != "packed/packed.json":
            (view / name).symlink_to(table / name)
    receipt.write(view / "packed" / "packed.json", header | {"rows_id": native_id})
    receipt.write(view / "build.json", build | {"rows_id": native_id, "store": str(spectra_source),
                                              "iso_rag_native_binding": semantic})
    return view


def _w1_representative_rows(native, projection):
    """Recover the representative chosen by W1's byte-equal graph compaction."""
    physical = ["row", "source", "source_row"]
    occurs = native.select(*physical).unique()
    if occurs.join(projection.select(physical), on=physical, how="anti").height:
        raise ValueError("native W1 occurrences differ from the signed physical graph projection")
    priority = dict(zip(SOURCES, range(len(SOURCES)), strict=True))
    anchors = (projection.with_columns(priority=pl.col("source").replace_strict(priority))
               .sort("row", "priority", "source_row").unique("row", keep="first", maintain_order=True)
               .select(*physical))
    return native.join(anchors, on=physical, how="semi").select("row", "qid", "ik14").unique()


def _drawings(data, lane, rows, meta, table: Path) -> pl.DataFrame:
    if lane == "w1":
        source = checked(data / "eval_v2g/shortlist_v3_frag_nosid_f.parquet", meta["inputs"]["drawings"])
        build = read(table / "build.json")
        native = pl.read_parquet(output(table, build, "table.parquet"),
                                 columns=["row", "qid", "ik14", "source", "source_row"])
        projection = pl.read_parquet(output(table, build, "row_projection.parquet"))
        occurrences = _w1_representative_rows(native, projection).join(rows.select("row").unique(), on="row", how="semi")
    else:
        folder = "np500-native" if lane == "np500-k128" else "h1-compact"
        source = checked(data / SIMDATA / folder / "panel.parquet", meta["inputs"]["registered_rows"])
        occurrences = rows.select("row", "qid", "ik14").unique()
    drawings = pl.read_parquet(source, columns=["qid", "ik14", "smiles"]).unique()
    frame = (occurrences.join(drawings, on=("qid", "ik14"), how="left", validate="m:1")
             .select("row", "smiles").unique().sort("row"))
    missing = rows["row"].n_unique() - frame["row"].n_unique()
    ambiguous = frame.filter(pl.col("row").is_duplicated())["row"].n_unique()
    unresolved = frame["smiles"].null_count()
    if missing or ambiguous or unresolved:
        raise ValueError(f"signed packed graph drawings have {missing} absent rows, {ambiguous} ambiguous rows "
                         f"and {unresolved} unresolved spellings")
    return frame


def _bind_acquisitions(bags, source, donor):
    # Hybrid retrieval compares every scan in a bag, so checking the winning
    # row alone would miss a donor that a different raw roster displaced.
    roster = bags.select("qid", "spectra").unique()
    expected = source.select("qid", pl.col("spectra").cast(pl.List(pl.Int64))).unique()
    right = roster.join(expected, on="qid", how="left", validate="m:1", suffix="_source")
    if not right.select((pl.col("spectra").list.sort() == pl.col("spectra_source").list.sort())
                        .fill_null(False).all()).item():
        raise ValueError("cached donor query acquisitions differ from native bags")
    bind = donor.join(roster, on="qid", how="left", validate="m:1")
    if not bind.select(pl.col("spectra").list.contains(pl.col("query_row")).fill_null(False).all()).item():
        raise ValueError("cached donor winner is outside its native bag")
    return donor


def _cached(data, lane, bags, coverage):
    parent = data / ANALOG_DATA
    if lane == "w1":
        src = checked(data / W1, coverage["signed_guard"]["inputs"][str(W1)])
        archive = parent / "eval/w1/eval-pack.json"
        readout = read(archive)
        if (readout["inputs"]["guard"]["guard"] != coverage["guard"]["guard"]
                or readout["inputs"]["index_generation"] != coverage["index_generation"]):
            raise ValueError("cached W1 donor guard differs from the current guard")
        path = checked(archive.with_name("donors.parquet"), readout["donors"])
    else:
        name = "np500" if lane == "np500-k128" else "h1"
        folder = "np500-native" if name == "np500" else "h1-compact"
        proof = coverage["inputs"][name]
        src = checked(data / SIMDATA / folder / "queries.parquet", proof["queries.parquet"])
        archive = data / ANALOG
        path = checked(archive.with_name(f"{name}-donors.parquet"), coverage["outputs"][f"{name}-donors.parquet"])
    donors = pl.read_parquet(path, columns=["qid", "query_row", "lib_row", "mol_id", "sim", "metric_key"])
    return _bind_acquisitions(bags, read_queries(src), donors), receipt.file_digest(archive)


@dataclass(frozen=True)
class _Windows:
    query: np.ndarray
    reference: np.ndarray
    lo: np.ndarray
    hi: np.ndarray

    @property
    def count(self) -> int:
        return int((self.hi - self.lo).sum())

    def prospective(self) -> np.ndarray:
        # Cover every touched reference once without expanding the pair ledger.
        delta = np.zeros(len(self.reference) + 1, np.int32)
        np.add.at(delta, self.lo, 1)
        np.add.at(delta, self.hi, -1)
        return self.reference[np.cumsum(delta[:-1]) > 0]

    def chunks(self, width: int = PAIR_CHUNK):
        offsets = np.r_[0, np.cumsum(self.hi - self.lo)]
        for start in range(0, offsets[-1], width):
            flat = np.arange(start, min(start + width, offsets[-1]))
            row = np.searchsorted(offsets, flat, side="right") - 1
            ref = self.lo[row] + flat - offsets[row]
            yield pl.DataFrame({"query_row": self.query[row], "lib_row": self.reference[ref]})


def _range_windows(q, r, mass: str, group: list[str]):
    """Index the precise cross-collection windows without materializing pairs."""
    groups = r.partition_by(group, as_dict=True)
    for key, query in q.partition_by(group, as_dict=True).items():
        ref = groups.get(key)
        if ref is None:
            continue
        for (collection,), lane in ref.partition_by("lib", as_dict=True).items():
            lane = lane.sort(mass)
            qr = query.filter(pl.col("lib") != collection)
            rm, qm = lane[mass].to_numpy(), qr[mass].to_numpy()
            lo = np.searchsorted(rm, qm - .02, side="left")
            hi = np.searchsorted(rm, qm + .02, side="right")
            found = lo < hi
            if found.any():
                yield _Windows(qr["spec_row"].to_numpy()[found], lane["spec_row"].to_numpy(), lo[found], hi[found])


def _physical_windows(meta, queries, refs):
    queries = meta.filter(pl.col("spec_row").is_in(pl.Series(queries).implode())).select(*ACQUISITION)
    refs = refs.select(*ACQUISITION)
    names = pl.concat([queries["adduct"], refs["adduct"]]).drop_nulls().unique()
    neutral, known = {}, []
    for name in names:
        adduct = parse_adduct(name)
        if adduct is None:
            continue
        known.append(name)
        if adduct.n_mol == 1 and abs(adduct.charge) == 1:
            neutral[name] = adduct.neutral_mass(0)

    def prepare(frame):
        return frame.filter(pl.col("adduct").is_in(known) & pl.col("precursor_mz").is_finite()).with_columns(
            pl.col("lib").replace(LIB_ALIASES),
            neutral=pl.col("precursor_mz") + pl.col("adduct").replace_strict(neutral, default=None,
                                                                          return_dtype=pl.Float64),
        )

    q, r = prepare(queries), prepare(refs)
    cross = _range_windows(q.drop_nulls("neutral"), r.drop_nulls("neutral"), "neutral", ["mode"])
    # Same registered monomer carrier already appears in the neutral window.
    native = _range_windows(q.filter(pl.col("neutral").is_null()), r.filter(pl.col("neutral").is_null()),
                            "precursor_mz", ["mode", "adduct"])
    return tuple(cross) + tuple(native)


def _cross_adduct_copies(pairs, library):
    """Replay the registered containment predicate when the raw mass gate is insufficient."""
    q, r = (pairs[name].to_numpy() for name in ("query_row", "lib_row"))
    far = np.abs(library.precursor_mz[q] - library.precursor_mz[r]) > PREC
    q, r = q[far], r[far]
    starts = np.arange(len(q) + 1)
    scores = _scan(q, r, starts[:-1], starts[1:], starts, library.mz, library.intensity, library.peak_off)
    hits = scores > 0
    return pl.DataFrame({"query_row": q[hits], "reference_row": r[hits], "cosine": scores[hits]})


def _top_ranks(hits, width=MAX_DONORS):
    return (hits.filter(pl.col("sim").is_finite() & (pl.col("sim") > 0))
            .sort("qid", "sim", "lib_row", "query_row", "exact_eligible",
                  descending=[False, True, False, False, True])
            .unique(["qid", "metric_key"], keep="first", maintain_order=True)
            .group_by("qid", maintain_order=True).head(width))


def _score_chunks(windows, cached, query_map, library, blocked, identities):
    """A key below the top distinct keys of its own chunk cannot enter the global top."""
    from itertools import chain

    def physical_pairs():
        for window in windows:
            for pairs in window.chunks():
                yield pairs.join(query_map, on="query_row").with_columns(exact_eligible=pl.lit(True))

    ref = identities.sort("mol_id")
    owners, labels = (ref[name].to_numpy() for name in ("mol_id", "metric_key"))
    fields = library.mz, library.intensity, library.peak_off, library.precursor_mz
    top = None
    scored = 0
    blocks = chain([cached.select("qid", "query_row", "lib_row").with_columns(exact_eligible=pl.lit(False))],
                   physical_pairs())
    for block in blocks:
        block = block.filter(~pl.Series(blocked[block["lib_row"].to_numpy()]))
        a, b = (block[name].to_numpy() for name in ("query_row", "lib_row"))
        unique = np.lexsort((b, a))
        if not len(a):
            continue
        # One physical spectrum pair can occur in multiple qids. Score it once
        # in this block and broadcast its exact measured result.
        u_q, u_r = a[unique], b[unique]
        first = np.r_[True, (u_q[1:] != u_q[:-1]) | (u_r[1:] != u_r[:-1])]
        full, fragment = _pair_sims(u_q[first], u_r[first], *fields, *fields)
        scores = np.empty(len(a), np.float64)
        scores[unique] = np.maximum(full, fragment)[np.cumsum(first) - 1]
        scored += len(full)
        mol = library.mol_id[b].astype(np.int64, copy=False)
        where = np.searchsorted(owners, mol)
        if (where >= len(owners)).any() or not np.array_equal(owners[where], mol):
            raise ValueError("blind library result lacks a corrected key for its physical owner")
        hit = block.select("qid", "query_row", "lib_row", "exact_eligible").with_columns(
            sim=pl.Series(scores), mol_id=pl.Series(mol), metric_key=pl.Series(labels[where], dtype=pl.String),
        )
        top = _top_ranks(pl.concat([top, hit]) if top is not None else hit)
    if top is None:
        top = cached.head(0).with_columns(exact_eligible=pl.lit(False))
    return top, scored


def _w1_exact(data, bags, cached, library, coverage, cap, max_replay, archive, *,
              count_only=False, donor_width=MAX_DONORS):
    guard = coverage["signed_guard"]
    analog_guard = coverage["guard"]
    guard_path = data / GUARD / "manifest.json"
    held = pl.read_parquet(output(guard_path.parent, guard, "outer-keys.parquet"))["metric_key"]
    meta, keys = metadata(data, guard, analog_guard["mirrors"])
    exact, registered, source_proofs = source_snapshots(data, meta, analog_guard["mirrors"])
    components = copy_components(exact, registered)
    blocked, prohib, exceptions, role_proof = w1_roles(data, guard, meta, bags, held)
    full_queries = role_proof.pop("full_query_acquisitions")
    legacy = checked(data / HISTORICAL_PROCESSED, analog_guard["processed_copy_input"])
    historical = pl.read_parquet(legacy, columns=["kind", "row"]).filter(kind="processed")["row"].to_numpy()
    blocked = np.union1d(blocked, historical)
    bad = np.isin(components, np.unique(components[blocked]))
    public = (meta.filter(pl.Series(library.adduct_id >= 0) & pl.col("high_res")
                          & ~pl.col("lib").str.starts_with("enveda")
                          & (pl.col("lib") != "unknown")).select("mol_id", *ACQUISITION)
              .join(keys, on="mol_id", validate="m:1"))
    eligible = eligible_reference_rows(public, public["spec_row"], pl.concat([held, prohib]).unique(),
                                       lane="w1", blocked_rows=np.flatnonzero(bad), w1_held_keys=exceptions)
    active = bags["spectra"].explode(empty_as_null=False).unique().sort().to_numpy()
    # Fully blinded: the pair universe uses only physical acquisitions and
    # collections. Every prospective exact library row enters copy replay.
    windows = _physical_windows(meta, active, eligible)
    pair_count = sum(window.count for window in windows)
    prospective = np.unique(np.concatenate([cached["lib_row"].to_numpy(), *(w.prospective() for w in windows)]))
    inputs = {"global_exact_rows": eligible.height, "blind_pairs": pair_count,
              "prospective_reference_rows": len(prospective), "registered_processed": source_proofs,
              "copy_roles": role_proof, "legacy_processed": receipt.file_digest(legacy)}
    if count_only:
        reference_meta = meta.select("spec_id", "mol_id", "mode", "precursor_mz")
        store = Reference(reference_meta, library.precursor_mz, library.mz, library.intensity, library.peak_off)
        mask = np.zeros(len(store), bool)
        mask[prospective] = True
        _, counts = audit(store, full_queries, mask, count_only=True)
        return None, inputs | {"copy_replay": counts, "cached_analog_hits": cached.height,
                               "max_measurement_pairs": pair_count + cached.height,
                               "max_buffer_pairs": PAIR_CHUNK}
    if pair_count > cap:
        raise ValueError(f"blind reference windows require {pair_count:,} independent pairs, exceeding cap {cap:,}")
    witnesses, counts, replay_proof = replay_candidates(data, meta, full_queries, prospective, max_replay)
    numba.set_num_threads(min(grant(), numba.config.NUMBA_NUM_THREADS))
    containment = [_cross_adduct_copies(pairs, library) for w in windows for pairs in w.chunks()]
    cross_count = sum(x.height for x in containment)
    witnesses = pl.concat([witnesses.select("query_row", "reference_row", "cosine"), *containment])
    if witnesses.height:
        witnesses.write_parquet(archive / "contained-copy-witnesses.parquet")
        merged = np.concatenate([registered, witnesses.select("query_row", "reference_row").to_numpy()])
        components = copy_components(exact, merged)
    query_map = bags.select("qid", "spectra").explode("spectra", empty_as_null=False).rename({"spectra": "query_row"})
    identities = pl.concat([
        keys.select(pl.col("mol_id").cast(pl.Int64), metric_key="key"),
        cached.select("mol_id", "metric_key"),
    ]).unique()
    if identities["mol_id"].is_duplicated().any():
        raise ValueError("one physical library owner has conflicting certified metric keys")
    blocked_refs = np.isin(components, np.unique(components[blocked]))
    hits, scored = _score_chunks(windows, cached, query_map, library, blocked_refs, identities)
    if donor_width > MAX_DONORS:
        # Keep modified-cosine prefix winners. Tail donors use the original
        # signed Flash ranking after replaying the exact same copy veto.
        prefix = hits.with_columns(rank=pl.col("lib_row").cum_count().over("qid") - 1)
        tail = _top_ranks(cached.filter(~pl.Series(blocked_refs[cached["lib_row"].to_numpy()]))
                          .with_columns(exact_eligible=pl.lit(False)), donor_width)
        hits = extend_donors(prefix, tail, donor_width, group="qid", key="metric_key")
    return hits, inputs | {
        "copy_replay": counts, "scored_physical_pairs": scored,
        "copy_witnesses": witnesses.height, "cross_adduct_copy_witnesses": cross_count,
        "replay_binding": replay_proof,
    }


def _rank_donors(bags, hits, structures, library, *, donor_width=MAX_DONORS):
    indexed = hits["lib_row"].to_numpy()
    if len(indexed) and (indexed.min() < 0 or indexed.max() >= len(library)):
        raise ValueError("cached donor physical row is outside the signed reference library")
    if not np.array_equal(library.mol_id[indexed], hits["mol_id"].to_numpy()):
        raise ValueError("cached donor refers to a different physical owner")
    signed = (structures.join(hits.select("mol_id", "metric_key").unique(), on="mol_id", validate="1:1")
              .select("mol_id", "metric_key", "formula", "smiles"))
    hits = hits.join(signed.select("mol_id", "metric_key", "formula"), on=("mol_id", "metric_key"),
                     how="left", validate="m:1")
    if hits["formula"].null_count():
        raise ValueError("a pulled library row has no signed reference formula")
    slots = (hits if "rank" in hits.columns else
             _top_ranks(hits, donor_width).with_columns(rank=pl.col("lib_row").cum_count().over("qid") - 1))
    donors = (bags.select("bag_id", "qid").join(slots, on="qid", validate="m:m")
              .select("bag_id", "lib_row", key="metric_key", formula="formula", rank="rank",
                      exact_eligible="exact_eligible", query_row="query_row", sim="sim")
              .sort("bag_id", "rank"))
    return donors, signed


def _storage(path, names, shown=None):
    return {"path": str(path) if shown is None else shown,
            "files": {name: receipt.file_digest(path / name) for name in names}}


def stage(data: Path, lane: str, out: Path, cap: int, max_replay: int, *,
          count_only=False, donor_width=MAX_DONORS):
    width_fields = donor_width_fields(donor_width)
    native, bags, rows, meta, evidence, table, query_path = _read_native(data, lane)
    drawings = _drawings(data, lane, rows, meta, table)
    analog_path = data / ANALOG
    coverage = read(analog_path)
    guard_path = checked(data / GUARD / "manifest.json", coverage["guard"]["guard"])
    coverage["signed_guard"] = read(guard_path)
    index_path = checked(data / "eval/analog_index/index.json", coverage["index"])
    index_proof = read(index_path)
    if index_proof["generation"] != coverage["index_generation"]:
        raise ValueError("historical donors bind a different published analog generation")
    structures = pl.read_parquet(checked(data / LIBRARY_STRUCTURES,
                                        coverage["signed_guard"]["inputs"][str(LIBRARY_STRUCTURES)]),
                                 columns=["mol_id", "formula", "smiles"]).cast({"mol_id": pl.Int64})
    library = SpectrumStore(data / LIBRARY)
    hits, proof = _cached(data, lane, bags, coverage)
    index = hits["lib_row"].to_numpy()
    if len(index) and (index.min() < 0 or index.max() >= len(library)):
        raise ValueError("cached donor physical row is outside the signed reference library")
    usable = (library.adduct_id[index] >= 0) & np.isfinite(library.precursor_mz[index]) & (library.precursor_mz[index] > 0)
    unusable_hits = int((~usable).sum())
    hits = hits.filter(pl.Series(usable))
    if lane == "w1":
        hits, exact = _w1_exact(data, bags, hits, library, coverage, cap, max_replay, out,
                               count_only=count_only, donor_width=donor_width)
        if count_only:
            return {"mode": "geometry only", "bags": bags.height, "candidates": rows.height, "exact_lane": exact}
    else:
        name = "np500" if lane == "np500-k128" else "h1"
        checked(query_path / "meta.parquet", coverage["inputs"][name]["spectrum_meta"])
        hits, exact = hits.with_columns(exact_eligible=pl.lit(False)), {}
    slots, reference = _rank_donors(bags, hits, structures, library, donor_width=donor_width)
    (out / "bags.parquet").symlink_to(native / "bags.parquet")
    rows.write_parquet(out / "lists_s3.parquet")
    drawings.write_parquet(out / "drawings.parquet")
    slots.write_parquet(out / "donors.parquet")
    reference.write_parquet(out / "reference_structures.parquet")
    view = _view(table, query_path, evidence, out)
    relative = view != table
    packed = view / "spectra"
    extra = ("packed.json",) if (packed / "packed.json").exists() else ()
    stores = {
        "packed": _storage(packed, (*SPECTRA_INPUTS, *extra), "read-table/spectra" if relative else None),
        "graph": _storage(view / "packed", ("packed.json",), "read-table/packed" if relative else None),
        "query_store": _storage(query_path, STORE_FILES),
        "reference_store": _storage(data / LIBRARY, STORE_FILES),
    }
    for name, bound in index_proof["definition"]["inputs"].items():
        if stores["reference_store"]["files"].get(name) != bound:
            raise ValueError(f"historical donors bind a different reference payload: {name}")
    spec = {
        "format": FORMAT, **width_fields,
        "tables": {role: {"path": file, "digest": receipt.file_digest(out / file)}
                   for role, (file, _) in TABLES.items()},
        "stores": stores, "native_evidence": receipt.file_digest(native / "evidence.json"),
        "native_table": "read-table" if relative else str(table),
        "analog_guard": receipt.file_digest(analog_path), "donor_source": proof, "exact_library": exact,
    }
    _snapshot(table, evidence)
    receipt.write(out / "input.json", spec)
    return {"bags": bags.height, "candidates": rows.height, "donors": slots.height,
            "exact_slots": int(slots["exact_eligible"].sum()), "unreadable_cached_hits": unusable_hits,
            "exact_lane": exact}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--panel", choices=PANELS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-pairs", type=int, default=2_000_000)
    parser.add_argument("--max-replay-pairs", type=int, default=80_000_000)
    parser.add_argument("--donor-width", type=int, default=MAX_DONORS)
    parser.add_argument("--count-only", action="store_true", help="count W1 physical pair windows without scoring")
    args = parser.parse_args()
    if args.count_only and args.panel != "w1":
        parser.error("--count-only is for the W1 live donor lane")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with TemporaryDirectory(prefix=".eval-stage-", dir=args.out.parent) as temp:
        out = Path(temp) / "staged"
        out.mkdir()
        with usage.Scope() as scope:
            result = stage(args.data.resolve(), args.panel, out, args.max_pairs, args.max_replay_pairs,
                           count_only=args.count_only, donor_width=args.donor_width)
        result["usage"] = scope.report()
        result["outputs"] = {p.name: receipt.file_digest(p) for p in out.iterdir() if p.is_file()}
        receipt.write(out / "stage.json", result)
        out.rename(args.out)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
