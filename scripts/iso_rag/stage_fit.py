"""Stage candidate-blind library references for the strict native Stage 3 fit."""
from __future__ import annotations

import argparse
import json
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numba
import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.analogs import _published
from casmi.compile_cache import grant
from casmi.data.mirrors import copies_in
from casmi.e2s.kpack import PackedSpectra
from casmi.queries import read_queries
from casmi.spectra import LIB_INDEX, SpectrumStore
from scripts.bench.series_copies import Reference, audit
from scripts.editproposer.copy_screen import Selection, read_raw_h1, rows_for_bags, selected_reference
from scripts.iso_rag import c1_census as census
from scripts.iso_rag.pack import FORMAT, SPECTRA_INPUTS, STORE_FILES, _check_spectra
from scripts.iso_rag.reference_guard import copy_components
from scripts.iso_rag.retrieve import donor_width_fields, extend_donors, retrieve_donors
from scripts.setrank.transfer_guard import ARRAYS, H1_STORE, NP_STORE

FINAL_WIDTH = 4
RETRIEVAL_WIDTH = 8
SEARCH_DEPTH = 24
PRECURSOR_DA = .02
INDEX = Path("eval/analog_index")
EDIT = Path("tmp/iso_unified_20261124/switch-pack")
KMINE = Path("e2s/kmine2")
H1_COMPACT = Path("tmp/simdata_20261124/h1-compact/queries.parquet")
NATIVE_COPY = Path("tmp/setrank_20261124/cv/h1-acquisition-guard.json")
FIT_COPY = Path("tmp/iso_rag_20261124/c1-fit")
INHERITED_SELECTION = Path("e2s/ksel/s2.parquet")


def choose_pivots(bags: pl.DataFrame, peak_counts: np.ndarray) -> pl.DataFrame:
    """Use the most informative physical scan by count, with stable physical ties."""
    def pick(scans: list[int]) -> list[int]:
        if not scans:
            return []
        if min(scans) < 0 or max(scans) >= len(peak_counts):
            raise ValueError("a fit bag scan is outside the physical spectrum store")
        return [min(scans, key=lambda row: (-int(peak_counts[row]), row))]

    return bags.select("bag_id", "spectra").with_columns(
        pl.Series("spectra", [pick(scans) for scans in bags["spectra"].to_list()], dtype=pl.List(pl.Int64)),
    )


def self_exclusions(pivots: pl.DataFrame, store: SpectrumStore, physical_codes: np.ndarray,
                    allowed_rows: np.ndarray, exact_rows: np.ndarray) -> pl.DataFrame:
    """Reject same-owner entries unless the independent pivot/ref pair can carry exact evidence."""
    source = pl.DataFrame({"key": physical_codes[allowed_rows], "ref": allowed_rows})
    qrows = np.array([rows[0] if rows else -1 for rows in pivots["spectra"].to_list()], dtype=np.int64)
    q = pivots.select("bag_id").with_columns(peak=pl.Series(qrows), key=pl.Series(physical_codes[qrows]))
    q = q.filter(pl.col("peak") >= 0).join(source, on="key", how="inner")
    qr, rr = (q[name].to_numpy() for name in ("peak", "ref"))
    exact = np.zeros(len(store), bool)
    exact[exact_rows] = True
    compatible = (exact[rr] & (store.lib_id[qr] != store.lib_id[rr])
                  & (store.adduct_id[qr] >= 0) & (store.adduct_id[qr] == store.adduct_id[rr])
                  & (np.abs(store.precursor_mz[qr] - store.precursor_mz[rr]) <= PRECURSOR_DA))
    forbidden = (q.filter(pl.Series(~compatible)).select("bag_id", ref=pl.col("ref").cast(pl.Int64))
                 .sort("bag_id", "ref").group_by("bag_id", maintain_order=True).agg(exclude_spectra=pl.col("ref")))
    return pivots.select("bag_id").join(forbidden, on="bag_id", how="left", validate="1:1").with_columns(
        pl.col("exclude_spectra").fill_null(pl.lit([], pl.List(pl.Int64))),
    )


def physical_roles(data, roster, guard_path, guard, meta, owners, bags, structure_atlas):
    _, veto, inputs = census.fit_roles(data, roster, guard_path, meta, owners, bags)
    fit_manifest_path = census.checked(data / census.OMNI_FIT / "manifest.json", roster["inputs"]["positive"])
    fit_manifest = census.read(fit_manifest_path)
    members_path = census.output(fit_manifest_path.parent, fit_manifest, "members.parquet")
    members = pl.read_parquet(members_path, columns=["mol_id", "spectra"])
    fit_pairs = (members.explode("spectra", empty_as_null=False).drop_nulls("spectra")
                 .rename({"spectra": "spec_row"}).cast({"mol_id": pl.UInt32, "spec_row": pl.Int64}))
    if fit_pairs.join(meta.select("spec_row", "mol_id"), on=("spec_row", "mol_id"), how="anti").height:
        raise ValueError("a guarded positive acquisition addresses another physical owner")
    member_scans = census._rows(fit_pairs, "spec_row")
    measured_path = data / census.POPULATION / "population.json"
    population = census.read(measured_path)
    wpack_fit = pl.read_parquet(census.output(measured_path.parent, population, "fit.parquet"),
                               columns=["spec_row"])["spec_row"].to_numpy()
    fit = np.intersect1d(member_scans, wpack_fit, assume_unique=True)
    active = census._rows(bags.select("spectra").explode("spectra", empty_as_null=False), "spectra")
    if not np.isin(active, fit).all():
        raise ValueError("a native strict bag scan is outside the intersection of signed fit roles")

    select_path = census.output(guard_path.parent, guard, "selection-scans.npy")
    selection = np.load(select_path, allow_pickle=False)
    if (selection.ndim != 1 or not len(selection) or selection[0] < 0 or selection[-1] >= meta.height
            or np.any(np.diff(selection) <= 0)):
        raise ValueError("the signed selection acquisition vector is not a sorted physical roster")
    selection_owners = meta["mol_id"].gather(selection).unique()
    reserved = structure_atlas.filter(pl.col("mol_id").is_in(selection_owners.implode()))
    if (reserved.height != len(selection_owners) or (reserved["metric_key"].str.len_bytes() != 14).any()
            or reserved["metric_key"].null_count()):
        raise ValueError("reserved selection owners lack corrected metric identities")

    s2_path = census.checked(data / INHERITED_SELECTION, fit_manifest["inputs"][str(INHERITED_SELECTION)])
    s2_owners = pl.read_parquet(s2_path, columns=["mol_id"])["mol_id"].unique()
    inherited = structure_atlas.filter(pl.col("mol_id").cast(pl.Int64).is_in(s2_owners.implode()))
    if inherited.height != len(s2_owners) or inherited["metric_key"].null_count():
        raise ValueError("an inherited excluded key lacks a corrected corpus identity")
    synthetic = pl.read_parquet(census.output(guard_path.parent, guard, "synthetic-excluded-keys.parquet"))["metric_key"]
    outer = pl.read_parquet(census.output(guard_path.parent, guard, "outer-keys.parquet"))["metric_key"]
    blocked_keys = pl.concat([veto, outer, synthetic, reserved["metric_key"], inherited["metric_key"]]).unique()
    if bags["truth_key"].is_in(blocked_keys.implode()).any():
        raise ValueError("the native strict fit includes a held query identity")
    return fit, active, selection, blocked_keys, member_scans, inputs | {
        "fit_members": receipt.file_digest(members_path), "selection_scans": receipt.file_digest(select_path),
        "selection_owners": reserved.height, "inherited_key_file": receipt.file_digest(s2_path),
    }


def held_queries(data, guard, analog, store, selection, meta):
    """Bind measured outer acquisitions, including the native copies removed from clean-z inference."""
    raw = Reference(meta.select("spec_id", "mol_id", "mode", "precursor_mz"), store.precursor_mz,
                    store.mz, store.intensity, store.peak_off)
    w1_path = census.checked(data / census.W1, guard["inputs"][str(census.W1)])
    w1 = read_queries(w1_path)
    w1_native = rows_for_bags(w1, "mol_id", raw, "w1")
    w1_full = census._rows(census.full_lists(w1, meta.drop("spec_row")), "spectrum")
    if not np.isin(w1_native, w1_full).all():
        raise ValueError("W1 query-source acquisitions lost an active spectrum")
    c3_path = data / census.C3 / "panels.json"
    c3 = census.read(c3_path)
    c3_queries = pl.read_parquet(census.output(c3_path.parent, c3, "queries.parquet"))
    z = c3_queries.filter(panel="clean_z")
    omitted = c3["stats"]["quarantined_acquisitions"]
    restored = pl.DataFrame({"qid": [int(k) for k in omitted], "spectra": list(omitted.values())},
                            schema={"qid": pl.Int64, "spectra": pl.List(pl.Int64)})
    if z.height != 738 or restored.join(z.select("qid"), on="qid", how="anti").height:
        raise ValueError("native clean-z roster or quarantine changed")
    z_rows = rows_for_bags(pl.concat([z.select("qid", "spectra"), restored]), "qid", raw, "clean_z")
    reserved = [Selection(name, raw, rows) for name, rows in
                (("w1", w1_full), ("clean_z", z_rows), ("selection", selection))]

    validate_path = data / NATIVE_COPY
    validation = census.read(validate_path)["binding"]["inputs"]
    native = {}
    for lane, directory in (("np500", NP_STORE), ("h1", H1_STORE)):
        signatures = validation[f"{lane}_store"]
        if signatures[0] != analog["inputs"][lane]["spectrum_meta"]:
            raise ValueError("registered native and analog query stores disagree")
        for file, stamp in zip(ARRAYS, signatures, strict=True):
            census.checked(data / directory / file, stamp)
        native[lane] = Reference.open(data / directory)
    n = c3_queries.filter(panel="np500")
    h1_path = census.checked(data / H1_COMPACT, analog["inputs"]["h1"]["queries.parquet"])
    h1 = pl.read_parquet(h1_path, columns=["mol_id", "spectra"])
    if n.height != 500 or h1.height != 154:
        raise ValueError("native external panel query roster changed")
    h1_original_path = census.checked(data / census.H1, guard["inputs"][str(census.H1)])
    h1_original = read_raw_h1(h1_original_path)
    external = [
        Selection("np500", native["np500"], rows_for_bags(n, "qid", native["np500"], "np500")),
        Selection("h1", native["h1"], rows_for_bags(h1, "mol_id", native["h1"], "h1")),
        Selection("h1_original", h1_original, np.arange(len(h1_original), dtype=np.int64)),
    ]
    c3_blocked = np.load(census.output(c3_path.parent, c3, "guard_rows.npy"), allow_pickle=False)
    return raw, reserved, external, c3_blocked, {
        "w1_queries": receipt.file_digest(w1_path), "c3": receipt.file_digest(c3_path),
        "native_copy_receipt": receipt.file_digest(validate_path), "h1_bags": receipt.file_digest(h1_path),
        "h1_original": receipt.file_digest(h1_original_path),
    }


def registered_components(data, native_receipt, guard_path, analog, exact, series):
    """Reuse positive physical witnesses, with no candidate-conditioned donor membership."""
    copy_root = data / FIT_COPY
    path = copy_root / "census.json"
    fit = census.read(path)
    if (fit["lane"] != "fit" or fit["inputs"]["native"] != native_receipt
            or fit["inputs"]["guard"] != receipt.file_digest(guard_path)
            or fit["inputs"]["analog_guard"] != receipt.file_digest(data / census.ANALOG)):
        raise ValueError("the fit copy witnesses were measured on another guarded roster")
    legacy = census.checked(data / census.HISTORICAL_PROCESSED, analog["guard"]["processed_copy_input"])
    previous = pl.read_parquet(census.output(copy_root, fit, "contained-copy-witnesses.parquet"),
                               columns=["query_row", "reference_row"]).to_numpy()
    known = np.concatenate([series, previous])
    legacy_rows = census._rows(pl.read_parquet(legacy, columns=["kind", "row"]).filter(kind="processed"), "row")
    return copy_components(exact, known), known, legacy_rows, receipt.file_digest(path)


def copy_replay(raw, reserved, external, active, refs, limit):
    """Audit used donor and native fit rows against all bound source acquisitions."""
    included = np.union1d(active, refs)
    samples = [Selection("fit_inputs", raw, included), *reserved, *external]
    store, start = selected_reference(samples)
    boundary = len(included)
    references = np.zeros(len(store), dtype=bool)
    references[np.searchsorted(included, refs)] = True
    fit_rows = np.searchsorted(included, active)
    queries = np.arange(boundary, len(store), dtype=np.int64)
    outer_refs = np.arange(len(store)) < boundary
    numba.set_num_threads(min(grant(), numba.config.NUMBA_NUM_THREADS))
    _, fit_cost = audit(store, fit_rows, references, count_only=True)
    _, outer_cost = audit(store, queries, outer_refs, count_only=True)
    if fit_cost["window_pairs"] + outer_cost["window_pairs"] > limit:
        raise ValueError(f"registered copy replay exceeds {limit:,} windows: {fit_cost=} {outer_cost=}")
    fit, _ = audit(store, fit_rows, references)
    outer, _ = audit(store, queries, outer_refs)
    left, right = (fit[key].to_numpy() for key in ("query_row", "reference_row"))
    contained = np.column_stack([included[left], included[right]])

    # The native exact-copy map already covers reserved corpus acquisitions.
    # Compare the external stores against the selected source rows even for
    # short exact duplicates that cannot enter the containment rule.
    small_refs, _ = selected_reference([samples[0]])
    equal = []
    mode = store.meta["mode"].to_numpy()
    for i, item in enumerate(external, start=len(reserved) + 1):
        lo, hi = start[i:i + 2]
        a, b = store.peak_off[[lo, hi]]
        matches = copies_in(small_refs, store.mz[a:b], store.intensity[a:b], store.peak_off[lo:hi + 1] - a,
                            store.precursor_mz[lo:hi], mode[lo:hi], n_min=1)
        equal.append(pl.DataFrame({"panel": [item.panel] * len(matches), "fit_row": included[matches]},
                                  schema={"panel": pl.String, "fit_row": pl.Int64}))
    external_rows = pl.concat(equal)
    scopes = {
        "fit_copy": fit_cost, "held_copy": outer_cost,
        "fit_contained_witnesses": fit.height, "held_contained_witnesses": outer.height,
        "external_exact_reference_rows": external_rows["fit_row"].n_unique(),
        "held_acquisitions": {item.panel: len(item.rows) for item in [*reserved, *external]},
    }
    held_sources = [item.panel for item in [*reserved, *external]]
    held_rows = np.concatenate([item.rows for item in [*reserved, *external]])
    outer_slots = outer["query_row"].to_numpy()
    panels = np.searchsorted(start[2:], outer_slots, side="right")
    outer = outer.with_columns(
        panel=pl.Series([held_sources[int(i)] for i in panels], dtype=pl.String),
        held_row=pl.Series(held_rows[outer_slots - boundary]),
        fit_row=pl.Series(included[outer["reference_row"].to_numpy()]),
        evidence=pl.lit("contained"),
    ).select("panel", "held_row", "fit_row", "cosine", "evidence")
    exact = external_rows.with_columns(held_row=pl.lit(None, pl.Int64), cosine=pl.lit(None, pl.Float64),
                                       evidence=pl.lit("equal_count")).select(outer.columns)
    witnesses = pl.concat([outer, exact])
    return contained, census._rows(witnesses, "fit_row"), witnesses, scopes


def cohort_exposures(witnesses, component, active, member_scans):
    """Project newly found holdout-linked components onto native and backbone fit scans."""
    rows = []
    for panel, cohort in witnesses.group_by("panel", maintain_order=True):
        roots = np.unique(component[cohort["fit_row"].to_numpy()])
        native_linked = active[np.isin(component[active], roots)]
        members_linked = member_scans[np.isin(component[member_scans], roots)]
        rows.append({
            "panel": panel[0], "direct_scans": cohort["fit_row"].n_unique(),
            "native_fit_scans": len(native_linked),
            "native_fit_scans_in_backbone": int(np.isin(native_linked, members_linked).sum()),
            "all_sealed_backbone_fit_scans": len(members_linked),
        })
    return sorted(rows, key=lambda item: item["panel"])


def compact(provisional, component, blocked_rows, blocked_bags, *, donor_width=FINAL_WIDTH):
    blocks = np.unique(component[blocked_rows])
    keep = ~np.isin(component[provisional["lib_row"].to_numpy()], blocks)
    kept = (provisional.filter(pl.Series(keep) & ~pl.col("bag_id").is_in(blocked_bags.implode()))
            .sort("bag_id", "rank"))
    wide = donor_width_fields(donor_width)
    original = (kept.filter(pl.col("in_prefix") & (pl.col("rank") < RETRIEVAL_WIDTH)).drop("in_prefix")
                if wide else kept)
    prefix = (original.group_by("bag_id", maintain_order=True).head(FINAL_WIDTH)
              .with_columns(rank=pl.col("lib_row").cum_count().over("bag_id") - 1))
    return extend_donors(prefix, kept, donor_width, group="bag_id", key="key")


def drawings(data, roster, candidates):
    inputs = roster["inputs"]
    smiles_path = census.checked(data / KMINE / "smiles.parquet", inputs["packed_base_spellings"])
    extension_path = census.checked(data / EDIT / "manifest.json", inputs["edit_extension"])
    extension = census.read(extension_path)
    edits_path = census.output(extension_path.parent, extension, "edits.parquet")
    pool_path = census.checked(data / KMINE / "pool.parquet", inputs["kmine_pool"])
    need = candidates.select("row", "key").unique().sort("row")
    if need["row"].n_unique() != need.height:
        raise ValueError("one physical fit row carries conflicting candidate keys")
    base = pl.scan_parquet(smiles_path).filter(pl.col("row").is_in(need["row"].implode())).collect()
    missing = need.join(base.select("row"), on="row", how="anti")
    extra = (pl.concat([
        pl.scan_parquet(path).select("row", "key", "smiles").filter(pl.col("row").is_in(missing["row"].implode()))
        for path in (pool_path, edits_path)
    ]).collect().join(missing, on=("row", "key"), how="semi").select("row", "smiles").unique())
    out = pl.concat([base, extra]).sort("row")
    if (not out["row"].equals(need["row"]) or out["smiles"].null_count()
            or out["smiles"].str.len_bytes().min() in (0, None)):
        raise ValueError("a sealed fit graph row is missing its unique signed drawing")
    return out


def store_stamps(path, names, known):
    return {"path": str(path.resolve()), "files": {f: known(path / f) for f in names}}


def run(data: Path, strict: Path, out: Path, limit: int, *, donor_width: int = FINAL_WIDTH) -> dict:
    width_fields = donor_width_fields(donor_width)
    provisional_width = 2 * donor_width if width_fields else RETRIEVAL_WIDTH
    search_depth = max(SEARCH_DEPTH, provisional_width)
    manifest = strict / "manifest.json"
    native_receipt = receipt.file_digest(manifest)
    roster = census.read(manifest)
    if roster["format"] != "iso-unified-lists-s3-v1":
        raise ValueError("a strict Stage 3 native roster is required")
    bags_path = census.output(strict, roster, "bags.parquet")
    candidates_path = census.output(strict, roster, "lists_s3.parquet")
    bags = pl.read_parquet(bags_path)
    if (not bags.height or bags["bag_id"].n_unique() != bags.height
            or bags["split"].unique().to_list() != ["fit"]):
        raise ValueError("the production donor slab requires the strict native fit roster")

    guard_path = data / census.GUARD / "manifest.json"
    analog_path = data / census.ANALOG
    analog = census.read(analog_path)
    guard = census.read(census.checked(guard_path, analog["guard"]["guard"]))
    meta, owners = census.metadata(data, guard, analog["guard"]["mirrors"])
    atlas = pl.read_parquet(census.checked(data / census.ATLAS, guard["inputs"][str(census.ATLAS)]),
                            columns=["mol_id", "metric_key", "formula", "smiles"])
    fit, active, selection, veto, member_scans, inputs = physical_roles(data, roster, guard_path, guard, meta, owners, bags, atlas)
    mirror, series, registered = census.source_snapshots(data, meta, analog["guard"]["mirrors"])
    components, known, legacy, census_stamp = registered_components(
        data, native_receipt, guard_path, analog, mirror, series,
    )

    index_path = data / INDEX
    index_manifest, index = _published(index_path)
    index_file = index_path / "index.json"
    census.checked(index_file, analog["index"])
    store_path = data / census.LIBRARY
    store = SpectrumStore(store_path)

    @cache
    def stamp(path: Path):
        return receipt.file_digest(path.resolve())

    def signature(path: Path, expected: dict):
        if stamp(path) != expected:
            raise ValueError(f"published spectrum index addresses other source bytes: {path}")

    for file, digest in index_manifest["definition"]["inputs"].items():
        signature(store_path / file, digest)

    # Fail early on any stale native candidate or acquisition input. This
    # projection supplies no identifiers or labels to the retrieval arm.
    candidate_drawings = drawings(data, roster, pl.read_parquet(candidates_path, columns=["row", "key"]))
    candidate_drawings.write_parquet(out / "drawings.parquet")
    del candidate_drawings
    graph = Path(roster["stores"]["packed"])
    packed = Path(roster["stores"]["spectra"])
    signature(graph / "packed.json", roster["inputs"]["packed_graph"])
    query_store = data / census.META.parent
    _check_spectra(PackedSpectra.load(packed), SpectrumStore(query_store), active)
    packed_files = SPECTRA_INPUTS + (("packed.json",) if (packed / "packed.json").exists() else ())
    stores = {"packed": store_stamps(packed, packed_files, stamp),
              "query_store": store_stamps(query_store, STORE_FILES, stamp),
              "reference_store": store_stamps(store_path, STORE_FILES, stamp),
              "graph": store_stamps(graph, ("packed.json",), stamp)}

    raw, reserved, external, c3_blocked, held = held_queries(data, guard, analog, store, selection, meta)
    held_rows = np.unique(np.concatenate([legacy, c3_blocked, *[item.rows for item in reserved]]))
    if (held_rows < 0).any() or (held_rows >= len(store)).any():
        raise ValueError("a held acquisition veto addresses another physical store")
    allowed_components = ~np.isin(components, np.unique(components[np.union1d(held_rows, active)]))
    key_field = np.full(store.mol_id.max() + 1, -1, dtype=np.int32)
    allowed_owners = owners.filter(~pl.col("key").is_in(veto.implode()))
    key_field[allowed_owners["mol_id"].to_numpy()] = allowed_owners.select(
        pl.col("key").rank("dense"),
    ).to_series().to_numpy()
    physical = key_field[store.mol_id]
    allowed = fit[allowed_components[fit] & (physical[fit] >= 0)]
    if not len(allowed):
        raise ValueError("the certified fit has no eligible reference acquisitions")
    public = ~np.isin(store.lib_id[allowed], [LIB_INDEX[name] for name in ("enveda-180", "enveda-np-examples", "unknown")])
    exact_rows = allowed[public & store.high_res[allowed]]
    pivots = choose_pivots(bags, np.diff(store.peak_off))
    blocked = self_exclusions(pivots, store, physical, allowed, exact_rows)
    print(f"preflight sealed {bags.height:,} bags, {len(active):,} scans and {len(allowed):,} allowed references",
          flush=True)
    provisional = retrieve_donors(pivots, blocked, store, store, index, atlas,
                                  allowed_rows=allowed, exact_rows=exact_rows, width=provisional_width,
                                  search_depth=search_depth, workers=min(4, grant()), precursor_da=PRECURSOR_DA,
                                  prefix_depth=SEARCH_DEPTH if width_fields else None)
    referenced = census._rows(provisional, "lib_row")
    contained, contaminated, witnesses, replay = copy_replay(raw, reserved, external, active, referenced, limit)
    components = copy_components(mirror, np.concatenate([known, contained]))
    exposure = cohort_exposures(witnesses, components, active, member_scans)
    external_block = np.union1d(held_rows, contaminated)
    fit_veto = np.isin(components[active], np.unique(components[external_block]))
    bad_scans = active[fit_veto]
    bad = (bags.select("bag_id", "spectra").explode("spectra", empty_as_null=False)
           .filter(pl.col("spectra").is_in(pl.Series(bad_scans).implode())).select("bag_id").unique().sort("bag_id"))
    final = compact(provisional, components, np.union1d(active, external_block), bad["bag_id"],
                    donor_width=donor_width)

    ref_structures = atlas.filter(pl.col("mol_id").is_in(pl.Series(store.mol_id[final["lib_row"].to_numpy()]).implode()))
    for table, name in ((final, "donors"), (ref_structures, "reference_structures"),
                        (bad, "blocked-fit-bags"), (witnesses, "held-copy-witnesses")):
        table.write_parquet(out / f"{name}.parquet")
    pl.DataFrame(contained, schema=["query_row", "reference_row"], orient="row").write_parquet(out / "fit-copy-witnesses.parquet")
    roles = {"bags": bags_path, "candidates": candidates_path, "drawings": out / "drawings.parquet",
             "donors": out / "donors.parquet", "reference_structures": out / "reference_structures.parquet"}
    tables = {name: {"path": path.name if path.parent == out else str(path.resolve()), "digest": stamp(path)}
              for name, path in roles.items()}
    # Only the completed donor roster is compared with the truth.
    truths = pl.scan_parquet(candidates_path).filter("is_true").select("bag_id", "key").collect()
    same = truths.join(
        final.filter("exact_eligible").select("bag_id", "key"), on=("bag_id", "key"), how="semi")
    result = {
        "format": FORMAT, "tables": tables, "stores": stores, "lane": "fit", **width_fields,
        "native_roster": native_receipt,
        "scope": "signed strict Stage 3 fit and independently acquired references, one blind retrieval pivot per bag",
        "fit_requires_exclusion": bad.height > 0,
        "blocked_fit_bags": {"path": "blocked-fit-bags.parquet", "digest": stamp(out / "blocked-fit-bags.parquet")},
        "new_held_copy_exposures": exposure,
        "inputs": inputs | held | {
            "fit_copy_receipt": census_stamp, "index": receipt.file_digest(index_file), "index_generation": index.path.name,
            "guard": receipt.file_digest(guard_path), "analog_guard": receipt.file_digest(analog_path),
            "registered_processed": registered,
        },
        "outputs": {file.name: stamp(file) for file in out.glob("*.parquet")},
        "retrieval": {
            "provisional_depth": search_depth, "provisional_width": provisional_width,
            "width": donor_width, "precursor_da": PRECURSOR_DA,
            "query_bags": bags.height, "native_query_scans": len(active),
            "admitted_reference_scans": len(allowed), "admitted_exact_scans": len(exact_rows),
            "provisional_pairs": provisional.height, "retained_pairs": final.height,
            "supported_bags": final["bag_id"].n_unique(), "truth_with_independent_exact_ref": same.height,
            "blocked_fit_scans": len(bad_scans), "blocked_fit_bags": bad.height,
            "excluded_native_scans_in_sealed_backbone_fit": int(np.isin(bad_scans, member_scans).sum()),
        } | replay,
        "source": receipt.source_digests(),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--slate", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-replay-pairs", type=int, default=180_000_000)
    parser.add_argument("--donor-width", type=int, default=FINAL_WIDTH)
    args = parser.parse_args()
    if args.max_replay_pairs < 1:
        parser.error("physical copy replay must have a positive window budget")
    data = args.data.resolve()
    native = args.slate or data / census.UNIFIED / "lists-s3-strict"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fit-refs-", dir=args.out.parent) as scratch:
        stage = Path(scratch) / "fit"
        stage.mkdir()
        with usage.Scope() as scope:
            report = run(data, native, stage, args.max_replay_pairs, donor_width=args.donor_width)
        report["usage"] = scope.report()
        receipt.write(stage / "input.json", report)
        stage.rename(args.out)
    print(json.dumps(report["retrieval"] | {"usage": report["usage"]}, indent=1), flush=True)


if __name__ == "__main__":
    main()
