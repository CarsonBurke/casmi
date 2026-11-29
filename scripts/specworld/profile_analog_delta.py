"""Stage signed fold-0 acquisition pairs and replay the compiled analog reader at zero LR."""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from casmi import compile_cache, receipt, usage
from casmi.analog_ctx.alignment import FragmentIndex
from casmi.cache import locked, random_access
from casmi.chem import morgan_cache, pack_morgan, parse_adduct
from casmi.cuda_graph import StaticBatch, compiled
from casmi.e2s.isomers import IsomerStore
from casmi.e2s.kpack import PackedStore
from casmi.forward.refit import require_reference_prefix
from casmi.specworld.analog_delta import AnalogDeltaReader
from casmi.specworld.analog_delta_training import CATALOGUE, AnalogBatch, analog_objective
from casmi.specworld.analog_neighbors import closest_controls, condition_scans
from casmi.specworld.data import check_unsealed
from casmi.specworld.training import BucketStep, FitThroughput, training_device
from casmi.specworld.union_library import CE_GAP, acquisition_conditions
from casmi.structure.graph import MAX_ATOMS, graph_cache
from casmi.training import EMA
from scripts.ceiling_audit.identifiability import versioned_ce
from scripts.diffspec_align.geometry import GEOMETRY, GraphStore
from scripts.diffspec_align.peaks import PEAKS, PeakStore, reference_peaks, soft_observed
from scripts.frag_physics.roster import Inputs, read
from scripts.modifinder_align.peaks import exact_mass
from scripts.neuralms.fitdata import V4_CORPUS
from scripts.specworld.analog_delta_coverage import donor_bank
from scripts.specworld.analog_delta_geometry import project_shifts
from scripts.specworld.physics_data import FitData, open_signed_fit
from scripts.specworld.prepare_union_native_shard import _nomination
from scripts.specworld.union_spectrum_views import open_v4_slots

FORMAT = "casmi-specreader-analog-fold0-profile-v2"
ROSTER_FORMAT = "casmi-specreader-v4-hard-negatives-v1"
GEOMETRY_FORMAT = "casmi-specreader-analog-training-geometry-v1"
QUARTER_FORMAT = "casmi-specreader-analog-quarter-geometry-v1"
RESERVE_FORMAT = "casmi-specreader-analog-reserve-v1"
NEAR63_FORMAT = "casmi-analog-val-nearest63-geometry-v1"
FULL_NEAR_FORMAT = "casmi-analog-v4-near-geometry-v1"
ROOT = Path("data/tmp/ranker_union_20261128")
DATA = Path("data")
K = 4
BIRTHS = 12
CANDIDATES = 16
MINIMUM = .50
NULLS = 4


def profile_slate(inputs, source, physical, slots, count):
    folder = ROOT / "matched-formula-stack/k40-fold0-nomination"
    manifest, spec, sealed = _nomination(folder, 0, 512, inputs)
    if manifest["scope"]["excluded_fold"] != 0:
        raise ValueError("fold-0 profile nomination descends from a different cross-fit fold")
    nominees = pl.read_parquet(inputs.bind(folder / spec["folder"] / "nominations.parquet")).join(
        sealed, on=["qid", "metric_key", "isomer_row"], how="semi",
    )
    audit = read(inputs.bind(V4_CORPUS / "manifest.json", source.binding["corpus"]))
    forbidden = pl.read_parquet(inputs.bind(V4_CORPUS / "blocked-keys.parquet",
                                            audit["outputs"]["blocked-keys.parquet"]))
    nominees = nominees.join(forbidden, on="metric_key", how="anti")
    qids = physical.select("qid").slice(spec["query_start"], spec["query_stop"] - spec["query_start"])
    route = (slots.join(qids, on="qid", how="semi").sort("qid", "slot")
             .unique("qid", keep="first", maintain_order=True))
    owners = source.members.select("key", "formula", qid="mol_id")
    nominees = (nominees.join(owners.select("qid", truth_key="key", truth_formula="formula"), on="qid", validate="m:1")
                .filter((pl.col("metric_key") != pl.col("truth_key")) & (pl.col("formula") == pl.col("truth_formula")))
                .sort("qid", "source_rank"))
    route = route.join(nominees.select("qid").unique(), on="qid", how="semi").sort("qid").head(count)
    if len(route) != count:
        raise ValueError(f"the signed profile part lacks {count} competitive owners with paired acquisitions")
    nominees = nominees.join(route.select("qid"), on="qid", how="semi").group_by("qid", maintain_order=True).head(8)
    fit = FitData(source=source)
    qid = route["qid"].to_numpy()
    member = np.searchsorted(fit.owners, qid)
    if not np.array_equal(fit.owners[member], qid):
        raise ValueError("profile owners escaped the signed V4 roster")
    rows, keys, valid = fit._select_slates(member, 7)
    legacy = pl.DataFrame({"qid": np.broadcast_to(qid[:, None], rows.shape)[valid],
                           "key": keys[valid].tolist(), "row": rows[valid]})
    native = inputs.bind(source.packed.parent / "smiles.parquet")
    legacy = legacy.join(pl.scan_parquet(native).select("row", "smiles").collect(),
                         on="row", validate="m:1").select("qid", "key", "smiles")
    index = IsomerStore(unmasked=True)
    marker = index.path / "meta.json"
    inputs.bind(marker, manifest["inputs"][str(marker.resolve())])
    rows = nominees["isomer_row"].to_numpy()
    v7 = nominees.select("qid", key="metric_key").with_columns(pl.Series("smiles", index.smiles(rows)))
    catalogue = pl.concat((legacy, v7)).unique(["qid", "key"], keep="first", maintain_order=True)
    if catalogue.join(forbidden, left_on="key", right_on="metric_key", how="semi").height:
        raise ValueError("profile nominee overlaps the V4 exact-key embargo")
    positive = owners.select("qid", "formula", truth_key="key")
    candidates = catalogue.join(positive, on="qid", validate="m:1").with_columns(
        positive=pl.col("key") == pl.col("truth_key"))
    if candidates.group_by("qid").agg(pl.col("positive").sum()).filter(pl.col("positive") != 1).height:
        raise ValueError("profile requires one admitted truth per slate")
    candidates = candidates.with_columns(
        pl.when("positive").then(0).otherwise(CATALOGUE).cast(pl.UInt8).alias("source_flags"),
    )
    return route, candidates, native, index, nominees["isomer_row"].unique().to_numpy()


def signed_slots(source, inputs, fold):
    roles = "selection-roles" if fold == 4 else "family-routes"
    slots, route_proof = open_v4_slots(ROOT / "formula-recipients", ROOT / roles, fold)
    if Path(route_proof["raw"]).resolve() != source.raw.path.resolve():
        raise ValueError("fold-0 controls use different physical acquisition ordinals")
    for filename, stamp in route_proof["physical"].items():
        path = source.raw.path / filename
        live = receipt.raw_file_identity(path)
        if live == stamp or receipt.file_identity(path) == stamp:
            continue
        # The signed fit loader verifies the exact vocabulary against
        # the source acquisition metadata. A refreshed ctime is benign
        # when inode, size and content mtime still match.
        if filename == "adducts.txt" and live[:4] == stamp[:4]:
            inputs.bind(path, source.binding["adduct_vocab"])
            continue
        raise ValueError(f"control receipt changed physical file {filename}")
    physical = pl.read_parquet(inputs.bind(ROOT / f"formula-recipients/fold{fold}.parquet", route_proof["queries"]))
    return slots, physical, route_proof


def prep(out, owners_per_tile):
    inputs = Inputs()
    source = open_signed_fit(read_peak_features=False)
    slots, physical, route_proof = signed_slots(source, inputs, 0)
    route, candidates, native, store, isomer_rows = profile_slate(
        inputs, source, physical, slots, 2 * owners_per_tile,
    )
    result = pack_geometry(out, source, route, candidates, native, store, isomer_rows,
                           inputs, fold=0, owners_per_tile=owners_per_tile, candidate_width=CANDIDATES)
    return result | {"format": FORMAT, "slots": route_proof, "code": receipt.source_digests()}


def prepare_reserve(out, owners_per_tile):
    """Project the existing independent reserve for criterion-only checkpoint selection."""
    from scripts.specworld.union_native_stock import SELECTION_SHA
    from scripts.specworld.union_selection_roles import SELECTION

    inputs = Inputs()
    source = open_signed_fit(read_peak_features=False)
    slots, physical, proof = signed_slots(source, inputs, 4)
    folder = ROOT / "selection-roles"
    selected_path = inputs.bind(folder / "manifest.json", SELECTION_SHA)
    selected = read(selected_path)
    keys = pl.read_parquet(inputs.bind(folder / "keys.parquet", selected["outputs"]["keys.parquet"]))
    selections = pl.read_parquet(
        inputs.bind(DATA / SELECTION / "roster.parquet", selected["inputs"]["selection_roster"]),
        columns=["mol_id", "metric_key", "formula"],
    )
    truth = keys.select("qid", "metric_key").join(
        selections.rename({"mol_id": "qid"}), on=["qid", "metric_key"], validate="1:1",
    )
    corpus = pl.read_parquet(inputs.bind(DATA / "corpus/structures.parquet"),
                             columns=["mol_id", "smiles", "formula"])
    truth = truth.join(corpus.rename({"mol_id": "qid"}).cast({"qid": pl.Int64}),
                       on=["qid", "formula"], validate="1:1")
    if len(truth) != 134 or not truth.select("qid").sort("qid").equals(physical.select("qid")):
        raise ValueError("reserve truths differ from the signed independent owner order")
    shelf = ROOT / "matched-formula-stack/reserve/slate"
    receipt_path = inputs.bind(shelf / "manifest.json")
    manifest = read(receipt_path)
    if (manifest["panel"] != "plateau-reserve"
            or manifest["physical_sources"]["selection"] != receipt.file_digest(selected_path)):
        raise ValueError("reserve candidate slate belongs to a different owner inventory")
    nominated = pl.read_parquet(
        inputs.bind(shelf / "slate.parquet", manifest["outputs"]["slate.parquet"]),
        columns=["qid", "metric_key", "formula", "isomer_row", "source_rank"],
    )
    negative = nominated.join(truth.select("qid", "formula"), on=["qid", "formula"], how="semi").join(
        truth.select("qid", "metric_key"), on=["qid", "metric_key"], how="anti",
    ).sort("qid", "source_rank").group_by("qid", maintain_order=True).head(12)
    print(f"quarter reserve exact independent shelf: {len(truth)} truths plus {len(negative)} rivals", flush=True)
    store = IsomerStore(unmasked=True)
    inputs.bind(store.path / "meta.json")
    ids = negative["isomer_row"].to_numpy()
    negative = negative.with_columns(smiles=pl.Series(store.smiles(ids)))
    columns = ["qid", "metric_key", "formula", "smiles", "positive", "source_flags"]
    candidates = pl.concat((
        truth.with_columns(positive=pl.lit(True), source_flags=pl.lit(0, dtype=pl.UInt8)).select(columns),
        negative.with_columns(positive=pl.lit(False),
                              source_flags=pl.lit(CATALOGUE, dtype=pl.UInt8)).select(columns),
    )).rename({"metric_key": "key"}).sort("qid", "key")
    if candidates.select("qid", "key").is_duplicated().any():
        raise ValueError("reserve candidates require one drawing per exact key")
    route = physical.select("qid", condition_scan=pl.col("spectra").list.first(),
                            component=pl.lit(-1, dtype=pl.Int32))
    route = route.join(slots.select("qid", "condition_scan", "swap_qid", "peak_scan"),
                       on=["qid", "condition_scan"], how="left", validate="1:1")
    native = inputs.bind(source.packed.parent / "smiles.parquet")
    stage = pack_geometry(out, source, route, candidates, native, store, np.unique(ids), inputs, fold=4,
                          owners_per_tile=owners_per_tile,
                          candidate_width=int(candidates.group_by("qid").len()["len"].max()))
    return stage | {"format": RESERVE_FORMAT, "slots": proof, "shelf": receipt.file_digest(receipt_path)}


def shared_shard(out, roster, fold, first, stop, owners_per_tile, *, development=False, quarter=False, near=None,
                 retrieval_device="cpu", donor_bank_path=None):
    """Consume a signed shard of the shared release or a fold-0 development source."""
    from scripts.specworld.fragment_reader_roster import open_fold

    began = time.perf_counter()
    inputs = Inputs()
    roster_manifest = inputs.bind(roster / "manifest.json")
    publication = read(roster_manifest)
    if development or quarter:
        # A producer may publish a development partition before the
        # aggregate ledger exists. Its role cannot be used for a real fit.
        subdir, manifest = roster, publication
    else:
        if (publication["format"] != ROSTER_FORMAT or publication["owners"] != 240_400
                or [part["fold"] for part in publication.get("parts", [])] != list(range(4))
                or any(set(part["sources"]) != {"catalogue", "writer", "edits"}
                       for part in publication["parts"])):
            raise ValueError("analog fit geometry requires all three signed sources and all four V4 folds")
        part = publication["parts"][fold]
        subdir = check_unsealed(roster / part["path"])
        manifest = read(inputs.bind(subdir / "manifest.json", part["manifest"]))
        if manifest["owners"] != part["owners"] or manifest["sources"] != part["sources"]:
            raise ValueError("partition differs from the signed aggregate release")
    if manifest["fold"] != fold or not 0 <= first < stop <= manifest["owners"]:
        raise ValueError("invalid shard of the signed fit roster")
    if quarter and (fold, first, stop, manifest["owners"]) != (0, 0, 60_941, 60_941):
        raise ValueError("the quarter-data fit must cover the entire signed fold 0")
    checked = open_fold(DATA, subdir, fold, development=development) if near is None else None
    addresses = (checked.owners if checked is not None else pl.read_parquet(
        inputs.bind(subdir / "owners.parquet", manifest["outputs"]["owners.parquet"]),
    ))
    source = open_signed_fit(read_peak_features=False)
    slots, physical, route_proof = signed_slots(source, inputs, fold)
    if not addresses.select("qid").equals(physical.select("qid")):
        raise ValueError("candidate and acquisition owner orders disagree")
    native = inputs.bind(source.packed.parent / "smiles.parquet")
    native_drawings = pl.read_parquet(native, columns=["row", "smiles"])
    truth = (addresses.slice(first, stop - first).select("qid", "formula", key="truth_key").join(
        source.members.select("row", "formula", "key", qid="mol_id"), on=["qid", "formula", "key"],
        how="inner", validate="1:1", maintain_order="left",
    ).join(native_drawings, on="row", validate="m:1", maintain_order="left"))
    if len(truth) != stop - first:
        raise ValueError("candidate shard truth is inconsistent with the V4 graph store")
    route = physical.slice(first, len(truth)).select("qid", condition_scan=pl.col("spectra").list.first())
    route = route.join(slots.select("qid", "condition_scan", "swap_qid", "peak_scan"),
                       on=["qid", "condition_scan"], how="left", validate="1:1", maintain_order="left")
    store = None
    if near is None and "catalogue" in manifest["sources"]:
        store = IsomerStore(unmasked=True)
        marker = store.path / "meta.json"
        inputs.bind(marker, manifest["inputs"][str(marker.resolve())])
    width = int(addresses.slice(first, len(truth))["negative_count"].max()) + 1
    forbidden_components = []
    near_rows = near_digest = near_validation = None
    withheld = []
    withheld_swaps = 0
    near_source_owners = {}
    if near is not None:
        tape, tape_sha256, validation, validation_sha256, width = near
        near_rows, near_digest, near_validation, forbidden_components, withheld, held_qids = near_candidates(
            tape, tape_sha256, validation, validation_sha256, truth, source, inputs, fold, width,
        )
        truth = truth.filter(~pl.col("qid").is_in(withheld))
        route = route.join(truth.select("qid"), on="qid", how="semi", maintain_order="left")
        held_swap = pl.col("swap_qid").is_in(held_qids).fill_null(False)
        withheld_swaps = int(route.select(held_swap.sum()).item())
        route = route.with_columns(pl.when(held_swap).then(None).otherwise(pl.col(name)).alias(name)
                                   for name in ("swap_qid", "peak_scan"))
        sizes = near_rows.group_by("qid").len().sort("qid")
        if not sizes["qid"].equals(truth["qid"].cast(pl.Int64)):
            raise ValueError("near-first rows must leave a rival for each ordered training owner")
        near_offsets = np.r_[0, np.cumsum(sizes["len"].to_numpy(), dtype=np.int64)]
        near_source_owners = {name: near_rows.filter((pl.col("source_flags") & bit) != 0)["qid"].n_unique()
                              for name, bit in (("catalogue", 1), ("writer", 2), ("edits", 4))}
    context = geometry_context(source, inputs, fold, forbidden_components=forbidden_components,
                               retrieval_device=retrieval_device, donor_bank_path=donor_bank_path)
    binding = {
        "roster": receipt.file_digest(roster_manifest), "candidate_width": width, "tile_owners": owners_per_tile,
        "code": receipt.file_digest(Path(__file__)), "first": first, "stop": stop,
        "input_files": dict(inputs.digests), "near_roster": near_digest, "retrieval_device": retrieval_device,
    }
    progress_path = out / "progress.json"
    tiles, unsupported = [], 0
    staging_seconds = {}
    completed, shape = 0, None
    recoverable = quarter or near is not None
    if recoverable and progress_path.exists():
        progress = read(progress_path)
        if progress["binding"] != binding:
            raise ValueError("the recoverable quarter geometry belongs to another input or projection")
        tiles, unsupported = progress["files"], progress["unsupported_native_pairs"]
        staging_seconds = progress.get("staging_wall_s", {})
        completed, shape = progress["owners"], progress["shape"]
        if not 0 <= completed <= len(truth) or completed != sum(item["owners"] for item in tiles):
            raise ValueError("quarter partial tile counts do not cover the committed owner prefix")
        for item in tiles:
            path = out / item["name"]
            inputs.bind(path, {name: item[name] for name in ("bytes", "sha256")})
    stride = max(4, (1024 + owners_per_tile - 1) // owners_per_tile) * owners_per_tile if recoverable else len(truth)
    columns = ["qid", "key", "formula", "smiles", "source_flags", "positive"]
    for offset in range(completed, len(truth), stride):
        count = min(stride, len(truth) - offset)
        owners = truth.slice(offset, count)
        if near_rows is None:
            begin, end = (int(checked.owner_offsets[i]) for i in (first + offset, first + offset + count))
            negatives = checked.negatives.slice(begin, end - begin).rename({"metric_key": "key"})
            isomer_rows = negatives["isomer_row"].drop_nulls().unique().to_numpy()
        else:
            begin, end = near_offsets[offset], near_offsets[offset + count]
            negatives = near_rows.slice(int(begin), int(end - begin))
            isomer_rows = np.empty(0, np.int64)
        candidates = pl.concat((
            owners.with_columns(source_flags=pl.lit(0, dtype=pl.UInt8), positive=pl.lit(True)).select(columns),
            negatives.with_columns(positive=pl.lit(False)).select(columns),
        )).sort("qid", "key")
        stage = pack_geometry(
            out, source, route.slice(offset, count), candidates, native_drawings, store, isomer_rows, inputs,
            fold=fold, owners_per_tile=owners_per_tile, candidate_width=width, context=context,
            first_tile=len(tiles),
        )
        tiles.extend(stage["files"])
        shape = stage["shape"]
        unsupported += stage["unsupported_native_pairs"]
        for phase, seconds in stage["staging_wall_s"].items():
            staging_seconds[phase] = staging_seconds.get(phase, 0.) + seconds
        if recoverable:
            receipt.write(progress_path, {
                "binding": binding, "files": tiles, "unsupported_native_pairs": unsupported,
                "owners": offset + count, "shape": shape,
                "staging_wall_s": staging_seconds,
            })
            print(f"packed {offset + count}/{len(truth)} owners ({len(tiles)} tiles)", flush=True)
    kind = FULL_NEAR_FORMAT if near is not None else QUARTER_FORMAT if quarter else FORMAT if development else GEOMETRY_FORMAT
    return {"format": kind, "shape": shape, "files": tiles, "owners": route["qid"].to_list(),
                    "fit": source.binding, "inputs": inputs.digests,
                    "unsupported_native_pairs": unsupported,
                    "slots": route_proof, "code": receipt.source_digests(), "pools": sorted(manifest["sources"]),
                    "fold": fold, "first": first, "stop": stop, "roster": receipt.file_digest(roster_manifest),
                    "checked_roster": checked.binding if checked is not None else receipt.file_digest(subdir / "manifest.json"),
                    "near_roster": near_digest, "near_validation": near_validation,
                    "forbidden_components": forbidden_components, "withheld": withheld,
                    "withheld_swap_recipients": withheld_swaps, "near_source_owners": near_source_owners,
                    "staging_wall_s": staging_seconds, "prepare_attempt_wall_s": time.perf_counter() - began}


def near_candidates(tape, tape_sha256, validation, validation_sha256, truth, source, inputs, fold, width):
    proof = inputs.bind(validation, validation_sha256)
    val = pl.read_parquet(proof).select(pl.col("qid").cast(pl.Int64), "metric_key")
    rows = pl.read_parquet(inputs.bind(tape, tape_sha256)).select(
        pl.col("qid").cast(pl.Int64), pl.col("rank").cast(pl.Int32), key="metric_key", smiles="smiles", formula="formula",
        source_flags=pl.col("source_flags").cast(pl.UInt8),
    )
    truth_ids = truth.select(pl.col("qid").cast(pl.Int64), truth_key="key", truth_formula="formula")
    _, donors, _, _ = donor_bank(DATA, inputs)
    anchors = val.join(donors.select("qid", "metric_key", "component"), on=["qid", "metric_key"], validate="1:1")
    if not len(anchors) or len(anchors) != len(val):
        raise ValueError("the full validation role differs from the signed V4 owners")
    forbidden_components = sorted(anchors["component"].unique().to_list())
    siblings = donors.filter(pl.col("component").is_in(forbidden_components))
    withheld = sorted(siblings.join(truth_ids, on="qid", how="semi")["qid"].to_list())
    rows = rows.join(truth_ids.select("qid"), on="qid", how="semi").filter(~pl.col("qid").is_in(withheld))
    truth_ids = truth_ids.filter(~pl.col("qid").is_in(withheld))
    joined = rows.join(truth_ids, on="qid", how="left", validate="m:1")
    if (rows.select("qid", "key").is_duplicated().any() or rows["qid"].n_unique() != len(truth_ids)
            or joined.filter(pl.col("truth_key").is_null() | (pl.col("key") == pl.col("truth_key"))
                             | (pl.col("formula") != pl.col("truth_formula"))).height
            or rows.null_count().sum_horizontal().item() or not rows["source_flags"].is_between(1, 7).all()):
        raise ValueError("shared near-first rows must cover the signed owners, exact keys, formulas and source bits")
    audit = read(inputs.bind(V4_CORPUS / "manifest.json", source.binding["corpus"]))
    blocked = pl.read_parquet(inputs.bind(V4_CORPUS / "blocked-keys.parquet", audit["outputs"]["blocked-keys.parquet"]))
    if not rows.join(blocked.select(key="metric_key"), on="key", how="semi").is_empty():
        raise ValueError("shared near-first rows contain an embargoed key")
    banned = donors.filter((pl.col("fold") != fold) | pl.col("component").is_in(forbidden_components))
    rows = (rows.join(banned.select(key="metric_key"), on="key", how="anti").sort("qid", "rank", "key")
            .group_by("qid", maintain_order=True).head(width - 1).sort("qid", "key"))
    return (rows, receipt.file_digest(tape), receipt.file_digest(proof), forbidden_components, withheld,
            siblings["qid"].to_list())


def geometry_context(source, inputs, fold, *, forbidden_components=(), forbidden_qids=(), retrieval_device="cpu",
                     donor_bank_path=None):
    bank, owners, signed, _ = donor_bank(DATA, inputs)
    if retrieval_device == "cuda":
        from casmi.specworld.analog_neighbors_cuda import CudaNeighbourIndex

        if not os.environ.get("MLQ_JOB_ID"):
            raise RuntimeError("CUDA geometry staging must run under mlq and gpuscope")
        bank = CudaNeighbourIndex(bank, training_device())
    if forbidden_qids:
        veto = owners.filter(pl.col("qid").is_in(list(forbidden_qids)))
        if len(veto) != len(set(forbidden_qids)):
            raise ValueError("a held owner is absent from the signed donor inventory")
        forbidden_components = set(forbidden_components) | set(veto["component"].to_list())
    library = DATA / "library/spectra_store"
    metadata = pl.read_parquet(inputs.bind(library / "meta.parquet"),
                               columns=["adduct", "mode", "precursor_mz", "spec_id", "mol_id"])
    identity = ["spec_id", "mol_id"]
    raw_metadata = pl.read_parquet(inputs.bind(source.raw.path / "meta.parquet"), columns=identity)
    require_reference_prefix(raw_metadata, metadata.select(identity))
    metadata = metadata.drop(identity).with_row_index("spec_row").cast({"spec_row": pl.Int64})
    energies = versioned_ce(library, DATA, inputs)
    lanes = ["adduct", "mode", "unit"]
    scans = acquisition_conditions(metadata, signed.select("scan", "owner"), "scan", energies)
    allowed = pl.col("fold") != fold
    if forbidden_components:
        allowed &= ~pl.col("component").is_in(list(forbidden_components))
    eligible = owners.filter(allowed).select("owner")
    scans = scans.join(eligible, on="owner", how="semi")
    copies = owners["group"].rank("dense").to_numpy()
    donor_tables = scans.partition_by(lanes, as_dict=True)

    @lru_cache(maxsize=64)
    def conditioned(lane, energy):
        available = donor_tables.get(lane)
        chosen = np.full(len(owners), -1, np.int32)
        if available is not None:
            row, scan, ce = (available[c].to_numpy() for c in ("owner", "scan", "energy"))
            chosen = condition_scans(row, scan, np.zeros(len(row), np.int8), ce, len(owners), 0,
                                     energy if energy is not None else np.nan, CE_GAP)
        owner = np.flatnonzero(chosen >= 0)
        scan = chosen[owner]
        mass = source.raw.precursor_mz[scan]
        finite = np.flatnonzero(np.isfinite(mass))
        order = finite[np.lexsort((scan[finite], mass[finite]))]
        chosen.flags.writeable = False
        return chosen, (mass[order], scan[order], copies[owner[order]])

    packed = PackedStore(source.packed)
    for array in (source.raw.mz, source.raw.intensity, packed.atom_feat, packed.bonds,
                  packed.bond_feat, packed.frag_lo, packed.formula_mass):
        random_access(array)
    peak_store = PeakStore(source.raw)

    @lru_cache(maxsize=256)
    def fragment(drawing):
        return FragmentIndex.from_store(packed, drawing)

    @lru_cache(maxsize=32768)
    def donor_reference(drawing, scan, atoms):
        return reference_peaks(peak_store.read(scan), fragment(drawing), atoms)

    frozen = None
    if donor_bank_path is not None:
        from scripts.specworld.analog_donor_references import DonorReferenceTape

        frozen = DonorReferenceTape(donor_bank_path, source, inputs)
    return bank, owners, metadata, energies, lanes, copies, conditioned, packed, peak_store, donor_reference, frozen


def retrieve_donor_lanes(route, candidates, names, fps, bank, lanes, copies, conditioned, fold):
    """Gather distinct requests by acquisition lane and scatter back to the signed slate order."""
    owner_qids = route["qid"].to_numpy()
    candidate_qids = candidates["qid"].to_numpy()
    offsets = np.searchsorted(candidate_qids, owner_qids)
    if not len(owner_qids) or np.any(offsets >= len(candidate_qids)) or not np.array_equal(
        candidate_qids[offsets], owner_qids,
    ):
        raise ValueError("a signed acquisition lacks its candidate rows")
    offsets = np.r_[offsets, len(candidates)]
    owner_index = np.repeat(np.arange(len(route), dtype=np.int32), np.diff(offsets))
    if not np.array_equal(candidate_qids, owner_qids[owner_index]):
        raise ValueError("candidate rows escaped the signed acquisition owners")
    name_ids = np.searchsorted(names.to_numpy(), candidates["smiles"].to_numpy())
    fingerprints = np.stack([fps[name].view(np.uint64) for name in names])
    exact_owner = candidates["owner"].to_numpy()
    components = route["component"].to_numpy()
    requests = np.column_stack((name_ids, exact_owner, components[owner_index])).astype(np.int32)
    near = np.full((len(candidates), K), -1, np.int32)
    physical = np.full_like(near, -1)
    quality = np.zeros(near.shape, np.float64)
    controls = [None] * len(route)
    lane_table = route.select(*lanes, "energy").with_row_index("owner_index")
    for (*lane, energy), group in lane_table.partition_by([*lanes, "energy"], as_dict=True).items():
        chosen, control_index = conditioned(tuple(lane), energy if energy is not None and np.isfinite(energy) else None)
        members = group["owner_index"].to_numpy()
        include = np.zeros(len(route), dtype=np.bool_)
        include[members] = True
        ids = np.flatnonzero(include[owner_index])
        distinct, inverse = np.unique(requests[ids], axis=0, return_inverse=True)
        owner, scan, sims = bank.query(
            fingerprints[distinct[:, 0]], chosen, distinct[:, 2], np.full(len(distinct), fold, dtype=np.uint8),
            distinct[:, 1], k=K, minimum=MINIMUM,
        )
        near[ids], physical[ids], quality[ids] = owner[inverse], scan[inverse], sims[inverse]
        for index in members:
            controls[index] = control_index
    precursor = route["precursor_mz"].to_numpy()
    nulls = []
    for index, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        excluded = np.r_[near[start:stop].ravel(), exact_owner[start:stop]]
        nulls.append(closest_controls(*controls[index], precursor[index], copies[excluded[excluded >= 0]], NULLS))
    return offsets, near, physical, quality, nulls


def pack_geometry(out, source, route, candidates, native, store, isomer_rows, inputs, *,
                  fold, owners_per_tile, candidate_width, context=None, first_tile=0, observation_store=None):
    """Project fixed slates and their physical acquisition slots into compiled inputs."""
    expected_owners = route["qid"].sort()
    started = time.perf_counter()
    seconds = dict.fromkeys(("pair_coordinates", "donor_references", "graph_projection", "responses", "tile_io"), 0.)
    bank, owners, metadata, energies, lanes, copies, conditioned, packed, peak_store, donor_reference, frozen = (
        geometry_context(source, inputs, fold) if context is None else context
    )
    route = route.rename({"condition_scan": "scan"})
    if observation_store is None:
        route = acquisition_conditions(metadata, route, "scan", energies)
    if "component" not in route.columns:
        route = route.join(owners.select("qid", "component"), on="qid", validate="m:1")
    route = route.sort("qid")
    if not route["qid"].equals(expected_owners):
        raise ValueError("geometry projection changed the signed acquisition owners")
    candidates = (candidates.join(owners.select("owner", key="metric_key"), on="key", how="left",
                                  validate="m:1", maintain_order="left")
                  .with_columns(pl.col("owner").cast(pl.Int32).fill_null(-1)).sort("qid", maintain_order=True))
    names = candidates["smiles"].unique().sort()
    fps = (dict(zip(store.smiles(isomer_rows), store.fp[isomer_rows], strict=True))
           if store is not None else {})
    missing = names.filter(~names.is_in(pl.Series(list(fps), dtype=pl.String).implode()))
    if len(missing):
        cache = morgan_cache()
        rows = cache.rows(missing, workers=compile_cache.grant())
        idx, _, offsets = cache.arrays()
        fps.update(zip(missing, pack_morgan(idx, offsets, rows), strict=True))
    members = source.members.select("row", "formula", "key", qid="mol_id").join(
        owners.select("qid", "owner", key="metric_key"), on=["qid", "key"], validate="1:1")
    if len(members) != len(owners):
        raise ValueError("analogue molecules must bind to the signed V4 owner and exact-key roster")
    owner_keys = dict(owners.select("qid", "metric_key").iter_rows())
    owner_keys.update(candidates.filter("positive").select("qid", "key").iter_rows())

    mark = time.perf_counter()
    seconds["candidate_coordinates"] = mark - started
    offsets, near, physical, quality, nulls = retrieve_donor_lanes(route, candidates, names, fps, bank, lanes, copies,
                                                                  conditioned, fold)
    plans = []
    for index, view in enumerate(route.iter_rows(named=True)):
        start, stop = offsets[index:index + 2]
        plans.append((view, candidates.slice(int(start), int(stop - start)), near[start:stop], physical[start:stop],
                      quality[start:stop], nulls[index]))
    live = near[near >= 0]
    drawings = native if isinstance(native, pl.DataFrame) else pl.read_parquet(native, columns=["row", "smiles"])
    members = (members.filter(pl.col("owner").is_in(pl.Series(np.unique(live), dtype=pl.UInt32).implode()))
               .join(drawings, on="row", validate="m:1"))
    print(f"retrieved {len(live)} donor lanes for {len(expected_owners)} owners "
          f"in {time.perf_counter() - started:.2f}s", flush=True)
    after_retrieval = time.perf_counter()
    seconds["neighbours_and_controls"] = after_retrieval - mark
    donors = {row["owner"]: row for row in members.iter_rows(named=True)}
    # Appearance hypotheses come from complements of transferred donor
    # fragments. A cold candidate needs only its shared drawn graph.
    cache = graph_cache()
    cache.rows(names, workers=compile_cache.grant())
    print(f"resolved shared drawn graphs in {time.perf_counter() - started:.2f}s", flush=True)
    graph = GraphStore()
    for array in graph.columns.values():
        random_access(array)
    names = pl.concat((members["smiles"], names)).unique()
    graph_rows = dict(zip(names, graph.rows(names), strict=True))
    atom_counts = {name: graph.atom_count(row) for name, row in graph_rows.items()}
    observation = peak_store if observation_store is None else PeakStore(observation_store)
    member_rows = members.sort("row")
    native_rows = member_rows["row"].to_numpy()
    graph_ids = np.array([graph_rows[name] for name in member_rows["smiles"]], np.int64)
    matching = graph.donor_orders(graph_ids, packed, native_rows)
    bound_donors = dict(zip(native_rows[matching], graph_ids[matching], strict=True))
    seconds["graph_lookup_and_binding"] = time.perf_counter() - after_retrieval

    condition_channels = 5
    shape = AnalogBatch(owners_per_tile, owners_per_tile, candidate_width, K, PEAKS, BIRTHS,
                        len(GEOMETRY), condition_channels)
    _, nbytes = shape.layout()
    files = []
    unsupported_pairs = 0
    for start in range(0, len(plans), shape.owners):
        mark = time.perf_counter()
        byte_buffer = torch.zeros(nbytes, dtype=torch.uint8)
        dest = shape.views(byte_buffer)
        items = plans[start:start + shape.owners]
        dest["owner"].fill_(shape.owners)
        dest["owner"][:len(items)].copy_(torch.arange(len(items), dtype=torch.int32))
        lane_rows, context_rows, work = [], [], []
        for owner, (view, slate, near, physical, quality, null) in enumerate(items):
            width = len(slate)
            dest["eligible"][owner, :width].fill_(True)
            dest["positive"][owner, :width].copy_(torch.from_numpy(slate["positive"].to_numpy().copy()))
            dest["source"][owner, :width].copy_(torch.from_numpy(slate["source_flags"].to_numpy().copy()))
            obs = observation.read(view["scan"])
            if len(null) < NULLS or not obs.polarity:
                continue
            swap = view["swap_qid"]
            wrong = None
            if swap is not None:
                wrong = observation.read(view["peak_scan"])
                dest["wrong_eligible"][owner, :width].copy_(
                    torch.from_numpy((slate["key"] != owner_keys[swap]).to_numpy().copy()),
                )
            controls = [peak_store.read(int(scan)) for scan in null]
            c, k = np.nonzero(near >= 0)
            if not len(c):
                continue
            selected = [donors[int(row)] for row in near[c, k]]
            cand = slate["smiles"].to_numpy()[c]
            crows = np.array([graph_rows[s] for s in cand])
            drows = np.array([graph_rows[row["smiles"]] for row in selected])
            scans = physical[c, k]
            keep = np.asarray([
                0 < atom_counts[cn] <= MAX_ATOMS and 0 < atom_counts[dn["smiles"]] <= MAX_ATOMS
                and bound_donors.get(dn["row"]) == dr
                for cn, dn, dr in zip(cand, selected, drows, strict=True)
            ], dtype=bool)
            unsupported_pairs += int((~keep).sum())
            if not keep.any():
                continue
            c, k, cand, crows, drows, scans = (a[keep] for a in (c, k, cand, crows, drows, scans))
            selected = [d for d, ok in zip(selected, keep, strict=True) if ok]
            context_rows.append(np.column_stack(([d["row"] for d in selected], scans)))
            delta = (np.array([exact_mass(formula) for formula in slate["formula"].to_numpy()[c]])
                     - np.array([exact_mass(d["formula"]) for d in selected]))
            lane_rows.append((crows, drows, delta, np.full(len(c), obs.polarity)))
            work.append((owner, c, k, scans, quality[c, k], view["energy"], obs, wrong, controls))
        after_coordinates = time.perf_counter()
        seconds["pair_coordinates"] += after_coordinates - mark
        after_references = after_coordinates
        if work:
            contexts, context = np.unique(np.concatenate(context_rows), axis=0, return_inverse=True)
            if frozen is not None:
                mz, weight, low, high = frozen.gather(contexts[:, 0], contexts[:, 1])
            else:
                peaks = [donor_reference(int(row), int(scan), int(packed.atom_off[row + 1] - packed.atom_off[row]))
                         for row, scan in contexts]
                mz, weight, low, high = (np.stack([getattr(p, field) for p in peaks])
                                         for field in ("mz", "weight", "low", "high"))
            after_references = time.perf_counter()
            crows, drows, delta, charge = (np.concatenate(column) for column in zip(*lane_rows, strict=True))
            projected = project_shifts(graph, crows, drows, context, mz, low, high, delta, charge)
            mz = mz[context]
            weights = weight[context] ** 2
        after_projection = time.perf_counter()
        seconds["donor_references"] += after_references - after_coordinates
        seconds["graph_projection"] += after_projection - after_references
        offset = 0
        for owner, c, k, scans, similarity, energy, obs, wrong, controls in work:
            part = slice(offset, offset + len(c))
            offset = part.stop
            edit, centres, allowed, mapped = (array[part] for array in projected)
            weight = weights[part]
            carrier = parse_adduct(obs.adduct).ion_mz(0.)
            complement = obs.precursor + carrier - centres[..., 2]
            support = edit[..., GEOMETRY.index("support")]
            live_birth = (allowed[..., 2] & (complement > 1.) & (complement < obs.precursor))
            support = np.where(live_birth, support, 0.)
            indices = np.argsort(-support * weight, axis=-1, kind="stable")[:, :BIRTHS]
            birth_support = np.take_along_axis(support, indices, axis=-1)
            birth_mass = np.take_along_axis(complement, indices, axis=-1)
            birth = np.stack((np.where(birth_support > 0., birth_mass, 0.), birth_support), axis=-1)
            targets = np.concatenate((centres.reshape(len(c), -1), birth[..., 0]), axis=-1)
            monitor = np.mean([soft_observed(ref, targets) for ref in controls], axis=0)
            lo, hi = energies[1][scans], energies[2][scans]
            finite = np.isfinite(lo) & np.isfinite(hi)
            midpoint = np.full(len(scans), np.nan, dtype=np.float32)
            midpoint[finite] = (lo[finite] + hi[finite]) * .5
            difference = midpoint - (energy if energy is not None else np.nan)
            conditions = np.stack((mapped, similarity,
                                   np.nan_to_num(difference) / CE_GAP, np.isfinite(difference),
                                   (source.raw.precursor_mz[scans] - obs.precursor) / 500.), axis=-1)
            values = {"donor_peaks": np.stack((mz[part], weight), axis=-1),
                      "edit": edit, "centres": centres, "allowed": allowed,
                      "births": birth, "condition": conditions, "coverage": similarity,
                      "response": soft_observed(obs, targets) - monitor}
            if wrong is not None:
                values["wrong_response"] = soft_observed(wrong, targets) - monitor
            for name, value in values.items():
                dest[name].numpy()[owner, c, k] = value
        after_responses = time.perf_counter()
        seconds["responses"] += after_responses - after_projection
        name = f"tile-{first_tile + len(files)}.npy"
        path = out / name
        np.save(path, byte_buffer.numpy(), allow_pickle=False)
        live_peaks = dest["donor_peaks"][..., 1] > 0.
        files.append({"name": name, **receipt.file_digest(path),
                      "owners": len(items),
                      "live_candidates": int(dest["eligible"].sum()),
                      "paired_candidates": int(dest["wrong_eligible"].sum()),
                      "live_donors": int(live_peaks.any(-1).sum()), "live_peaks": int(live_peaks.sum()),
                      "live_births": int((dest["births"][..., 1] > 0.).sum()),
                      "supported_owners": int(live_peaks.flatten(1).any(-1).sum())})
        seconds["tile_io"] += time.perf_counter() - after_responses
    return {"shape": asdict(shape), "files": files, "fit": source.binding, "inputs": inputs.digests,
            "owners": route["qid"].to_list(), "unsupported_native_pairs": unsupported_pairs, "staging_wall_s": seconds}


def profile(root, out, updates, debug_updates, *, resident=False):
    if not os.environ.get("MLQ_JOB_ID"):
        raise RuntimeError("the CUDA profile must run under mlq and gpuscope")
    device = training_device()
    inputs = Inputs()
    path = inputs.bind(root / "manifest.json")
    spec = read(path)
    if spec["format"] != FORMAT:
        raise ValueError("expected the signed fold-0 debug pack")
    shape = AnalogBatch(**spec["shape"])
    tiles = [torch.from_numpy(np.load(inputs.bind(root / f["name"], {k: f[k] for k in ("bytes", "sha256")}),
                                      allow_pickle=False)) for f in spec["files"]]
    tiles = [tile.to(device) if resident else tile.pin_memory() for tile in tiles]
    model = AnalogDeltaReader(shape.edit_channels, shape.condition_channels).to(device)
    params = list(model.parameters())
    optimizer = torch.optim.AdamW(params, lr=0., weight_decay=0., capturable=True, fused=True)
    ema = EMA(params, .99)
    pool_names = ("catalogue", "writer", "edits")
    pools = spec.get("pools", ["catalogue"])
    quotas = tuple(min(shape.candidates, n) if pool in pools else 0
                   for pool, n in zip(pool_names, (6, 3, 3), strict=True))
    objective = compiled(lambda x: analog_objective(model, x, shape.owners, quotas),
                         variants=1, fullgraph=True, dynamic=False)
    metrics = torch.zeros(6, device=device)
    run = BucketStep(StaticBatch(shape, device), objective, optimizer, metrics, clip=1., ema=ema)
    with FitThroughput() as timing, usage.Scope() as scope:
        for _ in range(5):
            run(tiles[0])
        torch.cuda.synchronize()
        if run.graph is None:
            raise RuntimeError("analog debug update failed to capture")
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        warm = time.monotonic()
        wall = time.perf_counter()
        start.record()
        for i in range(updates):
            run(tiles[i % len(tiles)])
        end.record()
        end.synchronize()
        stop = time.monotonic()
        timing.record_interval(wall, start, end, updates)
        report = timing.report(updates * shape.owners, 240_400, profile=True)
        busy = [value for stamp, value in timing.busy if warm <= stamp <= stop]
        report.update(epochs_reached=0., v4_epoch_equivalents=0., updates=updates,
                      resident=resident,
                      warm_gpu_busy_pct=float(np.mean(busy)) if busy else None, warm_gpu_busy_samples=len(busy),
                      usage=scope.report(), input=inputs.digests[str(path.resolve())])
        if debug_updates:
            before = [p.detach().clone() for p in params]
            average = [p.clone() for p in ema.avg]
            steps = int(ema.n.item())
            optimizer.param_groups[0]["lr"].fill_(.0003)
            doses = torch.empty((debug_updates, len(pool_names)), device=device)
            for i in range(debug_updates):
                run(tiles[i % len(tiles)])
                doses[i].copy_(metrics[3:])
            finite = all(bool(p.isfinite().all()) for p in (*params, *ema.avg))
            changed = sum(not torch.equal(p, v) for p, v in zip(params, before, strict=True))
            avg_changed = sum(not torch.equal(p, v) for p, v in zip(ema.avg, average, strict=True))
            if not finite or not changed or not avg_changed or ema.n.item() != steps + debug_updates:
                raise RuntimeError("debug updates failed to change finite model and EMA weights as planned")
            mined = dict(zip(pool_names, doses.sum(0).to(torch.int64).tolist(), strict=True))
            if any(mined[name] == 0 for name in pools):
                raise RuntimeError("a present proposal pool was never mined during debug")
            report["debug"] = {"updates": debug_updates, "finite": finite, "tensors_changed": changed,
                               "ema_tensors_changed": avg_changed, "mined_by_pool": mined}
    receipt.write(out, report)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    parsers = cli.add_subparsers(required=True, dest="command")
    prepare = parsers.add_parser("prepare")
    prepare.add_argument("out", type=Path)
    prepare.add_argument("--owners-per-tile", type=int, default=32)
    shared = parsers.add_parser("prepare-shared-shard")
    shared.add_argument("roster", type=Path)
    shared.add_argument("out", type=Path)
    shared.add_argument("--fold", type=int, choices=range(4), required=True)
    shared.add_argument("--first", type=int, required=True)
    shared.add_argument("--stop", type=int, required=True)
    shared.add_argument("--owners-per-tile", type=int, default=128)
    shared.add_argument("--development", action="store_true", help="read one sealed fold-0 source partition")
    shared.add_argument("--quarter", action="store_true", help="admit the full three-source fold 0 for fitting")
    shared.add_argument("--near-tape", type=Path)
    shared.add_argument("--near-tape-sha256")
    shared.add_argument("--near-validation", type=Path)
    shared.add_argument("--near-validation-sha256")
    shared.add_argument("--near-width", type=int, help="total candidates per owner, including the exact truth")
    shared.add_argument("--retrieval-device", choices=("cpu", "cuda"), default="cpu")
    shared.add_argument("--donor-reference-tape", type=Path)
    reserve = parsers.add_parser("prepare-reserve")
    reserve.add_argument("out", type=Path)
    reserve.add_argument("--owners-per-tile", type=int, default=32)
    run = parsers.add_parser("profile")
    run.add_argument("source", type=Path)
    run.add_argument("out", type=Path)
    run.add_argument("--updates", type=int, default=2048)
    run.add_argument("--debug-updates", type=int, default=8)
    run.add_argument("--resident", action="store_true")
    args = cli.parse_args()
    if args.command == "prepare-shared-shard":
        near_args = (args.near_tape, args.near_tape_sha256, args.near_validation, args.near_validation_sha256, args.near_width)
        if any(item is not None for item in near_args) and (
            not all(near_args) or args.quarter or args.development or args.near_width < 13
        ):
            cli.error("near-first geometry needs pinned candidate and validation-owner tapes and a width of at least 13")
    out = check_unsealed(args.out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.command != "profile":
        from numba import set_num_threads

        set_num_threads(compile_cache.grant())
        if args.owners_per_tile < 1:
            cli.error("owners per tile must be positive")
        if args.command == "prepare-shared-shard" and (args.quarter or args.near_tape is not None):
            if args.development:
                cli.error("quarter fitting and development are distinct roles")
            near = None
            if args.near_tape is not None:
                near = (check_unsealed(args.near_tape), args.near_tape_sha256,
                        check_unsealed(args.near_validation), args.near_validation_sha256, args.near_width)
            with locked(out.with_name(f".{out.name}.lock")):
                if out.exists():
                    raise FileExistsError(out)
                stage = out.with_name(f".{out.name}.incomplete")
                stage.mkdir(exist_ok=True)
                with usage.Scope() as scope:
                    reference = check_unsealed(args.donor_reference_tape) if args.donor_reference_tape else None
                    result = shared_shard(stage, check_unsealed(args.roster), args.fold, args.first,
                                          args.stop, args.owners_per_tile, quarter=args.quarter, near=near,
                                          retrieval_device=args.retrieval_device, donor_bank_path=reference)
                    receipt.write(stage / "manifest.json", result | {"usage": scope.report()})
                stage.rename(out)
                (out / "progress.json").unlink()
            return
        with TemporaryDirectory(dir=out.parent) as tmp, usage.Scope() as scope:
            stage = Path(tmp) / "tiles"
            stage.mkdir()
            if args.command == "prepare":
                result = prep(stage, args.owners_per_tile)
            elif args.command == "prepare-reserve":
                result = prepare_reserve(stage, args.owners_per_tile)
            else:
                reference = check_unsealed(args.donor_reference_tape) if args.donor_reference_tape else None
                result = shared_shard(stage, check_unsealed(args.roster), args.fold, args.first,
                                      args.stop, args.owners_per_tile, development=args.development,
                                      retrieval_device=args.retrieval_device, donor_bank_path=reference)
            receipt.write(stage / "manifest.json", result | {"usage": scope.report()})
            stage.rename(out)
    else:
        if args.updates < 1 or args.debug_updates < 0:
            cli.error("updates must be positive and debug updates nonnegative")
        profile(check_unsealed(args.source), out, args.updates, args.debug_updates, resident=args.resident)


if __name__ == "__main__":
    main()
