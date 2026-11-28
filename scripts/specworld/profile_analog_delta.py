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
from casmi.chem import morgan_cache, pack_morgan, parse_adduct
from casmi.cuda_graph import StaticBatch, compiled
from casmi.e2s.isomers import IsomerStore
from casmi.e2s.kpack import PackedStore
from casmi.forward.refit import require_reference_prefix
from casmi.molstore import MolStore, mol_cache
from casmi.specworld.analog_delta import AnalogDeltaReader
from casmi.specworld.analog_delta_training import CATALOGUE, AnalogBatch, analog_objective
from casmi.specworld.analog_neighbors import closest_controls, condition_scans
from casmi.specworld.data import check_unsealed
from casmi.specworld.training import BucketStep, FitThroughput, training_device
from casmi.specworld.union_library import CE_GAP, acquisition_conditions
from casmi.structure.graph import MAX_ATOMS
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
    slots, route_proof = open_v4_slots(ROOT / "formula-recipients", ROOT / "family-routes", fold)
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


def shared_shard(out, roster, fold, first, stop, owners_per_tile, *, development=False):
    """Consume a signed shard of the shared release or a fold-0 development source."""
    from scripts.specworld.fragment_reader_roster import open_fold

    inputs = Inputs()
    roster_manifest = inputs.bind(roster / "manifest.json")
    publication = read(roster_manifest)
    if development:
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
    checked = open_fold(DATA, subdir, fold, development=development)
    addresses = checked.owners
    source = open_signed_fit(read_peak_features=False)
    slots, physical, route_proof = signed_slots(source, inputs, fold)
    if not addresses.select("qid").equals(physical.select("qid")):
        raise ValueError("candidate and acquisition owner orders disagree")
    own = addresses.slice(first, stop - first)
    start, limit = (int(checked.owner_offsets[i]) for i in (first, stop))
    negatives = checked.negatives.slice(start, limit - start).select(
        "qid", "formula", "smiles", "source_flags", "isomer_row", key="metric_key",
    )
    native = inputs.bind(source.packed.parent / "smiles.parquet")
    truth = own.select("qid", "formula", key="truth_key").join(
        source.members.select("row", "formula", "key", qid="mol_id"),
        on=["qid", "formula", "key"], how="inner", validate="1:1",
    ).join(pl.scan_parquet(native).select("row", "smiles").collect(), on="row", validate="m:1")
    if len(truth) != len(own):
        raise ValueError("candidate shard truth is inconsistent with the V4 graph store")
    columns = ["qid", "key", "formula", "smiles", "source_flags", "positive"]
    candidates = pl.concat((
        truth.with_columns(source_flags=pl.lit(0, dtype=pl.UInt8), positive=pl.lit(True)).select(columns),
        negatives.with_columns(positive=pl.lit(False)).select(columns),
    )).sort("qid", "key")
    route = physical.slice(first, stop - first).select("qid", condition_scan=pl.col("spectra").list.first())
    route = route.join(slots.select("qid", "condition_scan", "swap_qid", "peak_scan"),
                       on=["qid", "condition_scan"], how="left", validate="1:1")
    # All source rows are keyed by SMILES. Only rows whose spelling matches
    # the catalogue are eligible to use its direct cached fingerprint.
    rows = negatives["isomer_row"].drop_nulls().unique().to_numpy()
    store = None
    if len(rows):
        store = IsomerStore(unmasked=True)
        marker = store.path / "meta.json"
        inputs.bind(marker, manifest["inputs"][str(marker.resolve())])
    width = int(own["negative_count"].max()) + 1
    stage = pack_geometry(out, source, route, candidates, native, store, rows, inputs,
                          fold=fold, owners_per_tile=owners_per_tile, candidate_width=width)
    return stage | {"format": FORMAT if development else GEOMETRY_FORMAT,
                    "slots": route_proof, "code": receipt.source_digests(), "pools": sorted(manifest["sources"]),
                    "fold": fold, "first": first, "stop": stop, "roster": receipt.file_digest(roster_manifest),
                    "checked_roster": checked.binding}


def pack_geometry(out, source, route, candidates, native, store, isomer_rows, inputs, *,
                  fold, owners_per_tile, candidate_width):
    """Project fixed slates and their physical acquisition slots into compiled inputs."""
    expected_owners = route["qid"].sort()
    bank, owners, signed, _ = donor_bank(DATA, inputs)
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
    scans = scans.join(owners.select("owner", "fold"), on="owner", validate="m:1").filter(pl.col("fold") != fold)
    route = (acquisition_conditions(metadata, route.rename({"condition_scan": "scan"}), "scan", energies)
             .join(owners.select("qid", "component"), on="qid", validate="m:1").sort("qid"))
    if not route["qid"].equals(expected_owners):
        raise ValueError("geometry projection changed the signed acquisition owners")
    candidates = (candidates.join(owners.select("owner", key="metric_key"), on="key", how="left", validate="m:1")
                  .with_columns(pl.col("owner").cast(pl.Int32).fill_null(-1)))
    names = candidates["smiles"].unique().sort()
    fps = (dict(zip(store.smiles(isomer_rows), store.fp[isomer_rows], strict=True))
           if store is not None else {})
    missing = names.filter(~names.is_in(pl.Series(list(fps), dtype=pl.String).implode()))
    if len(missing):
        cache = morgan_cache()
        rows = cache.rows(missing, workers=compile_cache.grant())
        idx, _, offsets = cache.arrays()
        fps.update(zip(missing, pack_morgan(idx, offsets, rows), strict=True))
    slots_by_owner = {qid: rows for (qid,), rows in candidates.group_by("qid", maintain_order=True)}
    members = source.members.select("row", "formula", "key", qid="mol_id").join(
        owners.select("qid", "owner", key="metric_key"), on=["qid", "key"], validate="1:1")
    if len(members) != len(owners):
        raise ValueError("analogue molecules must bind to the signed V4 owner and exact-key roster")
    owner_keys = dict(owners.select("qid", "metric_key").iter_rows())
    copies = owners["group"].rank("dense").to_numpy()
    packed = PackedStore(source.packed)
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
        return chosen, (mass[order], scan[order], copies[owner[order]])

    plans, live = [], []
    for view in route.iter_rows(named=True):
        slate = slots_by_owner[view["qid"]]
        energy = view["energy"]
        chosen, controls = conditioned(tuple(view[key] for key in lanes),
                                       energy if energy is not None and np.isfinite(energy) else None)
        candidate_fp = np.stack([fps[name].view(np.uint64) for name in slate["smiles"]])
        width = len(slate)
        near, physical, quality = bank.query(candidate_fp, chosen, np.full(width, view["component"], np.int32),
                                             np.full(width, fold, np.uint8), slate["owner"].to_numpy(),
                                             k=K, minimum=MINIMUM)
        # The signed wrong scan also belongs to fold 0. Both views and every
        # candidate-selected donor owner are excluded from independent controls.
        exclude = np.r_[near.ravel(), slate["owner"].to_numpy()]
        excluded_groups = copies[exclude[exclude >= 0]]
        null = closest_controls(*controls, view["precursor_mz"], excluded_groups, NULLS)
        plans.append((view, slate, near, physical, quality, null))
        live.extend(near[near >= 0].tolist())
    members = (members.filter(pl.col("owner").is_in(pl.Series(sorted(set(live)), dtype=pl.UInt32).implode()))
               .join(pl.scan_parquet(native).select("row", "smiles").collect(), on="row", validate="m:1"))
    donors = {row["owner"]: row for row in members.iter_rows(named=True)}
    cache = mol_cache()
    candidate_fragments = dict(zip(names, cache.rows(names, workers=compile_cache.grant()), strict=True))
    # Cache preparation can append graph rows. Open the immutable mmap view afterwards.
    graph = GraphStore()
    names = pl.concat((members["smiles"], names)).unique()
    graph_rows = dict(zip(names, graph.rows(names), strict=True))
    atom_counts = {name: graph.atom_count(row) for name, row in graph_rows.items()}
    peak_store = PeakStore(source.raw)
    mols = MolStore(cache)

    @lru_cache(maxsize=256)
    def fragment(drawing):
        return FragmentIndex.from_store(packed, drawing)

    @lru_cache(maxsize=512)
    def reference(drawing, scan, row):
        if not graph.donor_order(row, packed, drawing):
            return None
        return reference_peaks(peak_store.read(scan), fragment(drawing), graph.atom_count(row))

    @lru_cache(maxsize=512)
    def birth_mass(candidate, drawing, adduct):
        row = candidate_fragments.get(candidate)
        if row is None or mols.status[row] == 2:
            return np.empty(0)
        _, masses = mols.formula_table(row)
        masses = np.asarray(masses)
        donor = fragment(drawing).by_mass
        if not len(donor) or not len(masses):
            return np.empty(0)
        index = np.searchsorted(donor, masses)
        left = donor[(index - 1).clip(0, len(donor) - 1)]
        right = donor[index.clip(0, len(donor) - 1)]
        new = masses[(np.minimum(abs(masses - left), abs(masses - right)) > .045) & (masses < masses.max() - 1.)]
        masses = new[np.linspace(0, len(new) - 1, min(BIRTHS, len(new)), dtype=np.int64)]
        return parse_adduct(adduct).ion_mz(masses)

    condition_channels = 5
    shape = AnalogBatch(owners_per_tile, owners_per_tile, candidate_width, K, PEAKS, BIRTHS,
                        len(GEOMETRY), condition_channels)
    _, nbytes = shape.layout()
    files = []
    unsupported_pairs = 0
    for start in range(0, len(plans), shape.owners):
        byte_buffer = torch.zeros(nbytes, dtype=torch.uint8)
        dest = shape.views(byte_buffer)
        items = plans[start:start + shape.owners]
        dest["owner"].fill_(shape.owners)
        dest["owner"][:len(items)].copy_(torch.arange(len(items), dtype=torch.int32))
        for owner, (view, slate, near, physical, quality, null) in enumerate(items):
            width = len(slate)
            dest["eligible"][owner, :width].fill_(True)
            dest["positive"][owner, :width].copy_(torch.from_numpy(slate["positive"].to_numpy().copy()))
            dest["source"][owner, :width].copy_(torch.from_numpy(slate["source_flags"].to_numpy().copy()))
            obs = peak_store.read(view["scan"])
            if len(null) < NULLS or not obs.polarity:
                continue
            swap = view["swap_qid"]
            wrong = None
            if swap is not None:
                wrong = peak_store.read(view["peak_scan"])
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
                and reference(int(dn["row"]), int(scan), int(dr)) is not None
                for cn, dn, scan, dr in zip(cand, selected, scans, drows, strict=True)
            ], dtype=bool)
            unsupported_pairs += int((~keep).sum())
            if not keep.any():
                continue
            c, k, cand, crows, drows, scans = (a[keep] for a in (c, k, cand, crows, drows, scans))
            selected = [d for d, ok in zip(selected, keep, strict=True) if ok]
            contexts, context = np.unique(np.column_stack((scans, [d["row"] for d in selected], drows)),
                                          axis=0, return_inverse=True)
            peaks = [reference(int(row), int(scan), int(g)) for scan, row, g in contexts]
            mz = np.stack([p.mz for p in peaks])
            shift = project_shifts(
                graph, crows, drows, context, mz, np.stack([p.low for p in peaks]), np.stack([p.high for p in peaks]),
                exact_mass(slate["formula"][0]) - np.array([exact_mass(d["formula"]) for d in selected]),
                np.full(len(c), obs.polarity),
            )
            weight = np.stack([p.weight for p in peaks])[context] ** 2
            birth = np.zeros((len(c), BIRTHS, 2), np.float32)
            for i, (name, donor) in enumerate(zip(cand, selected, strict=True)):
                masses = birth_mass(name, donor["row"], obs.adduct)
                mass = masses[(masses > 1.) & (masses < obs.precursor)]
                birth[i, :len(mass), 0] = mass
                birth[i, :len(mass), 1] = shift.mapped_fraction[i]
            centres = np.concatenate((shift.centres.reshape(len(c), -1), birth[..., 0]), axis=-1)
            monitor = np.mean([soft_observed(ref, centres) for ref in controls], axis=0)
            lo, hi = energies[1][scans], energies[2][scans]
            finite = np.isfinite(lo) & np.isfinite(hi)
            midpoint = np.full(len(scans), np.nan, dtype=np.float32)
            midpoint[finite] = (lo[finite] + hi[finite]) * .5
            difference = midpoint - (view["energy"] if view["energy"] is not None else np.nan)
            conditions = np.stack((shift.mapped_fraction, quality[c, k],
                                   np.nan_to_num(difference) / CE_GAP, np.isfinite(difference),
                                   (source.raw.precursor_mz[scans] - obs.precursor) / 500.), axis=-1)
            values = {"donor_peaks": np.stack((mz[context], weight), axis=-1),
                      "edit": shift.edit, "centres": shift.centres, "allowed": shift.allowed,
                      "births": birth, "condition": conditions, "coverage": quality[c, k],
                      "response": soft_observed(obs, centres) - monitor}
            if wrong is not None:
                values["wrong_response"] = soft_observed(wrong, centres) - monitor
            for name, value in values.items():
                dest[name].numpy()[owner, c, k] = value
        name = f"tile-{len(files)}.npy"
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
    return {"shape": asdict(shape), "files": files, "fit": source.binding, "inputs": inputs.digests,
            "owners": route["qid"].to_list(), "unsupported_native_pairs": unsupported_pairs}


def profile(root, out, updates, debug_updates):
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
                                      allow_pickle=False)).pin_memory() for f in spec["files"]]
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
    run = parsers.add_parser("profile")
    run.add_argument("source", type=Path)
    run.add_argument("out", type=Path)
    run.add_argument("--updates", type=int, default=2048)
    run.add_argument("--debug-updates", type=int, default=8)
    args = cli.parse_args()
    out = check_unsealed(args.out)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.command != "profile":
        from numba import set_num_threads

        set_num_threads(compile_cache.grant())
        if args.owners_per_tile < 1:
            cli.error("owners per tile must be positive")
        with TemporaryDirectory(dir=out.parent) as tmp, usage.Scope() as scope:
            stage = Path(tmp) / "tiles"
            stage.mkdir()
            if args.command == "prepare":
                result = prep(stage, args.owners_per_tile)
            else:
                result = shared_shard(stage, check_unsealed(args.roster), args.fold, args.first,
                                      args.stop, args.owners_per_tile, development=args.development)
            receipt.write(stage / "manifest.json", result | {"usage": scope.report()})
            stage.rename(out)
    else:
        if args.updates < 1 or args.debug_updates < 0:
            cli.error("updates must be positive and debug updates nonnegative")
        profile(check_unsealed(args.source), out, args.updates, args.debug_updates)


if __name__ == "__main__":
    main()
