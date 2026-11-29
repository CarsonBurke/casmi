"""Profile compiled Arm A on full acquisitions of signed V4 legacy-rival bags.

This uses the legacy rival archive to measure the native reader. It does
not issue a training endpoint or measure the proposed mining pipeline.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from casmi import batchbuf, receipt, usage
from casmi.aligned.feedback_contract import require_digest
from casmi.chem import ELEMENTS
from casmi.cuda_graph import StaticBatch, compiled
from casmi.e2s.gpumatch import SCALE, columns, count_rows, item_mz
from casmi.e2s.kpack import (
    COSTS,
    Costs,
    PackedSpectra,
    PackedStore,
    RaggedCollator,
    RaggedShape,
    first_fit,
    pack_store,
)
from casmi.forward.data import MATCH_ABS, MATCH_PPM, N_PEAK_FEATURES
from casmi.forward.model import ForwardConfig
from casmi.molstore import MolStore, mol_cache
from casmi.specworld.data import check_unsealed
from casmi.specworld.fragment_reader import (
    FragmentReader,
    annotation_moments,
    listwise_loss,
    mine_candidates,
    pool_acquisitions,
)
from casmi.specworld.lattice_geometry import LatticeGeometry
from casmi.specworld.training import BucketStep, FitThroughput, training_device
from scripts.forward_v3.peak_features import PeakFeatureSidecar, scan_features
from scripts.specworld.fragment_reader_roster import POOLS, open_fold
from scripts.specworld.physics_data import FitData, open_signed_fit
from scripts.specworld.prepare_lattice_reach import equal_formulas
from scripts.specworld.union_spectrum_views import SLOT_COLUMNS, _pack_slots, open_v4_slots


@dataclass(frozen=True)
class ProfileShape:
    raw: RaggedShape
    owners: int
    width: int
    hits: int
    windows: int
    with_source_flags: bool = False
    anchored: bool = False

    def layout(self):
        q, k = self.owners, self.width
        fields = self.raw.fields() | {
            "annotations": (np.float32, (self.raw.upeaks, 2 * len(ELEMENTS) + 1)),
            "cell_right": (np.int32, (self.raw.spectra,)),
            "cell_wrong": (np.int32, (self.raw.spectra,)),
            "valid": (np.bool_, (q, k)),
            "wrong_valid": (np.bool_, (q, k)),
            "positive": (np.bool_, (q, k)),
        }
        if self.with_source_flags:
            fields["source_flags"] = (np.uint8, (q, k))
        if self.anchored:
            fields["anchor"] = (np.float32, (self.raw.spectra,))
        return batchbuf.layout(fields)

    def views(self, buffer):
        return batchbuf.views(buffer, self.layout()[0])


def annotations_for(spectra, scan, formula, adducts, geometry):
    """Compute subformula summaries once per distinct acquisition."""
    lo, hi = spectra.off[scan:scan + 2]
    mz = spectra.mz[lo:hi]
    found = geometry.match(formula, adducts[spectra.adduct_id[scan]], mz, spectra.precursor_mz[scan])
    error = (mz[found.peak] - found.mz) / np.maximum(MATCH_ABS, MATCH_PPM * 1e-6 * mz[found.peak])
    return annotation_moments(torch.from_numpy(found.counts[found.node]), torch.from_numpy(found.peak),
                              torch.from_numpy(error), torch.ones(len(error), dtype=torch.bool), len(mz))


def objective(reader, shape, values, *, mining=None, expected_rivals=None):
    scores, counters = reader(values, shape.raw, values["annotations"], hits=shape.hits, window_capacity=shape.windows)
    torch._assert_async((counters["edge_overflow"] == 0) & (counters["hit_overflow"] == 0),
                        "profile native matching overflow")
    width = shape.owners * shape.width
    right, wrong = (pool_acquisitions(scores, values[f"cell_{direction}"], width).reshape(shape.owners, shape.width)
                    for direction in ("right", "wrong"))
    valid = values["valid"]
    if mining is not None:
        sources, limits = mining
        if sources is None:
            sources = values["source_flags"]
        valid = mine_candidates(right, values["positive"], valid, sources, limits)
    if expected_rivals is not None:
        rivals = (valid & ~values["positive"]).sum(-1)
        torch._assert_async((rivals == expected_rivals).all(), "debug mining admitted an unexpected rival count")
    loss = listwise_loss(right, values["positive"], valid, wrong=wrong, wrong_valid=values["wrong_valid"])
    return loss, torch.stack((loss.detach(), *(v.float() for v in counters.values())))


def catalogue_debug_positions(positions, ranks):
    """Pick dense V7 ranks 1, 2 and 33, returning canonical key order."""
    order = np.argsort(ranks, axis=-1, kind="stable")
    if not (np.take_along_axis(ranks, order, axis=-1) == np.arange(1, 41)).all():
        raise ValueError("catalogue debug requires two heads and a tail from each complete V7 draw")
    return np.sort(np.take_along_axis(positions, order[:, [0, 1, 32]], axis=1), axis=-1)


def mixed_debug_positions(flags, starts, counts, bits):
    """Return two exclusive rivals per active source in canonical key order."""
    picked = []
    for start, count in zip(starts, counts, strict=True):
        row = flags[start:start + count]
        lanes = [np.flatnonzero(row == bit)[:2] for bit in bits]
        if any(len(lane) != 2 for lane in lanes):
            raise ValueError("mixed debug owner lacks a pair of exclusive rivals from each active source")
        picked.append(start + np.sort(np.concatenate(lanes)))
    return np.stack(picked)


def shared_slates(out, folder, store, native_owners, allowed):
    """Stage a bounded debug slice from sealed proposals using the drawing cache."""
    roster = open_fold(Path("data"), folder, 0, development=True)
    stage = json.loads(check_unsealed(folder / "manifest.json").read_text())
    sources = stage["sources"]
    locations = {
        "catalogue": ("/v7/fold0", "negatives.parquet"),
        "writer": ("/writer/fold-0", "offers.parquet"),
        "edits": ("/edits-exact/fold-0", "negatives.parquet"),
    }
    producer = {}
    for name in sources:
        suffix, table = locations[name]
        producer[name] = {}
        for filename in ("manifest.json", table):
            path, = (Path(p) for p in stage["inputs"] if p.endswith(f"{suffix}/{filename}"))
            require_digest(check_unsealed(path), stage["inputs"][str(path)])
            producer[name][filename] = stage["inputs"][str(path)]

    mixed = len(sources) > 1
    source_mask = sum(POOLS[name] for name in sources)
    owners = roster.owners.join(native_owners, on="qid", validate="1:1").filter(pl.col("qid").is_in(allowed.tolist()))
    if mixed:
        # Exercise one independent quota per source. Require two exclusive
        # rivals in each source to make the expected selected count exact.
        bits = [POOLS[name] for name in sources]
        exclusive = roster.negatives.group_by("qid").agg(
            (pl.col("source_flags") == bit).sum().alias(f"source_{bit}") for bit in bits
        ).filter(pl.all_horizontal(pl.col(f"source_{bit}") >= 2 for bit in bits))
        owners = owners.join(exclusive.select("qid"), on="qid", how="semi")
    else:
        if not (roster.negatives["source_flags"] == source_mask).all():
            raise ValueError("single-source debug slate contains inconsistent proposal flags")
        if "catalogue" in sources:
            owners = owners.filter(pl.col("negative_count") == 40)
        else:
            owners = owners.filter(pl.col("negative_count") >= 3)
    owners = owners.sort("qid")
    rows = owners["row"].to_numpy()
    owners = owners.filter(store.status[rows] == 0)
    rows = owners["row"].to_numpy()
    lengths = store.frag_off[rows + 1] - store.frag_off[rows]
    order = np.argsort(lengths, kind="stable")
    width, tile_owners = (1 + 2 * len(sources) if mixed else 4), 16
    start = len(order) // 2
    pick = owners[order[start:start + 2 * tile_owners]]
    if len(pick) != 2 * tile_owners:
        raise ValueError("missing complete matched proposal debug bags")
    starts = pick["negative_offset"].to_numpy().astype(np.int64)
    n = pick["negative_count"].to_numpy().astype(np.int64)
    if mixed:
        positions = mixed_debug_positions(roster.negatives["source_flags"].to_numpy(), starts, n, bits)
    elif "catalogue" in sources:
        positions = starts[:, None] + np.arange(40)
        ranks = roster.negatives["catalogue_rank"].to_numpy()[positions]
        positions = catalogue_debug_positions(positions, ranks)
    elif "writer" in sources:
        ranks = roster.negatives["writer_rank"].to_numpy()
        positions = np.stack([
            start + np.sort(np.argsort(ranks[start:start + count], kind="stable")[:3])
            for start, count in zip(starts, n, strict=True)
        ])
    else:
        positions = starts[:, None] + np.arange(3)
    candidates = roster.negatives[positions.ravel()]
    flags = np.pad(candidates["source_flags"].to_numpy().reshape(-1, width - 1), ((0, 0), (1, 0)))
    refs = []
    cache = mol_cache()
    generation = cache.generation()
    proposal_rows = cache.rows(candidates["smiles"], workers=2)
    # CACHE commits can extend the mmap. Reopen after assigning every row.
    drawing = MolStore(cache)
    if cache.generation() != generation or (proposal_rows < 0).any() or drawing.status[proposal_rows].any():
        raise ValueError("the bounded proposal slice needs a graph with complete three-cut support")
    for row, rivals in zip(pick["row"], proposal_rows.reshape(-1, width - 1), strict=True):
        refs.append((store, row))
        refs.extend((drawing, r) for r in rivals)
    with TemporaryDirectory(prefix=".drawings-", dir=out.parent) as work:
        pack_store(refs, Path(work), threads=2)
        packed = PackedStore(Path(work))
    rows = np.arange(len(refs)).reshape(-1, width)
    keys = np.column_stack((pick["truth_key"].to_numpy(), candidates["metric_key"].to_numpy().reshape(-1, width - 1)))
    tags = np.column_stack((pick["row"].to_numpy(), proposal_rows.reshape(-1, width - 1)))
    binding = roster.binding | {
        "proposal_producer": producer, "source_flags": source_mask, "truth_row_store": str(store.path),
        "proposal_row_store": str(cache.root.resolve()), "proposal_row_generation": generation,
    }
    return packed, rows, keys, tags, flags, pick["qid"].to_numpy(), tile_owners, binding


def prepare(out, overflow=None, proposals=None):
    source = open_signed_fit(read_peak_features=False)
    store = PackedStore(source.packed)
    root = Path("data/tmp/ranker_union_20261128")
    route = check_unsealed(root / "family-routes/manifest.json")
    slots, binding = open_v4_slots(root / "formula-recipients", route.parent, 0)
    proposal = None
    flags = None
    repaired_count = 0
    overflow_stamp = None
    if proposals is not None:
        native_owners = source.members.select(qid="mol_id", row="row")
        allowed = slots["qid"].unique().sort().to_numpy()
        store, rows, keys, native_rows, flags, qids, owners, proposal = shared_slates(
            out, proposals, store, native_owners, allowed,
        )
        width = rows.shape[1]
        equal_formulas(store, rows, np.ones_like(rows, dtype=bool))
    else:
        fit = FitData(max_cuts=3, source=source)
        # Select two realistic fixed windows of signed fit owners, before scoring.
        owner_ix = slots["qid"].unique().sort().to_numpy()
        ix = np.searchsorted(fit.owners, owner_ix)
        if not np.array_equal(fit.owners[ix], owner_ix):
            raise ValueError("profile donors do not belong to signed V4")
        rivals = 1 if overflow is not None else 3
        lists = fit._select_slates(ix, rivals)
        has_four = lists.valid[:, -1]
        repairs = {}
        if overflow is not None:
            ref = check_unsealed(overflow / "manifest.json")
            seal = json.loads(ref.read_text())
            if (seal.get("format") != "casmi-specreader-frag-exact-overflow-v1" or seal.get("fold") != 0
                    or seal["fit"]["packed_rows"] != source.binding["packed_rows"]):
                raise ValueError("overflow records belong to a different fold or native drawing table")
            replacement_root = check_unsealed(overflow / "packed")
            for name, stamp in seal["packed"].items():
                if receipt.file_identity(check_unsealed(replacement_root / name)) != stamp:
                    raise ValueError("overflow pack changed after sealing")
            replacement = PackedStore(replacement_root)
            bridge = pl.read_parquet(require_digest(check_unsealed(overflow / "row-map.parquet"), seal["row_map"]))
            repairs = dict(bridge.iter_rows())
            status = store.status[lists.rows]
            covered = np.isin(lists.rows, bridge["row"].to_numpy())
            has_four &= covered[:, 0] & ((status == 0) | covered).all(axis=-1)
        eligible = np.flatnonzero(has_four)
        candidate_rows = lists.rows[eligible]
        sizes = (store.frag_off[candidate_rows + 1] - store.frag_off[candidate_rows]).sum(-1)
        ordered = eligible[np.argsort(sizes, kind="stable")]
        width, owners = rivals + 1, min(4, len(ordered) // 2) if overflow is not None else 32
        if owners == 0:
            raise ValueError("fewer than two repaired truths have a complete legacy pair")
        latter = min(4 * len(ordered) // 5, len(ordered) - owners)
        former = min(len(ordered) // 2, latter - owners)
        chosen = np.concatenate((ordered[former:former + owners], ordered[latter:latter + owners]))
        rows, keys, valid = (v[chosen] for v in lists)
        qids = owner_ix[chosen]
        equal_formulas(store, rows, valid)
        if not valid.all() or len(chosen) != 2 * owners:
            raise ValueError("missing competitive profile bags")
        native_rows = rows
        if repairs:
            selected, mapping = np.unique(rows, return_inverse=True)
            refs = [(replacement, repairs[r]) if r in repairs else (store, r) for r in selected]
            with TemporaryDirectory(prefix=".drawings-", dir=out.parent) as cache:
                pack_store(refs, Path(cache), threads=2)
                store = PackedStore(Path(cache))
            rows = mapping.reshape(rows.shape)
        overflow_stamp = receipt.file_digest(ref) if repairs else None
        repaired_count = sum(row in repairs for row in np.unique(native_rows))
    # Reuse signed recipient conditions with donor peaks, the guard's
    # training control. Compact virtual slots keep recipient formulas distinct.
    views = slots.filter(pl.col("qid").is_in(qids.tolist()))
    queries = source.members.filter(pl.col("mol_id").is_in(qids.tolist())).select(qid="mol_id", spectra="spectra")
    right = queries.select(
        "qid", swap_qid="qid", condition_scan="spectra", peak_scan="spectra",
        slot=pl.int_ranges(0, pl.col("spectra").list.len(), dtype=pl.UInt32),
    ).select(SLOT_COLUMNS).explode("slot", "condition_scan", "peak_scan", empty_as_null=False)
    if views.join(right.select("qid", "condition_scan"), on=("qid", "condition_scan"), how="anti").height:
        raise ValueError("swapped conditions leave the V4 owner's physical acquisitions")
    layout = pl.concat((right, views.select(SLOT_COLUMNS).cast(right.schema))).sort("qid", "swap_qid", "slot")
    ids = np.unique(layout["peak_scan"].to_numpy())
    peak_store = check_unsealed(Path("data/e2s/kmine2512/spectra"))
    physical = PackedSpectra.load(peak_store)
    physical.check(ids)
    lengths = physical.off[ids + 1] - physical.off[ids]
    if not np.array_equal(lengths, source.raw.peak_off[ids + 1] - source.raw.peak_off[ids]):
        raise ValueError("packed physical profile scan is missing raw peaks")
    maximum = int(lengths.max())
    offsets = np.zeros_like(physical.off)
    offsets[ids + 1] = lengths
    np.cumsum(offsets, out=offsets)
    features = np.concatenate([scan_features(source.raw, physical, int(s)) for s in ids])
    binding_512 = {p.name: receipt.file_identity(p) for p in peak_store.glob("*.npy")}
    bank = _pack_slots(physical, PeakFeatureSidecar(offsets, features, binding_512), layout, paired=True)
    same = pl.col("qid") == pl.col("swap_qid")
    scans = bank.slots.group_by("qid").agg(
        right=pl.col("virtual_scan").filter(same), wrong=pl.col("virtual_scan").filter(~same),
    )
    spectra = replace(bank.spectra, feat=bank.sidecar.features)
    scan_map = {qid: (right, wrong) for qid, right, wrong in scans.iter_rows()}
    donor_key = dict(views.select("qid", "swap_qid").unique().join(
        source.members.select("mol_id", "key"), left_on="swap_qid", right_on="mol_id", validate="m:1",
    ).select("qid", "key").iter_rows())
    parts = []
    total_scans = 0
    for start in range(0, len(qids), owners):
        mol, scan, cells, swapped = [], [], [], []
        wrong_valid = np.zeros((owners, width), bool)
        for local in range(owners):
            j = start + local
            uq = int(qids[j])
            right, wrong = scan_map[uq]
            allowed = keys[j] != donor_key[uq]
            total_scans += len(right)
            for k, row in enumerate(rows[j]):
                control = wrong if allowed[k] else []
                wrong_valid[local, k] = len(control) > 0
                n = len(right) + len(control)
                mol.extend([row] * n)
                scan.extend([*right, *control])
                cells.extend([local * width + k] * n)
                swapped.extend([False] * len(right) + [True] * len(control))
        parts.append((np.asarray(mol), np.asarray(scan), np.asarray(cells), np.asarray(swapped), wrong_valid))

    boxes, token_rows = [], []
    for mol, scan, _, _, _ in parts:
        costs = Costs.of(store, spectra, mol, scan)
        _, totals = costs.pack(np.full(len(COSTS), np.iinfo(np.int64).max // 4))
        boxes.append(totals[0])
        first = np.sort(np.unique(mol, return_index=True)[1])
        drawing = mol[first]
        lengths = store.atom_off[drawing + 1] - store.atom_off[drawing] + 1
        placement, _ = first_fit(lengths, 256, len(drawing))
        if (placement < 0).any():
            raise ValueError("profile drawing exceeds the native token width")
        token_rows.append(int(placement.max()) + 1)
    caps = dict(zip(COSTS, np.max(boxes, axis=0).tolist(), strict=True))
    raw = RaggedShape.from_caps(caps, 256, 256, N_PEAK_FEATURES)
    n_rows = max(token_rows)
    raw = replace(raw, rows=n_rows, atoms=n_rows * 256, chunks=n_rows + (raw.frags + 255) // 256)
    collator = RaggedCollator(store, spectra, raw)
    native_bytes = raw.layout()[1]
    buffers = [collator(mol, scan, out=np.zeros(native_bytes, dtype=np.uint8))["buf"]
               for mol, scan, *_ in parts]
    window_cap = 1
    for buf in buffers:
        matching = count_rows(raw.views(buf), raw)
        # Byte-for-byte the widened native search interval. Only its raw
        # occupancy is needed to bound the sparse matching output.
        inst = matching["peak_spec"].long()
        real = inst < raw.spectra - 1
        inst, mz = inst[real], matching["peak_mz"][real]
        row_key = matching["row_spec"].double() * SCALE + matching["row_mass"]
        shift, loss, carrier = columns(torch.device("cpu"))
        width_mz = (MATCH_PPM * 1e-6 * mz).clamp_min(MATCH_ABS) + 1e-6
        total = 0
        for h, w, k in zip(shift, loss, carrier, strict=True):
            offset = item_mz(0., matching["spec_charge"][inst].double(),
                             matching["spec_carrier_mass"][inst], h, w, k)
            base = inst.double() * SCALE + mz - offset
            left = torch.searchsorted(row_key, base - width_mz)
            right = torch.searchsorted(row_key, base + width_mz, right=True)
            total += int((right - left).sum())
        window_cap = max(window_cap, total)
    spec = ProfileShape(replace(raw, edges=window_cap), owners, width, 1, window_cap, flags is not None)
    native_layout, native_bytes = raw.layout()
    combined, total_bytes = spec.layout()
    if any(combined[name] != field for name, field in native_layout.items()):
        raise ValueError("profile fields changed the native buffer prefix")
    geometry = LatticeGeometry()
    out.mkdir(parents=True)
    files = []
    for i, ((mol, scan, cells, swapped, wrong_valid), buf) in enumerate(zip(parts, buffers, strict=True)):
        dest = torch.zeros(total_bytes, dtype=torch.uint8)
        dest[:native_bytes].copy_(buf)
        views = spec.views(dest)
        ids, first = np.unique(scan, return_index=True)
        form = store.formula_counts()[store.formula_off[mol[first] + 1] - 1]
        cursor = 0
        for s, count in zip(ids, form, strict=True):
            annotation = annotations_for(spectra, s, count, source.raw.adducts.names, geometry)
            views["annotations"][cursor:cursor + len(annotation)].copy_(annotation)
            cursor += len(annotation)
        views["valid"].fill_(True)
        views["positive"][:, 0] = True
        views["wrong_valid"].copy_(torch.from_numpy(wrong_valid))
        if flags is not None:
            views["source_flags"].copy_(torch.from_numpy(flags[i * owners:(i + 1) * owners]))
        for name, mask in (("right", ~swapped), ("wrong", swapped)):
            views[f"cell_{name}"].fill_(owners * width)
            views[f"cell_{name}"][:len(mol)].copy_(torch.from_numpy(np.where(mask, cells, owners * width)))
        path = out / f"tile-{i}.npy"
        np.save(path, dest.numpy(), allow_pickle=False)
        files.append({"name": path.name, **receipt.file_digest(path)})
    return {"format": "casmi-specreader-frag-profile-tiles-v1",
            "source": receipt.file_digest(Path(__file__)),
            "shape": asdict(spec), "fit": source.binding, "full_peaks": binding_512, "routes": receipt.file_digest(route),
            "swaps": binding, "files": files, "owners": len(qids), "right_scans": total_scans,
            "owner_ids": qids.tolist(), "candidate_rows": native_rows.tolist(), "candidate_keys": keys.tolist(),
            "acquisitions": bank.slots.select("qid", "condition_scan", "peak_scan").rows(),
            "overflow": overflow_stamp, "repaired_drawings": repaired_count,
            "proposals": proposal, "proposal_source_flag": proposal["source_flags"] if proposal is not None else 1,
            "max_full_peaks": maximum,
            "three_cut_slots": [
                int((view["frag_cuts"][:int(view["m_frags"].sum())] == 3).sum())
                for view in map(raw.views, buffers)
            ],
            "two_cut_drawing_count": int((store.status[np.unique(rows)] == 1).sum())}


def open_profile_tiles(source):
    manifest_path = check_unsealed(source / "manifest.json")
    manifest = json.loads(manifest_path.read_text())
    if manifest["format"] != "casmi-specreader-frag-profile-tiles-v1":
        raise ValueError("invalid fragment reader profile tile release")
    shape = ProfileShape(**(manifest["shape"] | {"raw": RaggedShape(**manifest["shape"]["raw"])}))
    data = []
    for i, ref in enumerate(manifest["files"]):
        if ref["name"] != f"tile-{i}.npy":
            raise ValueError("invalid fragment reader profile tile name")
        path = check_unsealed(source / ref["name"])
        if receipt.file_digest(path) != {k: ref[k] for k in ("bytes", "sha256")}:
            raise ValueError("profile tile differs from its receipt")
        data.append(torch.from_numpy(np.load(path, allow_pickle=False)).pin_memory())
    return manifest, shape, data


def reader_config():
    return ForwardConfig(d_model=128, n_layers=6, n_heads=4, library=False)


def profile(source, out, steps):
    if out.exists():
        raise FileExistsError(out)
    if steps < 1:
        raise ValueError("the timed replay requires at least one step")
    if not os.environ.get("MLQ_JOB_ID"):
        raise RuntimeError("the CUDA profile must run under mlq and gpuscope")
    device = training_device()
    manifest, shape, data = open_profile_tiles(source)
    graph = reader_config()
    model = FragmentReader(graph).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0., fused=True, capturable=True)
    metrics = torch.zeros(4, device=device)
    batch = StaticBatch(shape, device)
    kernel = compiled(lambda views: objective(model, shape, views), variants=1, fullgraph=True)
    step = BucketStep(batch, kernel, optimizer, metrics, clip=1.)
    with FitThroughput() as timing, usage.Scope() as scope:
        for _ in range(5):
            step(data[0])
        torch.cuda.synchronize()
        if step.graph is None:
            raise RuntimeError("profile failed to capture a CUDA graph")
        warm_start = time.monotonic()
        event_start = torch.cuda.Event(enable_timing=True)
        event_end = torch.cuda.Event(enable_timing=True)
        start_wall = time.perf_counter()
        event_start.record()
        for i in range(steps):
            step(data[i % len(data)])
        event_end.record()
        event_end.synchronize()
        warm_stop = time.monotonic()
        timing.record_interval(start_wall, event_start, event_end, steps)
        if metrics[2:].count_nonzero():
            raise ValueError("GPU matching did not clear the profile capacities")
        report = timing.report(steps * shape.owners, 240_400, profile=True)
        warm = [value for stamp, value in timing.busy if warm_start <= stamp <= warm_stop]
        report.update(warm_gpu_busy_pct=float(np.mean(warm)) if warm else None,
                      warm_gpu_busy_samples=len(warm), usage=scope.report(),
                      epochs_reached=0., v4_epoch_equivalents=0.,
                      profile_unique_owners=manifest["owners"], profile_updates=steps)
    receipt.write(out, report | {"input_tiles": receipt.file_digest(source / "manifest.json"), "graph": asdict(graph)})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("out", type=Path)
    variant = prep.add_mutually_exclusive_group()
    variant.add_argument("--overflow", type=Path)
    variant.add_argument("--roster", "--edits", dest="roster", type=Path)
    run = sub.add_parser("profile")
    run.add_argument("source", type=Path)
    run.add_argument("out", type=Path)
    run.add_argument("--steps", type=int, default=128)
    args = cli.parse_args()
    if args.command == "prepare":
        out = check_unsealed(args.out)
        if out.exists():
            raise FileExistsError(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as tmp, usage.Scope() as scope:
            stage = Path(tmp) / "tiles"
            result = prepare(stage, overflow=check_unsealed(args.overflow) if args.overflow else None,
                             proposals=check_unsealed(args.roster) if args.roster else None)
            receipt.write(stage / "manifest.json", result | {"usage": scope.report()})
            stage.rename(out)
    else:
        profile(check_unsealed(args.source), check_unsealed(args.out), args.steps)


if __name__ == "__main__":
    main()
