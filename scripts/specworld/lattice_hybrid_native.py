"""Extract frozen Physics-v5 likelihood and grammar coverage in lattice tape order."""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.aligned.feedback_contract import require_digest
from casmi.cuda_graph import (
    GraphedForward,
    StaticBatch,
    compile_static,
    use_blocking_sync,
    use_expandable_segments,
)
from casmi.e2s.gpumatch import RaggedModel, expand
from casmi.e2s.kpack import (
    Costs,
    PackedSpectra,
    PackedStore,
    RaggedCollator,
    RaggedShape,
    first_unique,
    pack_instances,
)
from casmi.forward.data import N_PEAK_FEATURES
from casmi.forward.model import INDEX_FIELDS, ForwardConfig
from casmi.kernels.match_lik import match_likelihood
from casmi.specworld.data import check_unsealed
from casmi.specworld.packed_physics import PackedHybridFragPhysics
from casmi.specworld.training import training_device
from scripts.forward_v3.isotopes import IsotopeLikelihood
from scripts.forward_v3.score import LL, physical_slots
from scripts.path_ion_fit.inputs import open_staged
from scripts.specworld import lattice_h1_k512 as fixed
from scripts.specworld import score_union_physics_v5 as native
from scripts.specworld.lattice_batches import LatticeTape, ordered_map
from scripts.specworld.lattice_probe import guarded_probe
from scripts.specworld.physics_data import REBIND, open_signed_fit
from scripts.specworld.prepare_lattice_reach import RIVALS, fit_sources, owner_lists, verify_probe_native
from scripts.specworld.prepare_physics_v6 import add_fit_paths, held_sources
from scripts.specworld.replay_reach_h1 import fixed_inputs
from scripts.specworld.train_physics_v5 import checked_v5_endpoint
from scripts.specworld.train_physics_v6 import verify_fit_tiles

FORMAT = "casmi-lattice-v5-companion-v1"
BASE_V6 = Path("tmp/specworld_physics_v6_20261128")
BASE_V7 = Path("tmp/specworld_physics_v7_20261128")
RUN_V5 = Path("tmp/specworld_physics_v5_20261127")
CHECKPOINT = "65f47471d8d5d43e6cdb8dc760d1455f8094bf80c6fcdebf10cd768b360b08dd"
FIELDS = {"v5_ll": np.float32, "residual_tic": np.float32, "residual_peak": np.bool_}


class FrozenV5Tile(RaggedModel):
    """Same checkpoint and likelihood as native v5, with its exact edge support exposed."""

    def __init__(self, model, shape, hits, isotope):
        super().__init__(model, shape, hits)
        self.isotope = isotope

    def _forward_tensor(self, views):
        batch, matching = expand(views, self.shape)
        model = self.model
        indexed = {k: t.long() if k in INDEX_FIELDS else t for k, t in batch.items()}
        rows, glob, cond, _ = model._ion_logits(indexed)
        gate = model.noise_logits(indexed, glob, cond)
        iso_rows, logits = self.isotope.isotope_logits(batch | matching, rows)
        out = match_likelihood(batch | matching | iso_rows, logits, gate, model.offset_ppm, model.log_sigma_ppm,
                               model.log_sigma_abs, edges=self.shape.edges, hits=self.hits,
                               per_peak=model.per_peak_noise, edge_table=True)
        coverage = torch.zeros_like(batch["peak_spec"], dtype=torch.bool).scatter(0, out["e_peak"].long(), True)
        return out["spec_ll"], coverage, torch.stack((out["edges"], out["edge_overflow"], out["hit_overflow"]))


class FrozenReaders:
    """One graph per input shape. Reuse a pair of pinned native14 upload buffers."""

    def __init__(self, model, vocab, device):
        self.model, self.device = model, device
        self.isotope = IsotopeLikelihood(vocab).to(device).eval()
        self.runners = {}
        self.totals = np.zeros(3, np.int64)

    @torch.inference_mode()
    def score(self, shape, hits, raw, peak):
        key = shape, hits
        if key not in self.runners:
            static = StaticBatch(shape, self.device)
            if shape.peak_feats:
                raise ValueError("the frozen reader expects native14 to extend the raw tile")
            augmented = replace(shape, peak_feats=N_PEAK_FEATURES)
            tile = FrozenV5Tile(self.model, augmented, hits, self.isotope).eval()
            static.views["p_feat"] = torch.empty((shape.upeaks, N_PEAK_FEATURES), device=self.device)
            staged = torch.empty_like(static.views["p_feat"], device="cpu", pin_memory=True)
            runner = GraphedForward(tile, compile_static(tile, variants=1, fullgraph=True), static, torch.bfloat16)
            self.runners[key] = runner, staged
        runner, staged = self.runners[key]
        views = shape.views(raw.numpy())
        n = int(views["n"][1])
        lengths = views["s_peaks"][views["i_spec"][:n]]
        q = int(lengths.sum())
        if peak.shape != (int(views["s_peaks"].sum()), N_PEAK_FEATURES) or q >= shape.peaks:
            raise ValueError("native peak features or expanded peak capacity differ from signed inputs")
        # Reading the result below fences the host feature buffer before its next use.
        staged[:len(peak)].copy_(torch.from_numpy(peak))
        runner.batch.load(raw.pin_memory())
        runner.batch.views["p_feat"].copy_(staged, non_blocking=True)
        ll, covered, info = runner(None)
        self.last_totals = info.cpu().numpy()
        self.totals += self.last_totals
        return ll[:n].cpu().numpy(), covered[:q].cpu().numpy()


def residual_observations(values, ll, covered):
    """Map expanded native (instance, peak) flags back to sparse lattice observations."""
    i_spec = values["i_spec"]
    lengths = values["s_peaks"][i_spec].astype(np.int64)
    n = len(i_spec)
    instance_off = np.r_[0, np.cumsum(lengths)]
    scan_off = np.r_[0, np.cumsum(values["s_peaks"], dtype=np.int64)]
    if len(ll) != n or int(instance_off[-1]) != len(covered) or (lengths <= 0).any():
        raise ValueError("native grammar output has a different physical peak inventory")
    inst = values["obs_inst"]
    ix = values["obs_peak"] - scan_off[i_spec[inst]] + instance_off[inst]
    if ((ix < instance_off[inst]) | (ix >= instance_off[inst + 1])).any():
        raise ValueError("lattice observation does not belong to its aligned acquisition")
    native_to_unique = np.arange(len(covered)) + np.repeat(scan_off[i_spec] - instance_off[:-1], lengths)
    uncovered = ~covered
    tic = np.add.reduceat(values["p_w"][native_to_unique] * uncovered, instance_off[:-1])
    if not np.isfinite(ll).all() or not np.isfinite(tic).all() or (tic < 0).any() or (tic > 1.00001).any():
        raise ValueError("nonfinite likelihood or invalid uncovered intensity")
    return ll, uncovered[ix], tic.astype(np.float32, copy=False)


def lattice_values(base, i):
    shape = base.actual[i]
    raw = base.steps.load(i, int(base.steps.nbytes[i]))
    return shape.views(raw.numpy())


def write_companion(base, out, checkpoint, project, matches, workers=1, compare=None, sample=None):
    """Concatenate tile-aligned scalars and masks with an atomic receipt."""
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    order = np.arange(len(base)) if sample is None else np.asarray(sample, dtype=np.int64)
    instance_off = np.r_[0, np.cumsum([base.actual[i].instances for i in order])]
    obs_off = np.r_[0, np.cumsum([base.actual[i].observations for i in order])]
    started = time.perf_counter()
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as tmp, usage.Scope() as scope:
        stage = Path(tmp) / "companion"
        stage.mkdir()
        arrays = {name: np.lib.format.open_memmap(stage / (name + ".npy"), mode="w+", dtype=dtype,
                  shape=(int(obs_off[-1] if name == "residual_peak" else instance_off[-1]),))
                  for name, dtype in FIELDS.items()}
        tic = 0.
        # Graph inference stays on the single admitted GPU thread. Prefetch at most
        # the caller's two bounded decode workers, with no retained decoded tape.
        prepared = ordered_map(project, order, workers)
        for j, (values, score) in enumerate(prepared):
            ll, covered = score()
            main, residual, fraction = residual_observations(values, ll, covered)
            a, b = instance_off[j:j + 2]
            c, d = obs_off[j:j + 2]
            arrays["v5_ll"][a:b] = main
            arrays["residual_tic"][a:b] = fraction
            arrays["residual_peak"][c:d] = residual
            tic += fraction.sum(dtype=np.float64)
            if (j + 1) % 1024 == 0:
                print(json.dumps({"lane": out.name, "tiles": j + 1, "instances": int(b)}), flush=True)
        errors = matches()
        if errors[1] or errors[2]:
            raise ValueError(f"native grammar overflow: {errors.tolist()}")
        parity = compare(arrays["v5_ll"], int(errors[0])) if compare is not None and sample is None else None
        for arr in arrays.values():
            arr.flush()
        del arrays
        files = {p.name: receipt.file_identity(p) for p in stage.glob("*.npy")}
        result = {"format": FORMAT, "base": base.digest, "checkpoint": checkpoint, "tiles": len(order),
                  "files": files, "counts": {"instances": int(instance_off[-1]), "observations": int(obs_off[-1])},
                  "mean_residual_tic": tic / instance_off[-1], "native_edges": int(errors[0]),
                  "parity": parity, "scope": scope.report(), "source": receipt.file_digest(Path(__file__)),
                  "wall_s": time.perf_counter() - started,
                  "vram_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
        if sample is not None:
            result["profile_tiles"] = order.tolist()
        receipt.write(stage / "manifest.json", result)
        stage.rename(out)
    return result


def measure_parity(ll, cells, expected, count, *, strict=True):
    replay = np.bincount(cells, weights=ll, minlength=len(expected))
    absolute = np.abs(replay - expected)
    relative = absolute / np.maximum(np.abs(expected), 1.)
    # Identical physical score law; changed padding can change floating point
    # accumulation at the last few digits on a different BF16 specialization.
    within = np.isclose(replay, expected, rtol=2.e-4, atol=2.e-4)
    if strict and not within.all():
        raise ValueError(f"frozen v5 parity failed: max abs {absolute.max():.6g}, max rel {relative.max():.6g}")
    return {"offers": len(expected), "instances": int(count), "max_abs": float(absolute.max()),
            "max_rel": float(relative.max()), "offers_outside_tolerance": int((~within).sum()),
            "bitwise_equal": bool(np.array_equal(replay, expected))}


def exact_project(base, source, reader, native_off, scans, hits, *, verify_edges=False):
    """Reuse the already-staged native fit/held tile in its original instance order."""
    def project(i):
        values = lattice_values(base, i)
        bucket = int(source.steps.bucket[i])
        shape = source.shapes[bucket]
        raw = source.steps.load(i, int(source.steps.nbytes[i]))
        vals = shape.views(raw.numpy())
        n = int(vals["n"][1])
        lo, hi = native_off[i:i + 2]
        a, b = base.scan_off[i:i + 2]
        physical = physical_slots(vals["i_spec"][:n], scans[lo:hi])
        if (n != len(values["i_spec"]) or not np.array_equal(physical, base.scan_ids[a:b])
                or not np.array_equal(vals["i_mol"][:n], values["i_mol"])
                or not np.array_equal(vals["i_spec"][:n], values["i_spec"])
                or not np.array_equal(vals["s_peaks"][:len(physical)], values["s_peaks"])
                or not np.array_equal(vals["p_w"][:len(values["p_w"])], values["p_w"])):
            raise ValueError("native and lattice tile changed the native instance/peak ordering")
        def score():
            result = reader.score(shape, hits, raw, values["p_feat"])
            if verify_edges and reader.last_totals[0] != int(source.edges[lo:hi].sum()):
                raise ValueError(f"native {source.panel} tile {i} differs from signed isotope edge count")
            return result

        return values, score
    return project


def gathered_project(base, store, spectra, mol, scan, reader, *, shape=None, counts=None, hits=32):
    """Repack deterministic signed pairs with no new molecule or spectrum derivation."""
    offsets = np.r_[0, np.cumsum([sh.instances for sh in base.actual])]
    if len(mol) != offsets[-1] or len(scan) != offsets[-1] or (store.status[mol] == 2).any():
        raise ValueError("signed lattice coverage pairs do not address usable packed drawings")
    if shape is None:
        costs = Costs.of(store, spectra, mol, scan)
        row_len = max(sh.row_len for sh in base.actual)
        shape = RaggedShape.fit(costs, pair_budget=375_000, quantile=.975, row_len=row_len)
        shape = replace(shape, edges=max(262_144, 12 * shape.peaks))
    collator = RaggedCollator(store, spectra, shape)

    def project(i):
        values = lattice_values(base, i)
        a, b = offsets[i:i + 2]
        local_mol, local_scan = mol[a:b], scan[a:b]
        s0, s1 = base.scan_off[i:i + 2]
        scans = base.scan_ids[s0:s1]
        # Lattice projection stores drawing slots in first occurrence order.
        # Inspect that invariant before collating smaller v5 tiles.
        unique, inverse = first_unique(local_mol)
        if (not np.array_equal(scans[values["i_spec"]], local_scan)
                or not np.array_equal(inverse, values["i_mol"])
                or not np.array_equal(store.atom_off[unique + 1] - store.atom_off[unique], values["m_atoms"])):
            raise ValueError("gathered slate does not preserve physical drawing or acquisition ordinals")
        lengths = values["s_peaks"]
        starts = np.r_[0, np.cumsum(lengths)]
        edge = None if counts is None else counts.lookup(local_mol, local_scan)
        ends = pack_instances(Costs.of(store, spectra, local_mol, local_scan, edges=edge), shape)

        def score():
            score_parts, coverage_parts = [], []
            for lo, hi in zip(np.r_[0, ends[:-1]], ends, strict=True):
                rows, physical = local_mol[lo:hi], local_scan[lo:hi]
                raw = collator(rows, physical)["buf"]
                v = shape.views(raw.numpy())
                distinct = physical_slots(v["i_spec"][:hi - lo], physical)
                pos = np.searchsorted(scans, distinct)
                if (pos >= len(scans)).any() or not np.array_equal(scans[pos], distinct):
                    raise ValueError("gathered native tile changes its signed spectra")
                peak = np.concatenate([values["p_feat"][starts[j]:starts[j + 1]] for j in pos])
                weights = np.concatenate([values["p_w"][starts[j]:starts[j + 1]] for j in pos])
                if (not np.array_equal(v["s_peaks"][:len(pos)], lengths[pos])
                        or not np.array_equal(v["p_w"][:len(weights)], weights)):
                    raise ValueError("gathered native tile changes its signed peak weights")
                ll, coverage = reader.score(shape, hits, raw, peak)
                score_parts.append(ll)
                coverage_parts.append(coverage)
            return np.concatenate(score_parts), np.concatenate(coverage_parts)
        return values, score
    return project


def locality_rank_project(base, store, spectra, sidecar, mol, scan, reader, workers):
    """Pack in drawing order and undo the permutation before writing the companion."""
    if len(mol) != len(scan) or len(mol) != base.counts["instances"]["total"] or (store.status[mol] == 2).any():
        raise ValueError("rank replay does not address the admitted physical candidate inventory")
    order = np.lexsort((scan, mol))
    mol_sorted, scan_sorted = mol[order], scan[order]
    native_cost = Costs.of(store, spectra, mol_sorted, scan_sorted)
    row_len = max(sh.row_len for sh in base.actual)
    shape = RaggedShape.fit(native_cost, pair_budget=375_000, quantile=.975, row_len=row_len)
    shape = replace(shape, edges=max(262_144, 12 * shape.peaks))
    collator = RaggedCollator(store, spectra, shape)
    instance_off = np.r_[0, np.cumsum([sh.instances for sh in base.actual])]
    instance_peaks = spectra.off[scan + 1] - spectra.off[scan]
    peak_off = np.r_[0, np.cumsum(instance_peaks, dtype=np.int64)]
    native_scores = native_covered = None

    def fill(lo, hi):
        rows, physical = mol_sorted[lo:hi], scan_sorted[lo:hi]
        collator.read_ahead(rows, physical)
        raw = collator(rows, physical)["buf"]
        unique = np.unique(physical)
        lengths = spectra.off[unique + 1] - spectra.off[unique]
        features = np.empty((int(lengths.sum()), N_PEAK_FEATURES), dtype=np.float32)
        sidecar.copy(features, unique, lengths)
        return lo, hi, raw, features

    def collect():
        # Only coverage bits and one likelihood per original instance are
        # retained. Graph buffers are streamed once in contiguous drawing order.
        ll = np.empty(len(order), np.float32)
        covered = np.empty(int(peak_off[-1]), bool)
        tiles = 0
        for block in range(0, len(order), 32_768):
            stop = min(block + 32_768, len(order))
            costs = Costs.of(store, spectra, mol_sorted[block:stop], scan_sorted[block:stop])
            ends = block + pack_instances(costs, shape)
            bounds = zip(np.r_[block, ends[:-1]], ends, strict=True)

            def prepare_range(bound):
                return fill(*bound)

            for lo, hi, raw, features in ordered_map(prepare_range, bounds, workers):
                score, mask = reader.score(shape, 32, raw, features)
                take = order[lo:hi]
                lengths = instance_peaks[take]
                starts = np.r_[0, np.cumsum(lengths[:-1], dtype=np.int64)]
                if len(mask) != lengths.sum():
                    raise ValueError("molecule-sorted rank replay changed native peak multiplicities")
                original = np.arange(len(mask), dtype=np.int64) + np.repeat(peak_off[take] - starts, lengths)
                ll[take] = score
                covered[original] = mask
                tiles += 1
            print(json.dumps({"lane": "rank", "row_sorted_pairs": stop, "tiles": tiles}), flush=True)
        return ll, covered

    def project(i):
        values = lattice_values(base, i)
        lo, hi = instance_off[i:i + 2]
        s0, s1 = base.scan_off[i:i + 2]
        scans = base.scan_ids[s0:s1]
        unique, inverse = first_unique(mol[lo:hi])
        if (not np.array_equal(scans[values["i_spec"]], scan[lo:hi])
                or not np.array_equal(inverse, values["i_mol"])
                or not np.array_equal(store.atom_off[unique + 1] - store.atom_off[unique], values["m_atoms"])):
            raise ValueError("rank lattice changed the admitted exact drawing or acquisition order")
        lengths = spectra.off[scans + 1] - spectra.off[scans]
        if not np.array_equal(lengths, values["s_peaks"]):
            raise ValueError("rank lattice changed the signed retained peak count")
        weights = np.concatenate([spectra.w[spectra.off[j]:spectra.off[j + 1]] for j in scans])
        if not np.array_equal(weights, values["p_w"]):
            raise ValueError("rank lattice changed the signed peak weight")

        def score():
            nonlocal native_scores, native_covered
            if native_scores is None:
                native_scores, native_covered = collect()
            return native_scores[lo:hi], native_covered[peak_off[lo]:peak_off[hi]]
        return values, score
    return project


def probe_rows(args, epoch, base):
    roster, proof = guarded_probe(args.data, args.audit, epoch)
    folder, native_stamp = verify_probe_native(args.data, proof["selection"], epoch.adducts)
    if base.binding["native"] != native_stamp or base.binding["selection"] != proof["selection"]:
        raise ValueError("native probe candidate slate changed its registered proof")
    bags = (pl.scan_parquet(folder / "bags.parquet").filter(lane="selection", variant="primary")
            .join(roster.lazy().select("qid", "spectra", truth_key=pl.col("metric_key"),
                                      truth_formula=pl.col("formula")), on=("qid", "spectra", "truth_key", "truth_formula"),
                  validate="1:1").collect().sort("qid"))
    row_lists = (pl.scan_parquet(folder / "lists_s3.parquet").filter("ok")
                 .join(bags.lazy().select("bag_id", "truth_formula"), on="bag_id", validate="m:1")
                 .filter(pl.col("formula") == pl.col("truth_formula")).collect()
                 .sort(["bag_id", "is_true", "rank"], descending=[False, True, False])
                 .partition_by("bag_id", as_dict=True))
    mol, scan = [], []
    for bag, spectra, key in bags.select("bag_id", "spectra", "truth_key").iter_rows():
        rows = row_lists[(bag,)].head(RIVALS + 1)
        if rows["is_true"].sum() != 1 or rows["key"][0] != key:
            raise ValueError("independent probe lacks the registered truth drawing")
        mol.extend(np.tile(rows["row"].to_numpy(), len(spectra)))
        scan.extend(np.repeat(spectra, len(rows)))
    return PackedStore(folder / "packed"), PackedSpectra.load(folder / "spectra"), np.asarray(mol), np.asarray(scan)


def held_parity(args, panel, checkpoint):
    root = args.data / RUN_V5 / "held-scores"
    report = check_unsealed(root / "scores.json")
    release = json.loads(report.read_text())
    if release["binding"]["checkpoint"] != checkpoint or release["binding"]["matching_law"] != "isotope":
        raise ValueError("native held baseline does not use stock v5 isotope likelihood")
    name = panel.panel
    seal_path = require_digest(check_unsealed(root / (name + ".json")), release["panels"][name])
    seal = json.loads(seal_path.read_text())
    source = require_digest(check_unsealed(root / (name + ".parquet")), seal["output"])
    reference = pl.read_parquet(source)
    key = ["panel", "bag_id", "qid", "row", "ik14"]
    joined = panel.rows.select(key).join(reference.select(*key, LL, "scan_count"), on=key,
                                        how="left", validate="1:1", maintain_order="left")
    counts = np.bincount(panel.cell_index, minlength=len(joined))
    if joined[LL].null_count() or not np.array_equal(counts, joined["scan_count"].to_numpy()):
        raise ValueError("native held baseline and the current panel differ in drawings or scan counts")
    expected_edges = seal["matching"]["isotope_edges"]
    if expected_edges != int(panel.edges.sum()):
        raise ValueError("native held archive and signed stage disagree on isotope edge inventory")

    def compare(ll, actual_edges):
        if actual_edges != expected_edges:
            raise ValueError("native held isotope edge inventory differs from archived v5")
        # Only archived v5 LL enters the held score. The recomputed value is diagnostic.
        return {"verified_isotope_edges": actual_edges,
                **measure_parity(ll, panel.cell_index, joined[LL].to_numpy(), len(panel.i_spec), strict=False)}

    return compare


def h1_project(args, reader):
    """Replay the stock H1 packing, then slice its outputs in lattice tile order."""
    path, request, base, offers, cells, v5 = fixed_inputs(args.data, args.data / BASE_V6 / "h1-k512/prepared")
    h1 = native._h1_sources(args.data)
    req = json.loads(native._signed(path.parent, request["prepared"]).read_text())
    if req["format"] != native.H1_PREPARED or request["spectrum_stamps"] != h1["spectrum_stamps"]:
        raise ValueError("H1 K512 native use must bind the original physical archive")
    store, graph = native._packed_store(path.parent, request["packed_graph"])
    if graph != request["counts"]["graph"]:
        raise ValueError("H1 K512 native graph bridge differs from its counted archive")
    peak_manifest = h1["peak_manifest"]
    spectra_path = check_unsealed(Path(json.loads(peak_manifest.read_text())["packed_path"]))
    sidecar = native._open_h1_peak_sidecar(peak_manifest, spectra_path)
    spectra = PackedSpectra.load(spectra_path)
    _, _, release, _, _ = fixed.sources(args.data)
    shape = RaggedShape(**release["shape"])
    counts = native.CountedPairs.open(path.parent, request["counts"])
    slate, drawings, views = native._h1_tables(h1)
    slate_path = native._signed(path.parent, request["slate"])
    drawing_path = native._signed(path.parent, request["drawing_map"])
    bridge = pl.read_parquet(drawing_path)
    if (not slate.equals(pl.read_parquet(slate_path)) or not drawings.equals(bridge.select(native.DRAWING))
            or not offers.equals(pl.read_parquet(v5, columns=offers.columns))):
        raise ValueError("H1 K512 native companion must preserve every released offer")
    mol, scan, mapped, ends = [], [], [], [0]
    offset = 0
    for block in native.bounded_chunks(slate_path, bridge, views):
        rows, references, local, wrong = native.pair_instances(block)
        if wrong.any():
            raise ValueError("unexpected H1 donor spectrum")
        order = native.h1_order(rows, references)
        rows, references = rows[order], references[order]
        mol.append(rows)
        scan.append(references)
        mapped.append(local[order] + offset)
        offset += len(block)
        edges = counts.lookup(rows, references)
        ends.extend(ends[-1] + pack_instances(Costs.of(store, spectra, rows, references, edges=edges), shape))
    if not np.array_equal(np.concatenate(mapped), cells):
        raise ValueError("H1 K512 physical pair order changed")
    mol, scan, ends = np.concatenate(mol), np.concatenate(scan), np.asarray(ends, dtype=np.int64)
    lattice_off = np.r_[0, np.cumsum([sh.instances for sh in base.actual])]
    peak_off = np.r_[0, np.cumsum(spectra.off[scan + 1] - spectra.off[scan], dtype=np.int64)]
    if int(ends[-1]) != len(mol) or int(lattice_off[-1]) != len(mol):
        raise ValueError("H1 native and lattice partitions differ in candidate inventory")
    collator = RaggedCollator(store, spectra, shape)
    expected = pl.read_parquet(v5, columns=["right_physics_v5"])["right_physics_v5"].to_numpy()
    last_tile = -1
    likelihood = coverage = None

    def project(i):
        values = lattice_values(base, i)
        lo, hi = lattice_off[i:i + 2]
        s0, s1 = base.scan_off[i:i + 2]
        base_i_spec = base.scan_ids[s0:s1][values["i_spec"]]
        if not np.array_equal(base_i_spec, scan[lo:hi]):
            raise ValueError("H1 lattice and archived v5 tiles disagree about physical acquisitions")
        # At most the previous archive tile straddles two adjacent lattice tiles.
        # Coverage and likelihood arrays already live on the host between readers.
        def score():
            nonlocal last_tile, likelihood, coverage
            ll, covered = [], []
            start = int(np.searchsorted(ends, lo, side="right") - 1)
            stop = int(np.searchsorted(ends, hi, side="left"))
            for j in range(start, stop):
                a, b = ends[j:j + 2]
                if j != last_tile:
                    raw = collator(mol[a:b], scan[a:b])["buf"]
                    physical = np.unique(scan[a:b])
                    n_peak = spectra.off[physical + 1] - spectra.off[physical]
                    features = np.empty((int(n_peak.sum()), N_PEAK_FEATURES), dtype=np.float32)
                    sidecar.copy(features, physical, n_peak)
                    likelihood, coverage = reader.score(shape, counts.hits, raw, features)
                    last_tile = j
                first, final = max(a, lo), min(b, hi)
                ll.append(likelihood[first - a:final - a])
                covered.append(coverage[peak_off[first] - peak_off[a]:peak_off[final] - peak_off[a]])
            return np.concatenate(ll), np.concatenate(covered)
        return values, score

    def parity(ll, _actual_edges):
        return measure_parity(ll, cells, expected, fixed.PAIRS)

    return base, project, parity


def profile_tiles(base, requested):
    if not requested:
        return None
    if requested < 3:
        raise ValueError("native profile needs three cold calls plus representative warm replay")
    by_bucket = {}
    for i, b in enumerate(base.steps.bucket):
        by_bucket.setdefault(int(b), []).append(i)
    order = []
    for rows in by_bucket.values():
        work = sorted(rows, key=lambda i: base.actual[i].edges)
        choose = np.linspace(len(work) // 4, min(len(work) - 1, len(work) * 3 // 4), requested).round()
        order.extend(work[int(k)] for k in choose)
    return order


def prepare(args):
    saved, finish = checked_v5_endpoint(args.data / RUN_V5 / "fit", args.audit)
    checkpoint = finish["checkpoint"]
    if checkpoint["sha256"] != CHECKPOINT:
        raise ValueError("the hybrid requires the immutable stock v5 checkpoint")
    use_expandable_segments()
    use_blocking_sync()
    device = training_device()
    vocab = tuple(saved["config"]["adducts"])
    model = PackedHybridFragPhysics(ForwardConfig(**saved["config"]["model"])).to(device).eval()
    model.load_state_dict(saved["weights"], strict=True)
    model.requires_grad_(False)

    def write(base, out, project, reader, compare=None):
        if base.adducts != vocab:
            raise ValueError("native v5 uses a different signed adduct vocabulary")
        return write_companion(base, out, checkpoint, project, lambda: reader.totals, args.workers,
                               compare=compare, sample=profile_tiles(base, args.profile_tiles))

    if args.lane == "held":
        results = {}
        for path, _, binding in held_sources(args.data):
            if args.panel is not None and args.panel != path.name:
                continue
            panel = open_staged(path)
            base = LatticeTape(args.data / BASE_V6 / "held-tape" / path.name, binding)
            base.full_order(len(panel))
            reader = FrozenReaders(model, vocab, device)
            project = exact_project(base, panel, reader, panel.inst_off, panel.i_spec, panel.hits,
                                    verify_edges=True)
            results[path.name] = write(base, args.out / path.name, project, reader,
                                       held_parity(args, panel, checkpoint))
            del project, reader
            torch.cuda.empty_cache()
        if not results:
            raise ValueError("unknown panel for the native v5 companion")
        return results
    reader = FrozenReaders(model, vocab, device)
    if args.lane == "h1-k512":
        base, project, parity = h1_project(args, reader)
        return write(base, args.out, project, reader, parity)
    epoch, binding, layout = fit_sources(args)
    if args.lane == "positive":
        base = LatticeTape(args.data / BASE_V6 / "fit-tape", binding | {"role": "fit"})
        verify_fit_tiles(base, epoch, profile=False)
        project = exact_project(base, epoch, reader, np.r_[0, np.cumsum(epoch.step_scan_count)], epoch.roster[:, 1],
                                epoch.hits)
        return write(base, args.out, project, reader)
    directory = args.data / BASE_V7 / args.lane / "base"
    seal = json.loads(check_unsealed(directory / "manifest.json").read_text())
    base = LatticeTape(directory, seal["binding"])
    if any(base.binding[k] != v for k, v in binding.items()):
        raise ValueError("rank/probe generation does not bind the same signed physical fit")
    if args.lane == "probe":
        store, spectra, mol, scan = probe_rows(args, epoch, base)
    else:
        source = open_signed_fit(read_peak_features=False)
        scans, rows, valid = owner_lists(epoch, source)
        if source.binding != base.binding["rivals"]:
            raise ValueError("same-formula candidates changed their frozen V4 source")
        store = PackedStore(source.packed)
        spectra_path = check_unsealed(Path(layout["spectra"]))
        spectra = PackedSpectra.load(spectra_path)
        mol, scan = rows[valid], np.repeat(scans, valid.sum(1))
        if not args.profile_tiles:
            peaks = require_digest(check_unsealed(args.features / "manifest.json"), binding["fit_peaks"])
            sidecar = native._open_h1_peak_sidecar(peaks, spectra_path)
            project = locality_rank_project(base, store, spectra, sidecar, mol, scan, reader, args.workers)
            return write(base, args.out, project, reader)
    return write(base, args.out, gathered_project(base, store, spectra, mol, scan, reader), reader)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lane", required=True, choices=("positive", "rank", "probe", "held", "h1-k512"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1, choices=(1, 2, 3, 4))
    parser.add_argument("--profile-tiles", type=int, default=0, help="sample this many representative raw tiles per bucket")
    parser.add_argument("--panel", choices=("w1", "h1-k128", "np500-table", "np500-table_perm", "np500-k128"))
    add_fit_paths(parser)
    args = parser.parse_args()
    if not os.getenv("MLQ_JOB_ID"):
        raise RuntimeError("frozen v5 CUDA companion must run under mlq and gpuscope")
    if args.profile_tiles < 0 or (args.panel and args.lane != "held"):
        raise ValueError("invalid native profile options")
    for k, v in vars(args).items():
        if isinstance(v, Path):
            setattr(args, k, check_unsealed(v))
    proof = args.data / native.H1_ROOT / "physics-v5/device-rebind.json" if args.lane == "h1-k512" else REBIND
    os.environ.setdefault(receipt.IDENTITY_REBIND, str(check_unsealed(proof)))
    print(json.dumps(prepare(args)), flush=True)


if __name__ == "__main__":
    main()
