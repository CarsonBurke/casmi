"""Stage and score the fragment reader on locked physical evaluation lanes."""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import torch

from casmi import batchbuf, receipt, usage
from casmi.aligned.feedback_contract import require_digest
from casmi.batchring import BatchRing
from casmi.chem import ELEMENT_INDEX, ELEMENTS
from casmi.compile_cache import grant
from casmi.cuda_graph import GraphedForward, StaticBatch, compiled
from casmi.e2s.kpack import (
    COSTS,
    Costs,
    PackedSpectra,
    PackedStore,
    RaggedCollator,
    RaggedShape,
    _copy_rows,
    append_records,
    pack_instances,
    pack_store,
)
from casmi.forward.data import N_PEAK_FEATURES
from casmi.forward.resident_data import SpectrumRows
from casmi.molstore import MAX_FRAGMENTS, MAX_K, _columns, record_from_graph
from casmi.specworld.data import check_unsealed
from casmi.specworld.fragment_reader import FragmentReader
from casmi.specworld.lattice_geometry import LatticeGeometry
from casmi.specworld.training import training_device
from scripts.frag_physics.roster import Inputs
from scripts.path_ion_fit.report import PHYSICAL
from scripts.specworld.lattice_batches import ordered_map
from scripts.specworld.physics_data import REBIND, open_panel
from scripts.specworld.prepare_fragment_reader_acquisitions import _annotation_features
from scripts.specworld.profile_fragment_reader import reader_config
from scripts.specworld.read_fragment_reader import (
    FULL_PANELS,
    QUARTER_PANELS,
    V6_REPORT,
    _read,
    _release,
    quarter_w1,
    stage_positions,
    stage_reference,
)

PLAN_FORMAT = "casmi-specreader-frag-quarter-held-plan-v1"
FULL_PLAN_FORMAT = "casmi-specreader-frag-v4-held-plan-v1"
RELEASE_FORMAT = "casmi-specreader-frag-held-v1"
CHECKPOINT_FORMAT = "casmi-specreader-frag-quarter-v1"
FULL_CHECKPOINT_FORMAT = "casmi-specreader-frag-v4-v1"
ANNOTATION_WIDTH = 2 * len(ELEMENTS) + 1

# Bounded static workspaces. The maximum single drawing/acquisition in the
# admitted plan raises a capacity when necessary. Overflowing match tiles split.
TILE_CAPS = (128, 3840, 96_000, 6144, 40_960, 180_000, 640, 60_000, 1536,
             220_000, 620_000, 160_000, 1_280_000)


def _json(path):
    return json.loads(check_unsealed(path).read_text())


def _scope(report_root, report, name):
    rows = _read(report_root, report, f"{name}.parquet", [*PHYSICAL, "formula", "is_true"])
    if name == "w1":
        queries = _read(report_root, report, "w1-rr.parquet", ["bag_id", "truth_formula", "disjoint_1713"])
        rows = quarter_w1(rows, queries)
    return rows


def exact_capped_record(store, row):
    """Recover depth three from the exact native graph, without reparsing drawings."""
    atoms = store.atoms(row)
    bonds, features = store.bond_arrays(row)
    counts, _ = store.formula_table(row)
    hydrogens = atoms[:, 2]
    # Individual counts in the native columns are lower bounds. Equality
    # with the whole-molecule count certifies every one of those bounds.
    whole = np.bincount(atoms[:, 0], minlength=len(ELEMENTS))
    whole[ELEMENT_INDEX["H"]] += int(hydrogens.sum())
    if not np.array_equal(whole, counts[-1]):
        raise ValueError(f"capped native drawing {row} needs exact drawn atom hydrogens")
    record = record_from_graph(atoms, bonds, features, hydrogens, MAX_K, np.iinfo(np.int64).max)
    full = record.formulas[record.formula_mass.argmax()]
    if record.status or len(record.frag_lo) <= MAX_FRAGMENTS or not np.array_equal(full, counts[-1]):
        raise ValueError(f"native drawing {row} did not produce its exact three-cut repair")
    return _columns([record])


def _scan_bank(raw, scans, formulas, workers):
    """One full-peak spectrum/annotation row per (physical scan, precursor formula)."""
    if len(scans) != len(formulas) or not len(scans):
        raise ValueError("held scan bank needs one formula for every acquisition slot")
    local = threading.local()

    lengths = raw.peak_off[scans + 1] - raw.peak_off[scans]
    packed = PackedSpectra.build(SpectrumRows(raw, scans), max_peaks=int(lengths.max()), features=True)
    if not np.array_equal(np.diff(packed.off), lengths):
        raise ValueError("the held reader scan bank truncated measured peaks")
    annotations = np.empty((int(packed.off[-1]), ANNOTATION_WIDTH), np.float32)

    def features(i):
        if not hasattr(local, "geometry"):
            local.geometry = LatticeGeometry()
        lo, hi = packed.off[i:i + 2]
        mz = packed.mz[lo:hi]
        found = local.geometry.match(formulas[i], raw.adducts.names[packed.adduct_id[i]], mz, packed.precursor_mz[i])
        _annotation_features(annotations[lo:hi], found.counts, found.node, found.peak, found.mz, mz)

    features(0)  # warm the shared annotation kernel before worker dispatch
    for _ in ordered_map(features, range(1, len(scans)), workers):
        pass
    if not np.isfinite(annotations).all():
        raise ValueError("nonfinite held subformula annotation")
    return packed, annotations


def stage_lane(data, report_root, report, name, out, workers):
    source = Inputs()
    stage, stage_digest = stage_reference(name, report)
    panel = open_panel(name, source, data, max_cuts=3, load_native_features=False)
    if source.digests.get(str(stage)) != stage_digest:
        raise ValueError(f"{name}: reader geometry did not open the locked acquisition stage")
    positions, selected = stage_positions(panel.rows, panel.cell, _scope(report_root, report, name))
    if not len(positions) or (name != "w1" and len(positions) != len(panel.cell)):
        raise ValueError(f"{name}: held admission changed the registered physical scope")
    store = panel.graph.store
    candidates, inverse = np.unique(panel.mol[positions], return_inverse=True)
    if np.any(store.status[candidates] > 1):
        raise ValueError(f"{name}: signed held drawing is unusable")
    formulas, formula_id = np.unique(
        store.formula_counts()[store.formula_off[candidates + 1] - 1], axis=0, return_inverse=True,
    )
    keys, scan_slots = np.unique(
        np.column_stack((panel.scan[positions], formula_id[inverse])), axis=0, return_inverse=True,
    )
    packed, annotation = _scan_bank(panel.spectra.store, keys[:, 0], formulas[keys[:, 1]], workers)
    out.mkdir()
    packed.save(out / "spectra")
    repair = candidates[store.status[candidates] == 1]
    if len(repair):
        repair_path = out / "repair"
        pack_store([], repair_path, threads=1)
        append_records(repair_path, ordered_map(lambda i: exact_capped_record(store, int(i)), repair, workers),
                       batch=32 << 20, threads=workers)
    for name_, value in (("positions", positions), ("scan_slots", scan_slots), ("scan_keys", keys),
                         ("annotations", annotation), ("repair_rows", repair)):
        np.save(out / f"{name_}.npy", value, allow_pickle=False)
    return {
        "stage": stage_digest, "inputs": source.digests, "graph": panel.physical,
        "rows": len(selected), "instances": len(positions), "virtual_scans": len(keys),
        "peak_rows": int(packed.off[-1]), "repair_rows": len(repair),
        "files": {str(p.relative_to(out)): receipt.file_digest(p) for p in out.rglob("*") if p.is_file()},
    }


def reused_lanes(quarter, report, stamp):
    """Bind the three identical lanes by reference to the sealed quarter plan."""
    manifest = check_unsealed(quarter / "manifest.json")
    info = _json(manifest)
    if info["format"] != PLAN_FORMAT or info["v6"] != stamp or set(info["lanes"]) != set(QUARTER_PANELS):
        raise ValueError("reused held plan is outside the locked quarter scope")
    for name, spec in info["lanes"].items():
        _, reference = stage_reference(name, report)
        if spec["stage"] != reference:
            raise ValueError(f"{name}: reused quarter lane has a different physical stage")
        for filename, digest in spec["files"].items():
            if check_unsealed(quarter / name / filename).stat().st_size != digest["bytes"]:
                raise ValueError(f"{name}: reused quarter lane has a changed file extent")
    return info["lanes"], {"path": str(quarter), "manifest": receipt.file_digest(manifest)}


def prepare(data, report_root, out, *, full_v4=False, reuse_quarter=None):
    if out.exists():
        raise FileExistsError(out)
    if reuse_quarter is not None and not full_v4:
        raise ValueError("reusing quarter lanes requires the full V4 held plan")
    report, stamp = _release(report_root, "casmi-specworld-physics-v6-held", V6_REPORT)
    panels = FULL_PANELS if full_v4 else QUARTER_PANELS
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as temp, usage.Scope() as scope:
        dest = Path(temp) / "lanes"
        dest.mkdir()
        counters = {}
        reuse = {}
        if reuse_quarter is not None:
            counters, ref = reused_lanes(check_unsealed(reuse_quarter), report, stamp)
            reuse["reused_quarter"] = ref
        for name in panels:
            if name in counters:
                continue
            counters[name] = stage_lane(data, report_root, report, name, dest / name, min(4, grant()))
            print(json.dumps({"lane": name, **{k: v for k, v in counters[name].items() if type(v) is int}}), flush=True)
        receipt.write(dest / "manifest.json", {
            "format": FULL_PLAN_FORMAT if full_v4 else PLAN_FORMAT, "v6_path": str(report_root), "v6": stamp,
            "lanes": counters, "source": receipt.file_digest(Path(__file__)), "usage": scope.report(), **reuse,
        })
        dest.rename(out)


@dataclass(frozen=True)
class ReadShape:
    raw: RaggedShape
    annotated: bool = True

    def layout(self):
        extra = {"annotations": (np.float32, (self.raw.upeaks, ANNOTATION_WIDTH))} if self.annotated else {}
        return batchbuf.layout(self.raw.fields() | extra)

    def views(self, buf):
        return batchbuf.views(buf, self.layout()[0])


def _shape(costs, caps=TILE_CAPS, annotated=True):
    single = np.r_[costs.mol.max(0), costs.spec.max(0), costs.inst.max(0)]
    # Python ints: dynamo specializes them, but traces numpy scalars as symbolic sizes.
    caps = np.maximum(caps, single).tolist()
    return ReadShape(RaggedShape.from_caps(dict(zip(COSTS, caps, strict=True)), 256, 256, N_PEAK_FEATURES),
                     annotated)


class ScoringTiles:
    """Reuse native collation and capture across physical lanes and exact repairs.

    `annotated` scorers read the per-peak subformula annotations; the others take `annotations=None`.
    """

    annotated = True

    def __init__(self, model, device, caps=TILE_CAPS):
        self.model, self.device, self.caps = model, device, np.asarray(caps, np.int64)
        self.runners = {}

    def _runner(self, shape):
        if shape not in self.runners:
            raw, model = shape.raw, self.model

            def forward(v):
                score, counters = model(v, raw, v["annotations"], hits=1, window_capacity=raw.edges)
                return score, counters["edge_overflow"] + counters["hit_overflow"]

            static = StaticBatch(shape, self.device)
            self.runners[shape] = GraphedForward(
                model, compiled(forward, variants=1, fullgraph=True), static, torch.bfloat16,
            )
        return self.runners[shape]

    def score(self, store, spectra, annotations, mol, scan):
        """Return one finite score per input ordinal, splitting exact window overflows."""
        if not len(mol):
            return np.empty(0, np.float32), {"tiles": 0, "split_tiles": 0}
        if (annotations is not None) != self.annotated:
            raise ValueError("annotations must be given exactly to annotated scorers")
        costs = Costs.of(store, spectra, mol, scan)
        shape = _shape(costs, self.caps, self.annotated)
        base = RaggedCollator(store, spectra, shape.raw)
        layout, nbytes = shape.layout()
        runner = self._runner(shape)
        out = torch.empty(len(mol), device=self.device, dtype=torch.float32)
        if self.annotated:
            _, dims, offset = layout["annotations"]
            end = offset + int(np.prod(dims)) * np.dtype(np.float32).itemsize

        def fill(a, b, buf):
            base(mol[a:b], scan[a:b], out=buf[:base.nbytes])
            if self.annotated:
                values = buf[offset:end].view(np.float32)
                ids = np.unique(scan[a:b])
                _copy_rows(values, annotations.reshape(-1), spectra.off, ids, ANNOTATION_WIDTH)

        def attempt(intervals):
            def load(i, buf):
                fill(*intervals[i], buf)

            def ahead(i):
                a, b = intervals[i]
                base.read_ahead(mol[a:b], scan[a:b])

            ring = BatchRing(np.full(len(intervals), nbytes, np.int64), load, max(1, min(2, grant() - 1)),
                             self.device, ahead=ahead)
            failures = torch.empty(len(intervals), device=self.device, dtype=torch.bool)
            with closing(ring.uploads()) as batches:
                for i, _, buffer in batches:
                    a, b = intervals[i]
                    scores, overflow = runner(buffer)
                    failures[i].copy_(overflow != 0)
                    out[a:b].copy_(scores[:b - a])
            return np.asarray(intervals, dtype=np.int64)[failures.cpu().numpy()]

        ends = pack_instances(costs, shape.raw)
        starts = np.r_[0, ends[:-1]]
        intervals = list(zip(starts, ends, strict=True))
        failed = attempt(intervals)
        split_count = 0
        while len(failed):
            if np.any(failed[:, 1] - failed[:, 0] == 1):
                raise ValueError("a held acquisition alone exceeds the native window capacity")
            split_count += len(failed)
            intervals = []
            for lo, hi in failed:
                mid = (lo + hi) // 2
                intervals.extend(((lo, mid), (mid, hi)))
            failed = attempt(intervals)
        scores = out.cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite held reader score")
        return scores, {"tiles": len(ends), "split_tiles": split_count}


@dataclass(frozen=True)
class LaneTerms:
    """A staged held lane's physical (drawing, acquisition) terms, grouped by the store that collates them."""

    cell: np.ndarray  # per term: signed physical cell index
    scan: np.ndarray  # per term: physical scan id
    groups: tuple  # (store, rows, slots, term positions)
    spectra: PackedSpectra
    annotations: np.ndarray | None

    def restrict(self, cells) -> LaneTerms:
        """Only the terms of `cells`; term positions keep indexing the full lane."""
        keep = np.isin(self.cell, cells)
        groups = tuple((store, rows[keep[at]], slots[keep[at]], at[keep[at]]) for store, rows, slots, at in self.groups)
        return LaneTerms(self.cell, self.scan, groups, self.spectra, self.annotations)

    def score(self, runner):
        """Per-term scores over the full lane (NaN outside the restriction) and tile counters."""
        scores = np.full(len(self.cell), np.nan, np.float32)
        timing = []
        for store, rows, slots, at in self.groups:
            if len(at):
                scores[at], metrics = runner.score(store, self.spectra, self.annotations, rows, slots)
                timing.append(metrics)
        return scores, {key: sum(item[key] for item in timing) for key in ("tiles", "split_tiles")}


def lane_terms(data, current, root, name, spec, *, annotated=True, native_repairs=False, max_peaks=None):
    """Stage a sealed held lane. `native_repairs`: score capped drawings as their native records instead of their
    exact three-cut repairs. `max_peaks`: re-pack each acquisition's strongest peaks (with their own peak features),
    as served."""
    for filename, digest in spec["files"].items():
        require_digest(check_unsealed(root / filename), digest)

    def array(filename):
        return np.load(check_unsealed(root / f"{filename}.npy"), mmap_mode="r", allow_pickle=False)

    source = Inputs()
    stage, stage_digest = stage_reference(name, current)
    panel = open_panel(name, source, data, max_cuts=3, load_native_features=False)
    if (stage_digest != spec["stage"] or source.digests.get(str(stage)) != stage_digest
            or source.digests != spec["inputs"] or panel.physical != spec["graph"]):
        raise ValueError(f"{name}: held signed source changed after staging")
    positions, slots, keys = (array(key) for key in ("positions", "scan_slots", "scan_keys"))
    scans, mol = panel.scan[positions], panel.mol[positions]
    if not np.array_equal(scans, keys[slots, 0]):
        raise ValueError(f"{name}: virtual slots differ from signed acquisition ordinals")
    repair = array("repair_rows")
    store = panel.graph.store
    if max_peaks is None:
        spectra = PackedSpectra.load(check_unsealed(root / "spectra"))
    else:
        spectra = PackedSpectra.build(SpectrumRows(panel.spectra.store, keys[:, 0]), max_peaks=max_peaks,
                                      features=True)
    # Dense draws share fragments across their physical acquisitions.
    groups = []
    for status in (0, 1):
        chosen = np.flatnonzero(store.status[mol] == status)
        if not len(chosen):
            continue
        rows = mol[chosen]
        order = np.lexsort((slots[chosen], rows))
        chosen, rows = chosen[order], rows[order]
        selected = store
        if status and not native_repairs:
            selected = PackedStore(check_unsealed(root / "repair"))
            mapped = np.searchsorted(repair, rows)
            if np.any(mapped >= len(repair)) or not np.array_equal(repair[mapped], rows):
                raise ValueError(f"{name}: a capped drawing lacks exact three-cut repair")
            rows = mapped
        groups.append((selected, rows, np.asarray(slots[chosen]), chosen))
    return LaneTerms(panel.cell[positions], scans, tuple(groups), spectra, array("annotations") if annotated else None)


def score_lane(data, current, root, name, spec, runner, out, *, native_repairs=False, max_peaks=None):
    terms = lane_terms(data, current, root, name, spec, annotated=runner.annotated, native_repairs=native_repairs,
                       max_peaks=max_peaks)
    scores, timing = terms.score(runner)
    if not np.isfinite(scores).all():
        raise ValueError(f"{name}: missing or duplicated physical reader instances")
    table = pl.DataFrame({"cell_index": terms.cell, "scan": terms.scan, "reader": scores})
    table.write_parquet(out)
    return receipt.file_digest(out), timing


def admitted_checkpoint(checkpoint, fit_manifest, *, full_v4=False):
    result_path = check_unsealed(checkpoint.with_name("result.json"))
    result = _json(result_path)
    checkpoint_stamp = receipt.file_digest(checkpoint)
    fit_stamp = receipt.file_digest(fit_manifest)
    expected = FULL_CHECKPOINT_FORMAT if full_v4 else CHECKPOINT_FORMAT
    data_flag = "full_v4" if full_v4 else "quarter_data"
    if (result.get("format") != expected or result.get("endpoint") != "validation_plateau"
            or result.get(data_flag) is not True or result.get("checkpoint") != checkpoint_stamp
            or result.get("fit_manifest") != fit_stamp):
        raise ValueError("checkpoint is outside the plateau-qualified held plan's fit scope")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (saved["format"] != expected or (not full_v4 and saved["fold"] != 0)
            or not 1 <= saved["epoch"] <= result["epochs"] or saved["fit_manifest"] != fit_stamp):
        raise ValueError("checkpoint does not bind the registered fit")
    return saved, checkpoint_stamp, receipt.file_digest(result_path)


def score(data, prepared, checkpoint, fit_manifest, out):
    if out.exists():
        raise FileExistsError(out)
    if not os.environ.get("MLQ_JOB_ID"):
        raise RuntimeError("fragment reader scoring requires mlq and gpuscope")
    prep = _json(prepared / "manifest.json")
    full_v4 = prep["format"] == FULL_PLAN_FORMAT
    panels = FULL_PANELS if full_v4 else QUARTER_PANELS
    if prep["format"] not in (PLAN_FORMAT, FULL_PLAN_FORMAT) or set(prep["lanes"]) != set(panels):
        raise ValueError("expected the sealed held plan with exactly its registered lanes")
    current, stamp = _release(check_unsealed(Path(prep["v6_path"])), "casmi-specworld-physics-v6-held", V6_REPORT)
    if stamp != prep["v6"]:
        raise ValueError("the held plan used a different comparator release")
    roots = dict.fromkeys(panels, prepared)
    if ref := prep.get("reused_quarter"):
        quarter = check_unsealed(Path(ref["path"]))
        lanes, actual = reused_lanes(quarter, current, stamp)
        if not full_v4 or ref != actual or any(lanes[name] != prep["lanes"][name] for name in lanes):
            raise ValueError("reused quarter comparison banks changed after plan admission")
        roots.update(dict.fromkeys(lanes, quarter))
    saved, checkpoint_stamp, plateau = admitted_checkpoint(checkpoint, fit_manifest, full_v4=full_v4)
    device = training_device()
    model = FragmentReader(reader_config()).to(device).eval()
    model.load_state_dict(saved["model"], strict=True)
    runner = ScoringTiles(model, device)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=f".{out.name}-") as temp, usage.Scope() as scope:
        dest = Path(temp)
        outputs, lanes = {}, {}
        for name in panels:
            started = time.monotonic()
            filename = f"{name}-scans.parquet"
            outputs[filename], timing = score_lane(
                data, current, roots[name] / name, name, prep["lanes"][name], runner, dest / filename,
            )
            lanes[name] = timing | {"wall_s": time.monotonic() - started}
            print(json.dumps({"lane": name, **lanes[name]}), flush=True)
        receipt.write(dest / "report.json", {
            "format": RELEASE_FORMAT, "scope": "full-v4" if full_v4 else "quarter", "v6": stamp,
            "checkpoint": checkpoint_stamp, "fit_manifest": saved["fit_manifest"], "fit_result": plateau,
            "epoch": saved["epoch"], "prepared": receipt.file_digest(prepared / "manifest.json"),
            "stages": {name: spec["stage"] for name, spec in prep["lanes"].items()}, "outputs": outputs,
            "source": receipt.file_digest(Path(__file__)), "usage": scope.report(), "lanes": lanes,
        })
        dest.rename(out)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    subs = cli.add_subparsers(dest="command", required=True)
    prep = subs.add_parser("prepare")
    prep.add_argument("--v6", type=Path, required=True)
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--full-v4", action="store_true")
    prep.add_argument("--reuse-quarter", type=Path)
    run = subs.add_parser("score")
    run.add_argument("--prepared", type=Path, required=True)
    run.add_argument("--checkpoint", type=Path, required=True)
    run.add_argument("--fit-manifest", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    data, out = map(check_unsealed, (args.data, args.out))
    os.environ.setdefault(receipt.IDENTITY_REBIND, str(check_unsealed(data / REBIND.relative_to("data"))))
    if args.command == "prepare":
        prepare(data, check_unsealed(args.v6), out, full_v4=args.full_v4, reuse_quarter=args.reuse_quarter)
    else:
        score(data, *(check_unsealed(path) for path in (args.prepared, args.checkpoint, args.fit_manifest)), out)


if __name__ == "__main__":
    main()
