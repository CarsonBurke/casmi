"""Bind the guarded forward parent and replay only the writer's planned ion requests."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from casmi import receipt, usage
from casmi.aligned import synth
from casmi.cache import locked
from casmi.data.domains import DOMAIN_INDEX
from casmi.forward.data import BatchShape
from casmi.forward.refit import WHOLE_SOURCE_RECEIPT, PreparedFit, stamp
from casmi.forward.train import make_collator
from casmi.spectra import LIB_INDEX, AdductVocab
from casmi.structure.graph import graph_cache
from scripts.bench.refit_writer import IONS

ROWS_PER_PART = 220_000
ION_FILES = ("c_ion_mz.npy", "c_ion_logp.npy")


def verify(path: Path, expected: dict) -> Path:
    if receipt.file_digest(path) != expected:
        raise ValueError(f"writer input changed: {path}")
    return path


def open_plan(prepared: Path, *, require_drawing_audit: bool = True) -> tuple[dict, dict]:
    path = prepared / "manifest.json"
    plan = json.loads(path.read_text())
    if plan["format"] != 1:
        raise ValueError("writer staging manifest uses an unsupported format")
    for name, signed in plan["assets"].items():
        verify(prepared / name, signed)
    for pack, outputs in plan["views"].items():
        for name, signed in outputs.items():
            verify(prepared / pack / name, signed)
        for name, expected in json.loads((prepared / pack / "fit_guard.json").read_text())["native"].items():
            native = prepared / pack / name
            if str(native.resolve()) != expected["source"] or stamp(native) != expected["stamp"]:
                raise ValueError(f"native writer asset changed: {native}")
    data = Path(plan["data"])
    for name in ("aligned/synth2/build.json", "corpus/spectra_store/adducts.txt"):
        verify(data / name, plan["inputs"][name])
    graph = graph_cache(data / "cache")
    expected = plan["graph"]
    if str(graph.root) != expected["path"] or graph.generation() != expected["generation"]:
        raise ValueError("the shared graph store's physical coordinates changed")
    verify(graph.root / "database.json", expected["database"])
    signed = receipt.file_digest(path)
    if require_drawing_audit:
        audit_path = prepared / "graph-guard.json"
        audit = json.loads(audit_path.read_text())
        if (audit["format"] != 1 or audit["writer_plan"] != signed or audit["graph"] != expected
                or audit["native_drawings"] != plan["forward"]["drawings"] or audit["rejections"]):
            raise ValueError("the native forward drawing audit does not match this writer plan")
        for name, expected_stamp in audit["isomer_heap"].items():
            if stamp(data / "e2s/isomers" / name) != expected_stamp:
                raise ValueError(f"the audited forward drawing heap changed: {name}")
        if "overrides" in audit:
            verify(prepared / "graph-overrides.npy", audit["overrides"])
        signed = {"plan": signed, "graph_guard": receipt.file_digest(audit_path)}
    return plan, signed


def clean_parent(prepared: Path, run: Path, plan: dict) -> tuple[Path, dict]:
    fit = PreparedFit.open(prepared)
    fit.require_whole_source()
    guard = plan["guard"]
    for namespace, name in (("series_manifest", "series-guard/v2/manifest.json"),
                            ("series_supplement", "series-guard/weights-v3/report.json"),
                            ("enveda-series/processed-guard-v2/manifest.json", "enveda-series/processed-guard-v2/manifest.json"),
                            ("np-series/processed-guard-v2/manifest.json", "np-series/processed-guard-v2/manifest.json")):
        # Both processed receipts are pinned by the canonical guard descriptor.
        if fit.manifest["guard"][name] != guard[namespace]:
            raise ValueError(f"writer and F carry different held populations: {name}")
    if fit.manifest["guard"][WHOLE_SOURCE_RECEIPT] != guard[WHOLE_SOURCE_RECEIPT]:
        raise ValueError("shared F used a different WFSR/Tübingen embargo")
    if (fit.data != Path(plan["data"]) or fit.manifest["corpus_meta"] != guard["spectra"]
            or fit.manifest["zenodo"]["descriptor"] != guard["embargo"]):
        raise ValueError("writer and F carry different signed corpus or confirmation coordinates")
    last, best = run / "last.pt", run / "best.pt"
    done, selected = (torch.load(p, map_location="cpu", mmap=True, weights_only=False) for p in (last, best))
    if done.get("split_binding") != selected.get("split_binding"):
        raise ValueError("last and selected forward checkpoints use different guarded inputs")
    for state in (done, selected):
        fit.require_checkpoint(state, prepared)
        cfg = state["config"]
        if cfg.get("init") or cfg.get("fit_lib") or cfg.get("ranking_manifest") or cfg["architecture"] != "graph":
            raise ValueError("synthetic acquisition F must be fresh and select on the jointly guarded corpus")
    if (done["status"] not in ("completed", "culled") or selected["selection_metric"] != "val_ll"
            or selected["selection_value"] != done["best"] or not 0 < selected["step"] <= done["step"]):
        raise ValueError("the guarded F run has no terminal selection receipt")
    return best, {"checkpoint": receipt.file_digest(best), "terminal": receipt.file_digest(last),
                  "guarded_fit": fit.binding["guarded_forward"], "selected_step": selected["step"]}


def part_range(total: int, index: int) -> tuple[int, int]:
    if not 0 <= index < (total + ROWS_PER_PART - 1) // ROWS_PER_PART:
        raise ValueError("writer synthetic slice is outside its registered drawing plan")
    begin = index * ROWS_PER_PART
    return begin, min(begin + ROWS_PER_PART, total)


def parents(plan_path: Path, forward: Path, run: Path) -> tuple[dict, Path, dict]:
    plan, signed = open_plan(plan_path)
    best, lineage = clean_parent(forward, run, plan)
    source_root = Path(synth.__file__).resolve().parents[1]
    source = {name: receipt.file_digest(source_root / name) for name in
              ("aligned/synth.py", "forward/data.py", "forward/train.py", "structure/graph.py", "molstore.py")}
    source["writer_synth"] = receipt.file_digest(Path(__file__))
    return plan, best, {"writer_plan": signed, "forward": lineage, "source": source,
                        "versions": receipt.versions(("torch", "numpy", "polars", "numba"))}


def load_arrays(prepared: Path, names: tuple[str, ...]) -> tuple[np.ndarray, ...]:
    return tuple(np.load(prepared / "acquisition" / f"{k}.npy", mmap_mode="r", allow_pickle=False) for k in names)


def selected_conditions(data: Path, prepared: Path, first: int, last: int) -> tuple:
    selected, adduct, energy, pmz = load_arrays(prepared, ("simulate", "cond_adduct", "cond_energies", "cond_pmz"))
    use = selected[first:last]
    ns = use.sum(1)
    if (ns < 1).any():
        raise ValueError("a staged drawing has no native acquisition")
    n = int(ns.sum())
    ads = AdductVocab((data / "corpus/spectra_store/adducts.txt").read_text().split("\n"))
    acquisitions = synth.Conditions(ads, adduct[first:last][use], pmz[first:last][use], energy[first:last][use],
                                    np.broadcast_to(np.int8(LIB_INDEX[synth.AS_LIB]), n),
                                    np.broadcast_to(np.int8(DOMAIN_INDEX[synth.AS_DOMAIN]), n))
    return ns, np.r_[0, np.cumsum(ns[:-1])], acquisitions, ads


def graph_slice(prepared: Path, graphs: np.ndarray, first: int, last: int) -> np.ndarray:
    raw = graphs[first:last]
    audit = json.loads((prepared / "graph-guard.json").read_text())
    if "overrides" not in audit:
        return raw
    overrides = np.load(verify(prepared / "graph-overrides.npy", audit["overrides"]), mmap_mode="r", allow_pickle=False)
    a, b = np.searchsorted(overrides[:, 0], [first, last])
    if a == b:
        return raw
    local = overrides[a:b, 0].astype(np.int64) - first
    if not np.array_equal(raw[local], overrides[a:b, 1]):
        raise ValueError("guarded graph overrides do not address the expected physical source rows")
    out = np.array(raw)
    out[local] = overrides[a:b, 2]
    return out


def record_part(model, cfg, dataset, adducts, workers: int, out: Path, conditions: int) -> dict:
    mz = np.lib.format.open_memmap(out / ION_FILES[0], "w+", np.float32, (conditions, IONS))
    logp = np.lib.format.open_memmap(out / ION_FILES[1], "w+", np.float16, (conditions, IONS))
    covered = np.zeros(conditions, dtype=bool)
    sim = synth.Simulation(model, cfg, dataset, adducts, workers, synth.TOP_ITEMS, IONS)
    for owner, _, ions, weights, failed in sim:
        if len(failed) or covered[owner].any() or len(np.unique(owner)) != len(owner):
            raise ValueError("a planned guarded condition failed or was simulated twice")
        if (ions[:, 0] <= 0).any() or not np.isfinite(ions[:, 0]).all() or not np.isfinite(weights[:, 0]).all():
            raise ValueError("a planned acquisition does not have a leading ion; the writer stream needs replanning")
        mz[owner], logp[owner], covered[owner] = ions, weights.astype(np.float16), True
    if not covered.all():
        raise ValueError("the sparse ion projection is missing a registered condition")
    mz.flush()
    logp.flush()
    for name in ION_FILES:
        with (out / name).open("rb") as handle:
            os.fsync(handle.fileno())
    return {"gpu_busy_proxy_s": sim.gpu_s, "batches": sim.batches, "workers": sim.cpu.report()}


def run_part(prepared: Path, forward: Path, run: Path, root: Path, index: int, workers: int) -> dict:
    """One bounded, source-bound part. No exposed peak arrays are opened."""
    plan, best, binding = parents(prepared, forward, run)
    data = Path(plan["data"])
    first, last = part_range(plan["forward"]["drawings"], index)
    out = root / "parts" / f"{index:03d}"
    with locked(root / f"part-{index:03d}.lock"):
        if (out / "manifest.json").exists():
            done = json.loads((out / "manifest.json").read_text())
            if done["binding"] != binding or (done["first"], done["last"]) != (first, last):
                raise ValueError("the existing part was generated under a different lineage")
            for name, signed in done["outputs"].items():
                verify(out / name, signed)
            return done
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        rows, graphs = load_arrays(prepared, ("rows", "graph"))
        formula = np.load(prepared / "wpack2/prior_formula.npy", mmap_mode="r", allow_pickle=False)
        source = synth.GraphRecords(graph_cache(data / "cache").root, graph_slice(prepared, graphs, first, last),
                                    formula, rows[first:last])
        source(np.empty(0, dtype=np.int64))
        n, starts, acquisitions, adducts = selected_conditions(data, prepared, first, last)
        model, cfg = synth.load(best)
        shape = BatchShape(**json.loads((data / "aligned/synth2/build.json").read_text())["shape"])
        dataset = synth.PackedRecords(source, starts, n, make_collator(acquisitions, shape, cfg))
        report = record_part(model, cfg, dataset, adducts, workers, out, int(n.sum()))
        report |= {"binding": binding, "first": first, "last": last, "conditions": int(n.sum()), "shape": asdict(shape),
                   "elapsed_s": time.monotonic() - t0,
                   "outputs": {name: receipt.file_digest(out / name) for name in ION_FILES}}
        receipt.write(out / "manifest.json", report)
        return report


def collect(prepared: Path, forward: Path, run: Path, root: Path) -> dict:
    with locked(root / ".collect.lock"):
        return _collect(prepared, forward, run, root)


def _collect(prepared: Path, forward: Path, run: Path, root: Path) -> dict:
    plan, _, binding = parents(prepared, forward, run)
    selected, simulate = load_arrays(prepared, ("selected", "simulate"))
    active = int(simulate.sum())
    at = np.full(simulate.shape, -1, dtype=np.int32)
    at[simulate] = np.arange(active, dtype=np.int32)
    shared = selected & ~simulate
    if shared[:, 0].any() or (at[shared[:, 1], 0] < 0).any():
        raise ValueError("a deduplicated synthetic condition lacks its equivalent simulated slot")
    at[shared[:, 1], 1] = at[shared[:, 1], 0]
    parts = []
    for i in range((len(selected) + ROWS_PER_PART - 1) // ROWS_PER_PART):
        part = root / "parts" / f"{i:03d}"
        report = json.loads((part / "manifest.json").read_text())
        a, b = part_range(len(selected), i)
        if (report["binding"] != binding or (report["first"], report["last"]) != (a, b)
                or report["conditions"] != int(simulate[a:b].sum())):
            raise ValueError("ion part does not cover its registered clean work")
        parts.append((report["conditions"], [verify(part / name, report["outputs"][name]) for name in ION_FILES]))
    final = root / "ions"
    if final.exists():
        done = json.loads((final / "manifest.json").read_text())
        if done["binding"] != binding:
            raise ValueError("the existing ion store uses another guarded binding")
        for name, signed in done["outputs"].items():
            verify(final / name, signed)
        return done
    with tempfile.TemporaryDirectory(prefix=".ions-", dir=root) as tmp:
        out = Path(tmp)
        report = publish_arrays(prepared, out, selected, at, parts, active, binding)
        os.replace(out, final)
    return report


def publish_arrays(prepared: Path, out: Path, selected: np.ndarray, at: np.ndarray, parts: list,
                   active: int, binding: dict) -> dict:
    buf = [np.lib.format.open_memmap(out / name, "w+", kind, (active, IONS))
           for name, kind in zip(ION_FILES, (np.float32, np.float16), strict=True)]
    a = 0
    for count, paths in parts:
        for path, array in zip(paths, buf, strict=True):
            array[a:a + count] = np.load(path, mmap_mode="r", allow_pickle=False)
        a += count
    np.save(out / "c_at.npy", at)
    # Every registered drawing has two feasible slots. The preflight stream may
    # access only selected slots, and any rogue call fails before a padded read.
    np.save(out / "present.npy", np.ones(selected.shape, dtype=bool))
    for v in buf:
        v.flush()
    for name in ("wpack", "wpack2"):
        view = out / name
        view.mkdir()
        (view / "eligible.npy").symlink_to(prepared / f"{name}_eligible.npy")
        for key in ("rows", "cond_ce", "cond_energies", "cond_adduct", "cond_pmz", "adduct_line"):
            (view / f"{key}.npy").symlink_to(prepared / "acquisition" / f"{key}.npy")
        for key in (*ION_FILES, "c_at.npy", "present.npy"):
            (view / key).symlink_to(Path("..") / key)
    report = {"binding": binding, "conditions": active, "drawings": len(selected), "parts": len(parts),
              "outputs": {p.name: receipt.file_digest(p) for p in out.glob("*.npy")}}
    receipt.write(out / "manifest.json", report)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("bind", "simulate", "collect"))
    ap.add_argument("--prepared", type=Path, required=True)
    ap.add_argument("--forward", type=Path, required=True)
    ap.add_argument("--forward-run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--part", type=int)
    ap.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = ap.parse_args()
    paths = tuple(p.resolve() for p in (args.prepared, args.forward, args.forward_run))
    if args.stage == "simulate" and args.part is None:
        ap.error("simulate needs a registered part index")
    with usage.Scope(whole=True) as scope:
        if args.stage == "bind":
            _, _, record = parents(*paths)
        elif args.stage == "collect":
            record = collect(*paths, args.out.resolve())
        else:
            record = run_part(*paths, args.out.resolve(), args.part, args.workers)
    print(json.dumps(record | {"scope": scope.report()}, indent=2))


if __name__ == "__main__":
    main()
