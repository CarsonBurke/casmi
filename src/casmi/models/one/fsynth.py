from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from numba import njit

from casmi import disk
from casmi.one import fdata

ROOT = Path(__file__).resolve().parents[4]
PACK = ROOT / "data/aligned/wpack2"
AS_LIB, AS_DOMAIN = "enveda-180", "timstof"
CHUNK = 256
COSINE_DA = 0.01
OK, NO_GRAPH, UNSUPPORTED, FORMULA, UNUSABLE, NO_CONDITION, NO_IONS = 1, 17, 18, 19, 20, 21, 22
STATES = {OK: "ok", NO_GRAPH: "no_drawn_graph", UNSUPPORTED: "graph_outside_trunk", FORMULA: "graph_formula_differs",
          UNUSABLE: "unusable_record", NO_CONDITION: "no_source_condition", NO_IONS: "no_ion_under_any_condition"}
EMPTY_PEAKS = (np.empty(0, np.float64), np.empty(0, np.float32),
               np.empty((0, fdata.N_PEAK_FEATURES), np.float32))


def condition(adducts, carrier_h: np.ndarray, adduct: int, energies: np.ndarray, pmz: float, lib: int,
              domain: int, *, peaks: bool = True) -> fdata.Spectrum:
    from casmi.forward.data import peak_features

    if peaks:
        mz, w = np.array([pmz]), np.ones(1, np.float32)
        feat = peak_features(mz, np.ones(1), pmz)
    else:
        mz, w, feat = EMPTY_PEAKS
    ce = np.full(fdata.CE_SLOTS, np.nan, np.float32)
    ce[:min(len(energies), fdata.CE_SLOTS)] = energies[:fdata.CE_SLOTS]
    return fdata.Spectrum(mz=mz, w=w, feat=feat, lib=lib, domain=domain, adduct=int(adduct),
                          ce=ce, pmz=float(pmz), charge=int(adducts.charge[adduct]),
                          carrier_mass=float(adducts.carrier_mass[adduct]), carrier_h=int(carrier_h[adduct]))


class Conditions:
    def __init__(self, source: Path, *, peaks: bool = True):
        from casmi.aligned.synth import carrier_hydrogens
        from casmi.data.domains import DOMAIN_INDEX
        from casmi.spectra import LIB_INDEX, SpectrumStore

        self.adducts = SpectrumStore().adducts
        self.carrier_h = carrier_hydrogens(self.adducts)
        self.lib, self.domain = LIB_INDEX[AS_LIB], DOMAIN_INDEX[AS_DOMAIN]
        self.present = np.load(source / "present.npy", mmap_mode="r")
        self.adduct = np.load(source / "cond_adduct.npy", mmap_mode="r")
        self.energies = np.load(source / "cond_energies.npy", mmap_mode="r")
        self.pmz = np.load(source / "cond_pmz.npy", mmap_mode="r")
        self.peaks = peaks

    def __call__(self, r: int) -> tuple[list[int], list[fdata.Spectrum]]:
        conds = np.flatnonzero(self.present[r]).tolist()
        return conds, [condition(self.adducts, self.carrier_h, int(self.adduct[r, c]), np.asarray(self.energies[r, c]),
                                 float(self.pmz[r, c]), self.lib, self.domain, peaks=self.peaks) for c in conds]


def jobs(units: np.ndarray, atoms: np.ndarray) -> list[tuple[int, np.ndarray]]:
    bucket = np.searchsorted(np.array([s.atoms for s in fdata.SHAPES]), atoms, side="left")
    out = []
    for k in range(len(fdata.SHAPES)):
        sel = units[bucket == k]
        out += [(k, sel[i:i + CHUNK]) for i in range(0, len(sel), CHUNK)]
    return out


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, source: Path, rows: np.ndarray, graph: np.ndarray, formula: np.ndarray,
                 work: list[tuple[int, np.ndarray]], *, layouts=None, fragment_plan=None, pack=None):
        self.source, self.fragment_plan, self.pack = source, fragment_plan, pack
        self.rows, self.graph, self.formula = (rows, graph, formula) if fragment_plan is None else (None, None, None)
        self.jobs, self.cursor, self.layouts = work, None, layouts

    def __iter__(self):
        from casmi.one.fread import GraphRecords
        from casmi.one.fread_runtime import SortedRecords, assigned_jobs, instance_arrays
        from casmi.structure.graph import graph_cache

        info = torch.utils.data.get_worker_info()
        w, workers = (0, 1) if info is None else (info.id, info.num_workers)
        wire = self.layouts is not None
        layouts = self.layouts if wire else fdata.SHAPES
        conds = Conditions(self.source, peaks=not wire)
        if self.fragment_plan is None:
            rows, graph, formula = self.rows, self.graph, self.formula
            recs = GraphRecords(graph_cache().columns())
        else:
            from casmi.molstore import MolStore, mol_cache

            rows, graph = instance_arrays(self.fragment_plan, "row", "fragment")
            formula = np.load(self.pack / "prior_formula.npy", mmap_mode="r")
            recs = SortedRecords(MolStore(mol_cache()))
        failed: list[tuple[int, int]] = []
        for k, units in assigned_jobs(self.jobs, self.cursor, w, workers):
            if self.fragment_plan is not None:
                recs.store.read_ahead(graph[units])
            sh = layouts[k]
            b, slots = fdata.Batch.empty(sh, wire=wire), []
            for u in units.tolist():
                row = int(rows[u])
                rec = fdata.record(recs, int(graph[u]), sh.frags)
                if rec is None:
                    failed.append((u, UNUSABLE))
                    continue
                expected = formula[u if self.fragment_plan is None else row]
                if not np.array_equal(rec.formula, expected):
                    failed.append((u, FORMULA))
                    continue
                cs, specs = conds(row)
                if not b.add(u, rec, specs):
                    yield self._out(b, slots, failed)
                    b, slots, failed = fdata.Batch.empty(sh, wire=wire), [], []
                    assert b.add(u, rec, specs), f"unit {u} overflows an empty {sh}"
                slots += [(u, c) for c in cs]
            if b.rows:
                yield self._out(b, slots, failed)
                failed = []
        if failed:
            yield self._out(None, [], failed)

    @staticmethod
    def _out(b: fdata.Batch | None, slots: list[tuple[int, int]], failed: list[tuple[int, int]]) -> dict:
        out = {"failed": np.array(failed, np.int64).reshape(-1, 2)}
        if b is None:
            return out
        unit, cond = np.full(b.shape.spectra, -1, np.int64), np.full(b.shape.spectra, -1, np.int64)
        if slots:
            unit[:len(slots)], cond[:len(slots)] = np.array(slots, np.int64).T
        payload = {"buf": b.buf} if b.wire else b.v
        return out | payload | {"unit": unit, "cond": cond, "bucket": np.array(fdata.bucket_of(b.shape.atoms))}


@torch.no_grad()
def ions(model, b: dict[str, torch.Tensor], top_items: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    from casmi.one.fsynth_runtime import predict_items, select_items

    return select_items(*predict_items(model, b), b["spec_valid"], top_items, k)


@njit(cache=True, nogil=True)
def ion_cosine(mz_a, w_a, mz_b, w_b, tol):
    n, k = mz_a.shape
    out = np.zeros(n)
    for i in range(n):
        na, nb, dot = 0.0, 0.0, 0.0
        for x in range(k):
            if mz_a[i, x] > 0:
                na += w_a[i, x] ** 2
            if mz_b[i, x] > 0:
                nb += w_b[i, x] ** 2
        used = np.zeros(k, np.bool_)
        for x in range(k):
            if mz_a[i, x] <= 0:
                continue
            best, at = tol, -1
            for y in range(k):
                if mz_b[i, y] > 0 and not used[y]:
                    d = abs(mz_a[i, x] - mz_b[i, y])
                    if d <= best:
                        best, at = d, y
            if at >= 0:
                used[at] = True
                dot += w_a[i, x] * w_b[i, at]
        out[i] = dot / np.sqrt(na * nb) if na > 0 and nb > 0 else 0.0
    return out


def copy_store(source: Path, out: Path, fallback: bool = False) -> None:
    disk.clone(source, out, fallback=fallback)


def write(out: Path, rows: np.ndarray, conds: np.ndarray, mz: np.ndarray, logp: np.ndarray, failed_rows: np.ndarray) -> dict:
    from casmi.one.fsynth_store import IonWriter

    writer = IonWriter(out)
    order = np.lexsort((conds, rows))
    writer.append(rows[order], conds[order], mz[order], logp[order])
    return writer.finish(np.unique(failed_rows))


def resynth(run: Path, rows: np.ndarray, source: Path, out: Path, pack: Path, workers: int,
            *, read_mode: str | None = None, fragment_plan: Path | None = None) -> dict:
    from tempfile import TemporaryDirectory

    from casmi.cache import _fsync_dir, locked

    if read_mode is None:
        read_mode = "wire" if fragment_plan is not None else "legacy"
    if read_mode not in {"wire", "legacy"}:
        raise ValueError(f"unknown synthesis read mode {read_mode!r}")
    if out.exists():
        raise FileExistsError(out)
    with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as staging:
        store = Path(staging) / "store"
        report = _resynth(run, rows, source, store, pack, workers, read_mode, fragment_plan)
        for name in ("fsynth.json", "fsynth_rows.parquet"):
            with (store / name).open("rb") as file:
                os.fsync(file.fileno())
        _fsync_dir(store)
        with locked(out.parent / ".fsynth-publish.lock"):
            if out.exists():
                raise FileExistsError(out)
            store.rename(out)
            _fsync_dir(out.parent)
    return report


def _resynth(run, rows, source, out, pack, workers, read_mode, fragment_plan):
    from casmi import usage
    from casmi.aligned.synth import TOP_ITEMS, prior_graph_rows
    from casmi.one import fsynth_runtime
    from casmi.one.fread import graph_supported, load
    from casmi.one.fread_runtime import batch_loader
    from casmi.one.fsynth_store import IonSummary, IonWriter
    from casmi.one.ftrain import restore, to_device
    from casmi.structure.graph import graph_cache

    start = time.monotonic()
    rows = np.unique(np.asarray(rows, np.int64))
    with usage.Scope(whole=True) as scope:
        copy_store(source, out)
        K = np.load(source / "c_ion_mz.npy", mmap_mode="r").shape[1]
        present = np.load(source / "present.npy", mmap_mode="r")
        state = np.zeros(len(rows), np.int64)
        static = read_mode != "legacy"
        if fragment_plan is None:
            graph = prior_graph_rows(pack, rows) if static else prior_graph_rows(pack)[rows]
            formula = np.asarray(np.load(pack / "prior_formula.npy", mmap_mode="r")[rows], np.int64)
        else:
            graph, fragments = fsynth_runtime.load_fragment_plan(fragment_plan, pack, rows)
            formula = None
        state[graph < 0] = NO_GRAPH
        cols = graph_cache().columns()
        at = np.flatnonzero(state == 0)
        supported = graph_supported(cols, graph[at]) if fragment_plan is None else fragments[at] >= 0
        state[at[~supported]] = UNSUPPORTED
        state[(state == 0) & ~np.asarray(present[rows]).any(1)] = NO_CONDITION
        units = np.flatnonzero(state == 0)
        off = np.asarray(cols["atom_off"])
        work = jobs(units, off[graph[units] + 1] - off[graph[units]])
        layouts = fsynth_runtime.SHAPES if static else None
        stream = Stream(source, rows, graph, formula, work, layouts=layouts, fragment_plan=fragment_plan, pack=pack)
        loader = batch_loader(stream, workers, optimized=static)
        ready = time.monotonic()
        batches = iter(loader)
        launched = time.monotonic()

        device = torch.device("cuda")
        torch.set_float32_matmul_precision("high")
        model, saved = load(run, device)
        recipe = restore(saved)
        loaded = time.monotonic()
        if static:
            readers = fsynth_runtime.graph_readers(model, {k for k, _ in work}, device)
        writer = IonWriter(out)
        summary = IonSummary(source, rows, present.shape[1], ion_cosine, COSINE_DA)
        gpu, device_s, write_s, write_wait = 0.0, 0.0, 0.0, 0.0
        waiting, submitted = 0.0, time.monotonic()
        def write_batch(unit, cond, mz, logp):
            before = time.monotonic()
            writer.append(rows[unit], cond, mz, logp)
            summary.append(unit, cond, mz, logp)
            return time.monotonic() - before

        with ThreadPoolExecutor(max_workers=1) as output:
            pending = None
            for batch in batches:
                waiting += time.monotonic() - submitted
                for u, s in batch.pop("failed").tolist():
                    state[u] = s
                if "bucket" not in batch:
                    submitted = time.monotonic()
                    continue
                unit, cond = batch.pop("unit").numpy(), batch.pop("cond").numpy()
                bucket = int(batch.pop("bucket"))
                tic = time.perf_counter()
                if static:
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    begin.record()
                    reader = readers[bucket]
                    item_lp, item_mz = reader(batch["buf"])
                    mz, logp = fsynth_runtime.select_items(
                        item_lp, item_mz, reader.batch.views["spec_valid"], TOP_ITEMS, K
                    )
                    end.record()
                else:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        mz, logp = ions(model, to_device(batch, device), TOP_ITEMS, K)
                mz, logp = mz.cpu().numpy(), logp.float().cpu().numpy()
                gpu += time.perf_counter() - tic
                keep = unit >= 0
                if static:
                    device_s += begin.elapsed_time(end) / 1000
                if pending is not None:
                    wait_start = time.monotonic()
                    write_s += pending.result()
                    write_wait += time.monotonic() - wait_start
                pending = output.submit(write_batch, unit[keep], cond[keep], mz[keep], logp[keep])
                submitted = time.monotonic()
            if pending is not None:
                wait_start = time.monotonic()
                write_s += pending.result()
                write_wait += time.monotonic() - wait_start
        generation_end = time.monotonic()
        has = summary.ion_count > 0
        state[(state == 0) & has.any(axis=1)] = OK
        state[state == 0] = NO_IONS
        counts = writer.finish(rows[state != OK])
        summary.table(state).write_parquet(out / "fsynth_rows.parquet")
    def quantiles(x, qs):
        return {q: float(np.quantile(x, q)) if len(x) else None for q in qs}

    report = {"run": str(run), "step": saved["step"], "holdout": recipe.holdout, "holdout_sha256": recipe.holdout_sha256,
              "source": str(source), "rows": len(rows), "conditioned_as": {"lib": AS_LIB, "domain": AS_DOMAIN},
              "top_items": TOP_ITEMS, "k": K, "states": {STATES[s]: int((state == s).sum()) for s in STATES},
              **counts, "ions_present": quantiles(summary.ion_count[has], (.1, .5, .9)),
              "mass_top8": quantiles(summary.mass[..., 0][has], (.5,))[.5],
              "mass_top32": quantiles(summary.mass[..., 1][has], (.5,))[.5],
              "cosine_to_source": quantiles(summary.cosine[has], (.1, .25, .5, .75, .9)),
              "gpu_s": gpu, "seconds": time.monotonic() - start, "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30,
              "read_mode": read_mode,
              "stages_s": {"binding": ready - start, "loader_launch": launched - ready, "model": loaded - launched,
                           "input_wait": waiting, "generate_wall": generation_end - loaded,
                           "device_events": device_s, "stream_write": write_s, "writer_wait": write_wait,
                           "publish": time.monotonic() - generation_end},
              "main": usage.process()}
    report["scope"] = scope.report()
    (out / "fsynth.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, help="an F run (`casmi.one.ftrain`): its last.pt, EMA weights")
    ap.add_argument("--rows", type=Path, required=True, help="an .npy of prior rows")
    ap.add_argument("--source", type=Path, default=ROOT / "data/aligned/synth2")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--pack", type=Path, default=PACK)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--read-mode", choices=("legacy", "wire"))
    plan = ap.add_mutually_exclusive_group()
    plan.add_argument("--prepare-fragments", type=Path, metavar="PLAN", help="bind prior drawings on CPU")
    plan.add_argument("--fragment-plan", type=Path, help="reuse a prepared binding")
    args = ap.parse_args()
    rows = np.load(args.rows)
    if args.prepare_fragments is not None:
        from casmi import usage
        from casmi.one.fsynth_runtime import prepare_fragments

        with usage.Scope(whole=True) as scope:
            result = prepare_fragments(args.pack, rows, args.prepare_fragments, args.workers)
        print(json.dumps(result | {"scope": scope.report()}))
        return
    if args.run is None or args.out is None:
        ap.error("--run and --out are required for synthesis")
    resynth(args.run, rows, args.source, args.out, args.pack, args.workers,
            read_mode=args.read_mode, fragment_plan=args.fragment_plan)


if __name__ == "__main__":
    main()
