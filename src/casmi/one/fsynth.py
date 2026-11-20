"""F's synthesised spectra of chosen prior rows, written into a copy of a synthesised store (`casmi.aligned.synth`).

    python -m casmi.one.fsynth --run runs/one/forward/f0 --rows ROWS.npy --source data/aligned/synth2 --out OUT
    python -m casmi.one.fsynth --rows ROWS.npy --prepare-fragments PLAN.npz --workers 4
    python -m casmi.one.fsynth --run runs/one/forward/f0/step4737 --rows ROWS.npy --fragment-plan PLAN.npz --out OUT

What it is for. data/aligned/synth2 was written by fwd-v2, which trained on every pack spectrum, the held-out
structures' included, so a hold-out masks the synthesised spectra of the prior rows near its structures
(`casmi.aligned.holdout`, kind synth_near). F trained under a hold-out never saw those spectra (f0 holds every key of
novel_z v3 out of every role, `casmi.one.ftrain.held_out`), so its ions for the near rows carry nothing of them: this
writes those, and a relaxed hold-out (`casmi.aligned.holdout.relax`) lets the writer train on them.

The copy. `--out` is `--source` copied with `cp --reflink=always` (btrfs: no data copied until written), then the
rows' ions are overwritten in place, in both the full arrays (`ion_mz`, `ion_logp`) and the compact ones the loader
reads (`c_ion_*` at `c_at`). Every other row keeps the source's ions byte for byte. A row keeps the source's
conditions (`cond_*`: adduct, collision energies, exact precursor), and only those the source has ions for
(`present`), so the loader's compact layout is unchanged; a condition F gives no ion for, and every condition of a
row F cannot read, is made absent (`present` False, `c_at` -1): such a row is drawn as formula-only.

Ions. Per (row, condition): F's item distribution (`casmi.one.forward.Forward.items`, normalised over the
structure's valid items; F reads no peak) conditioned as `casmi.aligned.synth` conditions fwd-v2 (library
enveda-180, domain timstof), its `TOP_ITEMS` most probable items merged and the `K` heaviest kept
(`casmi.aligned.synth.select_ions`, the source's K). F's item distribution is over sqrt-intensity peak weights, the
scale of fwd-v2's (intensity ** 0.5) and of the pack's `p_w`. Structures are the source's: the drawn graph of the
database row of the prior row's key (`casmi.aligned.synth.prior_graph_rows`), whose formula must be the row's.
A prepared fragment plan binds those drawings to the shared MolStore on CPU. Synthesis reads the registered
fragments in acquisition-only wire batches. The plain reader also supports drawn-graph arrays directly.

Out, beside the copy's arrays: fsynth.json (counts by outcome, F's checkpoint and step, its hold-out binding, GPU
seconds, the ions' mass at rank, and per condition the cosine of F's ions to the source's: how far the copy moved),
fsynth_rows.parquet (row, state, conditions written, cosine to the source's ions by condition).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from numba import njit

from casmi.one import fdata

ROOT = Path(__file__).resolve().parents[3]
PACK = ROOT / "data/aligned/wpack2"
AS_LIB, AS_DOMAIN = "enveda-180", "timstof"
CHUNK = 256  # units a worker makes records for at a time
COSINE_DA = 0.01
OK, NO_GRAPH, UNSUPPORTED, FORMULA, UNUSABLE, NO_CONDITION, NO_IONS = 1, 17, 18, 19, 20, 21, 22
STATES = {OK: "ok", NO_GRAPH: "no_drawn_graph", UNSUPPORTED: "graph_outside_trunk", FORMULA: "graph_formula_differs",
          UNUSABLE: "unusable_record", NO_CONDITION: "no_source_condition", NO_IONS: "no_ion_under_any_condition"}
EMPTY_PEAKS = (np.empty(0, np.float64), np.empty(0, np.float32),
               np.empty((0, fdata.N_PEAK_FEATURES), np.float32))


def condition(adducts, carrier_h: np.ndarray, adduct: int, energies: np.ndarray, pmz: float, lib: int,
              domain: int, *, peaks: bool = True) -> fdata.Spectrum:
    """A spectrum that is an acquisition only: one placeholder peak at the precursor (F's items read no peak, as
    `casmi.aligned.synth.Conditions`)."""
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
    """The source store's conditions of a row as `fdata.Spectrum`s: (conditions, spectra) of those it has ions for."""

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
    """Units as (bucket, unit indices) chunks: by atom bucket (`fdata.SHAPES`), at most `CHUNK` a chunk."""
    bucket = np.searchsorted(np.array([s.atoms for s in fdata.SHAPES]), atoms, side="left")
    out = []
    for k in range(len(fdata.SHAPES)):
        sel = units[bucket == k]
        out += [(k, sel[i:i + CHUNK]) for i in range(0, len(sel), CHUNK)]
    return out


class Stream(torch.utils.data.IterableDataset):
    """Plain `fdata.Batch`es of the units (prior row `rows[u]`, its drawn graph `graph[u]`, its formula
    `formula[u]`) with every condition the source has ions for, round-robin over workers by chunk. Each batch's
    fields plus `unit` and `cond` (per spectrum slot; -1 none) and `bucket`; a unit whose record is unusable or
    whose graph's formula is not its row's is reported in `failed` ((n, 2): unit, state) of the next batch, or of a
    final batch of no rows."""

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
    """Per spectrum slot of a batch on the device: F's `k` heaviest merged ions, m/z (S, k) float64 (0 absent) and
    log mass (S, k) (-inf absent), by descending mass (`casmi.aligned.synth.select_ions`; padding slots absent)."""
    from casmi.one.fsynth_runtime import predict_items, select_items

    return select_items(*predict_items(model, b), b["spec_valid"], top_items, k)


@njit(cache=True, nogil=True)
def ion_cosine(mz_a, w_a, mz_b, w_b, tol):
    """Per row: the cosine of two ion sets (m/z 0: absent), each ion of a paired with its nearest ion of b within
    `tol` Da (greedy over the pairs closest first, one to one)."""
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


def copy_store(source: Path, out: Path, reflink: str = "always") -> None:
    """`source` copied to `out` sharing its extents (`cp --reflink=always`: btrfs copies nothing until written; a
    filesystem that cannot share them fails the copy rather than duplicating 10 GB)."""
    if out.exists():
        raise FileExistsError(f"{out} exists: a copy is made once, from its source")
    subprocess.run(["cp", "-r", f"--reflink={reflink}", str(source), str(out)], check=True)


def write(out: Path, rows: np.ndarray, conds: np.ndarray, mz: np.ndarray, logp: np.ndarray, failed_rows: np.ndarray) -> dict:
    """The new ions into the copy at `out`: (rows[i], conds[i]) gets mz[i], logp[i] in the full and compact arrays,
    absent where it has no ion; every condition of `failed_rows` made absent. Returns the counts."""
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
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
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
