"""F's synthesised spectra of chosen prior rows, written into a copy of a synthesised store (`casmi.aligned.synth`).

    python -m casmi.one.fsynth --run runs/one/forward/f0 --rows ROWS.npy --source data/aligned/synth2 --out OUT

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
database row of the prior row's key (`casmi.aligned.synth.prior_graph_rows`), whose formula must be the row's,
made into F's records from the graph arrays (`casmi.one.fread.GraphRecords`, no RDKit).

Out, beside the copy's arrays: fsynth.json (counts by outcome, F's checkpoint and step, its hold-out binding, GPU
seconds, the ions' mass at rank, and per condition the cosine of F's ions to the source's: how far the copy moved),
fsynth_rows.parquet (row, state, conditions written, cosine to the source's ions by condition).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import polars as pl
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


def condition(adducts, carrier_h: np.ndarray, adduct: int, energies: np.ndarray, pmz: float, lib: int,
              domain: int) -> fdata.Spectrum:
    """A spectrum that is an acquisition only: one placeholder peak at the precursor (F's items read no peak, as
    `casmi.aligned.synth.Conditions`)."""
    from casmi.forward.data import peak_features

    mz, w = np.array([pmz]), np.ones(1, np.float32)
    ce = np.full(fdata.CE_SLOTS, np.nan, np.float32)
    ce[:min(len(energies), fdata.CE_SLOTS)] = energies[:fdata.CE_SLOTS]
    return fdata.Spectrum(mz=mz, w=w, feat=peak_features(mz, np.ones(1), pmz), lib=lib, domain=domain, adduct=int(adduct),
                          ce=ce, pmz=float(pmz), charge=int(adducts.charge[adduct]),
                          carrier_mass=float(adducts.carrier_mass[adduct]), carrier_h=int(carrier_h[adduct]))


class Conditions:
    """The source store's conditions of a row as `fdata.Spectrum`s: (conditions, spectra) of those it has ions for."""

    def __init__(self, source: Path):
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

    def __call__(self, r: int) -> tuple[list[int], list[fdata.Spectrum]]:
        conds = np.flatnonzero(self.present[r]).tolist()
        return conds, [condition(self.adducts, self.carrier_h, int(self.adduct[r, c]), np.asarray(self.energies[r, c]),
                                 float(self.pmz[r, c]), self.lib, self.domain) for c in conds]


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
                 work: list[tuple[int, np.ndarray]]):
        self.source, self.rows, self.graph, self.formula, self.work = source, rows, graph, formula, work

    def __iter__(self):
        from casmi.one.fread import GraphRecords
        from casmi.structure.graph import graph_cache

        info = torch.utils.data.get_worker_info()
        w, workers = (0, 1) if info is None else (info.id, info.num_workers)
        recs, conds = GraphRecords(graph_cache().columns()), Conditions(self.source)
        failed: list[tuple[int, int]] = []
        for k, units in self.work[w::workers]:
            sh = fdata.SHAPES[k]
            b, slots = fdata.Batch.empty(sh), []
            for u in units.tolist():
                rec = fdata.record(recs, int(self.graph[u]), sh.frags)
                if rec is None:
                    failed.append((u, UNUSABLE))
                    continue
                if not np.array_equal(rec.formula, self.formula[u]):
                    failed.append((u, FORMULA))
                    continue
                cs, specs = conds(int(self.rows[u]))
                if not b.add(u, rec, specs):
                    yield self._out(b, slots, failed)
                    b, slots, failed = fdata.Batch.empty(sh), [], []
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
        return out | b.v | {"unit": unit, "cond": cond, "bucket": np.array(fdata.SHAPES.index(b.shape))}


@torch.no_grad()
def ions(model, b: dict[str, torch.Tensor], top_items: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per spectrum slot of a batch on the device: F's `k` heaviest merged ions, m/z (S, k) float64 (0 absent) and
    log mass (S, k) (-inf absent), by descending mass (`casmi.aligned.synth.select_ions`; padding slots absent)."""
    from casmi.aligned.synth import select_ions

    S = b["spec_row"].shape[0]
    log_item, item_mz, _ = model.f.items(model.states(b), b)
    slot = torch.arange(S, device=log_item.device)
    row_spec = torch.where(b["spec_valid"], slot, S)  # a padding slot's rows are past the spectra: dropped
    mz, logp, _, _ = select_ions(log_item.float(), item_mz.double(), row_spec, S, top_items, k)
    return mz, logp


@njit(cache=True)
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
    from casmi.aligned.synth import save_whole

    present = np.load(out / "present.npy")
    at = np.load(out / "c_at.npy")
    full = {k: np.load(out / f"{k}.npy", mmap_mode="r+") for k in ("ion_mz", "ion_logp")}
    compact = {k: np.load(out / f"c_{k}.npy", mmap_mode="r+") for k in ("ion_mz", "ion_logp")}
    order = np.lexsort((conds, rows))
    rows, conds, mz, logp = rows[order], conds[order], mz[order].astype(np.float32), logp[order].astype(np.float16)
    assert (present[rows, conds]).all() and (at[rows, conds] >= 0).all(), "a condition the source has no ions for"
    has = mz[:, 0] > 0
    full["ion_mz"][rows, conds], full["ion_logp"][rows, conds] = mz, logp
    slot = at[rows[has], conds[has]]
    compact["ion_mz"][slot], compact["ion_logp"][slot] = mz[has], logp[has]
    present[rows[~has], conds[~has]], at[rows[~has], conds[~has]] = False, -1
    failed_rows = np.unique(failed_rows)
    full["ion_mz"][failed_rows], full["ion_logp"][failed_rows] = 0, -np.inf
    present[failed_rows], at[failed_rows] = False, -1
    for x in (*full.values(), *compact.values()):
        x.flush()
    save_whole(out / "present.npy", present)
    save_whole(out / "c_at.npy", at)
    ok = np.load(out / "ok.npy")
    ok[failed_rows] = False
    ok[rows] &= present[rows].any(1)
    save_whole(out / "ok.npy", ok)
    return {"conditions_written": int(has.sum()), "conditions_made_absent": int((~has).sum()),
            "rows_made_absent": int(len(failed_rows))}


def resynth(run: Path, rows: np.ndarray, source: Path, out: Path, pack: Path, workers: int) -> dict:
    from casmi import usage
    from casmi.aligned.synth import TOP_ITEMS, prior_graph_rows
    from casmi.one.fread import graph_supported, load
    from casmi.one.ftrain import restore, to_device
    from casmi.structure.graph import graph_cache

    start = time.monotonic()
    rows = np.unique(np.asarray(rows, np.int64))
    with usage.Scope() as scope:
        copy_store(source, out)
        K = np.load(source / "c_ion_mz.npy", mmap_mode="r").shape[1]
        present = np.load(source / "present.npy", mmap_mode="r")
        state = np.zeros(len(rows), np.int64)
        graph = prior_graph_rows(pack)[rows]
        state[graph < 0] = NO_GRAPH
        cols = graph_cache().columns()
        at = np.flatnonzero(state == 0)
        state[at[~graph_supported(cols, graph[at])]] = UNSUPPORTED
        state[(state == 0) & ~np.asarray(present[rows]).any(1)] = NO_CONDITION
        units = np.flatnonzero(state == 0)
        off = np.asarray(cols["atom_off"])
        formula = np.asarray(np.load(pack / "prior_formula.npy", mmap_mode="r")[rows], np.int64)
        work = jobs(units, off[graph[units] + 1] - off[graph[units]])

        device = torch.device("cuda")
        torch.set_float32_matmul_precision("high")
        model, saved = load(run, device)
        recipe = restore(saved)
        loader = torch.utils.data.DataLoader(Stream(source, rows, graph, formula, work), batch_size=None, num_workers=workers,
                                             pin_memory=True, prefetch_factor=4, multiprocessing_context="forkserver")
        got_u, got_c, got_mz, got_lp, gpu = [], [], [], [], 0.0
        for batch in loader:
            for u, s in batch.pop("failed").tolist():
                state[u] = s
            if "bucket" not in batch:
                continue
            unit, cond = batch.pop("unit").numpy(), batch.pop("cond").numpy()
            batch.pop("bucket")
            tic = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                mz, logp = ions(model, to_device(batch, device), TOP_ITEMS, K)
            mz, logp = mz.cpu().numpy(), logp.float().cpu().numpy()
            gpu += time.perf_counter() - tic
            keep = unit >= 0
            got_u.append(unit[keep]), got_c.append(cond[keep]), got_mz.append(mz[keep]), got_lp.append(logp[keep])
        u = np.concatenate(got_u)
        c = np.concatenate(got_c)
        mz, lp = np.concatenate(got_mz), np.concatenate(got_lp)
        # the source's ions of the same conditions, before they are overwritten: how far the copy moved
        src_at = np.load(source / "c_at.npy", mmap_mode="r")[rows[u], c]
        src_mz = np.asarray(np.load(source / "c_ion_mz.npy", mmap_mode="r")[src_at], np.float64)
        src_w = np.exp(np.asarray(np.load(source / "c_ion_logp.npy", mmap_mode="r")[src_at], np.float64))
        cosine = ion_cosine(mz, np.exp(lp), src_mz, np.where(src_mz > 0, src_w, 0.0), COSINE_DA)
        has = mz[:, 0] > 0
        any_ion = np.zeros(len(rows), bool)
        np.logical_or.at(any_ion, u, has)
        state[(state == 0) & any_ion] = OK
        state[state == 0] = NO_IONS
        counts = write(out, rows[u], c, mz, lp, rows[state != OK])
        mass = np.exp(lp)
        per = pl.DataFrame({"u": u, "cond": c, "cos": cosine, "has": has}).group_by("u").agg(
            pl.col("cond"), pl.col("cos"), pl.col("has").sum().alias("written"))
        table = (pl.DataFrame({"u": np.arange(len(rows)), "row": rows, "state": state})
                 .join(per, on="u", how="left").drop("u").sort("row"))
        table.write_parquet(out / "fsynth_rows.parquet")
    report = {"run": str(run), "step": saved["step"], "holdout": recipe.holdout, "holdout_sha256": recipe.holdout_sha256,
              "source": str(source), "rows": len(rows), "conditioned_as": {"lib": AS_LIB, "domain": AS_DOMAIN},
              "top_items": TOP_ITEMS, "k": K, "states": {STATES[s]: int((state == s).sum()) for s in STATES},
              **counts, "ions_present": {q: float(np.quantile((mz[has] > 0).sum(1), q)) for q in (.1, .5, .9)},
              "mass_top8": float(np.median(mass[has, :8].sum(1))), "mass_top32": float(np.median(mass[has, :32].sum(1))),
              "cosine_to_source": {q: float(np.quantile(cosine[has], q)) for q in (.1, .25, .5, .75, .9)},
              "gpu_s": gpu, "seconds": time.monotonic() - start, "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30,
              "main": usage.process()}
    report["scope"] = scope.report()
    (out / "fsynth.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", type=Path, required=True, help="an F run (`casmi.one.ftrain`): its last.pt, EMA weights")
    ap.add_argument("--rows", type=Path, required=True, help="an .npy of prior rows")
    ap.add_argument("--source", type=Path, default=ROOT / "data/aligned/synth2")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pack", type=Path, default=PACK)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    resynth(args.run, np.load(args.rows), args.source, args.out, args.pack, args.workers)


if __name__ == "__main__":
    main()
