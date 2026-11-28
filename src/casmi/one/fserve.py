"""F0's score of served rows: what the slot fill reads as `f0`, computed in the notebook.

A row's score is the sum of F0's log-likelihoods of its structure over every spectrum of its query, null where any
of them goes unread (`casmi.one.fread.row_scores`). Unread means the structure has no record or the trunk cannot
read it. This is the score bench v3's dev rows carry (`data/eval_lists/v1/f0_step4737`: `f0_sum` where
`n_scored == n_views`). Each structure is read through its record in the shared molecule cache
(`casmi.e2s.kgroups.records`: `casmi.molstore.mol_cache`, featurised from the drawn-graph store where absent),
formulas in stable mass order (`casmi.one.fread_runtime.SortedRecords`). These are the records omni's serve path
packs (`kpack.pack_store`) and the offline F0 read. In the notebook every stage resolves one `casmi.cache.ROOT`, so
one cache: the shortlist omni scored is already in it, and only the writes are featurised here. F0 reads the cache
in place, with no copy on the notebook's disk. The spectra
are packed with fwd-v2's peak settings, as `fread.prepare` packs them. The reader uses compiled wire batches
and a CUDA graph per bucket on native BF16 devices. FP16 uses the plain compiled reader.
F's normalisers are max-shifted (`casmi.one.forward`), so FP16's range holds them.

    python -m casmi.one.fserve export --run runs/one/forward/f0/step4737 --out F0.pt   # EMA weights alone
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.cuda_graph import compiled as compile_fn
from casmi.one import fdata, fread

MAX_PEAKS, POWER = 128, 0.5  # fwd-v2's peak settings (runs/forward/v2/best.pt's config), as `fread.prepare` packs
KEYS = ["qid", "ik14"]


def load(path: Path, device: torch.device) -> tuple[torch.nn.Module, int]:
    """F0 on `device` from `export`'s file, or from a run's last.pt (its EMA weights)."""
    from casmi.one.forward import ForwardConfig
    from casmi.one.ftrain import FModel
    from casmi.one.trunk import TrunkConfig
    from casmi.training import ema_weights

    saved = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
    model = FModel(TrunkConfig(**saved["recipe"]["model"]), ForwardConfig(**saved["recipe"]["forward"]))
    values = saved["model"]
    if "ema" in saved:  # a training checkpoint: the reads use the EMA of the trained parameters
        values = ema_weights(model, saved)
    model.load_state_dict(values, assign=True)
    return model.requires_grad_(False).eval().to(device), int(saved["step"])


def export(run: Path, out: Path) -> dict:
    """`run`'s last.pt as the weights its reads use (EMA applied), its step and recipe: what a notebook ships."""
    saved = torch.load(run / "last.pt", mmap=True, map_location="cpu", weights_only=True)
    model, step = load(run / "last.pt", torch.device("cpu"))
    with (run / "last.pt").open("rb") as f:
        source = hashlib.file_digest(f, "sha256").hexdigest()
    torch.save({"step": step, "recipe": {"model": saved["recipe"]["model"], "forward": saved["recipe"]["forward"]},
                "model": model.state_dict(), "source": {"run": str(run), "sha256": source}}, out)
    return {"step": step, "source_sha256": source, "bytes": out.stat().st_size}


def prepare(rows: pl.DataFrame, queries: pl.DataFrame, spectra, work: Path, workers: int) -> tuple[pl.DataFrame, dict]:
    """The read's inputs at `work` (instances.npz: molecule-cache row and spectrum per instance; spectra/) and per
    row (qid, ik14, smiles) its cache row (`graph`), whether the trunk reads it, and its query's spectra (`spec_id`).
    `queries`: (qid, spectra), ids of `spectra` (a `casmi.spectra.SpectrumStore`)."""
    from casmi.e2s.kgroups import records
    from casmi.e2s.kpack import PackedSpectra
    from casmi.molstore import MolStore, mol_cache
    from casmi.one.ftrain import supported

    tic = time.monotonic()
    work.mkdir(parents=True, exist_ok=True)
    have = records(rows["smiles"].drop_nulls(), workers, log=lambda *_: None).rename({"idx": "graph"})
    have = have.with_columns(supported=pl.Series(supported(MolStore(mol_cache()), have["graph"].to_numpy())))
    # F reads a spectrum of a known adduct only. Every dev query's spectra were (`f0_step4737`'s n_views is the
    # query's count); a served query's other spectra are left out of its sum.
    # Membership is a lookup in a per-spectrum mask over the flat ids: an `is_in` against the store's known ids inside
    # `list.eval` evaluates that literal (2.2M ids) once per query's list, 8 GB at 459 queries
    known = np.asarray(spectra.adduct_id) >= 0
    q = queries.select(pl.col("qid").cast(rows.schema["qid"]), spec_id=pl.col("spectra").cast(pl.List(pl.Int64)))
    flat = q.explode("spec_id", empty_as_null=False).drop_nulls("spec_id")
    flat = flat.filter(pl.Series(known[flat["spec_id"].to_numpy()]))
    unknown = int(q["spec_id"].list.len().sum()) - flat.height
    q = q.select("qid").join(flat.group_by("qid", maintain_order=True).agg("spec_id"), on="qid", how="left",
                             maintain_order="left").with_columns(pl.col("spec_id").fill_null([]))
    t = (rows.select(*KEYS, "smiles").join(have, on="smiles", how="left", maintain_order="left")
         .join(q, on="qid", how="left", maintain_order="left").with_columns(pl.col("supported").fill_null(False)))
    if t["spec_id"].null_count():
        raise ValueError("a served row's query has no spectra")
    ids = np.unique(flat["spec_id"].to_numpy())
    packed = PackedSpectra.build(spectra, ids, max_peaks=MAX_PEAKS, power=POWER)
    # The molecule-cache read takes each spectrum's peak features from the pack: fdata's own, computed once here
    # (as `challenge_f0_score.prepare` stores them), at the offsets of their m/z
    view = fdata.Spectra(packed)
    packed.feat = np.concatenate([fdata.spectrum(view, int(i)).feat for i in ids] + [np.zeros((0, fdata.N_PEAK_FEATURES), np.float32)])
    packed.save(work / "spectra")
    inst = t.filter("supported").select("graph", "spec_id").explode("spec_id", empty_as_null=False).unique()
    inst = inst.sort("graph", "spec_id")
    np.savez(work / "instances.npz", row=inst["graph"].to_numpy(), spec=inst["spec_id"].to_numpy())
    report = {"rows": t.height, "structures": have.height, "unsupported": int((~have["supported"]).sum()),
              "rows_without_smiles": int(t["smiles"].null_count()), "spectra": len(ids),
              "spectra_unknown_adduct": unknown, "instances": inst.height, "seconds": time.monotonic() - tic}
    return t.drop("smiles"), report


@torch.no_grad()
def read(work: Path, model: torch.nn.Module, device: torch.device, workers: int) -> tuple[np.ndarray, dict]:
    """Every instance's log-likelihood (instances.npz order; NaN where its record is unusable)."""
    from casmi.device import amp_dtype
    from casmi.molstore import MolStore, mol_cache
    from casmi.one.fread_runtime import batch_loader, instance_arrays, raw_functions, wire_graphs
    from casmi.one.ftrain import read_fn, to_device

    tic = time.monotonic()
    torch.set_float32_matmul_precision("high")
    (rows,) = instance_arrays(work / "instances.npz", "row")
    jobs = fread.chunks(np.asarray(rows), np.asarray(MolStore(mol_cache()).atom_off))
    buckets = sorted({k for k, _ in jobs})
    cuda = device.type == "cuda"
    with torch.cuda.device(device) if cuda else nullcontext():
        dtype = amp_dtype(device)
        wire = cuda and bool(buckets) and dtype == torch.bfloat16
        stream = fread.Stream(work, jobs, wire=wire)
        stream.molstore_rows = True  # instances name molecule-cache rows
        loader = batch_loader(stream, workers, optimized=wire)
        if wire:
            functions, _ = raw_functions(model, buckets, device)
            out = fread.score_batches(loader, len(rows), device, graphs=wire_graphs(functions, device))
        else:
            compiled = {k: compile_fn(read_fn, variants=2) for k in buckets}

            def plain(bucket: int, batch: dict) -> tuple[dict, torch.Tensor]:
                inst = batch.pop("inst").to(device, non_blocking=True)
                with torch.autocast(device.type, dtype=dtype):
                    return compiled[bucket](model, to_device(batch, device)), inst

            out = fread.score_batches(loader, len(rows), device, plain=plain)
    ll = out["values"]
    report = {"instances": len(rows), "unread": int((~np.isfinite(ll)).sum()), "precision": str(dtype).removeprefix("torch."),
              "wire_graph": wire, "capture_s": {int(k): v for k, v in out["capture"].items()},
              "batches": {int(k): int(v["batches"]) for k, v in out["counts"].items()},
              "first_call_s": {int(k): v for k, v in out["first_call"].items()},
              "gpu_batch_ms_median": {int(k): float(np.median(v)) for k, v in out["service"].items() if v},
              "input_wait_s": out["wait"], "seconds": time.monotonic() - tic}
    return ll, report


def f0_scores(rows: pl.DataFrame, queries: pl.DataFrame, spectra, model: torch.nn.Module, device: torch.device,
              work: Path, workers: int) -> tuple[pl.DataFrame, dict]:
    """(qid, ik14, f0) of `rows` (qid, ik14, smiles): F0's log-likelihood summed over each query's spectra."""
    t, prepared = prepare(rows, queries, spectra, work, workers)
    ll, read_report = read(work, model, device, workers)
    with np.load(work / "instances.npz") as d:
        f0 = fread.row_scores(t, d["row"], d["spec"], ll)
    out = t.select(KEYS).with_columns(f0=f0)
    return out, {"prepare": prepared, "read": read_report, "rows_scored": int(f0.is_not_null().sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("export",))
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    print(json.dumps(export(a.run, a.out), indent=1))


if __name__ == "__main__":
    main()
