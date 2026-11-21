"""F0's score of served rows: what the slot fill reads as `f0`, computed in the notebook.

A row's score is the sum of F0's log-likelihoods of its structure over every spectrum of its query that F reads (a
known adduct), null where any of them goes unread (`casmi.one.fread.row_scores`): the structure has no record or the
trunk cannot read it. This is the score bench v3's dev rows carry (`data/eval_lists/v1/f0_step4737`: `f0_sum` where
`n_scored == n_views`).

F0 reads the serve-time pack every structure scorer reads (`pack`), so a notebook featurises a candidate once: omni's
table layout (`casmi.omni.evaluate.build`), made the way it makes it. Each distinct SMILES's record in the shared
molecule cache (`casmi.e2s.kgroups.records`, featurised where absent) is copied into one `kpack.PackedStore`
(`packed/`, formulas sorted by mass, the order F0 trained on); `table.parquet` holds each row's store `row` and `ok`
(a record and a query with spectra); `queries.parquet` each query's spectra, all of them; `spectra/` packs those
of a known adduct (what any scorer reads) with fwd-v2's peak cut and intensity power and F0's per-peak features (`fdata.spectrum`'s), and
`raw_peaks.npy` their peak counts before the cut (omni's kinetics emission reads them). Which spectra a scorer reads
is its own rule: F0 its known adducts (`score`), omni its `e2s.data.training_spectra`.

The read is fread's plain path over the pack (`fread.Stream.packed`), `torch.compile`d per bucket under autocast at
the device's precision (`casmi.device.amp_dtype`: bf16 where native, fp16 on a T4). F's normalisers are max-shifted
log-sum-exps in fp32 (`casmi.one.forward`), so fp16's range holds them.

    python -m casmi.one.fserve export --run runs/one/forward/f0/step4737 --out F0.pt   # EMA weights alone
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.one import fdata, fread

MAX_PEAKS, POWER = 128, 0.5  # fwd-v2's peak settings (runs/forward/v2/best.pt's config), as omni and `fread.prepare` pack
KEYS = ["qid", "ik14"]
UNUSABLE = 2  # `casmi.molstore`'s status of a structure without a record


def load(path: Path, device: torch.device) -> tuple[torch.nn.Module, int]:
    """F0 on `device` from `export`'s file, or from a run's last.pt (its EMA weights)."""
    from casmi.one.forward import ForwardConfig
    from casmi.one.ftrain import FModel
    from casmi.one.trunk import TrunkConfig

    saved = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
    model = FModel(TrunkConfig(**saved["recipe"]["model"]), ForwardConfig(**saved["recipe"]["forward"]))
    values = saved["model"]
    if "ema" in saved:  # a training checkpoint: the reads use the EMA of the trained parameters
        names = {id(p): n for n, p in model.named_parameters()}
        values = values | dict(zip([names[id(p)] for p in model.trained()], saved["ema"]["avg"], strict=True))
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


def raw_peaks(peak_off: np.ndarray) -> np.ndarray:
    """Per spectrum of a store its peak count before `PackedSpectra.build`'s cut, int32. A store keeps at most
    `casmi.data.corpus.MAX_PEAKS` cleaned peaks and does not record the count past that, so a spectrum held at exactly
    MAX_PEAKS counts MAX_PEAKS + 1: cut, its true count unknown. That is omni's rule
    (`casmi.omni.data.store_peak_counts`) on its training stores too."""
    from casmi.data.corpus import MAX_PEAKS as STORED

    n = np.diff(np.asarray(peak_off)).astype(np.int32)
    if n.max(initial=0) > STORED:
        raise ValueError(f"a store spectrum holds more than {STORED} peaks")
    return np.where(n == STORED, STORED + 1, n).astype(np.int32)


def pack(rows: pl.DataFrame, queries: pl.DataFrame, spectra, out: Path, workers: int) -> dict:
    """The serve-time pack of `rows` (qid, ik14, smiles; one per (qid, ik14)) at `out` (the module's layout), and its
    report (also build.json). `queries`: (qid, spectra), ids of `spectra` (a `casmi.spectra.SpectrumStore`)."""
    from casmi.e2s.kgroups import records
    from casmi.e2s.kpack import PackedSpectra, pack_store
    from casmi.molstore import MolStore, mol_cache

    tic = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    if rows.select(pl.struct(KEYS).is_duplicated().any()).item():
        raise ValueError("the rows repeat a (qid, ik14)")
    smiles = rows["smiles"].drop_nulls().unique(maintain_order=True)
    located = smiles.to_frame().join(records(smiles, workers, log=lambda *_: None), on="smiles", how="left",
                                     maintain_order="left")
    mols = MolStore(mol_cache())  # opened after `records`, so its view covers what they appended
    pack_store([(mols, int(i)) for i in located["idx"].to_list()], out / "packed")
    del mols
    featurised = time.monotonic()
    usable = np.load(out / "packed/status.npy") != UNUSABLE
    q = queries.select(pl.col("qid").cast(rows.schema["qid"]), pl.col("spectra").cast(pl.List(pl.Int64)))
    t = (rows.select(*KEYS, "smiles")
         .join(smiles.to_frame().with_row_index("row").with_columns(pl.col("row").cast(pl.Int64)), on="smiles",
               how="left", maintain_order="left")
         .join(q.select("qid", n=pl.col("spectra").list.len()), on="qid", how="left", maintain_order="left"))
    if t["n"].null_count():
        raise ValueError("a row's query is not among the queries")
    has_record = t["row"].is_not_null().to_numpy() & usable[t["row"].fill_null(0).to_numpy()]
    t = t.select(*KEYS, "row", ok=pl.Series(has_record) & (pl.col("n") > 0))
    t.write_parquet(out / "table.parquet")
    q.write_parquet(out / "queries.parquet")
    listed = np.unique(np.concatenate([np.asarray(x, np.int64) for x in q["spectra"].to_list()] + [np.zeros(0, np.int64)]))
    ids = listed[np.asarray(spectra.adduct_id)[listed] >= 0]  # no scorer reads an unknown adduct's spectrum
    packed = PackedSpectra.build(spectra, ids, max_peaks=MAX_PEAKS, power=POWER)
    view = fdata.Spectra(packed)  # F0's per-peak features, at the offsets of their m/z
    packed.feat = np.concatenate([fdata.spectrum(view, int(i)).feat for i in ids]
                                 + [np.zeros((0, fdata.N_PEAK_FEATURES), np.float32)])
    packed.save(out / "spectra")
    np.save(out / "raw_peaks.npy", raw_peaks(spectra.peak_off))
    report = {"rows": t.height, "queries": q.height, "structures": len(smiles), "records_unusable": int((~usable).sum()),
              "rows_without_smiles": int(rows["smiles"].null_count()), "spectra": len(ids),
              "spectra_unknown_adduct": len(listed) - len(ids), "featurise_s": featurised - tic, "seconds": time.monotonic() - tic}
    (out / "build.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def instances(d: Path) -> pl.DataFrame:
    """The pack's table rows as F0 reads them (qid, ik14, graph: their store row, supported, spec_id: their query's
    spectra of a known adduct), and its distinct instances (store row, spectrum), sorted, at `d`/instances.npz: what
    `fread.Stream` reads."""
    from casmi.e2s.kpack import PackedSpectra, PackedStore
    from casmi.one.ftrain import supported

    known = pl.Series(np.flatnonzero(PackedSpectra.load(d / "spectra").kept)).implode()  # `pack`'s: known adducts
    q = pl.read_parquet(d / "queries.parquet").select(
        "qid", spec_id=pl.col("spectra").list.eval(pl.element().filter(pl.element().is_in(known))))
    t = pl.read_parquet(d / "table.parquet").join(q, on="qid", how="left", maintain_order="left")
    store = PackedStore(d / "packed")
    graph = t["row"].fill_null(0).to_numpy()
    t = t.select(*KEYS, graph="row", supported=pl.Series(supported(store, graph)) & pl.col("ok"), spec_id="spec_id")
    inst = t.filter("supported").select("graph", "spec_id").explode("spec_id", empty_as_null=False).drop_nulls()
    inst = inst.unique().sort("graph", "spec_id")
    np.savez(d / "instances.npz", row=inst["graph"].to_numpy(), spec=inst["spec_id"].to_numpy())
    return t


@torch.no_grad()
def read(d: Path, model: torch.nn.Module, device: torch.device, workers: int) -> tuple[np.ndarray, dict]:
    """Every instance's log-likelihood (`d`/instances.npz order; NaN where its record is unusable)."""
    from casmi.device import amp_dtype
    from casmi.e2s.kpack import PackedStore
    from casmi.one.fread_runtime import batch_loader, instance_arrays
    from casmi.one.ftrain import cap_compile_pool, read_fn, to_device

    tic = time.monotonic()
    cap_compile_pool()
    torch.set_float32_matmul_precision("high")
    (rows,) = instance_arrays(d / "instances.npz", "row")
    jobs = fread.chunks(np.asarray(rows), np.asarray(PackedStore(d / "packed").atom_off))
    stream = fread.Stream(d, jobs, wire=False)
    stream.packed = d / "packed"
    dtype = amp_dtype(device)
    compiled = {k: torch.compile(read_fn, dynamic=False) for k in sorted({k for k, _ in jobs})}

    def plain(bucket: int, batch: dict) -> tuple[dict, torch.Tensor]:
        inst = batch.pop("inst").to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=dtype):
            return compiled[bucket](model, to_device(batch, device)), inst

    out = fread.score_batches(batch_loader(stream, workers, optimized=False), len(rows), device, plain=plain)
    ll = out["values"]
    report = {"instances": len(rows), "unread": int((~np.isfinite(ll)).sum()), "precision": str(dtype).removeprefix("torch."),
              "batches": {int(k): int(v["batches"]) for k, v in out["counts"].items()},
              "first_call_s": {int(k): v for k, v in out["first_call"].items()},
              "gpu_batch_ms_median": {int(k): float(np.median(v)) for k, v in out["service"].items() if v},
              "input_wait_s": out["wait"], "seconds": time.monotonic() - tic}
    return ll, report


def score(d: Path, model: torch.nn.Module, device: torch.device, workers: int) -> tuple[pl.DataFrame, dict]:
    """(qid, ik14, f0) of every row of the pack at `d`, and the read's report."""
    t = instances(d)
    ll, report = read(d, model, device, workers)
    with np.load(d / "instances.npz") as x:
        f0 = fread.row_scores(t, x["row"], x["spec"], ll)
    return t.select(KEYS).with_columns(f0=f0), report | {"rows": t.height, "rows_scored": int(f0.is_not_null().sum())}


def f0_scores(rows: pl.DataFrame, queries: pl.DataFrame, spectra, model: torch.nn.Module, device: torch.device,
              work: Path, workers: int) -> tuple[pl.DataFrame, dict]:
    """(qid, ik14, f0) of `rows` (qid, ik14, smiles), packed at `work`."""
    packed = pack(rows, queries, spectra, work, workers)
    f0, read_report = score(work, model, device, workers)
    return f0, {"pack": packed, "read": read_report}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("export",))
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    print(json.dumps(export(a.run, a.out), indent=1))


if __name__ == "__main__":
    main()
