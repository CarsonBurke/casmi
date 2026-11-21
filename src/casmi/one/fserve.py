"""F0 at serve time: the frozen forward scorer's full-bag log-likelihood of a table's rows, read from the shared
structure pack, in the device's autocast precision.

The pack is the one serve-time featurisation every structure scorer reads (`pack`): each distinct SMILES of the
table once as a `casmi.e2s.kpack.PackedStore` row (`casmi.molstore.process_smiles`'s record, the shared molecule
cache's for the same SMILES, made here in parallel by `build_store` rather than gathered from a cache the kernel
does not have; formulas sorted by mass), and the queries' spectra as a `PackedSpectra` with fwd-v2's peak cut and intensity power
(the packing omni's reads use), plus the per-peak features F0 reads (`fdata.spectrum`'s, from the normalised w**2,
cached at the m/z offsets), and each packed spectrum's peak count before the cut (`raw_peaks.npy`, which omni's
kinetics emission reads to mark a spectrum as cut). `fdata.record` reads a PackedStore row as is, so F0 needs nothing else; omni reads the
same directories.

`score` is fread's plain read (one compiled read per bucket, `fread.Stream` batches) under autocast `amp`: bf16
where the GPU has it natively, else fp16 (`casmi.device.amp_dtype`; the T4 that scores a submission has no bf16).
Every normaliser of F0's likelihood is already a max-shifted log-sum-exp in fp32 (`forward.lse_rows`,
`segment_lse`, the per-peak sum), so autocast reaches the trunk and the emission's matmuls, not the reductions. A
row's score is the sum over its query's spectra; null when its structure has no usable record, falls outside the
trunk's support or any instance did not read.

    python -m casmi.one.fserve pack --table T.parquet --queries Q.parquet --out DIR [--workers 4]
    python -m casmi.one.fserve score --pack DIR --run runs/one/forward/f0/step4737 --out F.parquet [--amp fp16]

T: qid, ik14, smiles (one row per (qid, ik14)). Q: qid, spectra (the corpus spectrum store's rows, or `--spectra`'s).
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import polars as pl

KEYS = ["qid", "ik14"]
AMP = {"bf16": "bfloat16", "fp16": "float16"}


def pack(table: pl.DataFrame, queries: pl.DataFrame, spectra, out: Path, workers: int, log=print) -> dict:
    """`out`/packed (PackedStore: row i the i-th distinct SMILES of `table`), `out`/spectra (PackedSpectra of every
    query spectrum, with F0's peak features), `out`/table.parquet (`table` with `row`, its store row, and
    `ok`, a usable record and a query with spectra), `out`/queries.parquet (qid, spectra) and `out`/build.json (with
    `store`, the spectrum store the pack's rows align with) and `out`/raw_peaks.npy (`raw_peaks`):
    `casmi.omni.evaluate`'s table layout, so its `score --out` reads the same directory."""
    import torch

    from casmi.e2s.kgroups import FWD_V2
    from casmi.e2s.kpack import PackedSpectra, pack_store
    from casmi.forward.score import load_model
    from casmi.molstore import MolStore, build_store
    from casmi.one import fdata

    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    if table.select(pl.struct(KEYS).is_duplicated().any()).item():
        raise ValueError("the table repeats a (qid, ik14)")
    smiles = table["smiles"].unique(maintain_order=True)
    build_store(smiles.to_list(), out / "records", workers=workers)
    mols = MolStore(out / "records")
    pack_store([(mols, i) for i in range(len(smiles))], out / "packed")
    del mols
    shutil.rmtree(out / "records")
    featurised = time.monotonic()
    row = smiles.to_frame().with_row_index("row").with_columns(pl.col("row").cast(pl.Int64))
    q = queries.select(pl.col("qid").cast(table.schema["qid"]), pl.col("spectra").cast(pl.List(pl.Int64)))
    usable = np.load(out / "packed/status.npy") != 2  # `casmi.molstore`'s status of a structure without a record
    t = table.join(row, on="smiles", how="left", maintain_order="left")
    n_spectra = t.select("qid").join(q.select("qid", n=pl.col("spectra").list.len()), on="qid", how="left",
                                     maintain_order="left")["n"].fill_null(0).to_numpy()
    t.with_columns(ok=pl.Series(usable[t["row"].to_numpy()] & (n_spectra > 0))).write_parquet(out / "table.parquet")
    q.write_parquet(out / "queries.parquet")
    ids = np.unique(np.concatenate([np.asarray(s, np.int64) for s in q["spectra"].to_list()]))
    _, cfg = load_model(FWD_V2, torch.device("cpu"))
    if cfg.max_peaks > fdata.PEAKS:
        raise ValueError("F0 reads at most fdata.PEAKS peaks; the cached features would not line up with the m/z")
    packed = PackedSpectra.build(spectra, ids, max_peaks=cfg.max_peaks, power=cfg.intensity_power)
    packed.check(ids)
    view = fdata.Spectra(packed)
    packed.feat = np.concatenate([fdata.spectrum(view, int(i)).feat for i in ids])
    packed.save(out / "spectra")
    np.save(out / "raw_peaks.npy", raw_peaks(spectra.peak_off))
    report = {"rows": table.height, "queries": q.height, "structures": len(smiles), "spectra": len(ids),
              "records_unusable": int((~usable).sum()), "store": str(spectra.path),
              "featurise_s": featurised - start, "seconds": time.monotonic() - start}
    (out / "build.json").write_text(json.dumps(report, indent=1) + "\n")
    log(json.dumps(report))
    return report


def raw_peaks(peak_off: np.ndarray) -> np.ndarray:
    """Per spectrum of a store (the pack's rows, aligned with it) its peak count before `PackedSpectra.build`'s cut,
    int32. A store keeps at most `casmi.data.corpus.MAX_PEAKS` cleaned peaks and does not record the count past that,
    so a spectrum held at exactly MAX_PEAKS counts MAX_PEAKS + 1: cut, its true count unknown. That is omni's rule
    (`casmi.omni.data.store_peak_counts`) on the training stores too, so the serve-time counts match what it fit on."""
    from casmi.data.corpus import MAX_PEAKS

    n = np.diff(np.asarray(peak_off)).astype(np.int32)
    if n.max(initial=0) > MAX_PEAKS:
        raise ValueError(f"a store spectrum holds more than {MAX_PEAKS} peaks")
    return np.where(n == MAX_PEAKS, MAX_PEAKS + 1, n).astype(np.int32)


def instances(d: Path) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """The pack's table exploded to its instances (row, spectrum), and the distinct instances sorted by (row,
    spectrum) as `fread.Stream` reads them."""
    t = pl.read_parquet(d / "table.parquet").join(pl.read_parquet(d / "queries.parquet"), on="qid", how="left")
    e = t.select("row", "spectra").explode("spectra", empty_as_null=False).drop_nulls().unique().sort("row", "spectra")
    return t, e["row"].to_numpy(), e["spectra"].to_numpy()


def score(d: Path, run: Path, amp: str | None, workers: int, out: Path, log=print) -> dict:
    """(qid, ik14, f0) for the pack's table at `out`, and the read's report beside it (`out`.json)."""
    import torch

    from casmi import usage
    from casmi.device import amp_dtype
    from casmi.e2s.kpack import PackedStore
    from casmi.f0_runtime import load_ema
    from casmi.one import fread
    from casmi.one.fread_runtime import batch_loader
    from casmi.one.ftrain import cap_compile_pool, read_fn, to_device

    start = time.monotonic()
    device = torch.device("cuda")
    dtype = amp_dtype(device) if amp is None else getattr(torch, AMP[amp])
    t, rows, specs = instances(d)
    store = PackedStore(d / "packed")
    log(f"{t.height} rows, {len(rows)} instances of {len(np.unique(rows))} structures; amp {dtype}")
    np.savez(d / "instances.npz", row=rows, spec=specs)  # what `fread.Stream` reads
    jobs = fread.chunks(rows, np.asarray(store.atom_off))
    buckets = sorted({k for k, _ in jobs})
    cap_compile_pool()
    torch.set_float32_matmul_precision("high")
    with usage.Scope(whole=True) as scope:
        stream = fread.Stream(d, jobs)
        stream.packed = d / "packed"
        loader = iter(batch_loader(stream, workers, optimized=False))
        model = load_ema(run, device)
        compiled = {k: torch.compile(read_fn, dynamic=False) for k in buckets}

        def plain(bucket, batch):
            inst = batch.pop("inst").to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=dtype, cache_enabled=False):
                values = compiled[bucket](model, to_device(batch, device))
            return values, inst

        read = fread.score_batches(loader, len(rows), device, plain=plain)
    ll = read["values"]
    key = (rows.astype(np.int64) << 32) | specs.astype(np.int64)
    e = (t.with_row_index("i").select("i", "row", "spectra").explode("spectra", empty_as_null=False)
         .with_columns(k=(pl.col("row").cast(pl.Int64) << 32) | pl.col("spectra").fill_null(-1)))
    at = np.clip(np.searchsorted(key, e["k"].to_numpy()), 0, len(key) - 1)
    hit = key[at] == e["k"].to_numpy()
    v = np.where(hit, ll[at], np.nan)
    s = (e.select("i").with_columns(v=pl.Series(v)).group_by("i", maintain_order=True)
         .agg(f0=pl.when(pl.col("v").is_nan().any()).then(None).otherwise(pl.col("v").sum())))
    scores = t.with_row_index("i").join(s, on="i", how="left", maintain_order="left").select(*KEYS, "f0")
    scores.write_parquet(out)
    report = {"pack": str(d), "run": str(run), "amp": str(dtype).removeprefix("torch."), "rows": t.height,
              "instances": len(rows), "unread_instances": int((~np.isfinite(ll)).sum()),
              "unscored_rows": int(scores["f0"].null_count()), "buckets": buckets,
              "bucket_batches": {k: read["counts"][k]["batches"] for k in buckets},
              "first_call_s": read["first_call"], "input_wait_s": read["wait"],
              "read_s": read["finished"] - read["ready"], "seconds": time.monotonic() - start,
              "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30, "main": usage.process(), "scope": scope.report()}
    out.with_suffix(".json").write_text(json.dumps(report, indent=1) + "\n")
    log(json.dumps({k: v for k, v in report.items() if k not in ("scope", "main")}))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("pack", "score"))
    ap.add_argument("--table", type=Path, help="pack: qid, ik14, smiles")
    ap.add_argument("--queries", type=Path, help="pack: qid, spectra")
    ap.add_argument("--spectra", type=Path, help="pack: the spectrum store (default the corpus's)")
    ap.add_argument("--pack", type=Path, help="score: a pack's directory")
    ap.add_argument("--run", type=Path, help="score: F0's run (its last.pt)")
    ap.add_argument("--amp", choices=sorted(AMP), help="score: autocast precision (default the device's)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True, help="pack: the pack's directory; score: the scores parquet")
    a = ap.parse_args()
    if a.stage == "pack":
        from casmi.spectra import SpectrumStore

        pack(pl.read_parquet(a.table), pl.read_parquet(a.queries), SpectrumStore(*([a.spectra] if a.spectra else [])),
             a.out, a.workers)
    else:
        score(a.pack, a.run, a.amp, a.workers, a.out)


if __name__ == "__main__":
    main()
