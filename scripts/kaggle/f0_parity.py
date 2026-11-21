"""Does F0 rank the same in fp16 autocast (the T4's) as in bf16 (where it was trained and every eval read ran)?

Serving F0 on the scoring T4 means fp16: the GPU has no bf16. F0's likelihood normalisers are fp32 max-shifted
log-sum-exps already (`casmi.one.fserve`), so what fp16 can break is activation range: fp16 tops out at 65504
where bf16 reaches 3e38, and F0 squares activations (ReLU^2) in the trunk's FFNs, the cut messages and the
emission. Three stages:

  sample   a stratified sample of eval queries (by pool), every list row of each (`eval_lists/v1`: the rows the slot
           fill reads F0 on, members included, since its gaps are to the query's best row of any kind), as a
           `casmi.one.fserve` pack (CPU).
  margins  bf16 eager on the pack's first batches of every bucket: the largest |output| of every module and the
           largest ReLU^2 input (fp16 overflows past 65504, i.e. a ReLU^2 input past 255), so the range margin is
           read directly, not only through its effect (GPU).
  compare  the two `fserve score` reads (bf16, fp16) on identical rows: per-row |d|, non-finite rows, and within
           each query the order of its hypothesis rows (non-members and writes, which the slot fill reorders):
           Spearman, top-1 agreement, mean rank displacement; with the bf16 read against the archived eval read
           (`f0_step4737`, the cached-acquisition wire path) as a check that this path reads F0 as the fit saw it.

    python scripts/kaggle/f0_parity.py sample --queries 200 --out DIR
    python -m casmi.one.fserve score --pack DIR/pack --run runs/one/forward/f0/step4737 --amp bf16 --out DIR/bf16.parquet
    python -m casmi.one.fserve score --pack DIR/pack --run runs/one/forward/f0/step4737 --amp fp16 --out DIR/fp16.parquet
    python scripts/kaggle/f0_parity.py margins --out DIR [--batches 6]
    python scripts/kaggle/f0_parity.py compare --out DIR
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

DATA = Path("/home/marvin/Documents/repositories/casmi/data")
LISTS = DATA / "eval_lists/v1"
RUN = Path("/home/marvin/Documents/repositories/casmi/runs/one/forward/f0/step4737")
FP16_MAX = 65504.0
SEED = 20261121


def sample(n: int, out: Path, workers: int) -> None:
    from casmi.one.fserve import pack
    from casmi.spectra import SpectrumStore

    q = pl.read_parquet(LISTS / "queries.parquet", columns=["qid", "pool", "spectra"])
    rows = pl.read_parquet(LISTS / "rows.parquet", columns=["qid", "drawing_id", "source", "admitted50", "in_pubchem",
                                                            "in_coconut", "in_lotus"])
    q = q.join(rows.select("qid").unique(), on="qid", how="semi")
    rng = np.random.default_rng(SEED)
    share = n / q.height
    chosen = pl.concat([g.sample(max(1, round(share * g.height)), seed=int(rng.integers(1 << 31)))
                        for _, g in q.group_by("pool", maintain_order=True)])
    structures = pl.read_parquet(LISTS / "structures.parquet", columns=["drawing_id", "smiles"])
    t = (rows.join(chosen.select("qid"), on="qid", how="semi")
         .filter((pl.col("source") == "listed") | pl.col("admitted50"))
         .group_by("qid", "drawing_id", maintain_order=True)
         .agg(written=(pl.col("source") == "written").any(),
              member=(pl.col("source") == "listed").any()
              & pl.any_horizontal("in_pubchem", "in_coconut", "in_lotus").fill_null(False).any())
         .join(structures, on="drawing_id", how="left", validate="m:1")
         .with_columns(ik14=pl.col("drawing_id").cast(pl.String), hyp=~pl.col("member") | pl.col("written")))
    assert t["smiles"].null_count() == 0
    out.mkdir(parents=True, exist_ok=True)
    t.write_parquet(out / "rows.parquet")
    chosen.write_parquet(out / "queries.parquet")
    print(json.dumps({"queries": chosen.height, "by_pool": dict(chosen.group_by("pool").len().iter_rows()),
                      "rows": t.height, "hypothesis_rows": int(t["hyp"].sum())}))
    pack(t.select("qid", "ik14", "smiles"), chosen.select("qid", "spectra"), SpectrumStore(), out / "pack", workers)


def margins(out: Path, batches: int) -> None:
    """Largest |output| per module type path and largest ReLU^2 input, bf16 eager, over the first `batches` batches
    of each bucket."""
    import torch

    from casmi.e2s.kpack import PackedStore
    from casmi.f0_runtime import load_ema
    from casmi.one import forward, fread, trunk
    from casmi.one.fserve import instances
    from casmi.one.ftrain import to_device

    d = out / "pack"
    _, rows, specs = instances(d)
    np.savez(d / "instances.npz", row=rows, spec=specs)
    jobs = fread.chunks(rows, np.asarray(PackedStore(d / "packed").atom_off))
    by_bucket = defaultdict(list)
    for k, inst in jobs:
        if len(by_bucket[k]) < batches:
            by_bucket[k].append((k, inst))
    stream = fread.Stream(d, [j for js in by_bucket.values() for j in js])
    stream.packed = d / "packed"
    device = torch.device("cuda")
    model = load_ema(RUN, device)
    peak: dict[str, float] = defaultdict(float)
    relu_in: dict[str, float] = defaultdict(float)

    def hook(name):
        def record(_m, _i, output):
            if isinstance(output, torch.Tensor) and output.is_floating_point():
                finite = output[torch.isfinite(output)]
                if finite.numel():
                    peak[name] = max(peak[name], float(finite.abs().max()))
        return record

    for name, m in model.named_modules():
        if name:
            m.register_forward_hook(hook(name))
    plain_relu2 = forward.relu2

    def relu2(x):
        relu_in["forward.relu2"] = max(relu_in["forward.relu2"], float(x.detach().float().amax()))
        return plain_relu2(x)

    forward.relu2 = relu2
    trunk_relu = trunk.ReLU2.forward

    def trunk_relu2(self, x):
        relu_in["trunk.ReLU2"] = max(relu_in["trunk.ReLU2"], float(x.detach().float().amax()))
        return trunk_relu(self, x)

    trunk.ReLU2.forward = trunk_relu2
    start, n = time.monotonic(), 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for batch in stream:
            batch.pop("inst"), batch.pop("bucket"), batch.pop("sections", None)
            out_ll = model(to_device(batch, device))["ll"]
            assert torch.isfinite(out_ll).all()
            n += 1
    top = sorted(peak.items(), key=lambda kv: -kv[1])
    report = {"batches": n, "buckets": sorted(by_bucket), "seconds": time.monotonic() - start,
              "relu2_input_max": dict(relu_in), "relu2_fp16_limit": FP16_MAX ** 0.5,
              "modules_over_fp16_max": [k for k, v in top if v >= FP16_MAX],
              "largest_outputs": dict(top[:25]), "fp16_max": FP16_MAX}
    (out / "margins.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def order_stats(t: pl.DataFrame, a: str, b: str) -> dict:
    """Within each query, the hypothesis rows' order under `a` against `b` (rows both scored)."""
    h = t.filter(pl.col("hyp") & pl.col(a).is_not_null() & pl.col(b).is_not_null())
    h = h.with_columns(ra=pl.col(a).rank("average", descending=True).over("qid"),
                       rb=pl.col(b).rank("average", descending=True).over("qid"))
    per = h.group_by("qid").agg(n=pl.len(), rho=pl.corr("ra", "rb", method="pearson"),
                                top1=(pl.col(a).arg_max() == pl.col(b).arg_max()),
                                shift=(pl.col("ra") - pl.col("rb")).abs().mean(),
                                top25_kept=(pl.col("ra") <= 25).and_(pl.col("rb") <= 25).sum()
                                / pl.min_horizontal(pl.lit(25), pl.len()))
    per = per.filter(pl.col("n") > 1)
    return {"queries": per.height, "rows": h.height, "spearman_median": float(per["rho"].median()),
            "spearman_min": float(per["rho"].min()), "spearman_p05": float(per["rho"].quantile(0.05)),
            "top1_agree": float(per["top1"].mean()), "mean_rank_shift": float(per["shift"].mean()),
            "top25_overlap": float(per["top25_kept"].mean())}


def compare(out: Path) -> None:
    t = pl.read_parquet(out / "rows.parquet")
    for name in ("bf16", "fp16"):
        s = pl.read_parquet(out / f"{name}.parquet").rename({"f0": name})
        t = t.join(s, on=["qid", "ik14"], how="left", validate="1:1")
    archive = (pl.read_parquet(LISTS / "f0_step4737/scores.parquet").filter(pl.col("n_scored") == pl.col("n_views"))
               .select("qid", "drawing_id", archive="f0_sum"))
    t = t.join(archive, on=["qid", "drawing_id"], how="left")
    both = t.filter(pl.col("bf16").is_not_null() & pl.col("fp16").is_not_null())
    d = (both["fp16"] - both["bf16"]).abs()
    arch = t.filter(pl.col("bf16").is_not_null() & pl.col("archive").is_not_null())
    da = (arch["bf16"] - arch["archive"]).abs()
    report = {
        "rows": t.height, "hypothesis_rows": int(t["hyp"].sum()),
        "unscored": {c: int(t[c].null_count()) for c in ("bf16", "fp16", "archive")},
        "scored_bf16_not_fp16": int((t["bf16"].is_not_null() & t["fp16"].is_null()).sum()),
        "abs_diff_fp16_bf16": {"median": float(d.median()), "p99": float(d.quantile(0.99)), "max": float(d.max())},
        "scale_median_abs_bf16": float(both["bf16"].abs().median()),
        "order_fp16_vs_bf16": order_stats(t, "fp16", "bf16"),
        "abs_diff_bf16_archive": {"median": float(da.median()), "p99": float(da.quantile(0.99)), "max": float(da.max())},
        "order_bf16_vs_archive": order_stats(t, "bf16", "archive"),
        "order_fp16_vs_archive": order_stats(t, "fp16", "archive"),
    }
    t.write_parquet(out / "compared.parquet")
    (out / "compare.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("sample", "margins", "compare"))
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--batches", type=int, default=6)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.stage == "sample":
        sample(a.queries, a.out, a.workers)
    elif a.stage == "margins":
        margins(a.out, a.batches)
    else:
        compare(a.out)


if __name__ == "__main__":
    main()
