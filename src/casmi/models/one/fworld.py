from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn

from casmi.one import fdata

ROOT = Path.cwd()
BUCKET = ROOT / "runs/one/forward/f0/holdout_bucket"
L2 = ROOT / "data/tmp/basin_20261119/l2"
EPS = 0.2
PEAKS = fdata.PEAKS
_LOAD: dict = {}
SAME_MZ = 1e-6


def build(out: Path, bucket_cap: int, seed: int = 0) -> None:
    out.mkdir(parents=True, exist_ok=True)
    near = pl.read_parquet(L2 / "fread/rows.parquet").filter("supported")
    qids = near["qid"].unique()
    bucket = pl.read_parquet(BUCKET / "rows.parquet").filter(pl.col("qid").is_in(qids.implode()) & pl.col("supported"))
    truth = bucket.filter("is_true").unique("qid", keep="first")
    assert truth.height == qids.len(), "a query without its truth"
    tkey = truth.select("qid", t_ik=pl.col("ik14"))
    near = near.join(tkey, on="qid").filter(pl.col("ik14") != pl.col("t_ik")).drop("t_ik")
    rivals = bucket.filter(~pl.col("is_true")).with_columns(u=pl.lit(0.0))
    rng = np.random.default_rng(seed)
    rivals = rivals.with_columns(u=pl.Series(rng.random(rivals.height))).filter(
        pl.col("u").rank("ordinal").over("qid") <= bucket_cap).drop("u")
    cols = ["qid", "ik14", "is_true", "graph", "spec_id"]
    table = pl.concat([truth.select(cols).with_columns(set=pl.lit("truth")),
                       near.select(cols).with_columns(set=pl.lit("near")),
                       rivals.select(cols).with_columns(set=pl.lit("bucket"))])
    table.write_parquet(out / "table.parquet")
    real = out / "real"
    real.mkdir(exist_ok=True)
    inst = truth.select("graph", "spec_id").explode("spec_id").unique().sort("graph", "spec_id")
    np.savez(real / "instances.npz", row=inst["graph"].to_numpy(), spec=inst["spec_id"].to_numpy())
    if not (real / "spectra").exists():
        (real / "spectra").symlink_to(BUCKET / "spectra")
    report = {"queries": qids.len(), "rows": table.height, "by_set": dict(table.group_by("set").len().iter_rows()),
              "truth_instances": inst.height, "bucket_cap": bucket_cap, "seed": seed}
    (out / "build.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


class ConstantNoise(nn.Module):
    def __init__(self, eps: float):
        super().__init__()
        self.logit = math.log(eps / (1 - eps))

    def forward(self, feat: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return torch.full(feat.shape[:2], self.logit, device=feat.device, dtype=torch.float32)


def world_model(run: Path, device, eps: float):
    from casmi.one.fread import load

    model, saved = _LOAD.get("fread", load)(run, device)
    model.f.noise = ConstantNoise(eps).to(device)
    with torch.no_grad():
        model.f.offset_ppm.zero_()
    return model, saved


def sigma_da(model, mz: np.ndarray, domain: int) -> np.ndarray:
    f = model.f
    ppm = float(torch.exp(f.log_sigma_ppm[domain]))
    floor = float(torch.exp(f.log_sigma_abs))
    return np.sqrt((ppm * mz * 1e-6) ** 2 + floor ** 2)


def merge_items(mz: np.ndarray, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    o = np.argsort(mz, kind="stable")
    mz, weight = mz[o], weight[o]
    new = np.r_[True, np.diff(mz) > SAME_MZ]
    group = np.cumsum(new) - 1
    return mz[new], np.bincount(group, weights=weight)


def draw(rng: np.random.Generator, logp: np.ndarray, item_mz: np.ndarray, n: int, eps: float, pmz: float,
         sigma) -> tuple[np.ndarray, np.ndarray]:
    ok = np.isfinite(logp)
    p, mz = np.exp(logp[ok].astype(np.float64)), item_mz[ok].astype(np.float64)
    p /= p.sum()
    if n == 0:
        m, w = merge_items(mz, p)
        keep = np.sort(np.argsort(-w, kind="stable")[:PEAKS])
        m, w = m[keep], w[keep]
        return m, w / w.sum()
    n0 = rng.binomial(n, eps)
    counts = rng.multinomial(n - n0, p)
    hit = counts > 0
    m, c = merge_items(mz[hit], counts[hit].astype(np.float64))
    m = m + rng.normal(0.0, 1.0, len(m)) * sigma(m)
    m = np.r_[m, rng.uniform(0.0, pmz, n0)]
    c = np.r_[c, np.ones(n0)]
    keep = np.argsort(-c, kind="stable")[:PEAKS]
    m, c = m[keep], c[keep]
    o = np.argsort(m)
    return m[o], (c[o] / c.sum())


def cosine(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray], tol: float = 0.01) -> float:
    (ma, wa), (mb, wb) = a, b
    i, j = np.nonzero(np.abs(ma[:, None] - mb[None, :]) <= tol)
    prod = wa[i] * wb[j]
    ua, ub, s = set(), set(), 0.0
    for k in np.argsort(-prod, kind="stable"):
        if i[k] in ua or j[k] in ub:
            continue
        ua.add(i[k]), ub.add(j[k])
        s += prod[k]
    return float(s / math.sqrt((wa ** 2).sum() * (wb ** 2).sum()))


@torch.no_grad()
def synth(run: Path, out: Path, ions: list[int], eps: float, reps: int, workers: int, seed: int = 0) -> None:
    from casmi import usage
    from casmi.e2s.kpack import PackedSpectra
    from casmi.one.fread import Stream, chunks
    from casmi.one.ftrain import to_device
    from casmi.structure.graph import graph_cache

    start = time.monotonic()
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    model, saved = world_model(run, device, eps)
    real = out / "real"
    d = np.load(real / "instances.npz")
    rows, specs = d["row"], d["spec"]
    jobs = chunks(rows, np.asarray(graph_cache().columns()["atom_off"]))
    loader = torch.utils.data.DataLoader(Stream(real, jobs), batch_size=None, num_workers=workers,
                                         multiprocessing_context="forkserver")
    src = PackedSpectra.load(real / "spectra")
    rng = np.random.default_rng(seed)
    meta, mzs, ws, cos = [], [], [], []
    with usage.Scope() as scope:
        for batch in loader:
            batch.pop("bucket")
            inst = batch.pop("inst")
            b = to_device(batch, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v = model.states(b)
                logp, item_mz, _ = model.f.items(v, b)
            logp, item_mz = logp.float().cpu().numpy(), item_mz.double().cpu().numpy()
            for s in np.flatnonzero(inst >= 0):
                k = int(inst[s])
                sp = int(specs[k])
                pmz, dom = float(src.precursor_mz[sp]), int(src.domain_id[sp])
                sig = lambda m, dom=dom: sigma_da(model, m, dom)  # noqa: E731
                for n in ions:
                    draws = [draw(rng, logp[s], item_mz[s], n, eps, pmz, sig) for _ in range(1 if n == 0 else reps)]
                    for r, (m, w) in enumerate(draws):
                        meta.append((len(meta), sp, int(rows[k]), n, r, len(m)))
                        mzs.append(m), ws.append(w)
                    if n and reps > 1:
                        cos.append((sp, int(rows[k]), n, cosine(draws[0], draws[1]), len(draws[0][0])))
        world = pl.DataFrame(meta, schema=["id", "real_spec", "graph", "ions", "rep", "peaks"], orient="row")
        idx = world["real_spec"].to_numpy()
        lens = world["peaks"].to_numpy()
        packed = PackedSpectra(mz=np.concatenate(mzs), w=np.concatenate(ws).astype(np.float32),
                               off=np.r_[0, np.cumsum(lens)].astype(np.int64), feat=None,
                               adduct_id=np.asarray(src.adduct_id)[idx], lib_id=np.asarray(src.lib_id)[idx],
                               domain_id=np.asarray(src.domain_id)[idx], ce=np.asarray(src.ce)[idx],
                               precursor_mz=np.asarray(src.precursor_mz)[idx], charge=np.asarray(src.charge)[idx],
                               carrier_mass=np.asarray(src.carrier_mass)[idx], carrier_h=np.asarray(src.carrier_h)[idx],
                               kept=np.ones(len(idx), bool))
        packed.save(out / "spectra")
        world.write_parquet(out / "world.parquet")
        pl.DataFrame(cos, schema=["real_spec", "graph", "ions", "cos", "peaks"], orient="row").write_parquet(out / "cosine.parquet")
        _instances(out, world)
    report = {"run": str(run), "step": saved["step"], "eps": eps, "ions": ions, "reps": reps, "seed": seed,
              "truth_instances": len(rows), "world_spectra": world.height, "seconds": time.monotonic() - start,
              "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30, "scope": scope.report()}
    (out / "synth.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


def _instances(out: Path, world: pl.DataFrame) -> None:
    table = pl.read_parquet(out / "table.parquet").with_row_index("t")
    w0 = world.filter(pl.col("rep") == 0).select("id", spec_id="real_spec", ions="ions")
    e = table.select("t", "qid", "graph", "spec_id").explode("spec_id").join(w0, on="spec_id")
    per = e.group_by("t", "ions").agg(pl.col("id").sort().alias("world_ids"))
    assert per.height == table.height * w0["ions"].n_unique(), "a row without a world spectrum for some N"
    inst = e.select("graph", "id").unique().sort("graph", "id")
    np.savez(out / "instances.npz", row=inst["graph"].to_numpy(), spec=inst["id"].to_numpy())
    per.write_parquet(out / "rows.parquet")


def read(run: Path, out: Path, shard: int, shards: int, workers: int, eps: float) -> None:
    import casmi.one.fread as fr

    _LOAD.setdefault("fread", fr.load)
    fr.load = lambda r, device: world_model(r, device, eps)
    fr.read(run, out, shard, shards, workers)


def finish(run: Path, out: Path) -> None:
    import casmi.one.fread as fr

    d = np.load(out / "instances.npz")
    parts = sorted(out.glob("ll_*.npz"))
    ll = np.full(len(d["row"]), np.nan)
    for p in parts:
        x = np.load(p)
        ll[x["mine"]] = x["ll"][x["mine"]]
    table = pl.read_parquet(out / "table.parquet").with_row_index("t")
    per = pl.read_parquet(out / "rows.parquet")
    t = per.join(table.select("t", "qid", "set", "ik14", "is_true", "graph"), on="t").with_columns(supported=pl.lit(True))
    t = t.rename({"world_ids": "spec_id"})
    t = t.with_columns(score=fr.row_scores(t, d["row"], d["spec"], ll))
    t.select("t", "qid", "set", "ik14", "is_true", "ions", "score").write_parquet(out / "scores.parquet")
    print("rows", t.height, "unscored", t["score"].null_count())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("build", "synth", "read", "finish"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--run", type=Path, default=ROOT / "runs/one/forward/f0/step4737")
    ap.add_argument("--bucket-cap", type=int, default=255)
    ap.add_argument("--ions", type=int, nargs="+", default=[0, 10, 30, 100, 300])
    ap.add_argument("--eps", type=float, default=EPS)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.stage == "build":
        build(a.out, a.bucket_cap)
    elif a.stage == "synth":
        synth(a.run, a.out, a.ions, a.eps, a.reps, a.workers)
    elif a.stage == "read":
        read(a.run, a.out, a.shard, a.shards, a.workers, a.eps)
    else:
        finish(a.run, a.out)


if __name__ == "__main__":
    main()
