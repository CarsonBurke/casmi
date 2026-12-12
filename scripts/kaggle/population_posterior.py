from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).parent))
import lb_power  # noqa: E402
import population_probes  # noqa: E402

DATA = Path("/home/marvin/Documents/repositories/casmi/data")
N_BOARD = 133
POOLS = ("pub", "np", "e180")
READS = ("T", "A", "N", "S")
OBSERVED = {"T": 0.510, "A": 0.063, "S": 0.012}
JITTER = {"T": 0.002, "A": 0.002, "N": 0.002, "S": 0.002 * np.sqrt(2)}
GAPS = (-0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
NH_SCALES = (0.85, 1.15)
SEED = 20261121
FLOOR = DATA / "tmp/kaggle_20261120/population/floor_probe.parquet"
FLOOR_MASKS = ("all_scans_min_ge_0.001", "all_scans_min_ge_0.005", "all_scans_min_ge_0.01", "median_peaks_le_50")
FLOOR_COST = 0.02
PHIS = (0.0, 0.1, 0.25, 0.5, 1.0)
SUMMARISED = ("a", "RR_a", "RR_p", "e_w_e180", "w_pub", "w_np", "z_a", "z_p", "F_np_head")


def frame() -> pl.DataFrame:
    df, _ = lb_power.load()
    truth = population_probes.load().select(pl.col("qid").cast(pl.UInt32), "truth_pubchem")
    masks = pl.read_parquet(FLOOR, columns=["qid", *FLOOR_MASKS]).with_columns(pl.col("qid").cast(pl.UInt32))
    df = df.join(truth, on="qid", validate="1:1").join(masks, on="qid", validate="1:1")
    assert df.height == 2750
    return df.select("qid", "pool", *FLOOR_MASKS, absent=~pl.col("truth_pubchem"), rr="rel510", nh="np_head",
                     d=pl.col("rel510") - pl.col("gate_no_insert"))


def cells(df: pl.DataFrame, rng: np.random.Generator | None = None, nh_scale: float = 1.0) -> tuple:
    flips = np.random.default_rng([SEED, int(nh_scale * 1000)])
    m1, m2, rr = [], [], []
    for pool in POOLS:
        for absent in (True, False):
            x = df.filter((pl.col("pool") == pool) & (pl.col("absent") == absent))
            if rng is not None:
                x = x[rng.integers(0, x.height, x.height)]
            r, nh = x["rr"].to_numpy(), x["nh"].to_numpy()
            if pool != "e180" and nh_scale != 1.0:
                share = nh.mean()
                u = flips.uniform(size=len(nh))
                if nh_scale < 1:
                    nh = nh & (u < nh_scale)
                else:
                    nh = nh | (u < min(share * (nh_scale - 1) / (1 - share), 1.0))
            v = np.stack([r, r * absent, r * nh, x["d"].to_numpy(), np.clip(r - FLOOR_COST, 0, None),
                          *(r * x[m].to_numpy() for m in FLOOR_MASKS)], 1)
            m1.append(v.mean(0))
            m2.append(v.T @ v / len(v))
            rr.append(float(r.mean()))
    return np.array(m1), np.array(m2), np.array(rr).reshape(len(POOLS), 2)


def sample(reads: dict[str, float], cell: tuple, draws: int, rng: np.random.Generator,
           gap: float | None = None, *, include_floor: bool = True) -> dict:
    m1, m2, rr = cell
    use = [READS.index(k) for k in READS if k in reads]
    y = np.array([reads[READS[i]] for i in use])
    w = rng.dirichlet(np.ones(len(POOLS)), draws)
    a = rng.uniform(size=draws)
    if gap is None:
        za, zp = rng.uniform(size=(2, draws))
    else:
        zp = rng.uniform(max(0.0, -gap), min(1.0, 1.0 - gap), draws)
        za = zp + gap
    status = np.stack([a * (1 - za), (1 - a) * (1 - zp)], 1)
    k = (w[:, :, None] * status[:, None, :]).reshape(draws, -1)
    mean = k @ m1[:, use]
    second = np.einsum("dc,cij->dij", k, m2[np.ix_(range(len(m1)), use, use)])
    jitter = np.diag([JITTER[READS[i]] ** 2 for i in use])
    cov = (second - mean[:, :, None] * mean[:, None, :]) / N_BOARD + jitter
    resid = y - mean
    _, logdet = np.linalg.slogdet(cov)
    loglik = -0.5 * (np.einsum("di,di->d", resid, np.linalg.solve(cov, resid[..., None])[..., 0]) + logdet
                     + len(use) * np.log(2 * np.pi))
    derived = {"a": a, "RR_a": (1 - za) * (w @ rr[:, 0]), "RR_p": (1 - zp) * (w @ rr[:, 1]), "e_w_e180": w[:, 2],
               "w_pub": w[:, 0], "w_np": w[:, 1], "z_a": za, "z_p": zp, "F_np_head": (k @ m1[:, 2]) / (k @ m1[:, 0])}
    floor = {}
    floored = len(READS)
    for j, mask in enumerate(FLOOR_MASKS if include_floor else (), floored + 1):
        for phi in PHIS:
            mu = phi * (k @ m1[:, floored]) + (1 - phi) * (k @ m1[:, j])
            second = phi * (k @ m2[:, floored, floored]) + (1 - phi) * (k @ m2[:, j, j])
            floor[f"{mask}|{phi}"] = (mu, (second - mu**2) / N_BOARD + JITTER["T"] ** 2)
    return {"loglik": loglik, "derived": derived, "predicted": {READS[i]: mean[:, j] for j, i in enumerate(use)},
            "floor": floor}


def pooled(samples: list[dict]) -> dict:
    weights = []
    for s in samples:
        p = np.exp(s["loglik"] - s["loglik"].max())
        weights.append(p / p.sum() / len(samples))
    p = np.concatenate(weights)

    def q(v: np.ndarray, t: float) -> float:
        order = np.argsort(v)
        return float(v[order][min(np.searchsorted(np.cumsum(p[order]), t), len(v) - 1)])

    out = {}
    for name in SUMMARISED:
        v = np.concatenate([s["derived"][name] for s in samples])
        medians = []
        for s, wb in zip(samples, weights, strict=True):
            order = np.argsort(s["derived"][name])
            medians.append(s["derived"][name][order][np.searchsorted(np.cumsum(wb[order]) * len(samples), 0.5)])
        out[name] = {"mean": float(p @ v), "q05": q(v, 0.05), "q50": q(v, 0.5), "q95": q(v, 0.95),
                     "median_sd_over_resamples": float(np.std(medians)) if len(samples) > 1 else None}
    predicted = {r: float(p @ np.concatenate([s["predicted"][r] for s in samples])) for r in samples[0]["predicted"]}
    noise = np.random.default_rng([SEED, 1]).standard_normal(len(p))
    floor = {}
    for key in samples[0]["floor"]:
        mu = np.concatenate([s["floor"][key][0] for s in samples])
        read = mu + np.sqrt(np.concatenate([s["floor"][key][1] for s in samples])) * noise
        floor[key] = {"expected": q(mu, 0.5), "read_q05": q(read, 0.05), "read_q50": q(read, 0.5), "read_q95": q(read, 0.95)}
    loglik = np.concatenate([s["loglik"] for s in samples])
    return {"ess": float(1 / (p**2).sum()), "draws": int(len(p)), "resamples": len(samples),
            "log_marginal": float(logsumexp(loglik) - np.log(len(loglik))), "posterior": out, "predicted_reads": predicted, "floor_probe": floor}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--np-head", type=float, required=True, help="the np_head probe's public score")
    ap.add_argument("--boot", type=int, default=32, help="bootstrap resamples of eval within cells")
    ap.add_argument("--draws", type=int, default=150_000, help="prior draws per resample")
    ap.add_argument("--out", type=Path, default=DATA / "tmp/kaggle_20261120/population/posterior.json")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    df = frame()
    boots = [cells(df, np.random.default_rng([SEED, b])) for b in range(args.boot)]
    reads = OBSERVED | {"N": args.np_head}
    two = {k: reads[k] for k in ("T", "A", "N")}

    def run(r: dict, gap: float | None = None, cell_sets: list = boots) -> dict:
        return pooled([sample(r, c, args.draws, rng, gap) for c in cell_sets])

    report = {
        "reads": reads,
        "eval_cell_rr": {
            f"{p}|{s}": v for p, row in zip(POOLS, cells(df)[2], strict=True)
            for s, v in zip(("absent", "present"), row, strict=True)
        },
        "two_reads": run(two),
        "two_reads_tied": run(two, 0.0),
        "two_reads_and_step": run(reads),
        "gap_profile": {f"{g:+.1f}": run(two, g) for g in GAPS},
        "nh_scale": {f"{f:.2f}": run(two, None, [cells(df, np.random.default_rng([SEED, b]), f) for b in range(args.boot)])
                     for f in NH_SCALES},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")

    def line(name: str, r: dict) -> str:
        p = r["posterior"]
        cell = lambda k: f"{p[k]['q50']:.3f} [{p[k]['q05']:.3f}, {p[k]['q95']:.3f}]"  # noqa: E731
        return (f"{name:22s} logZ {r['log_marginal']:7.2f} ess {r['ess']:6.0f}  a {cell('a')}  RR_a {cell('RR_a')}  "
                f"RR_p {cell('RR_p')}  e {cell('e_w_e180')}")

    for name in ("two_reads", "two_reads_tied", "two_reads_and_step"):
        print(line(name, report[name]))
    for g, r in report["gap_profile"].items():
        print(line(f"gap {g}", r))
    for f, r in report["nh_scale"].items():
        print(line(f"nh_scale {f}", r))
    for name in ("two_reads", "two_reads_tied"):
        print(f"floor probe under {name}: read median [90% predictive] per phi")
        for mask in FLOOR_MASKS:
            cells_ = [f"{phi}: {v['read_q50']:.3f} [{v['read_q05']:.3f}, {v['read_q95']:.3f}]"
                      for phi in PHIS for v in [report[name]["floor_probe"][f"{mask}|{phi}"]]]
            print(f"  {mask:24s}", "  ".join(cells_))


if __name__ == "__main__":
    main()
