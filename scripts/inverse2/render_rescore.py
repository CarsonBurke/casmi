"""Serve-time acquisition rendering on the board condition (lead, 2026-11-21 21:55): each query spectrum re-rendered
the way public QTOF libraries record it, then scored by the served inverse under its own token, qtof and unknown.

Facts this tests: Enveda spectra are dense at a low floor (median 210 peaks at relative floor 1e-4) and public ones
sparse (20 at 7e-3), the board keeps weak peaks, and on dev np (Enveda timsTOF spectra of NP chemistry) the qtof
token alone lifts the inverse's RR@25 from .065 to .203 (kaggle 22716). Dense-to-sparse rendering is feasible
(removal only); it puts a board spectrum where the model saw NP chemistry.

Render, per query spectrum s (all three pools alike): draw one public QTOF spectrum j (high-res, non-Enveda,
domain qtof) with a generator seeded by (SEED, s). Keep s's peaks at or above j's relative floor (its weakest peak
over its base peak), then at most j's peak count of the strongest, in m/z order, and give s j's collision energies.
Floor, count and energies come from one recorded acquisition, so they stay jointly plausible. A spectrum already
sparser or higher-floored keeps its peaks.

Same model, roster, queries and scorer as kaggle's token_rescore.py (22716; its snapshot's src on PYTHONPATH), so
22716's own and qtof columns are the unrendered arms. The rendered store holds only the query spectra's peaks
(every other spectrum is empty, and is never read).

    render_rescore.py prep OUT                  (CPU: the public acquisition draws, OUT/public_acq.npz)
    render_rescore.py score OUT [--workers 2]   (GPU: OUT/scores.parquet, columns inv_{mean,max}_render_{own,qtof,unknown})
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

DATA = Path("/home/marvin/Documents/repositories/casmi/data")
CKPT = DATA.parent / "runs/inverse/v3_frag/best.pt"
ROSTER = DATA / "tmp/inverse2_20261121/shortlist/roster.parquet"
TOKEN = DATA / "tmp/kaggle_20261122/token"  # 22716: the unrendered arms
DOMAINS = {"own": "", "qtof": "qtof", "unknown": "unknown"}
SEED = 20261121
SAMPLE = 200_000  # public acquisitions drawn from


def prep(out: Path) -> None:
    """Floor, peak count and CE row of a seeded sample of public QTOF spectra."""
    from casmi.data.domains import DOMAIN_INDEX
    from casmi.spectra import LIB_INDEX, SpectrumStore

    store = SpectrumStore()
    enveda = [LIB_INDEX[name] for name in LIB_INDEX if name.startswith("enveda")]
    counts = np.diff(store.peak_off)
    pool = np.flatnonzero((store.domain_id == DOMAIN_INDEX["qtof"]) & store.high_res
                          & ~np.isin(store.lib_id, enveda) & (counts > 0))
    pick = np.sort(np.random.default_rng(SEED).choice(pool, min(SAMPLE, len(pool)), replace=False))
    starts = store.peak_off[pick]
    floor = np.empty(len(pick), np.float32)
    for k, (a, n) in enumerate(zip(starts.tolist(), counts[pick].tolist(), strict=True)):
        i = store.intensity[a : a + n]
        floor[k] = i.min() / i.max()
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "public_acq.npz", spec=pick, floor=floor, count=counts[pick].astype(np.int32),
             ce=store.ce[pick].astype(np.float32))
    summary = {"pool": int(len(pool)), "drawn": int(len(pick)), "floor_q": np.quantile(floor, [.1, .5, .9]).tolist(),
               "count_q": np.quantile(counts[pick], [.1, .5, .9]).tolist()}
    (out / "public_acq.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary))


def rendered_store(store, spec_ids: np.ndarray, acq: dict):
    """A copy of `store` whose spectra `spec_ids` are rendered (module docstring) and whose others are empty."""
    import copy

    spec_ids = np.unique(spec_ids)
    out = copy.copy(store)
    out.ce = store.ce.copy()
    lengths = np.zeros(len(store), np.int64)
    mz, inten = [], []
    changed = 0
    for s in spec_ids.tolist():
        j = np.random.default_rng([SEED, s]).integers(len(acq["floor"]))
        m, i = store.peaks(s)
        keep = np.flatnonzero(i >= acq["floor"][j] * i.max()) if len(i) else np.zeros(0, np.int64)
        if len(keep) > acq["count"][j]:
            keep = np.sort(keep[np.argsort(-i[keep], kind="stable")[: acq["count"][j]]])
        changed += len(keep) < len(i)
        mz.append(m[keep])
        inten.append(i[keep])
        lengths[s] = len(keep)
        out.ce[s] = acq["ce"][j]
    out.peak_off = np.concatenate([[0], np.cumsum(lengths)])
    out.mz = np.concatenate(mz) if mz else store.mz[:0]
    out.intensity = np.concatenate(inten) if inten else store.intensity[:0]
    # The rendered spectra's peaks sit in spec_ids order, which cumsum over store order matches: spec_ids is sorted.
    return out, {"spectra": int(len(spec_ids)), "peaks_cut": int(changed),
                 "peaks_before": int(np.diff(store.peak_off)[spec_ids].sum()), "peaks_after": int(lengths.sum())}


def score(out: Path, workers: int) -> None:
    import polars as pl
    import torch

    import casmi
    from casmi import usage
    from casmi.inverse.score import load_inverse, score_joint
    from casmi.queries import read_queries
    from casmi.spectra import SpectrumStore

    acq = dict(np.load(out / "public_acq.npz"))
    with usage.Scope(whole=True) as scope:
        t0 = time.time()
        roster = pl.read_parquet(ROSTER)
        queries = read_queries(DATA / "splits/queries.parquet").filter(
            pl.col("qid").is_in(roster["qid"].unique().implode())).select("qid", "spectra")
        spec_ids = np.concatenate([np.asarray(s, np.int64) for s in queries["spectra"].to_list()])
        store, render = rendered_store(SpectrumStore(), spec_ids, acq)
        device = torch.device("cuda")
        model, cfg = load_inverse(CKPT, device, "unknown")
        scores = score_joint(model, cfg, roster, queries, store, device, workers, domains=tuple(DOMAINS.values()))
        assert scores.select("qid", "ik14").equals(roster.select("qid", "ik14"))
        names = {f"inv_{agg}_{d or 'own'}": f"inv_{agg}_render_{arm}" for arm, d in DOMAINS.items()
                 for agg in ("mean", "max")}
        scores = scores.rename(names)
        scores.write_parquet(out / "scores.parquet")
        report = {"rows": scores.height, "queries": queries.height, "render": render, "wall_s": time.time() - t0,
                  "ckpt": str(CKPT), "roster": str(ROSTER), "casmi": casmi.__file__, "seed": SEED,
                  "column_std": {c: float(scores[c].std()) for c in scores.columns[2:]}}
    report["usage"] = scope.report()
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(json.dumps({k: report[k] for k in ("rows", "render", "wall_s")}, default=str))
    assert np.isfinite(scores.select(pl.exclude("qid", "ik14")).to_numpy()).all()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=("prep", "score"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    prep(a.out) if a.phase == "prep" else score(a.out, a.workers)


if __name__ == "__main__":
    main()
