"""Where the best in-training read of each omni ladder run fell: every saved read's sel re-derived on the fast
reads' queries (the shared population; the last, full read covers all of S1), and the last read minus the best
earlier one, paired.

    best_epoch.py [--runs runs/omni/ladder]      # CPU, ~1 min

Per read: `kread.S1(index, raw).own_x("all", lambda_halves)` (sel's own RR at the read's cross-fitted lambdas),
restricted to the queries the run's last fast read scored, and averaged as sel is (the mean of the e180 queries'
and the rest's). The paired difference is `kread.paired_sel` over the same queries. A run that read fast and full at
one step (a cull's full read) saved both to reads/<step>.npz before the uncontrolled one took `_full`; there the
row shows the file's read for both.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from casmi.e2s import kread


def sel(rr: np.ndarray, e180: np.ndarray, on: np.ndarray) -> float:
    return 0.5 * (np.nanmean(rr[on & e180]) + np.nanmean(rr[on & ~e180]))


def run_reads(run: Path) -> tuple[dict, np.ndarray] | None:
    """Per (step, kind) of the run's reads its per-query own RR, and the queries' e180 flags."""
    index = dict(np.load(run / "index.npz", allow_pickle=True))
    per, e180 = {}, None
    for r in map(json.loads, (run / "reads.jsonl").read_text().splitlines()):
        step, kind = r["step"], r.get("read")
        f = run / "reads" / f"{step}_fast.npz"  # the warm start's uncontrolled step-0 read
        f = f if kind == "fast" and f.exists() else run / "reads" / f"{step}.npz"
        # The read's own file (`train.fit_prior_run`'s rule): a culled run's full read is `<step>_full`, `<step>` its
        # fast read; runs from before the record named it hold `<step>_full` alone.
        full = run / "reads" / f"{step}_full.npz"
        if r.get("file"):
            f = run / "reads" / f"{r['file']}.npz"
        elif kind == "full" and full.exists():
            f = full
        if not f.exists():
            continue
        s = kread.S1(index, dict(np.load(f, allow_pickle=True)))
        per[(step, kind)], e180 = s.own_x("all", tuple(r["sel"]["lambda_halves"]))["rr"], s.e180
    return (per, e180) if per else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/omni/ladder")
    a = ap.parse_args()
    print("run | status | fast queries | sel per read on them (f fast, F full) | last - best earlier (paired)")
    for run in sorted(p.parent for p in Path(a.runs).glob("*/reads.jsonl")):
        if not (run / "index.npz").exists() or (got := run_reads(run)) is None:
            continue
        per, e180 = got
        fast = [k for k in per if k[1] == "fast"]
        if not fast:
            continue
        on = np.isfinite(per[fast[-1]])  # the fast reads' queries
        keys = sorted(per, key=lambda k: (k[0], k[1] == "full"))
        vals = {k: sel(per[k], e180, on) for k in keys}
        status = json.loads((run / "result.json").read_text()).get("status") if (run / "result.json").exists() else None
        cells = " ".join(f"{s}{'F' if kind == 'full' else 'f'} {vals[(s, kind)]:.4f}" for s, kind in keys)
        last = keys[-1]
        earlier = [k for k in keys[:-1] if 0 < k[0] < last[0]]  # earlier steps (not the last step's own fast read)
        delta = ""
        if earlier:
            best = max(earlier, key=vals.get)
            d = kread.paired_sel(np.where(on, per[last], np.nan), np.where(on, per[best], np.nan), e180)
            delta = f"{d['mean']:+.4f} +- {d['se']:.4f} (best earlier at {best[0]})"
        print(f"{run.name} | {status} | {int(on.sum())} | {cells} | {delta}")


if __name__ == "__main__":
    main()
