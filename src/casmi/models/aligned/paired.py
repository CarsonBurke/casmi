"""Two development reads of the writer compared query by query: what an A/B of training recipes is judged on.

    python -m casmi.aligned.paired A B [--step N] [--bootstrap 2000]

A and B are runs of `casmi.aligned.wtrain` (their reads/<step>.npz, `wtrain.per_query_reads`; the latest step both
read unless --step) or such files. Every number is A minus B over the queries both read, by part: e180, other and
sel (the mean of the two parts' means, as the selection read weighs them):

  <score>_rr, <score>_top1   S1 ranking read (`casmi.aligned.score.S1Read`): RR@25 and P(rank 1) of each truth among
                             the database structures of its formula; own (the writer's score), pmi, prior
  nll, nll_formula           nats per structure with spectra and with the formula alone (lower is better)
  evidence                   nll_formula - nll: what the spectra remove

Each line: A, B, the paired difference, its SE and z (the JSON's verdict is A's: for the nll reads lower is better), and the minimum detectable effect at that SE (two-sided .05,
power .8: 2.80 SE). The SE treats queries as independent (S1's 882 queries are 882 distinct molecules). Each query's
difference holds that query's share of the training noise, so the SE holds it too; it does not hold a shift that
training gives every query alike. The protocol bounds that from arms that differ in nothing (`docs/validation.md`,
"Writer A/Bs"). With --bootstrap the SE is also
estimated by resampling queries within each part, a check on the formula.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from casmi.e2s.kread import mean_se, paired_sel, verdict

POWER = 2.80  # z(.975) + z(.8): a true effect of POWER SE is found at two-sided .05 four times in five
RANKED = ("own", "pmi", "prior", "board", "seq")


def load(path: Path, step: int | None) -> tuple[dict[str, np.ndarray], int | None]:
    """A read's arrays, from a file or from a run's reads at `step` (default: its latest)."""
    if path.is_file():
        return dict(np.load(path)), None
    steps = sorted(int(p.stem) for p in (path / "reads").glob("*.npz"))
    if not steps:
        raise FileNotFoundError(f"{path} has no reads/<step>.npz")
    at = steps[-1] if step is None else step
    return dict(np.load(path / "reads" / f"{at}.npz")), at


def common_step(a: Path, b: Path) -> int | None:
    """The latest step both runs read (None: either is a file). Both runs must have finished: a run culled or paused
    early would otherwise be compared at an earlier step than its schedule's end without a word (--step to choose)."""
    if a.is_file() or b.is_file():
        return None
    for run in (a, b):
        status = run / "status.json"
        if status.exists() and not json.loads(status.read_text())["done"]:
            raise ValueError(f"{run} has not finished its schedule: name the step to compare (--step)")
    steps = [{int(p.stem) for p in (r / "reads").glob("*.npz")} for r in (a, b)]
    both = steps[0] & steps[1]
    if not both:
        raise ValueError(f"{a} and {b} have no read at a common step")
    return max(both)


def aligned(a: dict, b: dict, key: str) -> tuple[np.ndarray, np.ndarray]:
    """Positions in a and in b of the queries (by the id array `key`) both read. One read may hold queries the
    other does not: a run under a hold-out (`casmi.aligned.holdout`) reads none of its molecules, so its arm's
    queries are the other's less those. Every other difference refuses."""
    a_in, b_in = np.isin(a[key], b[key]), np.isin(b[key], a[key])
    if not (a_in.all() or b_in.all()):
        raise ValueError(f"the two reads hold different queries ({key}): neither's are among the other's")
    ia = np.flatnonzero(a_in)
    order = np.argsort(b[key])
    return ia, order[np.searchsorted(b[key], a[key][ia], sorter=order)]


def bootstrap_se(d: np.ndarray, e180: np.ndarray, draws: int, seed: int = 0) -> dict[str, float]:
    """SEs of the e180, other and sel means of `d` (NaN: not read) by resampling queries within each part."""
    rng = np.random.default_rng(seed)
    parts = {"e180": d[e180 & np.isfinite(d)], "other": d[~e180 & np.isfinite(d)]}
    means = {k: x[rng.integers(len(x), size=(draws, len(x)))].mean(1) for k, x in parts.items()}
    means["sel"] = 0.5 * (means["e180"] + means["other"])
    return {k: float(m.std(ddof=1)) for k, m in means.items()}


LOWER_IS_BETTER = ("nll", "nll_formula")


def compare(x: np.ndarray, y: np.ndarray, e180: np.ndarray, draws: int = 0, lower_is_better: bool = False) -> dict[str, dict]:
    """A minus B of one per-query read, by part; the verdict ("gain", "loss", "unresolved" under 2 SE) is A's."""
    d = x - y  # NaN where either did not read the query
    both = np.isfinite(d)
    out = {}
    for part, mask in (("e180", e180), ("other", ~e180)):
        out[part] = verdict(mean_se(np.where(mask, d, np.nan))) | {
            "a": float(x[mask & both].mean()), "b": float(y[mask & both].mean())}
    out["sel"] = paired_sel(np.where(both, x, np.nan), np.where(both, y, np.nan), e180) | {
        "a": 0.5 * (out["e180"]["a"] + out["other"]["a"]), "b": 0.5 * (out["e180"]["b"] + out["other"]["b"])}
    for r in out.values():
        r["mde"] = POWER * r["se"]
        if lower_is_better and r["verdict"] != "unresolved":
            r["verdict"] = {"gain": "loss", "loss": "gain"}[r["verdict"]]
    if draws:
        for part, se in bootstrap_se(d, e180, draws).items():
            out[part]["se_boot"] = se
    return out


def paired(a: dict, b: dict, draws: int = 0) -> dict[str, dict[str, dict]]:
    """Every read the two hold in common, A minus B by part."""
    ia, ib = aligned(a, b, "qid")
    da, db = aligned(a, b, "dev_qid")
    out = {"queries": {"a": len(a["qid"]), "b": len(b["qid"]), "both": len(ia)}}
    for name in RANKED:
        for what in ("rr", "top1"):
            key = f"{name}_{what}"
            if key in a and key in b:
                out[key] = compare(a[key][ia], b[key][ib], a["e180"][ia], draws)
    a_ev, b_ev = a["nll_formula"] - a["nll"], b["nll_formula"] - b["nll"]
    for key, x, y in (("nll", a["nll"], b["nll"]), ("nll_formula", a["nll_formula"], b["nll_formula"]),
                      ("evidence", a_ev, b_ev)):
        out[key] = compare(x[da], y[db], a["dev_e180"][da], draws, key in LOWER_IS_BETTER)
    return out


def table(result: dict[str, dict[str, dict]]) -> str:
    n = result["queries"]
    lines = [f"S1 queries: A {n['a']}, B {n['b']}, both {n['both']} (every difference is over these)",
             f"{'read':<14}{'part':<7}{'A':>9}{'B':>9}{'A-B':>9}{'SE':>8}{'z':>7}{'MDE':>8}"]
    for key, parts in result.items():
        if key == "queries":
            continue
        for part, r in parts.items():
            boot = f"  (bootstrap SE {r['se_boot']:.4f})" if "se_boot" in r else ""
            lines.append(f"{key:<14}{part:<7}{r['a']:9.4f}{r['b']:9.4f}{r['mean']:+9.4f}{r['se']:8.4f}{r['z']:7.2f}"
                         f"{r['mde']:8.4f}{boot}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--step", type=int, help="the step both runs read (default: the latest common one)")
    ap.add_argument("--bootstrap", type=int, default=0, help="also estimate each SE from this many resamples")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    step = args.step if args.step is not None else common_step(args.a, args.b)
    (a, _), (b, _) = load(args.a, step), load(args.b, step)
    result = paired(a, b, args.bootstrap)
    print(json.dumps({"step": step, "paired": result}, indent=1) if args.json else f"step {step}, A {args.a}, B {args.b}\n"
          + table(result))


if __name__ == "__main__":
    main()
