from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from casmi.e2s.kread import mean_se, paired_sel, verdict

POWER = 2.80
RANKED = ("own", "pmi", "prior", "board", "seq")


def load(path: Path, step: int | None) -> tuple[dict[str, np.ndarray], int | None]:
    if path.is_file():
        return dict(np.load(path)), None
    steps = sorted(int(p.stem) for p in (path / "reads").glob("*.npz"))
    if not steps:
        raise FileNotFoundError(f"{path} has no reads/<step>.npz")
    at = steps[-1] if step is None else step
    return dict(np.load(path / "reads" / f"{at}.npz")), at


def common_step(a: Path, b: Path) -> int | None:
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
    a_in, b_in = np.isin(a[key], b[key]), np.isin(b[key], a[key])
    if not (a_in.all() or b_in.all()):
        raise ValueError(f"the two reads hold different queries ({key}): neither's are among the other's")
    ia = np.flatnonzero(a_in)
    order = np.argsort(b[key])
    return ia, order[np.searchsorted(b[key], a[key][ia], sorter=order)]


def bootstrap_se(d: np.ndarray, e180: np.ndarray, draws: int, seed: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    parts = {"e180": d[e180 & np.isfinite(d)], "other": d[~e180 & np.isfinite(d)]}
    means = {k: x[rng.integers(len(x), size=(draws, len(x)))].mean(1) for k, x in parts.items()}
    means["sel"] = 0.5 * (means["e180"] + means["other"])
    return {k: float(m.std(ddof=1)) for k, m in means.items()}


LOWER_IS_BETTER = ("nll", "nll_formula")


def compare(x: np.ndarray, y: np.ndarray, e180: np.ndarray, draws: int = 0, lower_is_better: bool = False) -> dict[str, dict]:
    d = x - y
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
    ap = argparse.ArgumentParser()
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
