"""What a scorer loses when its query spectra are recorded with fewer weak peaks: per degraded build
(`casmi.omni.evaluate degrade`) and network, the per-query RR under the degraded spectra minus under the source
build's own, paired on identical rows, with a 90% query bootstrap; and omni's loss minus kin2's (whether omni is
the more fragile). W1 is read on its same-formula rows (`casmi.omni.evaluate.same_formula`'s per-query RR@25), a
series panel's shortlist on its truth formula's rows (`casmi.omni.panelread`, the formula scope).

    python scripts/omni/degrade_read.py --source data/e2s/omni/enveda-s1 --panel data/bench/enveda-series/input-v1 \
        --degraded data/e2s/omni/deg/enveda-s1-f01 ... --name omni-kin2 --name kin2 --out REPORT.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.e2s import evaluate as e2s
from casmi.omni import evaluate as ev
from casmi.omni import panelread as pr


def w1_rr(build: Path, scores: Path, name: str) -> pl.DataFrame:
    """(qid, rr): W1's same-formula per-query RR@25 of `scores`/<name>.parquet on `build`'s rows."""
    t = pl.read_parquet(build / "table.parquet")
    rows = t.select(*ev.KEYS, "formula", "is_true", *e2s.REFERENCES["W1"])
    s = e2s.read_scores(scores / f"{name}.parquet").select(*ev.KEYS, "score")
    return ev.per_query(e2s.attach(rows, s).with_columns(e2s.last("score")), "score").select("qid", "rr")


def panel_rr(build: Path, panel: Path, scores: Path, name: str) -> pl.DataFrame:
    """(qid, rr): a series panel's per-query RR on its truth formula's rows (`scores` is `build`'s own)."""
    assert scores == build / "scores"
    t, _ = pr.rows(build, panel, Path("/nonexistent"), [name])
    t = t.filter("in_formula")
    rr = pr.per_query(t, t[name].to_numpy())
    return pl.DataFrame({"qid": t["qid"].unique(maintain_order=True), "rr": rr})


def paired(d: np.ndarray, rng: np.random.Generator, draws: int = 2000) -> dict:
    d = d[np.isfinite(d)]
    boot = d[rng.integers(0, len(d), (draws, len(d)))].mean(1)
    return {"n": int(len(d)), "diff": float(d.mean()), "ci90": [float(np.quantile(boot, .05)), float(np.quantile(boot, .95))],
            "changed": int((np.abs(d) > 1e-9).sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--panel", type=Path, help="a series panel's input directory (default: W1's same-formula rows)")
    ap.add_argument("--degraded", type=Path, action="append", required=True)
    ap.add_argument("--name", action="append", required=True, help="networks; the first is paired against the rest")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    read = (lambda b, s, n: panel_rr(b, args.panel, s, n)) if args.panel else w1_rr
    base = {n: read(args.source, args.source / "scores", n) for n in args.name}
    rng = np.random.default_rng(0)
    result = {"source": str(args.source), "rows": "panel truth formula" if args.panel else "W1 same formula",
              "base": {n: float(np.nanmean(b["rr"].to_numpy())) for n, b in base.items()}, "degraded": {}}
    for deg in args.degraded:
        spec = json.loads((deg / "build.json").read_text())["degraded"]
        out = {"floor": spec["floor"], "cap": spec["cap"], "peaks_read": spec["peaks_read"], "rr": {}, "loss": {}}
        loss = {}
        for n in args.name:
            j = read(deg, deg / "scores", n).join(base[n].rename({"rr": "base"}), on="qid", validate="1:1")
            loss[n] = j.sort("qid")
            out["rr"][n] = float(np.nanmean(j["rr"].to_numpy()))
            out["loss"][n] = paired((j["rr"] - j["base"]).to_numpy(), rng)
        a = args.name[0]
        for n in args.name[1:]:
            j = loss[a].join(loss[n], on="qid", suffix="_r")
            out["loss"][f"{a} - {n}"] = paired(((j["rr"] - j["base"]) - (j["rr_r"] - j["base_r"])).to_numpy(), rng)
        result["degraded"][deg.name] = out
        cells = "  ".join(f"{k} {v['diff']:+.4f} [{v['ci90'][0]:+.4f}, {v['ci90'][1]:+.4f}]" for k, v in out["loss"].items())
        print(f"{deg.name:18s} peaks {spec['peaks_read']['before']:.0f}->{spec['peaks_read']['after']:.0f}  {cells}")
    args.out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
