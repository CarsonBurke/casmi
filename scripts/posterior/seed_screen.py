"""Initialize uncertainty for future graded comparisons from all verified posterior tapes."""

from pathlib import Path

import numpy as np
from scipy.stats import norm

from casmi.eval import cumulative
from casmi.eval.replay import require, roster
from casmi.usage import process
from scripts.posterior import leaderboard as board
from scripts.posterior.selection import ROOT


def seed(data: Path):
    require(not board._census(ROOT), "unfinished posterior fits")
    ledger, judge, groups, cells, v32, _ = board._panel(data, ROOT)
    runs, choices, aliases = board._tapes(ROOT, ledger, judge, cells)
    require(
        len(choices) == 40 and len(aliases) == 41 and all(v["report_sha256"] for v in runs.values()),
        "incomplete historical menu",
    )
    panel, _ = roster(data)
    member = cells["v13_C1C2"]
    keep = member | cells["c3"]
    design = cumulative.Design.build(panel["uid"].to_numpy()[keep].tolist(), groups, member[keep])
    out = {}
    control, clear = choices[board.CONTROL]
    for name, (a, b) in choices.items():
        out[name + " vs v32"] = (a - v32)[keep]
        if name != board.CONTROL:
            out[name + " vs source"] = (a - control)[keep]
            out[name + " vs source cleared"] = (b - clear)[keep]
    rows, maxima = design.measure(out)
    payload = cumulative.encode(
        dict(
            roster=design.roster,
            families=design.families.tolist(),
            member=design.member.tolist(),
            rows=rows,
            maxima=maxima.round(10).tolist(),
        )
    )
    sha = cumulative.digest(payload)
    root = data / cumulative.ROOT
    root.mkdir(exist_ok=True)
    path = root / cumulative.PREFIX
    if path.exists():
        require(path.read_bytes() == payload, "existing seed differs")
    else:
        require(sha == cumulative.PREFIX_SHA, "unexpected initialization")
        with path.open("xb") as f:
            f.write(payload)
        cumulative.initialize(root / "history.sqlite", maxima.round(10))
    cumulative.history(data)
    z = np.array([abs(v["delta"]) / v["se"] if v["se"] else 0 for v in rows.values()])
    q = np.quantile(maxima, 0.95)
    print(
        dict(
            path=str(path),
            sha=sha,
            size=len(payload),
            contrasts=len(z),
            pointwise=int((z > norm.ppf(0.975)).sum()),
            simultaneous=int((z > q).sum()),
            critical95=float(q),
            bonferroni=float(norm.ppf(1 - 0.025 / len(z))),
            usage=process(),
        )
    )


if __name__ == "__main__":
    seed(Path("data"))
