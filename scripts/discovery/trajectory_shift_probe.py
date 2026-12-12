"""Check how many abstract distant distinctions reach actual displacement inputs."""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.compile_cache import grant
from casmi.inverse import trajectory_shift as op
from casmi.inverse import trajectory_site
from scripts.discovery import trajectory_site_memory as source
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_trajectory_shift_20261212")
REFERENCE = "e3df9287ba7557c1dffe79c22569f5f30e556b834d903c9da74b3c3f631f1dfe"


def sensitivity(adj, valid):
    """Independent path energy relative to normalization by square root of degree."""
    n = (adj >= 0).sum(0).clip(1)
    power = reference = np.ones(len(valid))
    out = []

    def roll(x):
        return np.where(adj >= 0, x[adj], 0.0).sum(0) / n

    for _ in range(12):
        power = roll(power) / n
        reference = roll(reference)
        out.append(
            float(np.sqrt(power[valid].sum() / reference[valid].sum())) if reference[valid].sum() else None
        )
    return out


def check(panel, previous):
    graph = trajectory_site.Graph(panel.chemistry.bfloat16(), torch.from_numpy(panel.adj), None, None)
    long = op.transport(graph, 12)
    require(torch.equal(long[:, : 6 * 16], op.transport(graph, 6)), "different near prefix")
    digits = long.view(torch.int16).numpy()
    a, b = panel.pairs
    direct = source.intern(digits[:, :96])
    whole = source.intern(digits)
    near = (direct[a] != direct[b]) | (direct[a ^ 1] != direct[b ^ 1])
    split = (whole[a] != whole[b]) | (whole[a ^ 1] != whole[b ^ 1])
    require(
        (~near | split).all() and not near[panel.levels > 6].any() and not split[panel.levels > 12].any(),
        "displacement breaks exact neighborhood equivalence",
    )
    report = {}
    for m, label in enumerate(("direct", "ring")):
        for scope, mask in (
            ("all", panel.levels >= 0),
            ("supported", panel.supported),
            ("heavy_close", panel.supported & panel.close),
        ):
            group = (panel.kind[a] == m) & mask
            key = scope + "_" + label
            expected = previous["like"]["pairs"][key]
            cells = {}
            for low, high in ((0, 2), (3, 4), (5, 6), (7, 12), (13, 13)):
                sel = group & (panel.levels >= low) & (panel.levels <= high)
                require(sel.sum() == expected.get(str(low), {}).get("n", 0), "different pair block")
                values = sel & split
                cells[str(low)] = dict(
                    total=int(sel.sum()),
                    short=int((sel & near).sum()),
                    long=int(values.sum()),
                    owners=int(len(np.unique(panel.owner[values]))),
                )
            report[key] = cells
    return dict(cells=report, amplitude=sensitivity(panel.adj, panel.kind != 2))


def main():
    path = ROOT / "probe.json"
    require(not path.exists() and digest(source.OUT) == REFERENCE, "incorrect alias witness")
    original = json.loads(source.OUT.read_text())
    require(
        original["fit"] == source.FIT
        and original["issue"] == source.PIN
        and original["code"] == digest(source.__file__),
        "different alias lineage",
    )
    torch.set_num_threads(min(2, grant()))
    with usage.Scope() as scope:
        start = perf_counter()
        scores, menus, _ = source.raw.prices(
            source.raw.event.trial("cooperative_cleavage_issue"), source.FIT, source.PIN
        )
        report = dict(audit=REFERENCE, source=digest(__file__), operator=digest(op.__file__), roles={})
        for role, price in scores.items():
            z = price["products"]["like"]
            previous = original["roles"][role]
            require(sha(z) == previous["scores"], "different leader")
            panel = source.batch(role, menus[role]["products"], z)
            report["roles"][role] = check(panel, previous)
            del panel
    report.update(elapsed=perf_counter() - start, usage=usage.process(), scope=scope.report())
    ROOT.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(json.dumps(report, allow_nan=False, indent=2) + "\n")
    path.chmod(0o444)
    print(digest(path), report["usage"], report["scope"], flush=True)


if __name__ == "__main__":
    main()
