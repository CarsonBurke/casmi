"""Administrative projection. Supply no query structures, keys, identity slots or ports."""

from pathlib import Path

import numpy as np

from casmi import usage
from scripts.discovery import catalogue_replay, panel_nested, panel_targets
from scripts.discovery import inverse_writer as parent
from scripts.discovery.frontier_real import require

ROOT = Path("data/tmp/discovery_inverse_writer_absent_20261211")


def main():
    with usage.Scope() as scope:
        plan = panel_nested.Plan()
        targets = panel_targets.load()
        fit = targets.teacher(plan, (0,))
        bank = catalogue_replay.load()
        answers = catalogue_replay.answers(bank)
        q = answers < 0
        ix = targets.indices(bank.owners[q])
        require(
            plan.sha256 == parent.protocol.PLAN
            and len(ix) == 446
            and len(fit) == 70902
            and (targets.fold[ix] == 0).all()
            and not np.intersect1d(targets.family[fit], targets.family[ix]).size
            and not np.intersect1d(targets.keys[fit], targets.keys[ix]).size,
            "role mismatch",
        )
        ROOT.mkdir()
        path = ROOT / "role.npz"
        with path.open("xb") as f:
            np.savez(
                f,
                rows=targets.rows[fit],
                owners=targets.owners[ix],
                formula=bank.formula[bank.group[q]].astype(np.int32),
            )
        meta = dict(
            planner=plan.sha256,
            teacher=[0],
            targets=targets.sha256,
            code=parent.digest(__file__),
            role=parent.digest(path),
            witness=catalogue_replay.ANSWER_SHA,
            owners=parent.sha(targets.owners[ix]),
            rows=parent.sha(targets.rows[fit]),
            families=len(np.unique(targets.family[ix])),
            allow_promotion=False,
        )
    meta.update(process=usage.process(), scope=scope.report())
    print(meta)
    parent.stamp(ROOT / "role.json", meta)


if __name__ == "__main__":
    main()
