"""Aggregate post-issue separability of held chances and multi-parent transfer."""

import argparse

import numpy as np

from casmi import usage
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import rel_completion_fit_contact_grade as grade

PIN = "de1ddfb7572e2b18a725f73d9fbe1870dd0d9fbad10296dd72cfd047dbacf584"
OTHER = "c4275abf3042da5cee0bf14eb17cb31b3cc74276d330c173032652792cacd45a"


def inspect():
    grade.checked(grade.issue.ROOT / "grade.json", PIN)
    d = grade.opened(OTHER)
    counts = []
    for f in range(1, 5):
        batch = grade.issue.inputs.load(grade.issue.INPUT, f)
        for half in (0, 1):
            _, rows = grade.issue.split(batch, half)
            counts.append(batch["contact"][rows].sum(1))
        del batch
    total = np.concatenate(counts)
    indexed, reached = d["indexed"], d["reached"]
    grade.require(np.array_equal(total > 0, reached), "different multiplicity")
    group = {
        "indexed": indexed,
        "natural-available": ~indexed & reached,
        "natural-empty": ~indexed & ~reached,
    }
    summary = {}
    for i, law in enumerate(grade.issue.law.LAWS):
        z = np.where(indexed[:, None], d["visible"][:, :, i], d["withdrawn"][:, :, i])
        prior = z[:, 0]
        reach = -np.logaddexp(0.0, -z[:, 1])
        summary[law] = dict(
            correlations={k: float(np.corrcoef(prior[v], reach[v])[0, 1]) for k, v in group.items()},
            means={k: [prior[v].mean(), reach[v].mean()] for k, v in group.items()},
            auc={
                k: [grade.auc(y[v], y[indexed]) for y in (prior, reach)]
                for k, v in group.items()
                if k != "indexed"
            },
        )
    studies = {}
    for k, keep in (("natural", ~indexed), ("synthetic", indexed)):
        part = {}
        for name, m in (("single", total == 1), ("multiple", total > 1)):
            v = d["credits"][(keep & m)[reached]]
            part[name] = dict(
                n=len(v),
                means={
                    law: x.tolist()
                    for law, x in zip(("joint", "transfer", *grade.issue.law.LAWS), v.mean(0), strict=True)
                },
                transfer_to_balanced_first=[
                    int(((v[:, 1, 0] == a) & (v[:, 4, 0] == b)).sum()) for a, b in ((0, 1), (1, 0))
                ],
            )
        studies[k] = part
    return dict(source=summary, parent=studies)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    with usage.Scope() as scope:
        result = inspect()
    doc = dict(
        source=PIN,
        reader=grammar.digest(grade.__file__),
        code=grammar.digest(__file__),
        result=result,
        usage=usage.process(),
        scope=scope.report(),
    )
    grammar.stamp(grade.issue.ROOT / "diagnostic.json", doc)
    print(result["source"]["balanced"], doc["usage"], doc["scope"])
