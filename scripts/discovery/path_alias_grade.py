"""Compare the signed path reader and smooth single-cut decisions on fixed aliases.

Use a path-reader grade.json digest, after the registered primary comparisons.
No fitting or further choices of offers, cuts, peaks or model coefficients.
"""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import usage
from scripts.discovery import event_grade as grade
from scripts.discovery import ion_hazard_issue, path_alias, path_reader_issue
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

HAZARD = {
    "receiver": "e9b03df1ccfefe14e0a8718d3bdcad0f4dfde9e6336e3f52c0bb5412f9d34b10",
    "historical": "8175b617e6bb7cbac0ddfd61329dd0ab98a8857c362f5855b8eb080178b269d2",
}
SIGNATURE = {
    "receiver": "095f14c27a1b8fce4f850d45f400ea6190010de3ee0c938c66e2bba67af443fd",
    "historical": "12992b8d8cb8a357948479ff7d75b36a687e41e2aba7c31f6b3b34f5618c38ba",
}
PAIRS = (
    ("coupled", "environment"),
    ("coupled_joint", "environment_joint"),
    ("coupled", "paired"),
    ("coupled_joint", "paired_joint"),
    ("coupled", "no_ring"),
    ("coupled", "no_chain"),
    ("coupled", "no_pairs"),
    ("coupled", "independent"),
)


def reopen(trial, role, pin, ref):
    name = grade.trial_name(trial.__name__.split(".")[-1])
    path = grade.ROOT / name / role / "grade.json"
    doc = json.loads(grade.old.rel_issue._read(path, pin, 8 << 20))
    require(
        doc["trial"] == trial.__name__
        and doc["role"] == role
        and doc["schema"] == "casmi.discovery.event-grade.v1"
        and doc["evaluator"] == data.digest(grade.__file__)
        and doc["reference"] == grade.alias.PINS[role]
        and all(doc[k] == ref[k] for k in ("target", "family", "menu", "offsets"))
        and all(
            doc["sources"][m.__name__] == data.digest(m.__file__)
            for m in (trial, trial.TRAIN, grade.context, grade.event_issue, grade.stats, grade.live)
        )
        and doc["allow_promotion"] is False,
        "changed primary grade",
    )
    tape = trial.load(doc["issue"], doc["fit"], role)
    require(tape.menu == doc["menu"] and tape.sha256 == doc["issue"], "changed decisions")
    return doc, tape


def groups(panel):
    """Partition exact K1 and same-coverage witnesses by genuinely additional support."""
    for name, group in panel.groups.items():
        if name in ("same", "exact"):
            yield name, group
            for key in ("ring_only", "chain_only", "typed_only", "truth_only", "rival_only", "both"):
                yield f"{name}_{key}", group & panel.criteria[key]
        if name not in ("exact_more", "exact_equal", "exact_fewer"):
            for key in ("split", "equal"):
                yield f"{name}_{key}", group & panel.criteria[key]


def changes(metrics, panel, pairs):
    """Match a rescued or displaced answer to the actual wrong top choice, once per owner."""
    n, width = len(panel.target), panel.width
    row, slot = np.divmod(panel.right, width)
    require(
        len(np.unique(panel.right)) == len(row)
        and np.all((row >= 0) & (row < n))
        and np.array_equal(panel.left, row * width + panel.target[row])
        and (panel.target[row] < width).all()
        and (slot != panel.target[row]).all()
        and np.all((metrics.first >= 0) & (metrics.first < width)),
        "invalid physical rivals",
    )
    # Only the sparse list of same-coverage rivals requires a membership check.
    leaders = metrics.first[row] == slot[:, None]
    right = metrics.first == panel.target[:, None]
    out = {}
    for new, old in pairs:
        i, j = metrics.names.index(new), metrics.names.index(old)
        up = right[:, i] & ~right[:, j]
        down = right[:, j] & ~right[:, i]
        gain, loss = up[row] & leaders[:, j], down[row] & leaders[:, i]
        out[f"{new} - {old}"] = {
            "all": [int(up.sum()), int(down.sum())],
            **{k: [int((v & gain).sum()), int((v & loss).sum())] for k, v in groups(panel)},
        }
    return out


def compare(p, panel, tape, documents):
    require(
        np.array_equal(panel.target, p.target) and panel.width == p.native.shape[1],
        "different decision axis",
    )
    all_owners = p.masks["all"]
    total = grade.cell(p.metrics, p.family, all_owners, PAIRS, p.draws, primary=True)
    full = grade.live.report(p.family, p.masks, p.rr, PAIRS, all_owners) if hasattr(p, "rr") else None
    prices = dict(zip(p.metrics.names, (*tape.logits, p.native), strict=True))
    rivals = {
        k: grade.comparisons(
            prices,
            p.family,
            panel.left[v],
            panel.right[v],
            PAIRS,
            p.draws if k in ("same_split", "exact_split", "exact_equal") else 0,
        )
        for k, v in groups(panel)
        if v.any()
    }
    turnover = changes(p.metrics, panel, PAIRS)
    for doc in documents:
        for name in prices.keys() & set(doc["arms"]):
            require(
                abs(total["scores"][name]["rr25"] - doc["cells"]["all"]["scores"][name]["rr25"]) < 1e-12
                and all(
                    abs(rivals[k]["scores"][name]["pair_auc"] - doc["rivals"][k]["scores"][name]["pair_auc"])
                    < 1e-12
                    for k in ("same", "exact")
                ),
                "changed reference",
            )
            if full is not None:
                require(
                    abs(full["scores"]["exact"][name] - doc["full"]["scores"]["exact"][name]) < 1e-12,
                    "changed mixed reference",
                )
        for k in turnover.keys() & doc["turnover"].keys():
            expected = doc["turnover"][k]
            for label, suffix in (("all", ""), ("same", "_same"), ("exact", "_exact")):
                require(
                    turnover[k][label] == [expected["rescued" + suffix], expected["lost" + suffix]],
                    "changed lead turnover",
                )
    return dict(total=total, full=full, rivals=rivals, turnover=turnover)


def run(role, pin):
    ref = grade.context.reference(role)
    path, first = reopen(path_reader_issue, role, pin, ref)
    hazard, second = reopen(ion_hazard_issue, role, HAZARD[role], ref)
    old = grade.cleavage_issue.load(ref["issue"], ref["fit"], role)
    require(old.menu == ref["menu"] and old.sha256 == ref["issue"], "wrong baseline")
    names = tuple(dict.fromkeys(k for pair in PAIRS for k in pair))
    scores = {}
    for tape in (first, second, old):
        require(not set(scores) & set(tape.arms), "ambiguous arm")
        scores.update(zip(tape.arms, zip(tape.logits, tape.miss, strict=True), strict=True))
    merged = SimpleNamespace(
        arms=names,
        logits=np.stack([scores[k][0] for k in names]),
        miss=np.stack([scores[k][1] for k in names]),
    )
    del scores, first, second, old, tape
    panel = path_alias.load(role)
    require(
        panel.audit["signature"] == SIGNATURE[role] and panel.menu == ref["menu"],
        "different physical split",
    )
    p = grade.population(role, merged, ref)
    require(data.sha(p.family) == ref["family"], "different families")
    return compare(p, panel, merged, (path, hazard))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=grade.ROLE)
    parser.add_argument("grade", help="SHA256 of the original path-reader grade")
    args = parser.parse_args()
    with usage.Scope() as scope, threadpool_limits(limits=1):
        result = run(args.role, args.grade)
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))
    print(usage.process(), scope.report())
