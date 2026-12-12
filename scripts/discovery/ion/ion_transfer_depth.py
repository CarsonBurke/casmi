"""Score-free eligibility for deeper frozen challengers. A capacity bound, no trained scores."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.discovery import ion_transfer as audit
from scripts.discovery import ion_transfer_ancestry as ancestry
from scripts.discovery import ion_transfer_policy as policy
from scripts.discovery import sibling
from scripts.discovery.ion_transfer_sources import checked_source
from scripts.v33.blind_split import _sha

AUDIT_SHA = "9ef314da24b1d61209bfa9c6de631d36769c36d2bdb13ada711d6625ffc8ffc1"
OUT = audit.ROOT / "depth.json"


def deeper(start, formula, generated, score, keys, leaders):
    """Hold each nominated champion fixed and enumerate all rivals, including the second."""
    groups = {(i, formula[j], generated[j]): j for i, j, _ in leaders}
    require(len(groups) == len(leaders), "repeated champion group")
    pairs = []
    depth = []
    for i, (a, b) in enumerate(zip(start, np.r_[start[1:], len(score)], strict=True)):
        count = {}
        for j in a + np.lexsort((keys[a:b], -score[a:b])):
            group = (i, formula[j], generated[j])
            if group not in groups:
                continue
            first = groups[group]
            count[group] = count.get(group, 0) + 1
            if count[group] == 1:
                require(first == j, "wrong incumbent")
                continue
            pairs.append((i, first, j))
            depth.append(count[group])
    pairs = np.array(pairs, np.int64).reshape(-1, 3)
    depth = np.array(depth, np.int64)
    require(np.array_equal(pairs[depth == 2], leaders), "wrong top-two projection")
    return pairs, depth


def measure():
    old = json.loads(checked(audit.AUDIT, AUDIT_SHA).read_bytes())
    for name, sha in old["sources"].items():
        checked_source(sibling(name), sha)
    panel, rows, issued, menu, score, leaders, truth, weight, detail = policy.direct()
    duels, rank = deeper(
        menu.start,
        rows["formula"].to_numpy(),
        rows["generated"].to_numpy(),
        score,
        rows["mk"].to_numpy(),
        leaders,
    )
    data = ancestry.measure(panel, rows, issued, duels)
    gates = audit.gates(data, duels, policy.supported_pairs(score, duels))
    debit, optimum, _ = policy.oracle(menu, truth, rows, score, leaders, detail)
    idx, first, challenger = duels.T
    valid = np.ones(len(rank), bool)
    positive = truth[challenger] & (optimum[idx] > 0)
    require(
        np.array_equal(np.sort(idx[positive]), np.flatnonzero(optimum > 0)),
        "missing or repeated reachable truth",
    )
    generated = rows["generated"].to_numpy()[first]
    masked = panel["masked_c3"].to_numpy()[idx]
    bounds = {
        "second": rank == 2,
        "third": rank == 3,
        "fourth_fifth": (rank >= 4) & (rank <= 5),
        "six_to_ten": (rank >= 6) & (rank <= 10),
        "eleven_to_25": (rank >= 11) & (rank <= 25),
        "deeper": rank > 25,
    }

    def row(m):
        reach = idx[positive & m]
        return {
            "pairs": int(m.sum()),
            "queries": int(len(np.unique(idx[m]))),
            "corrections": int(len(reach)),
            "oracle": float(weight[reach] @ optimum[reach]),
            "debit": float(weight[reach] @ debit[reach]),
        }

    def detail(m):
        return {k: row(v & m) for k, v in bounds.items()}

    stages = {"all": row(valid)}
    baseline = detail(valid)
    for name, condition in gates.items():
        valid &= condition
        cell = stages[name] = row(valid)
        anchor = row(valid & (rank == 2))
        ref = old["report"]["steps"][name]
        require(
            anchor["pairs"] == ref["duels"]
            and anchor["queries"] == ref["queries"]
            and abs(anchor["oracle"] - ref["oracle"]) < 1e-12,
            f"second place support moved at {name}",
        )
        require(cell["oracle"] >= anchor["oracle"] - 1e-12, "nested gate violated")
    return {
        "support": AUDIT_SHA,
        "source": _sha(Path(__file__)),
        "steps": stages,
        "unrestricted": baseline,
        "strict": detail(valid),
        "strict_member": row(valid & ~masked),
        "strict_masked": row(valid & masked),
        "strict_catalogue": row(valid & ~generated),
        "strict_generated": row(valid & generated),
    }


if __name__ == "__main__":
    require(not OUT.exists(), "receipt already issued")
    with Scope() as usage:
        out = measure()
    receipt = dict(report=out, process=process(), scope=usage.report(), allow_promotion=False)
    with OUT.open("x") as f:
        f.write(json.dumps(receipt, allow_nan=False, indent=2) + "\n")
    print(_sha(OUT), receipt)
