"""Cross-check historical development chemistry against the fixed Arm A training run.

This never loads scores or drops overlapped rows. A zero intersection does not
exclude earlier adaptive selection, unknown aliases or upstream exposure.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require, roster
from casmi.oof_folds import resolve_ik14_to_skel
from casmi.usage import process
from scripts.v33.blind_split import _bags, _sha, _source
from scripts.v33.verify_blind_split import ARM_A_SHA256, TRAIN


def exposures(keys: dict[str, set[str]], positives: set[str], forward: set[str], rivals: set[str]) -> dict:
    known = sorted(positives | forward)
    panel = sorted(set.union(*keys.values()))
    a, b = resolve_ik14_to_skel([np.asarray(a, dtype="S14") for a in (known, panel)])
    skels = dict(zip(panel, b.tolist(), strict=True))
    trained = set(map(int, a)) - {0}
    forward_skel = {int(i) for key, i in zip(known, a, strict=True) if key in forward and i}
    rank_skel = {int(i) for key, i in zip(known, a, strict=True) if key in positives and i}
    by_key = {}
    for key, k in keys.items():
        family = {skels[x] for x in k} - {0}
        by_key[key] = {
            "ranker_positive": not k.isdisjoint(positives),
            "forward_positive": not k.isdisjoint(forward),
            "train_candidate": not k.isdisjoint(rivals),
            "candidate_only": not k.isdisjoint(rivals) and k.isdisjoint(positives) and k.isdisjoint(forward),
            "shared_forward_skeleton": not family.isdisjoint(forward_skel),
            "shared_ranker_skeleton": not family.isdisjoint(rank_skel),
            "shared_positive_skeleton": not family.isdisjoint(trained),
            "unresolved_skeleton": not family,
        }
    return by_key


def summary(rows: list[dict[str, bool]]):
    return {name: sum(row[name] for row in rows) for name in rows[0]}


def audit() -> dict:
    root = Path("data")
    path = root / "tmp/v33_blind_20261211/manifest.json"
    require(_sha(path) == ARM_A_SHA256, "unregistered split")
    registry = json.loads(path.read_text())["inputs_sha256"]
    inputs = {}
    val, train, forward, _ = _source(inputs)
    cohort, _ = roster(root)
    panel = pl.read_parquet(
        root / "tmp/reach_vs_order_20261211/panel.parquet", columns=["uid", "truth_key", "truth_ik14"]
    ).sort("uid")
    require(
        cohort["uid"].equals(panel["uid"]) and cohort["truth_key"].equals(panel["truth_key"]), "changed panel"
    )
    keys = {}
    for key, alias in panel.select("truth_key", "truth_ik14").iter_rows():
        keys.setdefault(key, {key}).add(alias)
    positive, rivals = set(), set()
    n = 0
    panel_ids = set.union(*keys.values())
    for i, bag, meta in _bags(TRAIN, inputs, 1, train):
        n += 1
        positive.update(train[i].aliases)
        rivals.update(panel_ids.intersection(meta["metric_keys"]))
        rivals.update(panel_ids.intersection(bag["cand_ik14"]))
    require(
        n == 5355 and len(keys) == 954 and all(registry.get(k) == v for k, v in inputs.items()),
        "different training population",
    )
    roles = json.loads(path.read_bytes())["roles"]
    confirm = {str(i): set(owner.aliases) for i, owner in val.items() if roles[str(i)].startswith("confirm:")}
    require(len(confirm) == 992, "different confirmation cohort")
    both = exposures(keys | confirm, positive, forward, rivals)
    confirmed = summary([both[k] for k in confirm])
    for metric in ("train_candidate", "candidate_only"):
        del confirmed[metric]  # prior ranker candidate audit is restricted to panel keys here
    masks = {name: sorted(k for k in keys if both[k][name]) for name in next(iter(both.values()))}
    return dict(
        masks=masks,
        confirm_identity_only=confirmed,
        split=ARM_A_SHA256,
        n_fit=n,
        n_keys=len(keys),
        scope="Declared aliases on archived slates. Upstream retrieval, acquisitions and selection unverified.",
        counts=summary([both[k] for k in keys]),
        usage=process(),
    )


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
