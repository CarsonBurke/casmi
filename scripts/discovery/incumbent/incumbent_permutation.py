"""Distinguish query-specific information from a marginal shift in channel odds."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from casmi.eval.replay import paired, require, roster
from casmi.eval.screen import PINS
from casmi.eval.transfer import checked
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery import arbitrate as arb
from scripts.discovery.arbitrate_sensitivity import PRIMARY
from scripts.discovery.incumbent_terms import ARMS, terms
from scripts.discovery.incumbent_transfer import K, modern, rr25
from scripts.posterior.domains import _design

PREVIOUS = "656b11206b556f25ad247410855e7cca3b214a05292c6f03d1bbd7fe6d583cf8"
PAIRS = [(name.split("_no_")[0], name) for name in ARMS if "_no_" in name]


@dataclass(frozen=True)
class RankResponse:
    """Scores are a step function of log channel odds. At most K jumps affect RR@K."""

    floor: float
    threshold: np.ndarray
    jump: np.ndarray
    first: np.ndarray
    generated: bool

    def mean(self, values):
        """Uniform expectation over a sorted empirical distribution of log odds."""
        if not len(self.threshold):
            return self.floor
        before = np.searchsorted(values, self.threshold, side="left")
        after = np.searchsorted(values, self.threshold, side="right")
        # Equal scores retain the recipient's original relative order.
        wins = (
            len(values) - np.where(self.first, before, after)
            if self.generated
            else np.where(self.first, after, before)
        )
        return self.floor + float(wins @ self.jump) / len(values)


def response(proposal, truth):
    keys, scores, db = proposal
    generated = np.array([k not in db for k in keys])
    frozen = RankResponse(rr25(keys, truth), np.array([]), np.array([]), np.array([], bool), False)
    if truth not in keys or generated.all() or not generated.any():
        return frozen
    i = keys.index(truth)
    h = generated[i]
    best = 1 + np.count_nonzero(generated[:i] == h)
    if best > K:
        return frozen
    # Crossing opponent j improves the rank from best+j+1 to best+j (j begins at zero).
    opp = np.flatnonzero(generated != h)[: K - best + 1]
    rank = best + np.arange(len(opp))
    jump = 1 / rank - np.where(rank < K, 1 / (rank + 1), 0.0)
    worst = best + len(opp)
    offset = np.logaddexp.reduce(scores[generated][:K]) - np.logaddexp.reduce(scores[~generated][:K])
    threshold = offset + (scores[opp] - scores[i]) * (1 if h else -1)
    return RankResponse(1 / worst if worst <= K else 0.0, threshold, jump, i < opp, h)


def controls(odds, generated_first):
    """The two nulls retain the distribution of each group's realized scalar increment."""
    active = np.array([item is not None for item in odds])
    pools = {}
    for full, removed in PAIRS:
        diff = np.array([item[full] - item[removed] if item is not None else 0.0 for item in odds])
        pools[removed] = {
            None: np.sort(diff[active]),
            False: np.sort(diff[active & ~generated_first]),
            True: np.sort(diff[active & generated_first]),
        }
    return pools


def compare(proposals, odds, truth, families, cells, previous):
    generated_first = np.array([keys[0] not in db for keys, _, db in proposals])
    pools = controls(odds, generated_first)
    rr = {name: [] for name in ARMS}
    contrasts = []
    for full, removed in PAIRS:
        for prefix in ("unconditional", "conditioned"):
            name = f"{prefix}_{removed}"
            rr[name] = []
            contrasts.append((full, name))
    for slate, values, y, gen in zip(proposals, odds, truth, generated_first, strict=True):
        if values is None:
            unchanged = rr25(slate[0], y)
            for scores in rr.values():
                scores.append(unchanged)
            continue
        f = response(slate, y)
        for name in ARMS:
            rr[name].append(f.mean(np.array([values[name]])))
        for _, removed in PAIRS:
            for prefix, group in (("unconditional", None), ("conditioned", gen)):
                rr[f"{prefix}_{removed}"].append(f.mean(values[removed] + pools[removed][group]))
    results = paired(
        families, cells, {name: np.clip(x, 0.0, 1.0) for name, x in rr.items()}, contrasts, draws=8192
    )
    for cell in cells:
        for name in ARMS:
            require(
                abs(results["scores"][cell][name] - previous["scores"][cell][name]) < 1.0e-12,
                "wrong rank thresholds",
            )
    results["strata"] = {
        "generated_first": len(pools[PAIRS[0][1]][True]),
        "member_first": len(pools[PAIRS[0][1]][False]),
    }
    return results


def run():
    previous = json.loads(checked(arb.ROOT / "incumbent_terms.json", PREVIOUS).read_bytes())
    primary = json.loads(checked(arb.ROOT / "arbiter.json", PRIMARY).read_bytes())
    checked(Path(arb.__file__), primary["program"]["sha256"])
    panel, masks = roster(arb.DATA)
    frame, qids = _design(arb.DATA, panel, masks)
    exact = masks["v13_C1C2"] | masks["c3"]
    ids = panel["uid"].filter(exact)
    families = frame[qids]["family"].to_numpy()
    path = arb.DATA / "tmp/v32_full_run_20261211/slates/eval_1012_v13cond/panel_meta.json"
    meta = json.loads(checked(path, PINS["panel_meta"]).read_bytes())
    folds = np.array([meta["uid_to_fold"][u] for u in ids])
    require(len(ids) == 845 and len(set(families)) == 581, "changed population")
    proposals = modern(ids, folds, primary)["global"]
    cells = {k: masks[k][exact] for k in ("v13_C1C2", "c3", "v13_C1", "v13_C2", "v13_C3", "pub", "e180")}
    report = dict(program=file_digest(Path(__file__)), previous=PREVIOUS, allow_promotion=False)
    for variant, odds, _ in terms(qids):
        report[variant] = compare(
            proposals, odds, panel["truth_key"].filter(exact), families, cells, previous[variant]
        )
    report["usage"] = process()
    return report


if __name__ == "__main__":
    result = run()
    with (arb.ROOT / "incumbent_permutation.json").open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
    for name, c in result["v13_raw_window"]["contrasts"].items():
        print(name, round(c["exact"]["delta"], 5))
    print(result["usage"])
