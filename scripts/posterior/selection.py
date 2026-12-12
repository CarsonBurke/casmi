"""Stress replay of the already observed posterior search, conditional on its menu.

Run python -m scripts.posterior.selection from the checkout under cpujob.
Only the selector is cross-fitted. All score files and held-out identities are
fixed by the protocol, and no anchors participate in selection.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import Judge, require, roster
from casmi.eval.screen import ANCHOR_SHA, anchors
from casmi.eval.transfer import checked
from casmi.usage import process
from scripts.posterior.prepare import CANON, INPUTS, SPLIT, TEST, digest
from scripts.posterior.protocol import STUDIES, TENSORS, bind_slots, verify_inputs, verify_run

ROOT = Path("data/tmp/rival_attention_20261211/canonical")
RELEASES = {
    "fit": ("factorial", "2d419960563a33c5c3fa9ea5236fc6d5a679192b0ff3c87179a0f8c9252af976"),
    "shift": ("shift", "911c0a525708d10d35b7333cc81bbcf43d0bde6522630e0f51ed64c4fb23d568"),
}
PREP = "a1c863e5b843dcc473bcf2419a7a1578886017adf6e4fbb24ddb7ee82e710cff"
CONTROL = "source_open"
DRAWS = 16384
MEMBER = "v13_C1C2"
MASKED = "c3"


def _inputs(data: Path, root: Path):
    """Rebind the original slot ledger and rescore from the releases, independent of both reports."""
    _, receipt = verify_inputs(root)
    require(receipt == PREP, "different canonical release")
    for name, sha in TENSORS.items():
        checked(root / name, sha)
    panel, cells = roster(data)
    path = f"{SPLIT}/{TEST}/panel_meta.json"
    meta = json.loads(checked(data / "tmp" / path, INPUTS[path]).read_bytes())
    folds = np.array([meta["uid_to_fold"][uid] for uid in panel["uid"]])
    raw = (
        pl.read_parquet(
            checked(data / "tmp" / CANON, INPUTS[CANON]),
            columns=["uid", "metric_key", "mk", "is_alt_precursor_hyp", "score", "is_truth"],
        )
        .filter(pl.col("is_alt_precursor_hyp") == 0)
        .sort("uid", "metric_key")
    )
    judge = Judge.build(panel, raw)
    ledger = pl.read_parquet(root / "rows.parquet").rename({"query_id": "uid"})
    require(
        ledger.select("uid", "metric_key").equals(judge.ids)
        and ledger["mk"].equals(raw["mk"])
        and np.array_equal(ledger["slot"].to_numpy(), np.arange(raw.height))
        and np.array_equal(raw["is_truth"].to_numpy(), judge.truth),
        "changed canonical slots or answers",
    )
    fixed = anchors(data, panel)
    require(np.allclose(fixed["v32"], judge.rr(raw["score"].to_numpy()), rtol=0, atol=1e-7), "v32 mismatch")
    misses = ~np.logical_or.reduceat(judge.truth, judge.starts)
    rep = ledger["representative"].to_numpy()
    shared = {}
    rr = {}
    for folder, (study, sha) in RELEASES.items():
        run = root / folder
        checked(run / "train.json", sha)
        fit = verify_run(run, receipt)
        require(fit.get("study", "factorial") == study, "wrong study")
        with np.load(run / "scores.npz", allow_pickle=False) as z:
            slots = z["slots"]
            ix = bind_slots(slots, z["questions"], rep, judge.starts)
            for suffix in ("", "_clear", "_evidence", "_miss", "_clear_miss"):
                name = CONTROL + suffix
                value = z[name]
                require(
                    np.isfinite(value).all() and np.array_equal(shared.setdefault(name, value), value),
                    f"different shared control {name}",
                )
            for arm in STUDIES[study]:
                if arm in rr:
                    require(arm == CONTROL, "unexpected repeated arm")
                    continue
                scores = z[arm]
                require(scores.shape == slots.shape, "wrong compact slot shape")
                rr[arm] = judge.rr(scores[ix])
                require((rr[arm][misses] == 0).all(), "retrieval miss received credit")
    require(len(rr) == 16 and misses.sum() == 103, "registered arms or coverage changed")
    return panel["family"].to_numpy(), folds, cells, rr, fixed, misses


def _group_sums(groups, cells, values):
    """Store sufficient statistics including distinct denominators for each cell."""
    n = groups.max() + 1
    out = {}
    for key, mask in cells.items():
        require(mask.shape == groups.shape and mask.dtype == bool, "wrong cell mask")
        block = np.zeros((n, values.shape[1] + 1))
        np.add.at(block, groups[mask], np.c_[values[mask], np.ones(mask.sum())])
        out[key] = block
    return out


def _mean(block):
    require((block[..., -1] > 0).all(), "empty cell in resample")
    return block[..., :-1] / block[..., -1:]


def _mix(member, masked):
    return 0.85 * member + 0.15 * masked


def held_choices(groups, cells, candidates):
    """Choose by the exact mix outside each block. Never use a held block to resolve a tie."""
    blocks = _group_sums(groups, {k: cells[k] for k in (MEMBER, MASKED)}, candidates)

    def leave_one(block):
        # Exclude the held values from arithmetic too. Total minus held can
        # encode held rounding noise when the other arms are genuinely tied.
        lhs = np.zeros_like(block)
        rhs = np.zeros_like(block)
        lhs[1:] = block[:-1].cumsum(0)
        rhs[:-1] = block[:0:-1].cumsum(0)[::-1]
        return _mean(lhs + rhs)

    return _mix(leave_one(blocks[MEMBER]), leave_one(blocks[MASKED])).argmax(axis=1)


def _resample(blocks, draws):
    """One row of family multiplicities per draw across all models, slices and regimes."""
    n = len(blocks[MEMBER])
    width = blocks[MEMBER].shape[1] - 1
    estimates = {k: np.empty((draws + 1, width)) for k in blocks}
    for key, block in blocks.items():
        estimates[key][0] = _mean(block.sum(0))
    unused = np.empty((draws, width))
    rng = np.random.default_rng(20261211)
    for start in range(0, draws, 512):
        end = min(start + 512, draws)
        counts = rng.multinomial(n, np.full(n, 1 / n), size=end - start).astype(float)
        for key, block in blocks.items():
            estimates[key][start + 1 : end + 1] = _mean(counts @ block)
        oob = (counts == 0).astype(float)
        unused[start:end] = _mix(_mean(oob @ blocks[MEMBER]), _mean(oob @ blocks[MASKED]))
    estimates["exact"] = _mix(estimates[MEMBER], estimates[MASKED])
    estimates["v13cond"] = _mix(estimates[MEMBER], estimates["v13_C3"])
    return estimates, unused


def _contrasts(estimates, names):
    """Centered bootstrap max statistics. The denominator is fixed across draws within each pair."""
    left, right = np.triu_indices(len(names), 1)
    labels = [f"{names[i]} - {names[j]}" for i, j in zip(left, right, strict=True)]
    pairs = {label: {} for label in labels}
    for key, arr in estimates.items():
        dx = arr[:, left] - arr[:, right]
        limits = np.quantile(dx[1:], [0.025, 0.975], axis=0)
        for k, label in enumerate(labels):
            pairs[label][key] = {"delta": float(dx[0, k]), "ci95": limits[:, k].tolist()}
    arr = estimates["exact"]
    noise = arr[1:] - arr[0]
    d = noise[:, left] - noise[:, right]
    sd = d.std(axis=0, ddof=1)
    # Deterministic contrasts have no sampling error in this empirical distribution.
    sd[sd < 1e-14] = 0.0
    z = np.divide(d, sd, where=sd > 0, out=np.zeros_like(d))
    critical = float(np.quantile(np.max(np.abs(z), axis=1), 0.95))
    half = critical * sd
    low, high = np.quantile(d, [0.20, 0.80], axis=0)
    for k, label in enumerate(labels):
        rec = pairs[label]["exact"]
        rec.update(
            simultaneous95=[float(rec["delta"] - half[k]), float(rec["delta"] + half[k])],
            paired_se=float(sd[k]),
            shift_for_80pct_power=float(half[k] - low[k]) if sd[k] else 0.0,
            reverse_shift_for_80pct_power=float(half[k] + high[k]) if sd[k] else 0.0,
        )
    return pairs, critical


def _stability(scores, unused, names, control):
    b = scores[1:, : len(names)]
    top = b.argmax(1)
    rows = np.arange(len(top))
    gain = b[rows, top] - b[:, control]
    fresh = unused[rows, top] - unused[:, control]
    equal = b - scores[0, : len(names)]
    null = equal.max(1) - equal[:, control]
    return {
        "wins": dict(zip(names, np.bincount(top, minlength=len(names)).tolist(), strict=True)),
        "mean_in_bag_gain": float(gain.mean()),
        "mean_unused_gain": float(fresh.mean()),
        "mean_optimism": float((gain - fresh).mean()),
        "unused_beats_control_fraction": float(np.mean(fresh > 0)),
        "equal_means": {
            "mean_best_gain": float(null.mean()),
            "p95_best_gain": float(np.quantile(null, 0.95)),
            "fraction_at_least": {str(x): float(np.mean(null >= x)) for x in (0.005, 0.010, 0.020)},
        },
    }


def selection_report(families, folds, cells, arms, anchors, *, control=CONTROL, draws=DRAWS):
    require(control in arms and not (arms.keys() & anchors.keys()), "invalid anchor or control")
    require(families.shape == folds.shape and families.ndim == 1, "invalid family or fold assignment")
    _, family = np.unique(families, return_inverse=True)
    _, fold = np.unique(folds, return_inverse=True)
    require(len(np.unique(np.c_[family, fold], axis=0)) == family.max() + 1, "family spans folds")
    require(not np.any(cells[MEMBER] & cells[MASKED]), "exact views overlap")
    candidates = np.column_stack(list(arms.values())).astype(float)
    full = arms | anchors
    names = list(full)
    values = np.column_stack(list(full.values())).astype(float)
    require(
        len(values) == len(family) and np.isfinite(values).all() and values.min() >= 0 and values.max() <= 1,
        "invalid RR",
    )
    blocks = _group_sums(family, cells, values)
    estimates, unused = _resample(blocks, draws)
    scores = estimates["exact"]
    top = int(scores[0, : len(arms)].argmax())
    ci, critical = _contrasts(estimates, names)
    held = {}
    exact_support = cells[MEMBER] | cells[MASKED]
    for key, groups in [("family", family), ("fold", fold)]:
        choice = held_choices(groups, cells, candidates)
        issued = candidates[np.arange(len(family)), choice[groups]]
        exact = float(_mix(issued[cells[MEMBER]].mean(), issued[cells[MASKED]].mean()))
        active = np.unique(groups[exact_support])
        frequency = np.bincount(choice[active], minlength=len(arms))
        held[key] = {
            "active_groups": len(active),
            "choices": dict(zip(arms, frequency.tolist(), strict=True)),
            "exact": exact,
            "naive_minus_held": float(scores[0, top] - exact),
            "held_minus_fixed": {k: float(exact - scores[0, names.index(k)]) for k in [control, *anchors]},
        }
    return {
        "scope": "Retrospective development. Selection alone is cross-fitted. Fits and menu fixed.",
        "allow_promotion": False,
        "draws": draws,
        "n_families": int(family.max() + 1),
        "counts": {key: int(mask.sum()) for key, mask in cells.items()},
        "arms": list(arms),
        "anchors": list(anchors),
        "control": control,
        "naive_winner": names[top],
        "held": held,
        "stability": _stability(scores, unused, list(arms), names.index(control)),
        "scores": {key: dict(zip(names, x[0].tolist(), strict=True)) for key, x in estimates.items()},
        "simultaneous95_critical": critical,
        "contrasts": ci,
    }


def main():
    data = Path("data")
    families, folds, cells, rr, fixed, misses = _inputs(data, ROOT)
    report = selection_report(families, folds, cells, rr, fixed)
    report["misses"] = {k: int(misses[mask].sum()) for k, mask in cells.items()}
    report["sha256"] = {
        "prepare": PREP,
        "runs": {k: v[1] for k, v in RELEASES.items()},
        "anchors": ANCHOR_SHA,
        "archive": INPUTS[CANON],
        "selection": digest(Path(__file__)),
    }
    report["usage"] = process()
    print(json.dumps({k: v for k, v in report.items() if k not in {"contrasts", "scores"}}, indent=2))
    payload = json.dumps(report, allow_nan=False)
    with (ROOT / "selection.json").open("x") as out:
        out.write(payload + "\n")


if __name__ == "__main__":
    main()
