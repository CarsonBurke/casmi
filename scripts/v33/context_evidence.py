"""Blocked transfer experiment. Run as python -m scripts.v33.context_evidence under cpujob."""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import numpy as np
import torch

from casmi.eval.replay import require
from casmi.usage import process
from scripts.v33.context_evidence_controls import (
    CONCENTRATION,
    EDGES,
    EXTRA,
    SHARPNESS_EDGES,
    concentrate,
    fit_controls,
    fit_sharpness,
)
from scripts.v33.context_evidence_inputs import COHORTS, held_cohort, load
from scripts.v33.context_evidence_model import ARMS, fit
from scripts.v33.context_separation import _rank_rows


def _rank(scores, data, target):
    # Unsupported truths use a valid dummy index only for tensor gathers. They
    # always contribute zero to full-roster reciprocal rank.
    hits = target < scores.shape[1]
    t = torch.where(hits, target, 0)
    i = torch.arange(len(t))
    within = data.valid & (data.gen == data.gen[i, t, None])
    mixed = (data.gen & data.valid).any(1) & (~data.gen & data.valid).any(1)
    same = within & (data.cell == data.cell[i, t, None])
    raw = {}
    for j in range(scores.shape[-1]):
        column = scores[..., j]
        row = _rank_rows(SimpleNamespace(valid=data.valid, ctx=data.gen[..., None]), column, t)
        row["rr25"][~hits] = 0
        row["within_rr"] = _rank_rows(SimpleNamespace(valid=within, ctx=data.gen[..., None]), column, t)[
            "rr25"
        ]
        row["cell_rr"] = _rank_rows(SimpleNamespace(valid=same, ctx=data.gen[..., None]), column, t)["rr25"]
        leaders = data.valid & (column == column.masked_fill(~data.valid, -torch.inf).amax(1, keepdim=True))
        row["top_gen"] = (data.gen & leaders).sum(1) / leaders.sum(1)
        row["mixed_top_gen"] = row["top_gen"]
        for label, is_gen in (("catalogue", False), ("generated", True)):
            available = data.valid & (data.gen == is_gen)
            row[label + "_peak"] = column.masked_fill(~available, -torch.inf).softmax(-1).amax(1)
        for k, v in row.items():
            valid = hits & mixed if k not in ("rr25", "top_gen") else torch.ones_like(hits)
            raw.setdefault(k, []).append(v.double().masked_fill(~valid, torch.nan).numpy())
    values = {name: np.column_stack(parts) for name, parts in raw.items()}
    values["actual_gen"] = np.where((hits & mixed).numpy(), data.gen[i, t].numpy(), np.nan)
    return values


def _clusters(r):
    """Transitive union of owner aliases, families and truth formulas."""
    parent = np.arange(len(r.formula))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, group in enumerate(r.related):
        for key in sorted(group | {"formula:" + r.formula[i]}):
            parent[root(i)] = root(first.setdefault(key, i))
    return np.array([root(i) for i in range(len(parent))])


def _intervals(groups, contrasts):
    """Simultaneous paired max-|t| bounds from cluster multiplier resampling."""
    _, index = np.unique(groups, return_inverse=True)
    values = np.column_stack(list(contrasts.values()))
    count = np.isfinite(values).sum(0)
    require(count.min() > 0, "missing comparison")
    center = np.nanmean(values, axis=0)
    block = np.zeros((index.max() + 1, len(center)))
    np.add.at(block, index, np.nan_to_num(values - center) / count)
    se = np.linalg.norm(block, axis=0)
    rng = np.random.default_rng(35964)
    maxima = []
    for _ in range(16):
        draw = rng.standard_normal((256, len(block))) @ block
        maxima.append(np.max(np.abs(draw / np.where(se > 0, se, 1)), axis=1))
    width = np.quantile(np.concatenate(maxima), 0.95) * se
    return dict(
        zip(contrasts, np.column_stack((center, center - width, center + width)).tolist(), strict=True)
    )


def _report(data, target, r, keep, scores, controls, sharpness):
    values = _rank(scores, data.select(keep), target[keep])
    groups = _clusters(r)[keep]
    masks = {"all": np.ones(len(scores), bool), "members": ~r.masked[keep], "masked": r.masked[keep]}
    masks.update({k: r.cohort[keep] == k for k in COHORTS})
    masks.update(
        catalogue_competing=values["actual_gen"] == 0,
        generated_competing=values["actual_gen"] == 1,
    )
    arms = ARMS + (EXTRA if controls else ()) + (CONCENTRATION if sharpness else ())
    out = {"arms": arms, "clusters": len(np.unique(groups))}
    tests = {}
    for name, mask in masks.items():
        mixed = mask & np.isfinite(values["actual_gen"])
        cell = dict(n=int(mask.sum()), mixed_hits=int(mixed.sum()))
        for k, val in values.items():
            if np.isfinite(val[mask]).any():
                cell[k] = np.nanmean(val[mask], axis=0).tolist()
        out[name] = cell
        if name not in ("all", "members", "masked"):
            continue
        for k in ("rr25", "source_nll", "within_nll"):
            if k != "rr25" and name != "all":
                continue
            for a, b in (
                ("physical", "raw"),
                ("pooled", "physical"),
                ("normalized", "physical"),
                ("agreement", "physical"),
                ("normalized", "pooled"),
                ("agreement", "normalized"),
                ("agreement", "pooled"),
                ("pooled", "pooled_clear"),
                ("normalized", "normalized_clear"),
                ("agreement", "agreement_clear"),
                *(EDGES if controls else ()),
                *(SHARPNESS_EDGES if sharpness else ()),
            ):
                if k == "within_nll" and (not sharpness or (a, b) not in SHARPNESS_EDGES[:2]):
                    continue
                if k == "source_nll" and (a, b) in SHARPNESS_EDGES:
                    continue
                delta = values[k][:, arms.index(a)] - values[k][:, arms.index(b)]
                tests[f"{name}/{k}/{a}-{b}"] = np.where(mask, delta, np.nan)
    out["paired"] = _intervals(groups, tests)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--sharpness", action="store_true")
    args = parser.parse_args()
    sharpness = args.sharpness
    controls = args.controls or sharpness
    data, target, r, keep, audit = load()
    print("verified", audit, process(), flush=True)
    issued = torch.zeros(len(keep), dtype=torch.int64)
    n = len(ARMS) + (len(EXTRA) if controls else 0) + (len(CONCENTRATION) if sharpness else 0)
    scores = torch.full((*data.valid.shape, n), torch.nan)
    plans = {}
    for name in COHORTS:
        train, test, counts = held_cohort(r, keep, name)
        fitting, held = data.select(train), data.select(test)
        model = fit(fitting, target[train])
        pred = model.predict(held)
        if controls:
            matched = fit_controls(model, fitting, target[train])
            pred = torch.cat((pred, matched.predict(model, held, pred)), -1)
            if sharpness:
                slopes = fit_sharpness(model, matched, fitting, target[train])
                pred = torch.cat((pred, concentrate(held, pred, slopes)), -1)
        scores[test] = pred
        del fitting, held, pred
        issued[test] += 1
        plans[name] = dict(
            n_train=int(train.sum()),
            n_test=int(test.sum()),
            purge=counts,
            evidence=model.physical.tolist(),
            prior=model.prior.tolist(),
            proposal=model.proposal.tolist(),
            intercept=model.intercept,
            agreement=model.agreement.agreement,
            slopes=slopes.tolist() if sharpness else None,
        )
        print(name, counts, process(), flush=True)
    require(np.array_equal(issued.numpy(), keep.astype(int)), "owner scored more or less than once")
    require(scores[keep].isfinite().all(), "nonfinite prediction")
    result = _report(data, target, r, keep, scores[keep], controls, sharpness)
    if controls:
        previous = [
            0.552679488,
            0.567197268,
            0.703941534,
            0.716806347,
            0.715045847,
            0.615037776,
            0.683528519,
            0.683988890,
        ]
        if sharpness:
            previous.extend([0.712300636, 0.711485736, 0.719141380, 0.721609296])
        require(
            np.allclose(result["all"]["rr25"][: len(previous)], previous, atol=1e-7, rtol=0),
            "changed original fits",
        )
    print(
        json.dumps(
            dict(audit=audit, plans=plans, result=result, usage=process(), allow_promotion=False),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
