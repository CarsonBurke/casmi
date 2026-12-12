"""Frozen inverse models on TRAIN's family fold zero. No downstream ranker."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from casmi import metric, usage
from casmi.inverse import refit
from scripts.discovery import panel_ancestry, panel_nested, panel_spectra
from scripts.discovery import refit_model as trainer
from scripts.discovery import refit_model_data as data

FIT = "5795aef62737e5430dbea2d2e7f748a6bdf918a3486c5165004adcd8335c0f25"
PIN = "d26e6a524ec8d9fc245ade1979d50d84f8f30d30d6ee35aadd191a9d73c8fad1"
OUTPUT = data.ROOT / "grade.json"


def models_from_bytes(payload, expected, device):
    data.require(hashlib.sha256(payload).hexdigest() == expected, "changed model bytes")
    states = torch.load(io.BytesIO(payload), weights_only=True, map_location="cpu")
    data.require(isinstance(states, dict) and tuple(states) == refit.ARMS, "unexpected model arms")
    models = {}
    for arm, state in states.items():
        with torch.device("meta"):
            model = refit.Inverse(arm)
        expected_state = model.state_dict()
        data.require(
            state.keys() == expected_state.keys()
            and all(
                type(x) is torch.Tensor
                and x.dtype == torch.float32
                and x.shape == expected_state[k].shape
                and torch.isfinite(x).all()
                for k, x in state.items()
            ),
            "wrong or nonfinite tensors",
        )
        model.load_state_dict(state, strict=True, assign=True)
        models[arm] = model.to(device).requires_grad_(False).eval()
    return models


def load(plan, device):
    """Reverify the authenticated producer before opening any receiver input."""
    root = data.ROOT / "fit"
    declaration = trainer.declaration(root)
    raw = (root / "fit.json").read_bytes()
    data.require(hashlib.sha256(raw).hexdigest() == FIT, "changed fit")
    fit = json.loads(raw)
    parent = panel_ancestry.Parent(**fit["parent"])
    data.require(
        plan.sha256 == data.PLAN
        and tuple(fit["teacher"]) == data.TEACHER
        and fit["pin"] == PIN == plan.plan_sha256(data.TEACHER, **declaration)
        and fit["binding"]["pairs"] == data.sha(plan.fit_rows(data.TEACHER))
        and fit["trainer"] == data.digest(trainer.__file__)
        and all(fit["binding"][k] == v for k, v in data.contract().items())
        and Path(parent.artifact) == declaration["output"]
        and Path(parent.receipt) == declaration["receipt"]
        and fit["allow_promotion"] is False,
        "changed teacher or physical inputs",
    )
    digest = panel_ancestry.verify({"inverse": parent}, **panel_spectra.observed_sources())["inverse"]
    data.require(digest == fit["weights"], "wrong weight pin")
    return models_from_bytes(Path(parent.artifact).read_bytes(), digest, device)


def rotate(keys, groups):
    """A cycle in lexical key order within each formula. Singletons have no placebo."""
    order = np.lexsort((keys, groups))
    change = np.r_[True, np.diff(groups[order]) != 0]
    starts = np.flatnonzero(change)
    target = np.roll(order, -1)
    target[np.r_[starts[1:], len(order)] - 1] = order[starts]
    out = np.empty_like(order)
    out[order] = target
    return out


def counts(scores, target, same):
    """Use the same target-relative tolerance as casmi.metric.place."""
    ref = scores.gather(1, target[:, None])
    tied = (scores - ref).abs() <= metric.TIE_RTOL * ref.abs().clamp_min(1)
    better = (scores > ref) & ~tied
    return torch.stack(
        (better.sum(1), tied.sum(1) - 1, (better & same).sum(1), (tied & same).sum(1) - 1), dim=1
    )


def credit(above, tied):
    data.require((above >= 0).all() and (tied >= 0).all(), "invalid target or scores")
    return np.column_stack(
        (
            metric.expected_rr(above, tied),
            (above == 0) / (1.0 + tied),
            np.clip((metric.MAX_RANK - above) / (1.0 + tied), 0, 1),
        )
    )


def curve(delta, family):
    """Cluster sandwich for an equally weighted owner mean with fixed models."""
    _, code = np.unique(family, return_inverse=True)
    n = int(code.max()) + 1
    mean = delta.mean()
    detail = dict(delta=float(mean))
    if n > 1:
        residual = np.bincount(code, weights=delta - mean)
        se = np.sqrt(n / (n - 1) * (residual @ residual)) / len(delta)
        detail.update(se=float(se), ci95=[float(mean - 1.96 * se), float(mean + 1.96 * se)])
    return detail


def summarize(grades, widths, close, family):
    summary = {}
    for label, use in {
        "all": widths >= 1,
        "isomers": widths >= 2,
        "multiway": widths >= 4,
        "close": close,
    }.items():
        if not use.any():
            continue
        values = {}
        for name, v in grades.items():
            above, tied, above_same, tied_same = v[use].T
            values[name] = credit(above, tied) if label == "all" else credit(above_same, tied_same)
        chance = np.full_like(widths, len(widths)) if label == "all" else widths
        values["chance"] = credit(np.zeros(use.sum(), dtype=int), chance[use] - 1)
        ix = family[use]
        diff = values["joint"] - values["bits"]
        paired = dict(
            joint_minus_bits=curve(diff[:, 0], ix),
            improvements=int((diff[:, 0] > 0).sum()),
            harms=int((diff[:, 0] < 0).sum()),
        )
        if label != "all":
            for arm in refit.ARMS:
                paired[arm + "_minus_rotated"] = curve((values[arm] - values[arm + "_rotated"])[:, 0], ix)
        else:
            for arm in refit.ARMS:
                del values[arm + "_rotated"]
        summary[label] = dict(
            n=int(use.sum()),
            families=int(len(np.unique(ix))),
            bank_size=np.quantile(chance[use], [0.5, 0.9, 1]).tolist(),
            scores={
                k: dict(zip(("rr25", "first", "recall25"), x.mean(0).tolist(), strict=True))
                for k, x in values.items()
            },
            **paired,
        )
    return summary


def close_pairs(packed, groups):
    """Test each unordered, same-composition Morgan2 pair once using exact counts."""
    order = np.argsort(groups)
    first = np.flatnonzero(np.r_[True, np.diff(groups[order]) != 0])
    starts = np.repeat(first, np.diff(np.r_[first, len(order)]))
    previous = np.arange(len(order)) - starts
    left = np.repeat(np.arange(len(order)), previous)
    edges = previous.cumsum() - previous
    right = starts[left] + np.arange(len(left)) - edges[left]
    close = np.zeros(len(order), bool)
    count = np.bitwise_count(packed).sum(1, dtype=np.int32)
    for lo in range(0, len(left), 8192):
        sl = slice(lo, lo + 8192)
        a, b = order[left[sl]], order[right[sl]]
        hit = np.bitwise_count(packed[a] & packed[b]).sum(1, dtype=np.int32)
        choose = 100 * hit >= 65 * (count[a] + count[b] - hit)
        close[a[choose]] = close[b[choose]] = True
    return close


@torch.inference_mode()
def assess(models, table, keys, groups, families):
    """Separate the two encoders. Sort the candidate bank independently of the spectra."""
    device = table.packed.device
    order = np.argsort(keys)
    address = np.argsort(order)
    draws = rotate(keys, groups)
    size = np.bincount(groups)[groups]
    data.require(
        np.array_equal(keys[order[address]], keys)
        and len(np.unique(keys)) == len(keys)
        and np.array_equal(np.sort(draws), np.arange(len(keys)))
        and np.array_equal(groups[draws], groups)
        and np.array_equal(draws == np.arange(len(keys)), size == 1),
        "invalid candidate axis or cyclic control",
    )
    dst = torch.tensor(order, device=device)
    truth = torch.tensor(address, device=device)
    alternative = torch.tensor(address[draws], device=device)
    codes = torch.tensor(groups, device=device)
    close = close_pairs(table.packed[:, :256].cpu().numpy(), groups)
    grades = {}
    for arm, model in models.items():
        heads = model.log_odds.out_features + (model.query.out_features if arm == "joint" else 0)
        bank = torch.empty((len(keys), heads), device=device)
        pieces = []
        for start in range(0, len(keys), data.BATCH):
            sl = slice(start, start + data.BATCH)
            bank[sl] = model.candidate(table.fingerprints(dst[sl]))
        formula = codes[dst]
        for start in range(0, len(keys), data.BATCH):
            sl = slice(start, start + data.BATCH)
            ids, weights = table.observations(sl)
            query, _ = model.spectrum(ids, weights.float())
            score = query @ bank.T
            same = codes[sl, None] == formula
            pieces.append(
                torch.stack((counts(score, truth[sl], same), counts(score, alternative[sl], same)), dim=1)
            )
        del bank
        result = torch.cat(pieces).cpu().numpy()
        grades[arm] = result[:, 0]
        # Put each displaced query's grade back on its actual target family.
        grades[arm + "_rotated"] = result[np.argsort(draws), 1]
    return dict(
        ordered_bank=data.sha(keys[order]),
        family=data.sha(families),
        motion=data.sha(draws),
        ranks={k: data.sha(v) for k, v in grades.items()},
        cells=summarize(grades, size, close, families),
    )


def main():
    data.require(not OUTPUT.exists(), "already graded")
    trainer.configure()
    with usage.Scope() as scope:
        plan = panel_nested.Plan()
        models = load(plan, "cuda")
        inputs, keys, family = data.receiver(plan)
        data.require(len(keys) == 18038 and len(np.unique(family)) == 10668, "changed TRAIN fold")
        result = assess(models, data.Device(inputs), keys, inputs.groups, family)
    result.update(
        fit=FIT,
        pin=PIN,
        binding=inputs.binding,
        grader=data.digest(__file__),
        scope=scope.report(),
        usage=usage.process(),
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        allow_promotion=False,
    )
    with OUTPUT.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print("TRAIN fold 0", data.digest(OUTPUT), result["cells"]["isomers"], result["usage"])


if __name__ == "__main__":
    main()
