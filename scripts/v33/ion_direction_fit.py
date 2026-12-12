"""Diagnose the gap between low exclusive-ion loss and one-sided assignment.

Continue fixed local and linked models on the original training components only.
The two held spectra meet only in the diagnostics.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from casmi.cache import release_random
from casmi.compile_cache import grant
from casmi.eval.replay import require
from casmi.usage import Scope, process
from scripts.v33 import ion_direction as original
from scripts.v33 import ion_direction_paths as paths
from scripts.v33 import ion_direction_read as judge
from scripts.v33.blind_split import _sha
from scripts.v33.ion_pairs import OUT

BASE = "0da824dac5661bcdab5dd3ac5811cd175019f56aa96cfc92cf0f923db97dd7fd"
REPORT = OUT / "direction_fit.json"
PARAMETERS = OUT / "direction_fit.npz"
OBJECTIVES = ("continue", "neutral", "query")


def load_model(arm, params):
    width = len(original.ARMS[arm.split("_")[0]])
    net = original.Direction(width)
    net.load_state_dict({k: torch.from_numpy(params[arm + "." + k]) for k in net.state_dict()})
    return net.eval()


def objective_loss(logits, label, owner_x, scan, lengths, objective):
    """Labels apply to local losses only. Whole-query assignment receives the owner once."""
    exclusive = label < 2
    n = len(lengths)

    def mean(mask, loss):
        how_many = logits.new_zeros(n).index_add_(0, scan, mask.float())
        cost = logits.new_zeros(n).index_add_(0, scan, loss * mask)
        return (cost / how_many.clamp_min(1)).mean()

    local = nn.functional.binary_cross_entropy_with_logits(logits, (label == 0).float(), reduction="none")
    loss = mean(exclusive, local)
    if objective == "continue":
        return loss
    if objective == "neutral":
        ambiguous = nn.functional.softplus(logits) - 0.5 * logits - np.log(2.0)
        return loss + mean(~exclusive, ambiguous)
    if objective == "query":
        # Empty scans keep their position and contribute an even prior with no gradient.
        pooled = logits.new_zeros(n).index_add_(0, scan, logits) / lengths.clamp_min(1).float().sqrt()
        return loss + nn.functional.binary_cross_entropy_with_logits(pooled, owner_x.float())
    raise ValueError(objective)


def train(model, x, q, labels, lengths, held, objective):
    """Pack complete scan slices. Never concatenate one observation as features of another."""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    offset = np.r_[0, np.cumsum(lengths)]
    scans = np.flatnonzero(~np.repeat(held, 2))
    rng = np.random.default_rng(512)
    trace = []
    for _ in range(2):
        rng.shuffle(scans)
        total = 0.0
        for a in range(0, len(scans), 96):
            ids = scans[a : a + 96]
            size = lengths[ids]
            scan = np.repeat(np.arange(len(ids)), size)
            idx = offset[ids][scan] + np.arange(len(scan)) - (np.cumsum(size) - size)[scan]
            gather = torch.from_numpy(idx)
            logit = model(x.index_select(0, gather), q.index_select(0, gather))
            loss = objective_loss(
                logit,
                labels[gather],
                torch.from_numpy(ids % 2 == 0),
                torch.from_numpy(scan),
                torch.from_numpy(size),
                objective,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            value = loss.item()
            require(np.isfinite(value), "nonfinite training loss")
            total += value * len(ids)
        trace.append(total / len(scans))
    return model.eval(), trace


def split_votes(logits, lengths, labels):
    """Oracle split for diagnosis only. Shared labels are unavailable to the deployed score."""
    exclusive = labels < 2
    total = judge.scores(logits, lengths, np.repeat(1.0 / lengths, lengths))
    part = judge.scores(logits * exclusive, lengths, np.repeat(1.0 / lengths, lengths))
    sign = np.where(np.arange(len(total)) % 2 == 0, 1.0, -1.0)

    def decisions(score):
        return (score * sign > 0).astype(float) + 0.5 * (score == 0)

    added = decisions(total) - decisions(part)
    entries = {
        "exclusive_only": decisions(part),
        "shared_only": decisions(total - part),
        "shared_help": np.maximum(0.0, added),
        "shared_harm": np.maximum(0.0, -added),
    }
    return {k: v.reshape(-1, 2) for k, v in entries.items()}


def estimate(records, split, cluster, mask):
    # Compute bootstrap contrasts using the same resamples for both starting models.
    result = {}
    for family in ("local", "paths"):
        selected = {arm: records[family + "_" + arm] for arm in OBJECTIVES}
        base = records[family]
        # Reuse the exact paired ratio bootstrap, with the parent and continuation as references.
        comp = judge.group_result(
            {
                "teacher": selected["continue"],
                "counts": base,
                "pool": selected["neutral"],
                "local": base,
                "paths": selected["query"],
            },
            cluster,
            mask,
        )
        result[family] = {
            "base": {key: comp["counts"][key] for key in ("single", "both", "exchange", "nll", "direction")},
            "continue": comp["teacher"],
            "neutral": comp["pool"],
            "query": comp["paths"],
            "oracle_split": {k: float(v[mask].mean()) for k, v in split[family].items()},
        }
        result[family]["neutral"]["minus_continue"] = result[family]["neutral"].pop("minus_teacher")
        query = result[family]["query"]
        query["minus_continue"] = query.pop("minus_teacher")
        query["minus_base"] = query.pop("minus_local")
        query["minus_neutral"] = query.pop("minus_pool")
        del query["minus_counts"]
    return result


def run():
    torch.set_num_threads(grant())
    require(_sha(original.REPORT) == BASE, "wrong direction study")
    frozen = json.loads(original.REPORT.read_bytes())
    require(_sha(original.PARAMETERS) == frozen["model_sha"], "wrong parameters")
    require(
        _sha(Path(paths.__file__)) == frozen["paths"] and _sha(Path(judge.__file__)) == frozen["read"],
        "path or judge drift",
    )
    pairs, ids, rows, sp, peaks, y, store = original.checked_inputs()
    held = pairs["fold"].to_numpy() == 0
    n = np.diff(peaks.off)
    empty_train = int((n[~np.repeat(held, 2)] == 0).sum())
    print("empty training observations", empty_train, flush=True)
    test = np.flatnonzero(np.repeat(np.repeat(held, 2), n))
    lengths = n[np.repeat(held, 2)]
    tested = pairs.filter(held)
    groups = judge.strata(tested, store)
    features = paths.pathways(store, rows, sp, ids, peaks)
    release_random()
    print("paths", features.shape, process(), flush=True)
    q = torch.from_numpy(peaks.context)
    labels = torch.from_numpy(y)
    records, split, traces, states = {}, {}, {}, {}
    with np.load(original.PARAMETERS) as params:
        for family in ("local", "paths"):
            x = torch.from_numpy(features[:, :, : paths.LOCAL] if family == "local" else features)
            for objective in ("frozen", *OBJECTIVES):
                net = load_model(family, params)
                name = family if objective == "frozen" else family + "_" + objective
                if objective != "frozen":
                    net, traces[name] = train(net, x, q, labels, n, held, objective)
                    states.update({name + "." + k: v for k, v in original.state(net).items()})
                logits = original.infer(net, x, q, test)
                votes = judge.scores(logits, lengths, np.repeat(1.0 / lengths, lengths))
                records[name] = judge.measure(logits, votes, lengths, y[test], peaks.weight[test])
                single = [float(records[name]["single"][mask].mean()) for mask in groups.values()]
                if objective == "frozen":
                    split[family] = split_votes(logits, lengths, y[test])
                    require(
                        single == [frozen["results"][g][family]["single"] for g in groups],
                        "original ranking drift",
                    )
                print(name, single, process(), flush=True)
    results = {
        key: estimate(records, split, tested["component"].to_numpy(), mask) for key, mask in groups.items()
    }
    with PARAMETERS.open("xb") as f:
        np.savez(f, **states)
    return {
        "parent": BASE,
        "script": _sha(Path(__file__)),
        "parameters": _sha(PARAMETERS),
        "trace": traces,
        "empty_train": empty_train,
        "results": results,
    }


if __name__ == "__main__":
    require(not REPORT.exists() and not PARAMETERS.exists(), "direction fit already issued")
    with Scope() as scope:
        report = run()
    report.update(process=process(), scope=scope.report())
    payload = json.dumps(report, indent=2, allow_nan=False)
    with REPORT.open("x") as f:
        f.write(payload + "\n")
    print(_sha(REPORT), report["process"], report["scope"])
