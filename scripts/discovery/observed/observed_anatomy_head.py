"""Attribute fixed checkpoint identity decisions to explicit molecular coordinates."""

from __future__ import annotations

import argparse
import json
from time import perf_counter

import numpy as np
import torch
from scipy.special import expit

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import observed_anatomy as study
from scripts.discovery import observed_anatomy_report as report
from scripts.discovery import observed_anatomy_scan as scan
from scripts.discovery import observed_bank_io, observed_runtime
from scripts.discovery import observed_issue as issue
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

SCORES = report.assay.SCORES
CHANNELS = ("morgan2", "morgan3", "pair", "torsion")
SLICES = (slice(0, 2048), slice(2048, 6144), slice(6144, 8192), slice(8192, 9216))
N = 8


def sample(width, truth):
    """Evenly spaced in pseudo-random physical order, excluding only the answer."""
    m = min(N, width - 1)
    if not m:
        return np.array([], np.int64)
    idx = np.arange(m) * (width - 1) // m
    return idx + (idx >= truth)


def fetch(x, t, selected, bits):
    first = x.off[x.group[selected]]
    slot = first + x.target[selected]
    leader = np.searchsorted(x.physical, t["winner"].to_numpy()[selected])
    require(np.array_equal(x.physical[leader], t["winner"].to_numpy()[selected]), "leader lost")
    counts = np.minimum(N, x.width[selected] - 1)
    owners = np.repeat(np.arange(len(selected)), counts)
    controls = np.concatenate(
        [a + sample(int(x.width[i]), int(x.target[i])) for a, i in zip(first, selected, strict=True)]
    )
    rows, restore = np.unique(np.r_[slot, leader, controls], return_inverse=True)
    scratch = np.empty((len(rows), 1152), np.uint8)
    unique = scan.replace(bits, row=bits.row[rows])
    steps = [(a, min(a + issue.TILE, len(rows)), None) for a in range(0, len(rows), issue.TILE)]

    def buffers(j, n):
        return scratch[j * issue.TILE : j * issue.TILE + n]

    for _ in observed_bank_io.read(unique, steps, buffers, workers=grant()):
        pass
    return scratch[restore], owners


@torch.inference_mode()
def queries(model, x, selected):
    ptr, ids = scan.subset(x.indptr, selected)
    n = len(selected)
    dense = torch.zeros((n, 65536), dtype=torch.float32)
    # The issuer stores observation values in BF16 before the FP32 projection.
    col = torch.tensor(x.indices[ptr], dtype=torch.long)
    val = torch.tensor(x.values[ptr]).bfloat16().float()
    row = torch.repeat_interleave(torch.arange(n), torch.tensor(np.diff(ids)))
    dense[row, col] = val
    result = []
    for part in dense.split(192):
        hidden = model.encoder(part @ model.mass)
        logits = model.log_odds(hidden)
        result.append(logits.numpy())
    return np.concatenate(result)


def active_recall(logit, truth):
    """Recall among the top k logits, k set to the true positive count for each owner."""
    out = np.empty(len(truth))
    for i in range(len(out)):
        k = int(truth[i].sum())
        require(k > 0, "empty target")
        order = np.argpartition(-logit[i], k - 1)[:k]
        out[i] = np.mean(truth[i, order])
    return out


def margins(target, candidate, signal, prior):
    """Candidate normalization and evidence attribution under one frozen spectrum."""
    nt = target.sum(1).astype(float)
    nc = candidate.sum(1).astype(float)
    scale = 40.0 / np.linalg.norm(signal, axis=1)
    dt = (signal * target).sum(1, dtype=np.float64)
    dc = (signal * candidate).sum(1, dtype=np.float64)
    normalized = scale * (dt / np.sqrt(nt) - dc / np.sqrt(nc))
    unique_t = target & ~candidate
    unique_c = candidate & ~target
    t = unique_t.sum(1)
    c = unique_c.sum(1)
    valid = (t > 0) & (c > 0)

    def exclusive(q):
        target_mean = (q * unique_t).sum(1, dtype=float) / np.maximum(1, t)
        candidate_mean = (q * unique_c).sum(1, dtype=float) / np.maximum(1, c)
        return target_mean - candidate_mean

    result = dict(
        normalized=normalized,
        raw=dt - dc,
        balanced=exclusive(signal),
        prior=exclusive(prior),
        both=valid,
        truth_only=t,
        winner_only=c,
        nt=nt,
        nc=nc,
    )
    for label, sl in zip(CHANNELS, SLICES, strict=True):
        result[label] = scale * (
            (signal[:, sl] * target[:, sl]).sum(1, dtype=float) / np.sqrt(nt)
            - (signal[:, sl] * candidate[:, sl]).sum(1, dtype=float) / np.sqrt(nc)
        )
    require(np.allclose(sum(result[k] for k in CHANNELS), normalized, atol=1e-6), "non-additive components")
    return result


def inspect(model, x, t, selected, bits):
    start = perf_counter()
    rows, ctrl_owner = fetch(x, t, selected, bits)
    duration = perf_counter() - start
    print("Selected", len(selected), len(rows), "packed gather", round(duration, 3), flush=True)
    logits = queries(model, x, selected)
    prior = model.prior.detach().numpy()
    n = len(selected)
    y = np.unpackbits(rows[:n], axis=1).astype(bool)
    true_length = y.sum(1)
    posterior = logits + prior
    norm = 40 / np.linalg.norm(logits, axis=1)
    true_score = norm * (logits * y).sum(1, dtype=float) / np.sqrt(true_length)
    true_lift = (logits * y).sum(1, dtype=float) - (np.logaddexp(0, posterior) - np.logaddexp(0, prior)).sum(
        1, dtype=float
    )
    bce = (np.logaddexp(0, posterior) - posterior * y).mean(1, dtype=float)
    z = dict(
        active=true_length,
        expected=expit(posterior).sum(1),
        recall=active_recall(posterior, y),
        prior_recall=active_recall(np.broadcast_to(prior, y.shape), y),
        bce=bce,
        lift=true_lift,
        lift_bit=true_lift / true_length,
    )
    for label, sl in zip(CHANNELS, SLICES, strict=True):
        valid = y[:, sl].any(1)
        recall = np.full(n, np.nan)
        recall[valid] = active_recall(posterior[valid, sl], y[valid, sl])
        z["r_" + label] = recall
    error = np.abs(true_score - t["fingerprint_power"].to_numpy()[selected])
    require(error.max() < 5e-5, "wrong original fingerprint power")
    controls = {}
    for name, owners, candidates in (
        ("leader", np.arange(n), rows[n : 2 * n]),
        ("uniform", ctrl_owner, rows[2 * n :]),
    ):
        collect = []
        for a in range(0, len(owners), 128):
            who = owners[a : a + 128]
            bits = np.unpackbits(candidates[a : a + 128], axis=1).astype(bool)
            collect.append(margins(y[who], bits, logits[who], prior))
        values = {k: np.concatenate([v[k] for v in collect]) for k in collect[0]}
        if name == "leader":
            gap = np.abs(values["normalized"] - t["fingerprint_margin"].to_numpy()[selected])
            require(gap.max() < 5e-5, "wrong winner margin")
        controls[name] = (owners, values)
    print(
        "Parity",
        float(error.max()),
        float(gap.max()),
        "remaining",
        round(perf_counter() - start - duration, 3),
        flush=True,
    )
    return z, controls


def summarize(t, mask, z, controls):
    def mean(x):
        a = x[mask]
        return float(np.nanmean(a)) if np.isfinite(a).any() else None

    out = dict(n=int(mask.sum()), **{k: mean(v) for k, v in z.items()})
    out["hurt"] = int((z["lift"][mask] < 0).sum())
    for name, (owner, values) in controls.items():
        use = mask[owner]
        if name == "leader":
            use &= t["within_rank"].to_numpy()[owner] > 1
        valid = use & values["both"]

        def average(x, active=use, owner=owner):
            w = np.bincount(owner[active], minlength=len(t))
            totals = np.bincount(owner[active], weights=x[active], minlength=len(t))
            yes = w > 0
            return float(np.mean(totals[yes] / w[yes])) if yes.any() else None

        pos = values["normalized"] > 1e-5
        raw = values["raw"] > 1e-5
        balanced = values["balanced"] > 0
        posterior = values["balanced"] + values["prior"] > 0
        out[name] = dict(
            pairs=int(use.sum()),
            owners=len(np.unique(owner[use])),
            valid_exclusive=int(valid.sum()),
            normalized=average(pos),
            raw=average(raw),
            rescued=average(raw & ~pos),
            lost=average(pos & ~raw),
            balanced=average(balanced, valid),
            posterior=average(posterior, valid),
            prior=average(values["prior"] > 0, valid),
            **{k: average(values[k]) for k in ("truth_only", "winner_only", "nt", "nc", *CHANNELS)},
        )
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("profile", "measure"))
    args = p.parse_args()
    profile = args.command == "profile"
    out = study.ROOT / "head.json"
    require(not out.exists() and not out.is_symlink(), "already issued")
    with usage.Scope() as scope:
        torch.set_num_threads(grant())
        source = observed_runtime.ROOT
        meta = issue.read_receipt(source / "receipt.json", scan.RUNTIME)
        model = observed_runtime.restore(source / "structure.pt", meta["weights"], "cpu")
        doc = issue.read_receipt(scan.ROOT / "scores" / "receipt.json", SCORES)
        result = {}
        for role in study.PINS:
            t = report.table(role)
            x, bank, _ = scan.open_role(role, doc["projection"])
            require(np.array_equal(x.owner, t["owner"].to_numpy()), "wrong owner order")
            selected = np.linspace(0, len(t) - 1, 64, dtype=int) if profile else np.arange(len(t))
            z, controls = inspect(model, x, t, selected, bank.bits)
            if not profile:
                groups = {k: t[k].to_numpy() for k in study.SOURCES[role]}
                for name in study.SOURCES[role][:2]:
                    groups[name + "_N"] = groups[name] & (t["nitrogen"].to_numpy() > 0)
                    groups[name + "_noN"] = groups[name] & (t["nitrogen"].to_numpy() == 0)
                    groups[name + "_ce40"] = groups[name] & (t["ce40_count"].to_numpy() > 0)
                result[role] = {k: summarize(t, v, z, controls) for k, v in groups.items() if v.any()}
        if not profile:
            proof = dict(
                issuer=data.digest(__file__),
                runtime=scan.RUNTIME,
                inputs=doc["projection"],
                answers=report.ASSAY,
                roles=result,
                usage=usage.process(),
                scope=scope.report(),
                allow_promotion=False,
            )
            raw = json.dumps(proof, indent=2, allow_nan=False) + "\n"
            with out.open("x") as f:
                f.write(raw)
            print("Head", data.digest(out))
    print(usage.process(), scope.report())


if __name__ == "__main__":
    main()
