"""Local three-class supervision from two measurements, single-scan inference.

Run via cpujob from the repository root. The pair roster is a training-only
diagnostic, split internally by connected formula/skeleton components.
"""

from __future__ import annotations

import json
from pathlib import Path
from time import monotonic

import numpy as np
import polars as pl
import torch
from torch import nn

from casmi.cache import random_access, release_random
from casmi.compile_cache import grant
from casmi.e2s.kpack import PackedSpectra
from casmi.eval.replay import require
from casmi.molstore import MolStore, mol_cache
from casmi.usage import Scope, process
from scripts.v33 import ion_teacher_features as features
from scripts.v33.blind_split import EPOCH, _sha
from scripts.v33.ion_pairs import OUT, SPECTRA
from scripts.v33.ion_teacher_features import CONTEXT, EVIDENCE, graph_evidence, observations, presence_labels

PAIR_SHA = "d19115161bcf6e4a6e9412f05d05921033d2988aa66939632a6b66995ef95adb"
REPORT = OUT / "teacher.json"
PARAMETERS = OUT / "teacher.npz"
BATCH = 4096


def roster() -> tuple[pl.DataFrame, np.ndarray, np.ndarray, dict]:
    manifest = json.loads((OUT / "pairs.json").read_bytes())
    file = OUT / "pairs.parquet"
    require(_sha(file) == PAIR_SHA == manifest["sha256"], "wrong paired-ion split")
    for path in (EPOCH / "scan_meta.parquet", EPOCH / "epoch/manifest.json"):
        require(_sha(path) == manifest["input_hashes"][str(path)], "wrong epoch")
    pairs = pl.read_parquet(file)
    require(pairs.height == 16850 and (pairs["fold"] == 0).sum() == 3204, "changed local split")
    for key in ("formula", "component"):
        require(pairs.group_by(key).agg(pl.col("fold").n_unique())["fold"].max() == 1, "split leakage")

    def flat(x, y):
        return np.ascontiguousarray(pairs.select(x, y).to_numpy(), dtype=np.int64).ravel()

    ids = flat("s", "t")
    rows = flat("row_x", "row_y")
    for col in [ids, rows, flat("owner_x", "owner_y")]:
        require(len(np.unique(col)) == len(col), "owners or drawings reused")
    return (
        pairs,
        ids,
        rows,
        {
            "pairs": PAIR_SHA,
            "manifest": _sha(OUT / "pairs.json"),
            "features": _sha(Path(features.__file__)),
            "learner": _sha(Path(__file__)),
        },
    )


class Differential(nn.Module):
    """Permuting the graphs swaps only the exclusive logits. Common is symmetric."""

    def __init__(self, width: int):
        super().__init__()
        self.tower = nn.Sequential(
            nn.Linear(2 * width + len(CONTEXT), 32),
            nn.SiLU(),
            nn.Linear(32, 32),
            nn.SiLU(),
            nn.Linear(32, 2),
        )

    def forward(self, evidence, context):
        x, y = evidence.unbind(1)
        xy = torch.cat([x, y, context], 1)
        yx = torch.cat([y, x, context], 1)
        left, right = self.tower(torch.cat([xy, yx])).chunk(2)
        shared = (left[:, 1] + right[:, 1]) * 0.5
        return torch.stack([left[:, 0], right[:, 0], shared], 1)


def fit(evidence, context, y, w, fit_indices):
    """Weight ions within each measured query, so rich scans have one vote in aggregate."""
    torch.manual_seed(132)
    model = Differential(evidence.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    shuffle = torch.Generator().manual_seed(48)
    train = torch.from_numpy(fit_indices)
    trace = []
    for _ in range(5):
        total = 0.0
        for i in train[torch.randperm(len(train), generator=shuffle)].split(BATCH):
            logits = model(evidence.index_select(0, i), context.index_select(0, i))
            wt = w[i]
            nll = nn.functional.cross_entropy(logits, y[i], reduction="none")
            loss = (nll * wt).sum()
            opt.zero_grad(set_to_none=True)
            (loss / wt.sum()).backward()
            opt.step()
            total += loss.item()
        trace.append(total / float(w[train].sum()))
    return model.eval(), trace


@torch.no_grad()
def predict(model, evidence, context, index):
    probs = []
    for i in torch.from_numpy(index).split(BATCH):
        logits = model(evidence.index_select(0, i), context.index_select(0, i))
        probs.append(logits.double().softmax(1))
    return torch.cat(probs).numpy()


def frequency_table(hits, y, weight):
    """Pool both graph permutations with equal weight, then use a half-vote pseudocount."""
    counts = np.bincount(3 * hits + y, weights=weight, minlength=12).reshape(4, 3)
    counts = 0.5 + (counts + counts[[0, 2, 1, 3]][:, [1, 0, 2]]) * 0.5
    return counts / counts.sum(1, keepdims=True)


def margins(prob):
    # This is a decision convention for shared ions, not a fitted owner classifier.
    return np.log(prob[:, 0] + prob[:, 2] * 0.5) - np.log(prob[:, 1] + prob[:, 2] * 0.5)


def assignment(scores):
    """Scores are X versus Y, columns are measurements of X and Y, in that order."""
    x, y = np.asarray(scores).reshape(-1, 2).T
    return {
        "single": ((x > 0).astype(float) + (y < 0)) / 2,
        "exchange": (x > y).astype(float),
        "both": ((x > 0) & (y < 0)).astype(float),
        "ties": ((x == 0).astype(float) + (y == 0)) / 2,
    }


def measurements(prob, query, y, w, size):
    """Per-pair means before any stratification. Empty directions abstain."""

    def reduce(value):
        return np.bincount(query, weights=value * w, minlength=size)

    if prob.ndim == 1:
        return assignment(reduce(prob))
    require(np.isfinite(prob).all() and (prob > 0).all(), "bad posterior")
    present = reduce(np.ones(len(w))) > 0
    observed = prob[np.arange(len(y)), y]
    common = y == 2
    p_common = np.where(common, prob[:, 2], prob[:, :2].sum(1))
    brier = (prob**2).sum(1) + 1 - 2 * observed
    local = {
        "nll": -np.log(observed),
        "brier": brier,
        "shared_nll": -np.log(p_common),
        "direction_nll": np.log(p_common) - np.log(observed),
        "exclusive_hit": (~common)
        * (
            (prob[:, 0] > prob[:, 1]) * (y == 0)
            + (prob[:, 1] > prob[:, 0]) * (y == 1)
            + 0.5 * (prob[:, 0] == prob[:, 1])
        ),
        "true_shared": common,
        "pred_shared": prob[:, 2],
    }
    result = assignment(reduce(margins(prob)))
    for name, val in local.items():
        grouped = reduce(val).reshape(-1, 2)
        grouped[~present.reshape(-1, 2)] = np.nan
        result[name] = grouped
    return result


def summarize(rows, mask):
    result = {key: float(np.nanmean(val[mask])) for key, val in rows.items()}
    if "true_shared" in result:
        result["exclusive_hit"] /= 1 - result["true_shared"]
    return result


def paired(full, control, components, mask):
    """Pairs, including both directions, stay together in each component resample."""
    keys = ("nll", "shared_nll", "direction_nll", "brier", "single", "exchange", "both")
    _, ids = np.unique(components[mask], return_inverse=True)
    numerators, denominators = [], []
    for key in keys:
        val = (full[key][mask] - control[key][mask]).reshape(len(ids), -1)
        numerators.append(np.bincount(ids, np.nansum(val, 1)))
        denominators.append(np.bincount(ids, np.isfinite(val).sum(1)))
    sums = np.stack([numerators, denominators], axis=2).transpose(1, 0, 2)
    total = sums.sum(0)
    mean = total[:, 0] / total[:, 1]
    rng = np.random.default_rng(924)
    draws = []
    for _ in range(32):
        s = sums[rng.integers(0, len(sums), (64, len(sums)))].sum(1)
        draws.append(s[:, :, 0] / s[:, :, 1])
    lo, hi = np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0)
    return {
        key: [float(d), float(low), float(high)] for key, d, low, high in zip(keys, mean, lo, hi, strict=True)
    }


def readout(pairs, complete, counts, predictions, query, y, w):
    rows = {key: measurements(p, query, y, w, 2 * len(pairs)) for key, p in predictions.items()}
    near = pairs["similarity"].to_numpy() >= 0.5
    tims = pairs["domain"].to_numpy() == "timstof"
    cluster = pairs["component"].to_numpy()
    report = {}
    for name, mask in {
        "all": np.ones(len(pairs), bool),
        "near": near,
        "tims": tims,
        "near_tims": near & tims,
        "other": ~tims,
        "complete": complete,
        "near_complete": near & complete,
    }.items():
        n = counts.reshape(-1, 2)[mask]
        stats = {
            "pairs": len(n),
            "components": len(np.unique(cluster[mask])),
            "observed": int(n.sum()),
            "empty": int((n == 0).sum()),
            **{key: summarize(table, mask) for key, table in rows.items()},
            "full_minus_support": paired(rows["full"], rows["support"], cluster, mask),
        }
        report[name] = stats
    return report


def run():
    torch.set_num_threads(grant())
    pairs, ids, rows, metadata = roster()
    sp = PackedSpectra.load(SPECTRA)
    sp.check(ids)
    for values in [sp.mz, sp.w, sp.off, sp.charge, sp.precursor_mz, sp.ce]:
        random_access(values)
    for col in [sp.charge, sp.domain_id, sp.adduct_id, sp.lib_id]:
        require((col[ids[::2]] == col[ids[1::2]]).all(), "unmatched source")
    ce = np.where(sp.ce[ids] > 0, sp.ce[ids], 0)
    require(np.array_equal(ce[::2], ce[1::2]), "energy mismatch")
    peaks = observations(sp, ids)
    y = presence_labels(ids, peaks.off, peaks.mz, sp.off, sp.mz, sp.w)
    release_random()
    print("observed", len(y), process(), flush=True)
    store = MolStore(mol_cache())
    status = store.status[rows]
    complete = (status.reshape(-1, 2) == 0).all(1)
    metadata["store"] = store.root.name
    metadata["status"] = np.bincount(status).tolist()
    evidence = graph_evidence(store, rows, sp, ids, peaks)
    release_random()
    require(np.isfinite(evidence).all() and np.isfinite(peaks.context).all(), "invalid ion features")
    print("evidence", evidence.shape, metadata["status"], process(), flush=True)
    held = pairs["fold"].to_numpy() == 0
    n = np.diff(peaks.off)
    group = np.repeat(held, 2)
    judge = np.repeat(group, n)
    train, test = np.flatnonzero(~judge), np.flatnonzero(judge)
    support = evidence[:, :, 0]
    hits = (support[:, 0] + 2 * support[:, 1]).astype(np.int64)
    table = frequency_table(hits[train], y[train], peaks.weight[train])
    predictions = {"vote": support[test, 0] - support[test, 1], "table": table[hits[test]]}
    parameters = {"frequency": table}
    traces = {}
    for arm, width in (("support", 1), ("full", len(EVIDENCE))):
        covariates = torch.from_numpy(np.ascontiguousarray(evidence[:, :, :width]))
        context = torch.from_numpy(peaks.context)
        model, trace = fit(covariates, context, torch.from_numpy(y), torch.from_numpy(peaks.weight), train)
        traces[arm] = trace
        parameters.update({f"{arm}.{k}": v.detach().numpy() for k, v in model.state_dict().items()})
        predictions[arm] = predict(model, covariates, context, test)
        print(arm, trace, process(), flush=True)
    query = np.repeat(np.arange(group.sum()), n[group])
    report = readout(
        pairs.filter(held), complete[held], n[group], predictions, query, y[test], peaks.weight[test]
    )
    with PARAMETERS.open("xb") as dst:
        np.savez(dst, **parameters)
    return dict(
        inputs=metadata,
        parameters=_sha(PARAMETERS),
        context=CONTEXT,
        evidence=EVIDENCE,
        fit_ions=len(train),
        fit_pairs=int((~held).sum()),
        train_loss=traces,
        results=report,
    )


def main():
    require(not REPORT.exists() and not PARAMETERS.exists(), "teacher already issued")
    start = monotonic()
    with Scope() as usage:
        result = run()
    result.update(wall=monotonic() - start, usage=usage.report(), process=process())
    with REPORT.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print("report", REPORT, _sha(REPORT), result["usage"])
    for key in ("all", "near"):
        print(key, result["results"][key])


if __name__ == "__main__":
    main()
