"""Conditional discrimination of locked V34 predictions against global Forward evidence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import process
from scripts.v33 import response_transfer as judge
from scripts.v33.blind_split import _sha

SIGNED = "dbe1d2cbaf031357a78a0a3e23875f1c910c38cb6fcd4186625c06889386130c"
READ = "5136a97046ba293923c41608f7f3fa72cad19d7a38e4eb3464c9c6d8f35eb5e7"
ROOT = judge.ROOT


def quartile(channel, signal):
    """Rank boundaries on all candidate comparisons. Never use judged outcomes."""
    bins = np.empty(len(signal), np.int64)
    for value in np.unique(channel):
        selected = channel == value
        values = signal[selected]
        edges = np.quantile(values, [0.25, 0.50, 0.75], method="inverted_cdf")
        bins[selected] = np.searchsorted(edges, values, side="left")
    return bins


def compare(scores, positive, negative, groups, cell, bootstrap):
    """AUC among comparisons in the same stratum from different owner families."""
    i, j = np.nonzero(
        positive[:, None]
        & negative[None, :]
        & (cell[:, None] == cell[None, :])
        & (groups[:, None] != groups[None, :])
    )
    require(len(i) > 0, "empty matched comparison")
    names = list(scores)
    z = np.column_stack(list(scores.values()))
    a, b = z[i], z[j]
    wins = (a > b).astype(float) + 0.5 * (a == b)
    estimate = wins.mean(0)
    diff = wins[:, names.index("full")] - wins[:, names.index("forward")]
    ag, bg = groups[i], groups[j]
    # A single family draw changes all pair counts containing any owner in that family.
    lohi = []
    for offset in range(0, len(bootstrap), 128):
        block = bootstrap[offset : offset + 128]
        weights = block[:, ag] * block[:, bg]
        total = weights.sum(1)
        valid = total > 0
        lohi.append((weights @ diff)[valid] / total[valid])
    delta = np.concatenate(lohi)
    require(len(delta), "all bootstrap draws empty")
    return dict(
        comparisons=len(i),
        correct=int(np.unique(i).size),
        wrong=int(np.unique(j).size),
        wrong_families=int(np.unique(bg).size),
        valid_draws=len(delta),
        auc=dict(zip(names, estimate.tolist(), strict=True)),
        delta=float(diff.mean()),
        ci95=np.quantile(delta, [0.025, 0.975]).tolist(),
    )


def measure(fixed, margins, mask, previous, groups, draws):
    pairs = fixed["pairs"][mask]
    owner, first, second = pairs.T
    channel = fixed["generated"][first].astype(int)
    gap = fixed["score"][first] - fixed["score"][second]
    scores = {"gap": gap, **{name: data[mask] for name, data in margins.items()}}
    by_gap = 4 * channel + quartile(channel, gap)
    by_forward = 4 * by_gap + quartile(channel, scores["forward"])
    bins = dict(channel=channel, gap=by_gap, gap_forward=by_forward)
    y, n = fixed["truth"][first], fixed["truth"][second]
    require(not (y & n).any() and len(np.unique(owner[y | n])) == (y | n).sum(), "repeated owner")
    raw = {k: judge.legacy.rank_auc(s[y], s[n]) for k, s in scores.items()}
    for k in margins:
        require(raw[k] == previous[k]["all"]["rank_auc"], "different AUC from transfer archive")
    bound = {k: compare(scores, y, n, groups[owner], c, draws) for k, c in bins.items()}
    return dict(all=raw, **bound)


def run():
    receipt = json.loads(checked(ROOT / "receipt.json", judge.RECEIPT).read_bytes())
    with np.load(checked(ROOT / "judge.npz", receipt["judge"]), allow_pickle=False) as f:
        fixed = dict(f)
    path = ROOT / f"score_{SIGNED}_physics.json"
    primary = json.loads(checked(path, READ).read_bytes())
    require(primary["forward"] == judge.CLOSURE and primary["tape"] == SIGNED, "unbound report")
    votes = judge.read_predictions(ROOT.parent / "v34_finals_20261211/signed.npz", SIGNED)

    def load(name):
        return np.load(checked(ROOT / name, receipt["files"][name]), allow_pickle=False)

    votes["local_query"] = load("prior.npy")
    off, duel = load("off.npy"), load("duel_off.npy")
    margins = {
        k: judge.aggregate(a, off, duel, fixed["sign"], global_scan=k in ("forward", "observed"))
        for k, a in votes.items()
    }
    labels, groups = np.unique(fixed["family"], return_inverse=True)
    bootstrap = (
        np.random.default_rng(20261211)
        .multinomial(len(labels), np.full(len(labels), 1 / len(labels)), size=4096)
        .astype(np.float64)
    )
    support = judge.eligibility(fixed, True)
    rows = {}
    for scope in ("strict", "skeleton"):
        for name in ("cross", "within"):
            row = measure(
                fixed,
                margins,
                fixed[name] & support[scope],
                primary[scope]["summary"][name],
                groups,
                bootstrap,
            )
            rows[scope + "_" + name] = row
            print(scope, name, row["gap"], flush=True)
    result = dict(
        read=READ,
        scores=rows,
        source=_sha(Path(__file__)),
        usage=process(),
        allow_promotion=False,
    )
    target = ROOT / "auc.json"
    with target.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(_sha(target), result["usage"])


if __name__ == "__main__":
    run()
