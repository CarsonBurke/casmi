"""Issue anonymous, permutation-checked held predictions before any truth join."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v34 import nomination_grid as training_grid
from scripts.v34 import nomination_hold as held
from scripts.v34 import nomination_hold_grid as grid
from scripts.v34 import nomination_model as model

GRID_SHA = "5980bb34db704f1e904214222d0806e78b2d29f6aada35f7a4e69b1d085c2eed"
VERIFY_SHA = "c35ae3ce034e0e06f7d8aa25f85051ed7213f155754545dbe6911580c92722c7"
TRAIN_GRID = "6e4de7cba2cfd365bbbc0dfbda08fd6e07ce2ef02b926698a80c49b74dc4b28c"
TAPE = held.ROOT / "issued.npz"
RECEIPT = held.ROOT / "issued.json"
ARMS = ("raw", "pair", "complete", "nominee", "independent", "selection")


def arrangement(start, second=False):
    """Canonical source indices in anonymous order. No key or answer is needed to permute."""
    n = np.diff(start)
    require(start[0] == 0 and (n >= 2).all(), "invalid held list")
    seed = int(GRID_SHA[16:32] if second else GRID_SHA[:16], 16)
    random = np.random.default_rng(seed)
    queries = random.permutation(len(n))
    group = np.repeat(np.argsort(queries), n)
    slots = np.lexsort((random.random(len(group)), group))
    return queries, slots, np.r_[0, n[queries].cumsum()]


def inputs(data, second=False):
    q, ix, start = arrangement(data["start"], second)
    src = data["ion_off"]
    lengths = np.diff(src)[ix]
    off = np.r_[0, lengths.cumsum()]
    take = np.arange(off[-1]) + np.repeat(src[ix] - off[:-1], lengths)
    arrays = start, off, data["obs"][take], data["global"][ix]
    for a in arrays:
        a.flags.writeable = False
    return q, ix, arrays


def score(fit, arrays):
    result = model.predict(fit, *arrays)
    require(
        tuple(result) == ARMS and np.array_equal(result["raw"], arrays[-1][:, 0]),
        "wrong arms or raw direction",
    )
    for k, x in result.items():
        require(
            x.shape == (arrays[0][-1],) and x.dtype == np.float64 and np.isfinite(x).all(),
            f"bad scores for {k}",
        )
    return result


def compare(a, b, start):
    """Require identical weak order even among nontop alternatives and exact ties."""
    shift = 0.0
    width = np.diff(start)
    for key in ARMS:
        first, second = a[key], b[key]
        maximum = float(np.max(abs(first - second)))
        require(maximum <= 1e-11, f"nonlocal score for {key}: {maximum}")
        shift = max(shift, maximum)
        for n in np.unique(width):
            slots = start[:-1][width == n, None] + np.arange(n)
            x, y = first[slots], second[slots]
            order = np.argsort(x, axis=1, kind="stable")
            left = np.diff(np.take_along_axis(x, order, axis=1), axis=1)
            right = np.diff(np.take_along_axis(y, order, axis=1), axis=1)
            require(np.array_equal(np.sign(left), np.sign(right)), f"ranking drift for {key}")
    return shift


def check(fit, data):
    q, loc, arrays = inputs(data)
    start, off, obs, g = arrays
    scores = score(fit, arrays)
    isolated = []
    widths, positions = np.unique(np.diff(start), return_index=True)
    for pos in positions:
        a, b = start[pos : pos + 2]
        sub = (start[pos : pos + 2] - a, off[a : b + 1] - off[a], obs[off[a] : off[b]], g[a:b])
        isolated.append(compare({k: x[a:b] for k, x in scores.items()}, score(fit, sub), sub[0]))
    _, other, second = inputs(data, second=True)
    reverse = np.argsort(other)[loc]
    repeat = {k: v[reverse] for k, v in score(fit, second).items()}
    delta = compare(scores, repeat, start)
    return dict(start=start, **scores), dict(
        max_isolation=max(isolated),
        widths=widths.tolist(),
        max_permutation=delta,
        queries=grid.digest(q),
        positions=grid.digest(loc),
    )


def issue(fit_path, fit_sha):
    require(not TAPE.exists() and not RECEIPT.exists(), "already issued")
    meta = json.loads(checked(fit_path, fit_sha).read_bytes())
    training = training_grid.receipt(training_grid.ROOT, TRAIN_GRID)
    require(
        meta["grid"] == TRAIN_GRID
        and training["role"] == "fit"
        and meta["loader"] == training["sources"]["assembler"] == held.digest(Path(training_grid.__file__))
        and meta["forward"] == training["forward"] == held.FORWARD
        and meta["pairs"] == training["pairs"] == held.PAIR_SHA
        and not meta["allow_promotion"]
        and not training["allow_promotion"],
        "incorrect fit grid or checkpoint",
    )
    fit = model.load(fit_path, fit_sha)
    require(tuple(model.ARMS) == ARMS, "changed model contract")
    verified = json.loads(checked(held.ROOT / "verified.json", VERIFY_SHA).read_bytes())
    _, data = grid.load(GRID_SHA)
    require(
        verified["sha"] == GRID_SHA and verified["arrays"] == {k: grid.digest(v) for k, v in data.items()},
        "held projection fingerprint mismatch",
    )
    del data["candidate"]
    outputs, checks = check(fit, data)
    with TAPE.open("xb") as out:
        np.savez(out, **outputs)
    return dict(
        schema="casmi.v34.nomination-held-issue.v1",
        grid=GRID_SHA,
        verified=VERIFY_SHA,
        fit=fit_sha,
        fit_grid=TRAIN_GRID,
        model=held.digest(Path(model.__file__)),
        issuer=held.digest(Path(__file__)),
        checks=checks,
        tape=held.digest(TAPE),
        allow_promotion=False,
        arms=ARMS,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit_path", type=Path)
    parser.add_argument("fit_sha")
    args = parser.parse_args()
    with Scope() as scope:
        out = issue(args.fit_path, args.fit_sha)
    out.update(usage=process(), scope=scope.report())
    print(json.dumps(dict(receipt=held.publish(RECEIPT, out), **out), allow_nan=False))
