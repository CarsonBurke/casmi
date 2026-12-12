"""Replay the sealed multiple-choice observation and score grids without using the issuing judge."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.v34 import nomination_audit as audit

CENSUS = "b67a3ab1b2f53910a8f167a628fa0fcc44099d6f88f2f5ba1e729b01ebb7ee98"
GRIDS = {
    "fit": "6e4de7cba2cfd365bbbc0dfbda08fd6e07ce2ef02b926698a80c49b74dc4b28c",
    "held": "5980bb34db704f1e904214222d0806e78b2d29f6aada35f7a4e69b1d085c2eed",
}
SEALED = "14ff310621269abce64ce18c4d01a998c399991289defb1091e5e0c2c0a94a2f"
ARMS = ("raw", "pair", "complete", "nominee", "independent", "selection")


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def chunks(off, index, lengths):
    """Centroid locations by rectangular local ordinal, independent of a flattened ragged gather."""
    local = np.arange(lengths.max(initial=0))
    return (off[index, None] + local)[local < lengths[:, None]]


def weight_drift(start, off, obs, owner, candidate):
    """Query-only negative controls using exact centroid-weight vectors, independent of candidate identity."""
    signatures = np.zeros(len(owner), dtype=np.uint64)
    for i, (a, b) in enumerate(zip(off[:-1], off[1:], strict=True)):
        signatures[i] = int.from_bytes(
            hashlib.blake2b(obs[a:b, 7].tobytes(), digest_size=8).digest(), "little"
        )
    counts = np.unique(np.rec.fromarrays((owner, signatures)), return_inverse=True, return_counts=True)
    k = counts[2][counts[1]]
    size = np.diff(start)
    true = candidate == owner
    multi = size >= 4
    varies = k[true] != size
    x, y = signatures[candidate // 2 == owner // 2].reshape(-1, 2).T
    reused = (x == y) & (k[true] == 2) & multi
    result = dict(
        exact_consistency=bool(not varies.any()),
        any_difference=int(varies.sum()),
        multi_difference=int((varies & multi).sum()),
        pair_only=int(reused.sum()),
        original_disagreement=int((x != y).sum()),
    )
    score_options = {"uniform": np.zeros(len(k)), "twice": (k == 2).astype(float), "rare": -k.astype(float)}
    for name, score in score_options.items():
        result[name] = payoffs(start, true, score)[multi, :2].mean(0).tolist()
    return result


def physical(data, old, off, original, ids, rows, extra):
    start = data["start"]
    owner = np.repeat(np.arange(len(ids)), np.diff(start))
    candidate = data["candidate"]
    src = original[owner]
    counts = np.diff(off)[src]
    dst = data["ion_off"]
    require(np.array_equal(dst, np.r_[0, counts.cumsum()]), "peak counts drift")
    # Classify by physical row identity, not a local slot or a supplied provenance bit.
    pair = rows.reshape(-1, 2)[owner // 2]
    x, y = (rows[candidate, None] == pair).T
    prior = np.flatnonzero(x | y)
    fresh = np.flatnonzero(~(x | y))
    require(np.array_equal(owner[prior], np.repeat(np.arange(len(ids)), 2)), "reused slot count changed")
    require(np.all(x[prior[::2]]) and np.all(y[prior[1::2]]), "misordered graph columns")
    fresh = fresh[np.lexsort((ids[owner[fresh]], rows[candidate[fresh]]))]
    require(np.array_equal(fresh, extra["position"]), "displaced incremental measurement")
    for pos, values in ((prior, old["global"][original].reshape(-1, 4)), (fresh, extra["global"])):
        require(np.array_equal(data["global"][pos], values), "misplaced global vector")
    require(len(extra["obs"]) == counts[fresh].sum(), "wrong incremental length")
    count_drift = 0
    maximum = 0.0
    close = True
    for pos, is_old in ((prior, True), (fresh, False)):
        cursor = 0
        for a in range(0, len(pos), 1536):
            index = pos[a : a + 1536]
            n = counts[index]
            target = chunks(dst, index, n)
            base = chunks(off, src[index], n)
            truth = (
                old["obs"][base, np.repeat(y[index].astype(int), n)]
                if is_old
                else extra["obs"][cursor : cursor + len(target)]
            )
            require(np.array_equal(data["obs"][target], truth), "displaced ion evidence")
            # Distinguish every byte change from differences outside the model contract.
            maximum = max(maximum, float(np.abs(truth[:, 7] - old["obs"][base, 0, 7]).max(initial=0)))
            close &= np.allclose(truth[:, 7], old["obs"][base, 0, 7], rtol=1e-5, atol=1e-6)
            count_drift += int(np.count_nonzero(truth[:, 7] != old["obs"][base, 0, 7]))
            cursor += len(target)
    return dict(
        slots=len(owner),
        ion_rows=int(dst[-1]),
        reused=len(prior),
        extra=len(fresh),
        unequal_weight=count_drift,
        max_abs_weight=maximum,
        close=bool(close),
        diagnostic=weight_drift(start, dst, data["obs"], owner, candidate),
        raw=digest(data["global"][:, 0]),
    )


def projection(role, census, pairs, parent, old, off):
    from scripts.v34 import nomination_grid, nomination_hold_grid

    sha = GRIDS[role]
    if role == "fit":
        data, root = nomination_grid.load(sha), nomination_grid.ROOT
    else:
        (_, data), root = nomination_hold_grid.load(sha), nomination_hold_grid.ROOT
    proof = json.loads(checked(root / "receipt.json", sha).read_bytes())
    d = proof.get("identity", proof)
    require(
        d["pairs"] == audit.COHORT
        and d["forward"] == parent["inputs"]["checkpoint"]
        and d["training"] == audit.ARCHIVE
        and proof["graph_first"] is True
        and d["global_channels"] == parent["global_channels"]
        and d["obs_channels"] == parent["obs_channels"],
        "incompatible physical sources",
    )
    keep = np.repeat((pairs["fold"].to_numpy() == 0) == (role == "held"), 2)
    original = np.flatnonzero(keep)
    ids = pairs.select("s", "t").to_numpy().ravel()[keep].astype(np.int64)
    rows = pairs.select("row_x", "row_y").to_numpy().ravel()[keep].astype(np.int64)
    h = hashlib.sha256()
    for arr in (original, ids, rows, data["start"], data["candidate"]):
        h.update(np.ascontiguousarray(arr, dtype=np.int64))
    require(h.hexdigest() == census["axes"][role]["axis"], "audit axis mismatch")
    # Both public loaders have already checked the signed tensors. Read back their storage order separately.
    extra = {k: np.load(root / f"{k}.npy", mmap_mode="r") for k in ("position", "obs", "global")}
    out = physical(data, old, off, original, ids, rows, extra)
    print("weight diagnostic", role, out, flush=True)
    require(out["close"], "weights exceed model tolerance")
    return out, data


def restore(scores, start, anonymized_start, query, slots):
    n = len(start) - 1
    require(
        np.array_equal(np.sort(query), np.arange(n))
        and np.array_equal(np.sort(slots), np.arange(start[-1]))
        and anonymized_start[0] == 0
        and np.array_equal(np.diff(anonymized_start), np.diff(start)[query])
        and np.array_equal(
            np.searchsorted(start[1:], slots, side="right"), np.repeat(query, np.diff(anonymized_start))
        ),
        "invalid anonymous order",
    )
    require(scores.shape == slots.shape and np.isfinite(scores).all(), "incomplete scores")
    return scores[np.argsort(slots)]


def payoffs(start, target, scores):
    """Enumerate each tied rank's credit directly. One truth supplied per scan."""
    width = np.diff(start)
    require(
        len(width)
        and (width >= 2).all()
        and start[0] == 0
        and scores.shape == target.shape == (start[-1],)
        and target.dtype == bool
        and np.isfinite(scores).all()
        and np.all(np.add.reduceat(target.astype(int), start[:-1]) == 1),
        "missing, duplicated or unscored target",
    )
    output = np.empty((len(width), 3))
    for k in np.unique(width):
        selected = width == k
        ix = start[:-1][selected, None] + np.arange(k)
        z = scores[ix]
        answer = z[target[ix]][:, None]
        above = (z > answer).sum(1)
        tied = (z == answer).sum(1)
        rank = np.arange(1, k + 1)
        support = (rank > above[:, None]) & (rank <= (above + tied)[:, None])
        output[selected, 0] = (support / rank).sum(1) / tied
        output[selected, 1] = (above == 0) / tied
        output[selected, 2] = np.logaddexp.reduce(z - answer, axis=1)
    return output


def contrast(delta, tags):
    _, inverse, n = np.unique(tags, return_counts=True, return_inverse=True)
    require(len(n) > 1 and np.isfinite(delta).all(), "degenerate comparison")
    change = np.bincount(inverse, weights=delta)
    keep_one_out = (change.sum() - change) / (len(delta) - n)
    return dict(
        mean=float(delta.mean()),
        better=int((delta > 0).sum()),
        worse=int((delta < 0).sum()),
        groups=len(n),
        changing=int(np.count_nonzero(change)),
        leave_one_out=[float(keep_one_out.min()), float(keep_one_out.max())],
    )


def reconcile(data, census, p):
    from scripts.v34 import nomination_hold_issue as issue
    from scripts.v34 import nomination_model as model

    proof = json.loads(checked(issue.RECEIPT, SEALED).read_bytes())
    require(
        proof["grid"] == GRIDS["held"]
        and proof["fit_grid"] == GRIDS["fit"]
        and proof["allow_promotion"] is False
        and tuple(proof["arms"]) == ARMS,
        "wrong held issuer",
    )
    checked(Path(model.__file__), proof["model"])
    checked(Path(issue.__file__), proof["issuer"])
    fit = json.loads(checked(issue.held.nomination.OUT / "fit.json", proof["fit"]).read_bytes())
    require(
        fit["role"] == "fit"
        and fit["folds"] == [1, 2, 3, 4]
        and fit["grid"] == GRIDS["fit"]
        and fit["pairs"] == audit.COHORT
        and fit["issuer"] == proof["model"],
        "fit ancestry",
    )
    start = data["start"]
    q, slots, anonymous = issue.arrangement(start)
    require(
        digest(q) == proof["checks"]["queries"] and digest(slots) == proof["checks"]["positions"],
        "arrangement mismatch",
    )
    width = np.diff(start)
    owner = np.repeat(np.arange(len(width)), width)
    truth = p.select("owner_x", "owner_y").to_numpy().ravel()
    target = truth[owner] == truth[data["candidate"]]
    raw = data["global"][:, 0].astype(float)
    # Canonical row order here, independent linear readout from trained coefficients.
    x = model.features(start, data["ion_off"], data["obs"], data["global"])
    max_error = 0.0
    pay = {}
    with np.load(checked(issue.TAPE, proof["tape"]), allow_pickle=False) as tape:
        require(np.array_equal(tape["start"], anonymous), "changed issued row offsets")
        for arm in ARMS:
            z = restore(tape[arm], start, tape["start"], q, slots)
            if arm == "raw":
                require(np.array_equal(z, raw), "reversed raw scores")
                predicted = raw
            else:
                weights = fit["model"][arm]
                design = np.clip(x / np.asarray(weights["scale"]), -8, 8)
                predicted = raw + np.einsum("ij,j->i", design, weights["beta"])
            error = float(np.max(abs(z - predicted)))
            require(error <= 1e-11, "score readout changed")
            max_error = max(max_error, error)
            pay[arm] = payoffs(start, target, z)
            require(
                np.array_equal(pay[arm][:, :2], payoffs(start, target, predicted)[:, :2]), "target rank drift"
            )
    bad = np.unpackbits(np.frombuffer(bytes.fromhex(census["held_bad_component_hex"]), np.uint8)).astype(bool)
    require(bad.shape == width.shape, "wrong held exclusion length")
    tags = np.repeat(p["component"].to_numpy(), 2)
    near = np.repeat(p["similarity"].to_numpy() >= 0.5, 2)
    groups = {}
    for name, mask in (
        ("multi", width >= 4),
        ("clean_multi", (width >= 4) & ~bad),
        ("near_multi", (width >= 4) & near),
        ("wide", width >= 10),
        ("two", width == 2),
    ):
        delta = pay["selection"][mask, 0] - pay["complete"][mask, 0]
        groups[name] = dict(
            queries=int(mask.sum()),
            scores={k: v[mask].mean(0).tolist() for k, v in pay.items()},
            selection_minus_complete=contrast(delta, tags[mask]),
        )
    return dict(readout_max_error=max_error, metrics=["mrr", "top1", "nll"], groups=groups)


def main():
    from scripts.v34 import nomination

    dest = audit.ROOT / "replay.json"
    require(not dest.exists(), "replay already issued")
    with usage.Scope() as scope:
        census = json.loads(checked(audit.ROOT / "census.json", CENSUS).read_bytes())
        pairs = pl.read_parquet(checked(nomination.PAIR_PATH, audit.COHORT))
        parent = json.loads(checked(audit.ARCHIVE_PATH / "receipt.json", audit.ARCHIVE).read_bytes())
        require(
            parent["candidate_order"] == ["x", "y"] and parent["global_channels"][0] == "ll_fwd", "sign drift"
        )
        off = np.load(
            checked(nomination.judge.INPUT / "off.npy", parent["inputs"]["offset_file"]), mmap_mode="r"
        )
        old = {
            k: np.load(checked(audit.ARCHIVE_PATH / f"{k}.npy", parent["files"][f"{k}.npy"]), mmap_mode="r")
            for k in ("obs", "global")
        }
        result = {}
        for role in ("fit", "held"):
            result[role], data = projection(role, census, pairs, parent, old, off)
            print(role, result[role], usage.process(), flush=True)
            if role == "held":
                result["sealed"] = reconcile(data, census, pairs.filter(pl.col("fold") == 0))
            del data
    result.update(
        grids=GRIDS,
        census=CENSUS,
        archive=audit.ARCHIVE,
        issue=SEALED,
        source=receipt.file_digest(Path(__file__)),
        scope=scope.report(),
        process=usage.process(),
    )
    receipt.write(dest, result)
    print(receipt.file_digest(dest), result["sealed"]["groups"]["multi"], usage.process(), scope.report())


if __name__ == "__main__":
    main()
