"""Issue calibrated common evidence. Only raw log_L_E bypasses development label calibration."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi.usage import Scope, process
from scripts.discovery import common_e
from scripts.v34 import slate_inputs
from scripts.v35 import common_calibration as cal
from scripts.v35 import common_calibration_archive as archive
from scripts.v35.common_calibration import checked, digest, require

OPERATOR = "670bb18e3c8dbbef12a0f51cdda8e5a08cc8ba18d3a745de535cecb3e2b87fe8"
SCHEMA = "casmi.v35.common-calibration.v1"
EXPOSURE = {
    "ll_E": "other evaluation folds",
    "full_ll_E": "all evaluation outcomes",
    "log_L_E": "unmodified common E without Part 5",
}


def _array(folder, meta, name):
    key = name + ".npy"
    return np.load(checked(folder / key, meta["files"][key]), allow_pickle=False)


def aggregate(values, start, mh):
    """Reduce ordered scan values to sum, max and two adduct means."""
    require(
        values.ndim == 1
        and np.isfinite(values).all()
        and mh.shape == values.shape
        and mh.dtype == bool
        and start[0] == 0
        and np.all(np.diff(start) > 0)
        and start[-1] < len(values),
        "partial Forward observations",
    )
    output = [np.add.reduceat(values, start), np.maximum.reduceat(values, start)]
    for mask in (mh, ~mh):
        count = np.add.reduceat(mask, start)
        total = np.add.reduceat(np.where(mask, values, 0.0), start)
        output.append(np.divide(total, count, out=np.full(len(start), np.nan), where=count > 0))
    return np.column_stack(output)


def summaries(arm, forward, projection, mh):
    if arm == "v8":
        from scripts.v35 import common_forward

        root = common_forward.ROOT
        meta = json.loads(checked(root / "receipt.json", forward).read_bytes())
        require(
            all(meta[k] == v for k, v in common_forward.CONTRACT.items())
            and tuple(meta["slot_channels"]) == cal.AGG,
            "changed v8 observation contract",
        )
        return _array(root, meta, "slots")
    require(arm == "v10_48" and forward == common_e.CORRECTED, "unknown comparison arm")
    root = slate_inputs.ROOT / "physics_domains"
    meta = json.loads(checked(root / "receipt.json", forward).read_bytes())
    require(
        meta["projection"] == cal.PROJECTION and meta["global_channels"][0] == "ll_fwd",
        "changed v10 observation contract",
    )
    values = _array(root, meta, "global")[:, 0]
    slot = _array(slate_inputs.ROOT, projection, "slot_instance")
    scan = _array(slate_inputs.ROOT, projection, "scan_ids")[slot]
    start = _array(slate_inputs.ROOT, projection, "slot_off")[:-1]
    return aggregate(values[slot].astype(float), start, mh[scan])


def project(arm, evidence):
    data = json.loads(checked(archive.ARCHIVE, OPERATOR).read_bytes())
    meta = json.loads(checked(slate_inputs.ROOT / "receipt.json", cal.PROJECTION).read_bytes())
    owner = _array(slate_inputs.ROOT, meta, "owner")
    e = common_e.load(evidence, arm)
    issued = json.loads(checked(common_e.ROOT / arm / "receipt.json", evidence).read_bytes())
    require(
        issued["direction"] == "higher"
        and issued["precision"] == "float32"
        and issued["checkpoint"] == cal.CHECKPOINT
        and meta["slots"] == issued["slots"] == data["slots"] == cal.SLOTS
        and issued["projection"] == cal.PROJECTION == data["projection"]
        and tuple(data["terms"]) == cal.TERMS
        and tuple(data["aggregates"]) == cal.AGG
        and data["max_abs"] < 1e-9
        and data["all_data_sha"] == cal.PRIOR,
        "mismatched calibration projection",
    )
    fwd = summaries(arm, issued["forward"], meta, np.asarray(data["mh"]))
    require(
        fwd.dtype == np.float64
        and fwd.shape == (cal.N, 4)
        and np.array_equal(fwd[:, 0].astype(np.float32), e["ll_fwd"]),
        "different Forward anchor",
    )
    x = cal.design(e["log_L_E"], fwd, np.asarray(data["regime"])[owner])
    fold = np.asarray(data["fold"])[owner]
    scores = {
        "ll_E": cal.apply(x, fold, np.asarray(data["recovered"])),
        "full_ll_E": x @ np.asarray(data["all_data"]),
    }
    return scores, issued["forward"]


def validate(scores, n):
    require(
        set(scores) == {"ll_E", "full_ll_E"}
        and all(a.shape == (n,) and a.dtype == np.float64 and np.isfinite(a).all() for a in scores.values()),
        "invalid calibrated vectors",
    )


def load(receipt_sha, arm="v8", *, engineering=False):
    """Default OOF coefficients match the original five-fold selection.

    Both ll_E and the optional all-data control full_ll_E are engineering
    diagnostics only. log_L_E is verified against the original E source.
    For explicit isolation from calibration use common_e.load directly.
    """
    require(arm in common_e.ARMS, "unknown E arm")
    root = cal.ROOT / arm
    meta = json.loads(checked(root / "receipt.json", receipt_sha).read_bytes())
    require(
        meta["schema"] == SCHEMA
        and meta["projection"] == cal.PROJECTION
        and meta["slots"] == cal.SLOTS
        and meta["arm"] == arm
        and meta["operator"] == OPERATOR
        and meta["exposure"] == EXPOSURE
        and meta["allow_promotion"] is False
        and meta["direction"] == "higher",
        "wrong calibrated axis or exposure",
    )
    with np.load(checked(root / "scores.npz", meta["predictions"]), allow_pickle=False) as z:
        require(len(z.files) == 2, "ambiguous archive")
        d = dict(z)
    validate(d, cal.N)
    e = common_e.load(meta["evidence"], arm)
    d["log_L_E"] = e["log_L_E"]
    require({k: common_e.digest(v) for k, v in d.items()} == meta["arrays"], "wrong array digests")
    if not engineering:
        del d["full_ll_E"]
    return d


def issue(arm, evidence):
    require(arm in common_e.ARMS and not (cal.ROOT / arm).exists(), "calibration already issued")
    d, forward = project(arm, evidence)
    validate(d, cal.N)
    raw = common_e.load(evidence, arm)["log_L_E"]
    with TemporaryDirectory(dir=cal.ROOT) as tmp:
        root = Path(tmp)
        np.savez(root / "scores.npz", **d)
        meta = dict(
            schema=SCHEMA,
            arm=arm,
            evidence=evidence,
            forward=forward,
            operator=OPERATOR,
            projection=cal.PROJECTION,
            slots=cal.SLOTS,
            exposure=EXPOSURE,
            allow_promotion=False,
            direction="higher",
            source=digest(Path(__file__)),
            predictions=digest(root / "scores.npz"),
            arrays={k: common_e.digest(v) for k, v in (d | {"log_L_E": raw}).items()},
        )
        receipt = root / "receipt.json"
        receipt.write_text(json.dumps(meta, sort_keys=True, allow_nan=False))
        sha = digest(receipt)
        os.rename(root, cal.ROOT / arm)
    return sha


def comparison(p, new):
    """Measure likelihood transfer on known keys, independently of outcomes."""
    from scripts.v35 import likelihood_proxy as lp

    known = p["channel"] != 2
    shared = p["channel"] == 1
    owner, start, y = p["owner"], p["start"], p["ll_E"]
    i, j, same = lp.pairs(owner, p["formula_id"], known, np.where(shared, 0, -1))
    old = y[i] - y[j]
    pred = new[i] - new[j]
    credit = 0.5 + 0.5 * np.sign(old) * np.sign(pred)
    groups = {
        "all": known,
        "shared": shared,
        "exclusive": known & ~shared,
        "generated": known & p["generated"],
        "catalogue": known & ~p["generated"],
        "shared_generated": shared & p["generated"],
        "shared_catalogue": shared & ~p["generated"],
    }
    diff = new - y
    avg = np.add.reduceat(np.where(known, diff, 0.0), start) / np.add.reduceat(known, start)
    result = {}
    for name, mask in groups.items():
        part = diff[mask]
        if len(part):
            result[name] = dict(
                n=len(part),
                bias=float(part.mean()),
                mae=float(np.abs(part).mean()),
                centered_mae=float(np.abs(part - avg[owner[mask]]).mean()),
                rmse=float(np.sqrt(np.mean(part**2))),
            )
    for name, mask in (
        ("pairs", old != 0),
        ("same", (old != 0) & same),
        ("near", (old != 0) & (abs(old) <= 1)),
    ):
        result[name] = dict(
            n=int(mask.sum()),
            credit=float(credit[mask].sum()),
            rate=float(credit[mask].mean()) if mask.any() else None,
        )
    original = known & (y == np.maximum.reduceat(np.where(known, y, -np.inf), start)[owner])
    leader = known & (new == np.maximum.reduceat(np.where(known, new, -np.inf), start)[owner])
    matched = np.add.reduceat((leader & original).astype(int), start) / np.add.reduceat(
        leader.astype(int), start
    )
    had_shared = np.logical_or.reduceat(original & shared, start)
    result["leader"] = dict(
        owners=len(start),
        credit=float(matched.sum()),
        shared=int(had_shared.sum()),
        shared_credit=float(matched[had_shared].sum()),
    )
    result["replace_shared_only"] = lp.top(owner, known, np.where(shared, 0, -1), y, new)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=common_e.ARMS)
    parser.add_argument("evidence")
    args = parser.parse_args()
    with Scope() as scope:
        sha = issue(args.arm, args.evidence)
        print("issued", sha, flush=True)
        data = load(sha, args.arm, engineering=True)
        p = archive.retained()
        result = {k: comparison(p, data[k]) for k in ("ll_E", "full_ll_E")}
    result.update(receipt=sha, usage=process(), scope=scope.report())
    path = cal.ROOT / args.arm / "comparison.json"
    with path.open("x") as stream:
        json.dump(result, stream, sort_keys=True, allow_nan=False)
    print("comparison", digest(path), result["usage"], result["ll_E"])


if __name__ == "__main__":
    main()
