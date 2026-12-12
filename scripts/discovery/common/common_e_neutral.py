"""Native common E control with no relative Spec2FP retrieval inputs.

This keeps the original batch shapes and reductions because rounding under
head compaction can change exact ties.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.discovery import common_e as e
from scripts.discovery import common_e_channel as channel
from scripts.discovery.common_e import require

ROOT = Path("data/tmp/discovery_common_e_neutral_20261211")
CONTROL = "ea9bb36d278c9d8135bdd85365fc39bf30365e5e870992541dbe3737d77fe77e"
BINDING = dict(
    schema="casmi.discovery.common-e-native-neutral.v1",
    parent=channel.PARENT,
    slots=e.SLOTS,
    forward=channel.FWD,
    prepared=channel.PREP,
    head=CONTROL,
    level=4.76,
    allow_promotion=False,
)


def load(receipt_sha, *, root=ROOT):
    """Return ll_fwd, log_L_E and delta_ll_E on all Direct rows after the native neutral pass."""
    meta = root / "receipt.json"
    require(e.sha(meta) == receipt_sha, "changed neutral receipt")
    info = json.loads(meta.read_bytes())
    require(all(info[k] == v for k, v in BINDING.items()), "different neutral endpoint")
    path = root / "scores.npz"
    require(e.sha(path) == info["predictions"], "changed neutral predictions")
    with np.load(path, allow_pickle=False) as z:
        scores = dict(z)
    e.validate(scores, e.N)
    require(
        info["arrays"] == {k: e.digest(x) for k, x in scores.items()}
        and np.array_equal(scores["ll_fwd"], e.load(channel.PARENT)["ll_fwd"]),
        "changed anchor",
    )
    return scores


def neutralize(bags):
    """A constant zero input becomes exactly 4.76 after the pinned valid-mean shift."""
    for b in bags:
        b["cand_phys_feat"][:, 8] = 0


def issue():
    import torch

    app = channel.audit_sources()
    require(e.sha(channel.INPUT) == channel.PREP, "changed native preparation")
    with np.load(channel.INPUT, allow_pickle=False) as z:
        bags, order = app.unflatten({k: z[k] for k in (*app.FIELDS, "p", "n", "order")})
    neutralize(bags)
    model = e.CommonEvidence(app.CHECKPOINT, "cuda")
    torch.cuda.synchronize()
    t = time.monotonic()
    raw = app.restore(model.score(bags), order)
    elapsed = time.monotonic() - t
    ctrl = channel.load(CONTROL)
    diff = float(np.max(abs(ctrl["delta_ll_E"] - raw["delta_ll_E"])))
    require(diff < 1e-5 and np.array_equal(ctrl["ll_fwd"], raw["ll_fwd"]), "unexpected native output")
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        folder = Path(tmp)
        pred = folder / "scores.npz"
        np.savez(pred, **raw)
        meta = dict(
            **BINDING,
            source=e.sha(__file__),
            predictions=e.sha(pred),
            max_delta=diff,
            arrays={k: e.digest(x) for k, x in raw.items()},
        )
        receipt = folder / "receipt.json"
        receipt.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
        pin = e.sha(receipt)
        os.rename(folder, ROOT)
    require(all(np.array_equal(x, raw[k]) for k, x in load(pin).items()), "wrong native readback")
    channel.INPUT.unlink()
    return dict(
        receipt=pin, max_delta=diff, score_s=elapsed, reserved=torch.cuda.max_memory_reserved() / 2**30
    )


def read(pin):
    from scripts.v34 import slate_prior

    m = slate_prior.receipt(channel.PRIOR)
    path = slate_prior.ROOT / "prior.npz"
    require(m["slots"] == e.SLOTS and e.sha(path) == m["predictions"], "wrong source tape")
    with np.load(path, allow_pickle=False) as z:
        start, owner, source = (z[k] for k in ("start", "owner", "channel"))
    readings = {}
    top = {}
    for name, arm in (
        ("original", e.load(channel.PARENT)),
        ("compact", channel.load(CONTROL)),
        ("native", load(pin)),
    ):
        score = arm["log_L_E"]
        best = top[name] = score == np.maximum.reduceat(score, start)[owner]
        count = np.add.reduceat(best.astype(int), start)
        leader = [
            float((np.add.reduceat((best & (source == i)).astype(int), start) / count).sum())
            for i in range(3)
        ]
        avg = [float(arm["delta_ll_E"][source == i].mean()) for i in range(3)]
        readings[name] = dict(leaders=leader, ties=int((count > 1).sum()), mean=avg)
    for name in ("original", "compact"):
        changed = np.logical_or.reduceat(top[name] != top["native"], start)
        readings[name]["different_from_native"] = int(changed.sum())
    return readings


def main():
    from casmi.usage import Scope, process

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("issue", "read"))
    p.add_argument("pin", nargs="?")
    args = p.parse_args()
    with Scope() as scope:
        if args.task == "issue":
            import torch

            torch.set_num_threads(1)
            result = issue()
        else:
            result = read(args.pin)
    print(json.dumps(dict(**result, usage=process(), scope=scope.report()), allow_nan=False))


if __name__ == "__main__":
    main()
