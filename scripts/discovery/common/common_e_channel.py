"""Direct sensitivity of common E to the three Spec2FP retrieval inputs.

One frozen comparative pass supplies the final normalization input. The
retrieval value enters E only here, as the raw level and two contrasts.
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
from scripts.discovery.common_e import require

PARENT = "fa6c32786fac5e2382060c31311d3e5e04e9f3c33f98c6a604714c54b66cace2"
FWD = "879662f99ef89d5bc97ae2bd9610f17425f9c43c2f7aec994bd74a6dbc5c30ea"
PREP = "750aee4c2baad029ba10109e6758a9163eb7b99e948d21423c8d2cdd431b450f"
PRIOR = "e1b477c981dcf444223bc7ff10d2451b9b55b800482afeea90fa260fe2a614d6"
ROOT = Path("data/tmp/discovery_common_e_channel_20261211")
INPUT = e.ROOT / "v8.inputs.npz"
SCHEMA = "casmi.discovery.common-e-neutral.v1"


def load(receipt_sha, *, root=ROOT):
    """Same three vectors as common_e.load, all retrieval contrasts removed."""
    path = root / "receipt.json"
    require(e.sha(path) == receipt_sha, "changed channel receipt")
    m = json.loads(path.read_bytes())
    require(
        m["schema"] == SCHEMA
        and m["parent"] == PARENT
        and m["slots"] == e.SLOTS
        and m["allow_promotion"] is False
        and m["channel"] == [4.76, 0.0, 0.0],
        "wrong intervention",
    )
    archive = root / "scores.npz"
    require(e.sha(archive) == m["predictions"], "changed neutral likelihood")
    with np.load(archive, allow_pickle=False) as z:
        scores = dict(z)
    e.validate(scores, e.N)
    require(
        m["arrays"] == {k: e.digest(x) for k, x in scores.items()}
        and np.array_equal(scores["ll_fwd"], e.load(PARENT)["ll_fwd"]),
        "different anchor",
    )
    return scores


def audit_sources():
    from scripts.discovery import common_e_issue as app
    from scripts.discovery import live_evidence

    m = json.loads((e.ROOT / "v8/receipt.json").read_bytes())
    e.load(PARENT)
    require(
        m["forward"] == FWD
        and m["prepared"] == PREP
        and m["sources"]
        == dict(
            producer=e.sha(app.__file__),
            kernel=e.sha(e.__file__),
            reader=e.READER,
            alignment=e.sha(live_evidence.__file__),
        ),
        "changed common inputs",
    )
    return app


def projected(model, bags):
    """Return the exact score and eight head conditions in input slot order."""
    import torch
    from torch.nn import functional as F

    net = model.model
    cfg = net.cfg
    require(
        not net.training and cfg.cand_phys_dim == 16 and cfg.center_output and net.frag_head is None,
        "unexpected E head",
    )
    captured = []
    hook = net.head_norm.register_forward_pre_hook(lambda _net, args: captured.append(args[0]))
    try:
        actual = model.score(bags)
    finally:
        hook.remove()
    counts = np.array([len(b["ll_fwd"]) for b in bags])
    start = counts.cumsum() - counts
    # Reconstruct the batching permutation. Retain each valid row, never a padding token.
    targets = []
    for ids, block in zip(e.batches(bags), captured, strict=True):
        b, k, d = block.shape
        require(b == len(ids) and k == max(counts[ids]), "changed common batching")
        for i in ids:
            targets.append(np.where(np.arange(k) < counts[i], start[i] + np.arange(k), -1))
    target = np.concatenate(targets)
    live = np.flatnonzero(target >= 0)
    src = live[np.argsort(target[live])]
    require(np.array_equal(target[src], np.arange(counts.sum())), "dropped hidden rows")
    axis = np.repeat(np.arange(len(counts)), counts)
    k = int(counts.max())
    dst = axis * k + np.arange(len(axis)) - start[axis]
    idx = torch.as_tensor(dst, device=model.device)
    scale = torch.as_tensor(counts[:, None], device=model.device, dtype=torch.float32)
    with torch.inference_mode():
        fused = torch.cat([x.flatten(0, 1) for x in captured], 0).index_select(
            0, torch.as_tensor(src, device=model.device)
        )
        first = 2 * cfg.d_model + 4 + 3 * int(cfg.use_ref_peak_channel)
        require(first + 3 * cfg.cand_phys_dim == fused.size(1), "unexpected physical features")
        deltas = []
        for subset in range(8):
            x = fused.clone()
            for i, neutral in enumerate((4.76, 0.0, 0.0)):
                if not subset & (1 << i):
                    x[:, first + 8 + i * cfg.cand_phys_dim] = neutral
            raw = net.head_out(net.head_drop(F.gelu(net.head_fc1(net.head_norm(x))))).squeeze(1)
            if cfg.residual_clip > 0:
                raw = cfg.residual_clip * torch.tanh(raw / cfg.residual_clip)
            values = raw.new_zeros(k * len(counts)).index_copy_(0, idx, raw).view(len(counts), k)
            centered = values - values.sum(1, keepdim=True) / scale
            deltas.append(centered.flatten().index_select(0, idx))
        out = torch.stack(deltas).cpu().numpy().astype(np.float64)
    require(np.max(abs(out[-1] - actual["delta_ll_E"])) <= 2e-5, "head replay mismatch")
    return actual, out


def intervention(actual, delta):
    x = actual["ll_fwd"]
    scores = dict(
        ll_fwd=x, delta_ll_E=delta, log_L_E=(x.astype(np.float32) + delta.astype(np.float32)).astype(float)
    )
    e.validate(scores, len(x))
    return scores


def contributions(out):
    """Average over all six orders of restoring level, all and same-formula margins."""
    require(len(out) == 8 and np.isfinite(out).all(), "expected eight head evaluations")
    parts = np.zeros((3, out.shape[1]), float)
    for i in range(3):
        for mask in range(8):
            if not mask & (1 << i):
                parts[i] += (out[mask | (1 << i)] - out[mask]) / (6 if mask.bit_count() == 1 else 3)
    require(np.allclose(parts.sum(0), out[7] - out[0], atol=1e-11, rtol=0), "broken decomposition")
    return parts


def verify_neutral(model, bags):
    _, delta = projected(model, bags)
    neutral = []
    for bag in bags:
        copy = bag["cand_phys_feat"].copy()
        copy[:, 8] = 0.0
        neutral.append(dict(bag, cand_phys_feat=copy))
    expected = model.score(neutral)["delta_ll_E"]
    error = float(np.max(abs(expected - delta[0])))
    require(error <= 2e-5, "non-neutral head")
    return error


def prepare():
    app = audit_sources()
    result = app.prepare("v8", FWD)
    require(result["prepared"] == PREP, "different prepared source")
    with np.load(INPUT, allow_pickle=False) as z:
        bags, _ = app.unflatten({k: z[k] for k in (*app.FIELDS, "p", "n", "order")})
    count = np.array([len(b["peak_mz"]) for b in bags])
    # Test a 25-candidate owner, a median-length owner and the peak cap.
    selected = [
        np.argmin([len(b["ll_fwd"]) for b in bags]),
        np.argsort(count)[len(count) // 2],
        np.argmax(count),
    ]
    result["neutral_error"] = verify_neutral(e.CommonEvidence(app.CHECKPOINT), [bags[i] for i in selected])
    return result


def issue():
    import torch

    app = audit_sources()
    require(e.sha(INPUT) == PREP, "changed preparation")
    with np.load(INPUT, allow_pickle=False) as z:
        bags, order = app.unflatten({k: z[k] for k in (*app.FIELDS, "p", "n", "order")})
    model = e.CommonEvidence(app.CHECKPOINT, "cuda")
    torch.cuda.synchronize()
    t = time.monotonic()
    actual, delta = projected(model, bags)
    elapsed = time.monotonic() - t
    actual = app.restore(actual, order)
    delta = delta[:, np.argsort(order)]
    raw = e.load(PARENT)
    for field in e.OUTPUTS:
        require(np.array_equal(raw[field], actual[field]), "changed full E score")
    stage = e.ROOT / "channel-deltas.npy"
    with stage.open("xb") as f:
        np.save(f, delta, allow_pickle=False)
    INPUT.unlink()
    return dict(
        sha=e.sha(stage),
        score_s=elapsed,
        max_abs=float(np.max(abs(delta[-1] - raw["delta_ll_E"]))),
        allocated=torch.cuda.max_memory_allocated() / 2**30,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


def report(delta, anchor, owner, channel):
    first = np.r_[0, np.flatnonzero(np.diff(owner)) + 1]

    def firsts(x):
        best = x == np.maximum.reduceat(x, first)[owner]
        count = np.add.reduceat(best.astype(int), first)
        return [
            float((np.add.reduceat((best & (channel == i)).astype(int), first) / count).sum())
            for i in range(3)
        ]

    def by_source(x):
        return [float(x[channel == i].mean()) for i in range(3)]

    arms = []
    for values in delta:
        score = (values.astype(np.float32) + anchor.astype(np.float32)).astype(float)
        arms.append(dict(leaders=firsts(score), mean=by_source(values)))
    original = arms[-1]["mean"]
    neutral = arms[0]["mean"]
    return dict(
        conditions=arms,
        components=[by_source(x) for x in contributions(delta)],
        decrease=float(1 - (neutral[1] - neutral[2]) / (original[1] - original[2])),
    )


def publish(pin):
    from scripts.v34 import slate_prior

    source = e.ROOT / "channel-deltas.npy"
    require(e.sha(source) == pin, "changed component result")
    delta = np.load(source, allow_pickle=False)
    raw = e.load(PARENT)
    scores = intervention(raw, delta[0])
    require(delta.shape == (8, e.N) and np.max(abs(delta[-1] - raw["delta_ll_E"])) <= 2e-5, "changed support")
    m = slate_prior.receipt(PRIOR)
    path = slate_prior.ROOT / "prior.npz"
    require(m["slots"] == e.SLOTS and e.sha(path) == m["predictions"], "wrong diagnostic ordering")
    with np.load(path, allow_pickle=False) as z:
        reading = report(delta, raw["ll_fwd"], z["owner"], z["channel"])
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        folder = Path(tmp)
        pred = folder / "scores.npz"
        np.savez(pred, **scores)
        receipt = folder / "receipt.json"
        meta = dict(
            schema=SCHEMA,
            parent=PARENT,
            slots=e.SLOTS,
            allow_promotion=False,
            channel=[4.76, 0.0, 0.0],
            code=e.sha(__file__),
            deltas=pin,
            predictions=e.sha(pred),
            arrays={k: e.digest(x) for k, x in scores.items()},
            diagnostics=reading,
        )
        receipt.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
        sha = e.sha(receipt)
        os.rename(folder, ROOT)
    check = load(sha)
    require(all(np.array_equal(check[k], v) for k, v in scores.items()), "changed issued neutral scores")
    source.unlink()
    return dict(receipt=sha, **reading)


def main():
    from casmi.usage import Scope, process

    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("action", choices=["prepare", "issue", "publish"])
    args.add_argument("pin", nargs="?")
    args = args.parse_args()
    with Scope() as scope:
        if args.action == "publish":
            result = publish(args.pin)
        else:
            import torch

            torch.set_num_threads(1)
            result = prepare() if args.action == "prepare" else issue()
    print(json.dumps(dict(**result, usage=process(), scope=scope.report()), allow_nan=False))


if __name__ == "__main__":
    main()
