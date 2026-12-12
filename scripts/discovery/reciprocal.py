"""Swap V5 evidence only between distinct owners with identical candidate formulas.

The construction uses the spellings' approved support and the owner/formula
addresses. No outcome enters the definition of a comparison or the scoring.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.eval.replay import require
from casmi.receipt import file_digest
from casmi.v34.receipt import authenticated
from scripts.discovery import density, uniform

ROOT = Path("data/tmp/discovery_reciprocal_20261211")
SCHEMA = "casmi.discovery.reciprocal.v1"


def _binding():
    return dict(
        schema=SCHEMA,
        source=uniform._binding(),
        code=file_digest(Path(__file__))["sha256"],
        allow_promotion=False,
    )


def _axis(index, formulas):
    """All directed slot/peer-group assignments. The peer is a stable address, not a candidate choice."""
    live = np.flatnonzero(index >= 0)
    group = index[live]
    require(
        index.ndim == 1
        and (index >= -1).all()
        and np.array_equal(np.unique(group), np.arange(len(formulas)))
        and (formulas >= 0).all()
        and formulas.any(1).all(),
        "invalid formula address",
    )
    slot_formula = np.zeros((len(index), formulas.shape[1]), dtype=formulas.dtype)
    slot_formula[live] = formulas[group]
    first = np.full(len(formulas), len(index), np.int64)
    np.minimum.at(first, group, live)
    # Every encoder address was bound to a unique (owner, formula) in 37736.
    _, inv, count = np.unique(formulas, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    order = inv.argsort(kind="stable")
    offsets = np.r_[0, count.cumsum()]
    left, right = [], []
    for value in np.flatnonzero(count > 1):
        ids = order[offsets[value] : offsets[value + 1]]
        rows = live[inv[group] == value]
        for other in ids:
            current = rows[index[rows] != other]
            left.append(current)
            right.append(np.full(len(current), first[other], dtype=np.int64))
    if not left:
        return np.empty(0, np.int64), np.empty(0, np.int64), slot_formula
    slot, peer = np.concatenate(left), np.concatenate(right)
    sort = np.lexsort((peer, slot))
    return slot[sort], peer[sort], slot_formula


def _verify(tape):
    require(tape.keys() == {"slot", "peer", "formula", "length", *uniform.CONDITIONS}, "wrong output fields")
    slot, peer, formula, length = (tape[k] for k in ("slot", "peer", "formula", "length"))
    n = len(slot)
    require(
        n == 2891
        and slot.shape == peer.shape == (n,)
        and slot.dtype == peer.dtype == np.int64
        and length.shape == (n, 2)
        and length.dtype == np.int64
        and formula.shape == (uniform.N, 16)
        and formula.dtype == np.int16
        and (slot >= 0).all()
        and (slot < uniform.N).all()
        and (peer >= 0).all()
        and (peer < uniform.N).all()
        and np.all(slot != peer)
        and np.unique(slot).size == 2775
        and np.unique(np.stack((slot, peer), 1), axis=0).shape[0] == n
        and np.array_equal(formula[slot], formula[peer])
        and formula[slot].any(1).all(),
        "mismatched swaps",
    )
    live = length[:, 0] > 0
    require((length[live] >= 2).all() and (length[~live] == 0).all(), "inconsistent support")
    for k in uniform.CONDITIONS:
        a = tape[k]
        require(
            a.shape == (n, 2, 2)
            and a.dtype == np.float32
            and np.isnan(a[~live]).all()
            and np.isfinite(a[live]).all()
            and (a[live] <= 0).all(),
            "invalid assignment score",
        )
    require(np.array_equal(tape["prior"][live, :, 0], tape["prior"][live, :, 1]), "bundle-dependent prior")
    return tape


def score(model, arrays, projection, *, batch=48):
    """Emit scores [directed comparison, spelling, evidence bundle] including paired controls."""
    import torch

    from casmi.aligned.writer import evidence_fields

    index = arrays["index"]
    slot, peer, formula = _axis(index, arrays["formula"])
    require(
        len(slot) > 0
        and batch > 0
        and not model.training
        and (projection.owner[slot] != projection.owner[peer]).all(),
        "need distinct owners",
    )
    length = np.stack((arrays["length"][slot], projection.length[slot]), 1) - 1
    live = np.flatnonzero(projection.length[slot] > 0)
    length[projection.length[slot] == 0] = 0
    require(
        len(live) > 0
        and (length[live] >= 2).all()
        and np.array_equal(formula[slot[live]], projection.formula[slot[live]]),
        "no matched assignment",
    )
    groups, addr = np.unique(np.stack((index[slot[live]], index[peer[live]]), 1), return_inverse=True)
    addr = addr.reshape(-1, 2)
    # Sort by the larger spelling. Neither serialization nor bundle can change the other axis's padding.
    sizes = length[live].max(1) + 1
    order = sizes.argsort(kind="stable")
    cfg, device = model.config, next(model.parameters()).device
    fields = evidence_fields(cfg)
    with (
        torch.inference_mode(),
        torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"),
    ):
        tokens = np.stack((arrays["tokens"][slot[live]], projection.tokens[slot[live]]), 1)
        table = torch.as_tensor(tokens, device=device, dtype=torch.long)
        f = torch.as_tensor(arrays["formula"][groups], device=device)
        ev = {k: torch.as_tensor(arrays[k][groups], device=device) for k in fields}
        ctx = {k: torch.as_tensor(arrays[k][groups], device=device) for k in density.CONTEXT}
        output = torch.full((len(live), 3, 2, 2, 2), torch.nan, device=device, dtype=torch.float32)
        for i, k in enumerate(uniform.CONDITIONS):
            memory = density._encode(model, f, ev, ctx, k)
            bundles = 1 if k == "prior" else 2
            # Two copies of the same formula-only memory cannot distinguish the bundle.
            for start in range(0, len(order), batch):
                pick = order[start : start + batch]
                width = int(sizes[pick[-1]])
                ids = torch.as_tensor(pick, device=device)
                x = table[ids, :, :width]
                rows = x.unsqueeze(2).expand(-1, 2, bundles, -1).reshape(-1, width)
                source = torch.as_tensor(addr[pick, :bundles], device=device)
                source = source[:, None, :].expand(-1, 2, -1).reshape(-1)
                scores = model.read(rows, source, f, *memory).reshape(-1, 2, bundles, 2)
                output[ids, i] = scores.expand(-1, -1, 2, -1)
        raw = output.cpu().numpy()
    require((raw[..., 1] == length[live, None, :, None]).all(), "inconsistent target lengths")
    result = dict(slot=slot, peer=peer, formula=formula, length=length)
    for col, k in enumerate(uniform.CONDITIONS):
        a = np.full((len(slot), 2, 2), np.nan, np.float32)
        a[live] = -raw[:, col, :, :, 0]
        result[k] = a
    return result


def load(sha):
    meta = json.loads(authenticated(ROOT / "receipt.json", sha))
    require(
        meta["allow_promotion"] is False and all(meta.get(k) == v for k, v in _binding().items()),
        "different reciprocal study",
    )
    with np.load(io.BytesIO(authenticated(ROOT / "swap.npz", meta["scores"])), allow_pickle=False) as src:
        require(len(src.files) == len(set(src.files)), "duplicate field")
        tape = _verify(dict(src))
    originals, standardized = uniform.load(meta["uniform"])
    require(
        np.array_equal(
            tape["length"], np.column_stack((originals["length"], standardized["length"]))[tape["slot"]]
        ),
        "spelling support drift",
    )
    return tape


def issue(model, arrays, projection, pin):
    import torch

    require(not ROOT.exists(), "already published")
    binding = _binding()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    with usage.Scope() as scope:
        result = _verify(score(model, arrays, projection))
    elapsed = perf_counter() - start
    cost = dict(
        wall_s=elapsed,
        cuda_allocated=torch.cuda.max_memory_allocated(),
        cuda_reserved=torch.cuda.max_memory_reserved(),
        process_cumulative=usage.process(),
        scope=scope.report(),
    )
    require(_binding() == binding, "producer changed during scoring")
    with TemporaryDirectory(dir=ROOT.parent, prefix=".reciprocal-") as tmp:
        p = Path(tmp)
        np.savez(p / "swap.npz", **result)
        doc = dict(
            **binding,
            uniform=pin,
            scores=file_digest(p / "swap.npz")["sha256"],
            cost=cost,
            matched=int(np.sum(result["length"][:, 0] > 0)),
            targets=int(5 * result["length"].sum()),
        )
        sha = density._publish(p / "receipt.json", doc)
        p.rename(ROOT)
    load(sha)
    print(json.dumps(dict(sha=sha, matched=doc["matched"], targets=doc["targets"], cost=cost)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha", required=True, help="uniform traversal receipt")
    parser.add_argument("--resume", help="published uniform score receipt after interruption")
    args = parser.parse_args()
    require(not ROOT.exists(), "already published")
    if args.resume:
        from scripts.discovery.density_evidence import load_model

        uniform.load(args.resume)
        meta = json.loads(authenticated(uniform.ROOT / "receipt.json", args.resume))
        require(meta["spelling"] == args.sha, "different traversal issue")
        arrays, data, _, _ = uniform._input(args.sha)
        issue(load_model().requires_grad_(False).to("cuda"), arrays, data, args.resume)
    else:
        uniform.issue(args.sha, after_publication=issue)


if __name__ == "__main__":
    main()
