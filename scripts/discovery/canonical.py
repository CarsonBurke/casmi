"""Match three V5 traversals per drawing, reading each distinct sequence once."""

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

ROOT = Path("data/tmp/discovery_canonical_20261211")
UNIFORM = "f5fac7d74c7af97d65100ec5e306edfad50f1833feab610f8df05a2b0355aaad"
DFS = "53218449d80f3296637284a33324d8b7b86b1bbc20427af7bb83fbd42eafcbec"
CONDITIONS = uniform.CONDITIONS
N = uniform.N


def _binding():
    return dict(
        schema="casmi.discovery.canonical.v1",
        density=uniform.BASE,
        uniform=UNIFORM,
        traversal=DFS,
        slots=density.SLOTS,
        code=file_digest(Path(__file__))["sha256"],
        serialization=file_digest(Path(__file__).with_name("canonical_spelling.py"))["sha256"],
        producer=uniform._binding(),
        allow_promotion=False,
    )


def _plan(a, other, canonical, *, group_batch=128, batch=64):
    """Keep each comparison in a single padded batch. Map duplicates to their first occurrence."""
    require(group_batch > 0 and batch > 0, "invalid batches")
    table = np.stack([a["tokens"], other.tokens, canonical.tokens], 1)
    length = np.stack([a["length"], other.length, canonical.length], 1)
    valid = (length > 0).all(1)
    require((a["index"][valid] >= 0).all(), "missing evidence")
    original, second, third = table.transpose(1, 0, 2)
    diff_ab = valid & (original != second).any(1)
    diff_ac = valid & (original != third).any(1)
    diff_bc = valid & (second != third).any(1)
    fresh = diff_ab | diff_ac
    # Targets count EOS and exclude BOS. Unsupported rows abstain in all three arms.
    targets = np.where(valid[:, None], length - 1, 0)
    distinct = np.column_stack([fresh, diff_ab, diff_ac & diff_bc])
    gather = np.column_stack([np.zeros(len(valid), int), diff_ab, np.where(diff_ac, 1 + diff_bc, 0)])
    groups = []
    padded = 0
    for group, blocks in uniform._paired_rows(
        a, np.maximum(other.length, canonical.length), fresh, group_batch=group_batch, pair_batch=batch
    ):
        reads = []
        for slots, addr, width in blocks:
            rows, versions = np.nonzero(distinct[slots])
            reads.append((slots[rows] * 3 + versions, addr[rows], width))
            padded += len(rows) * (width - 1)
        groups.append((group, reads))
    stats = dict(
        represented=int(valid.sum()),
        reused=int((valid & ~fresh).sum()),
        two_distinct=int((distinct.sum(1) == 2).sum()),
        three_distinct=int(distinct.all(1).sum()),
        canonical_vs_original=int(diff_ac.sum()),
        canonical_vs_uniform=int(diff_bc.sum()),
        sequences=int(distinct.sum()),
        groups=sum(len(group) for group, _ in groups),
        reads_per_pass=sum(len(b) for _, b in groups),
        targets=int(targets[distinct].sum()) * len(CONDITIONS),
        padded=padded * len(CONDITIONS),
    )
    return table, groups, gather, targets, stats


def _score(model, arrays, plan, base):
    """Share encoder memory by owner and formula and apply one decoder width per matched set."""
    import torch

    from casmi.aligned.writer import evidence_fields

    table, groups, gather, targets, _ = plan
    n = len(table)
    require(not model.training, "training mode")
    require(np.array_equal(base["length"], np.maximum(arrays["length"] - 1, 0)), "unmatched baseline")
    valid = targets[:, 0] > 0
    fresh = gather.any(1)
    scores = np.repeat(np.stack([base[k] for k in CONDITIONS], 1)[:, None, :], 3, axis=1)
    scores[~valid] = np.nan
    device = next(model.parameters()).device
    fields = evidence_fields(model.config)
    with (
        torch.inference_mode(),
        torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"),
    ):
        seq = torch.as_tensor(table.reshape(n * 3, -1), device=device)
        raw = torch.full((n * 3, len(CONDITIONS), 2), torch.nan, dtype=torch.float32, device=device)
        x = {k: torch.as_tensor(arrays[k], device=device) for k in ("formula", *fields, *density.CONTEXT)}
        for group, blocks in groups:
            idx = torch.as_tensor(group, device=device)
            formula = x["formula"][idx]
            ev = {k: x[k][idx] for k in fields}
            ctx = {k: x[k][idx] for k in density.CONTEXT}
            reads = []
            for rows, local, width in blocks:
                dst = torch.as_tensor(rows, device=device)
                reads.append((dst, torch.as_tensor(local, device=device), seq[dst, :width].long()))
            for col, name in enumerate(CONDITIONS):
                mem = density._encode(model, formula, ev, ctx, name)
                for dst, owner, spell in reads:
                    raw[dst, col] = model.read(spell, owner, formula, *mem)
        result = raw.cpu().numpy()[np.flatnonzero(fresh)[:, None] * 3 + gather[fresh]]
    require((result[..., 1] == targets[fresh, :, None]).all(), "incorrect target count")
    scores[fresh] = -result[..., 0]
    tape = {
        "length": targets,
        "gather": gather,
        **{name: scores[:, :, j] for j, name in enumerate(CONDITIONS)},
    }
    _unpack(tape, n)
    return tape


def _unpack(tape, n):
    require(tape.keys() == {"length", "gather", *CONDITIONS}, "unexpected fields")
    g, t = tape["gather"], tape["length"]
    require(
        g.shape == t.shape == (n, 3)
        and t.dtype == g.dtype == np.int64
        and (g >= 0).all()
        and (g <= np.arange(3)).all()
        and np.array_equal(g, np.take_along_axis(g, g, axis=1)),
        "invalid traversal mapping",
    )
    live = t[:, 0] > 0
    require((t[live] >= 2).all() and not t[~live].any() and not g[~live].any(), "invalid support")
    for key in ("length", *CONDITIONS):
        a = tape[key]
        if key != "length":
            require(
                a.shape == (n, 3)
                and a.dtype == np.float32
                and np.isnan(a[~live]).all()
                and np.isfinite(a[live]).all()
                and (a[live] <= 0).all(),
                f"invalid scores for {key}",
            )
        require(np.array_equal(a[live], np.take_along_axis(a[live], g[live], axis=1)), "different duplicates")
    changes = g[:, :2] != g[:, 2:]
    triples = tuple({k: tape[k][:, j].copy() for k in ("length", *CONDITIONS)} for j in range(3))
    return triples, changes


def _read(sha):
    receipt, path = ROOT / "receipt.json", ROOT / "triples.npz"
    require(not any(p.is_symlink() for p in (ROOT, receipt, path)), "linked artifact")
    meta = json.loads(authenticated(receipt, sha))
    require(
        meta["allow_promotion"] is False and all(meta[k] == v for k, v in _binding().items()),
        "traversal study changed",
    )
    with np.load(io.BytesIO(authenticated(path, meta["scores"])), allow_pickle=False) as src:
        require(len(src.files) == len(set(src.files)), "duplicate array")
        triples, changes = _unpack(dict(src), N)
    stats = meta["stats"]
    require(
        stats["represented"] == int((triples[0]["length"] > 0).sum())
        and stats["canonical_vs_original"] == int(changes[:, 0].sum())
        and stats["canonical_vs_uniform"] == int(changes[:, 1].sum()),
        "coverage drift",
    )
    return triples, changes


def load(sha):
    return _read(sha)[0]


def changed(sha):
    """Per slot, did canonical differ from the original or the DFS spelling?"""
    return _read(sha)[1]


def _input(sha):
    from scripts.discovery import canonical_spelling
    from scripts.discovery.writer_input import CONFIG

    arrays, other, diff, _ = uniform._input(DFS)
    require(np.array_equal(diff, uniform.changed(UNIFORM)), "different DFS projection")
    data = canonical_spelling.load(sha)
    uniform._validate(arrays, data, CONFIG)
    plan = _plan(arrays, other, data)
    require(plan[-1]["canonical_vs_uniform"] > 0, "empty intervention")
    return arrays, plan


def issue(sha):
    import torch

    from scripts.discovery.density_evidence import load_model

    require(not ROOT.exists() and not ROOT.is_symlink(), "already issued")
    binding = _binding()
    start = perf_counter()
    with usage.Scope() as scope:
        arrays, plan = _input(sha)
        base = density.load(uniform.BASE)
        previous = uniform.load(UNIFORM)[1]
        model = load_model().requires_grad_(False).to("cuda")
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        ready = perf_counter()
        tape = _score(model, arrays, plan, base)
        end = perf_counter()
    cost = dict(
        wall_s=end - start,
        setup_s=ready - start,
        score_s=end - ready,
        cuda_allocated=torch.cuda.max_memory_allocated(),
        cuda_reserved=torch.cuda.max_memory_reserved(),
        process=usage.process(),
        scope=scope.report(),
    )
    replay = {}
    fresh = tape["gather"].any(1)
    for i, (name, reference) in enumerate((("original", base), ("uniform", previous))):
        replay[name] = {}
        for key in CONDITIONS:
            drift = tape[key][fresh, i].astype(float) - reference[key][fresh]
            replay[name][key] = dict(max=float(np.max(np.abs(drift))), rms=float(np.sqrt(np.mean(drift**2))))
    require(_binding() == binding, "code changed during scoring")
    with TemporaryDirectory(dir=ROOT.parent, prefix=".canonical-") as tmp:
        path = Path(tmp)
        np.savez(path / "triples.npz", **tape)
        doc = dict(
            **binding,
            spelling=sha,
            stats=plan[-1],
            replay=replay,
            cost=cost,
            scores=file_digest(path / "triples.npz")["sha256"],
        )
        pin = density._publish(path / "receipt.json", doc)
        path.rename(ROOT)
    load(pin)
    print(json.dumps(dict(sha=pin, stats=plan[-1], drift=replay, cost=cost)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "issue"))
    parser.add_argument("--sha", required=True, help="Digest of the canonical spelling projection")
    args = parser.parse_args()
    if args.command == "check":
        print(json.dumps(dict(stats=_input(args.sha)[1][-1], cost=usage.process())))
    else:
        issue(args.sha)


if __name__ == "__main__":
    main()
