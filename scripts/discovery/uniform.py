"""Compare two serializations of the same Direct drawings with shared V5 memory.

An interleaved pair uses the same owner, formula, donors, kernel and decoder
width. Equal serializations reuse the original sealed forward pass. Nothing
downstream of prediction can supply a class, grade or preferred serialization.
"""

from __future__ import annotations

import argparse
import hashlib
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
from scripts.discovery import density

ROOT = Path("data/tmp/discovery_uniform_20261211")
PREP = "f32c8ef004988237938c3f1ad2a04d02defe3768c66f0e81d4bd4891620fa5b4"
BASE = "26ac702d98adb0474d953ea8f2e906ec199273a9e0742df03211f688d0014d5c"
CONDITIONS = ("prior", "free", "native")
SCHEMA = "casmi.discovery.uniform.v1"
N = 34_615


def _binding():
    return {
        "schema": SCHEMA,
        "density": BASE,
        "inputs": PREP,
        "code": file_digest(Path(__file__))["sha256"],
        "serialization": file_digest(Path(__file__).with_name("uniform_spelling.py"))["sha256"],
        "producer": density._binding(),
        "slots": density.SLOTS,
        "allow_promotion": False,
    }


def _validate(arrays, data, cfg):
    """An alternate traversal cannot change the chemistry, roster or token envelope."""
    require(data.slot_sha == density.SLOTS and data.uid_hash == density.ROSTER, "projection binding")
    owner = data.owner
    require(owner.shape == (N,) and owner.dtype == np.int64, "owner axis")

    require(hashlib.sha256(owner).hexdigest() == density.PROJECTION["owner"], "owner order")
    live, index = data.length > 0, arrays["index"]
    require(
        data.length.shape == (N,)
        and data.length.dtype == np.int64
        and (data.length >= 0).all()
        and data.formula.shape == (N, 16)
        and data.formula.dtype == np.int16
        and (index[live] >= 0).all()
        and not data.formula[~live].any()
        and np.array_equal(data.formula[live], arrays["formula"][index[live]]),
        "formula or support changed",
    )
    t = data.tokens
    require(
        t.shape == (N, cfg.max_len)
        and t.dtype == np.uint8
        and t.max() < cfg.vocab
        and (data.length[live] >= 3).all()
        and np.array_equal(t != cfg.pad, np.arange(cfg.max_len) < data.length[:, None])
        and (t[live, 0] == 1).all()
        and (t[live, data.length[live] - 1] == 2).all()
        and np.array_equal((t == 1).sum(1), live)
        and np.array_equal((t == 2).sum(1), live),
        "token framing",
    )
    return live & np.any(t != arrays["tokens"], axis=1)


def _paired_rows(arrays, length, different, *, group_batch, pair_batch):
    """Yield two traversals per changed slot without splitting any pair across calls."""
    slots = np.flatnonzero(different)
    group, index = np.unique(arrays["index"][slots], return_inverse=True)
    pair_width = np.maximum(arrays["length"][slots], length[slots])
    for _, local, blocks in density._plan(
        index.reshape(-1), pair_width, np.zeros(len(group), bool), group_batch, pair_batch
    ):
        yield group[local], [(slots[r], addr, width) for r, addr, width in blocks]


def _stats(arrays, data, different):
    covered = data.length > 0
    tokens = (arrays["length"][different] + data.length[different] - 2).sum()
    blocks = list(_paired_rows(arrays, data.length, different, group_batch=128, pair_batch=96))
    padding = sum((width - 1) * len(slots) * 2 for _, b in blocks for slots, _, width in b)
    return dict(
        represented=int(covered.sum()),
        identical=int((covered & ~different).sum()),
        different=int(different.sum()),
        groups=sum(len(group) for group, _ in blocks),
        blocks_per_pass=len(blocks),
        reads_per_pass=sum(len(b) for _, b in blocks),
        targets=int(tokens) * len(CONDITIONS),
        padded=int(padding) * len(CONDITIONS),
    )


def _pair(model, arrays, tokens, length, different, base, *, group_batch=128, pair_batch=96):
    """Log probabilities are sums over targets, including EOS and excluding BOS."""
    import torch

    from casmi.aligned.writer import evidence_fields

    device = next(model.parameters()).device
    cfg = model.config
    n = len(length)
    valid = length > 0
    require(not model.training and group_batch > 0 and pair_batch > 0, "invalid scoring settings")
    require(
        np.array_equal(base["length"], np.maximum(arrays["length"] - 1, 0))
        and different.shape == length.shape
        and different.dtype == bool
        and (arrays["index"][valid] >= 0).all()
        and (valid[different]).all(),
        "mismatched slots",
    )
    require(np.array_equal(different, valid & (tokens != arrays["tokens"]).any(1)), "unpaired traversal")
    targets = np.stack((arrays["length"], length), 1) - 1
    targets[~valid] = 0
    scores = np.repeat(np.stack([base[k] for k in CONDITIONS], 1)[:, None, :], 2, axis=1)
    scores[~valid] = np.nan
    if different.any():
        fields = evidence_fields(cfg)
        group_keys = ("formula", *fields, *density.CONTEXT)
        with (
            torch.inference_mode(),
            torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"),
        ):
            table = torch.as_tensor(np.stack((arrays["tokens"], tokens), axis=1), device=device)
            raw = torch.full((n, 2, len(CONDITIONS), 2), torch.nan, dtype=torch.float32, device=device)
            inputs = {k: torch.as_tensor(arrays[k], device=device) for k in group_keys}
            for groups, blocks in _paired_rows(
                arrays, length, different, group_batch=group_batch, pair_batch=pair_batch
            ):
                addr = torch.as_tensor(groups, device=device)
                formula = inputs["formula"][addr]
                ev = {k: inputs[k][addr] for k in fields}
                ctx = {k: inputs[k][addr] for k in density.CONTEXT}
                reads = []
                for rows, local, width in blocks:
                    slot = torch.as_tensor(rows, device=device)
                    pair = table[slot, :, :width].reshape(-1, width).long()
                    owner = torch.as_tensor(np.repeat(local, 2), device=device)
                    reads.append((slot, owner, pair))
                for col, name in enumerate(CONDITIONS):
                    memory = density._encode(model, formula, ev, ctx, name)
                    for slot, owner, pair in reads:
                        raw[slot, :, col] = model.read(pair, owner, formula, *memory).view(-1, 2, 2)
            result = raw.cpu().numpy()[different]
        require((result[..., 1] == targets[different, :, None]).all(), "wrong target count")
        scores[different] = -result[..., 0]
    return _unpack(
        dict(
            length=targets,
            different=different,
            **{name: scores[:, :, j] for j, name in enumerate(CONDITIONS)},
        ),
        n,
    )


def _unpack(tape, n):
    require(tape.keys() == {"length", "different", *CONDITIONS}, "unexpected paired fields")
    t, different = tape["length"], tape["different"]
    require(
        t.shape == (n, 2)
        and t.dtype == np.int64
        and ((t == 0) | (t >= 2)).all()
        and different.shape == (n,)
        and different.dtype == bool,
        "wrong traversal layout",
    )
    live = t[:, 0] > 0
    require(
        np.array_equal(live, t[:, 1] > 0)
        and live[different].all()
        and np.array_equal(t[~different, 0], t[~different, 1]),
        "unmatched traversal support",
    )
    for name in CONDITIONS:
        a = tape[name]
        require(
            a.shape == (n, 2)
            and a.dtype == np.float32
            and np.isnan(a[~live]).all()
            and np.isfinite(a[live]).all()
            and (a[live] <= 0).all()
            and np.array_equal(a[~different, 0], a[~different, 1], equal_nan=True),
            f"inconsistent paired scores for {name}",
        )
    return tuple({k: tape[k][:, i].copy() for k in ("length", *CONDITIONS)} for i in range(2))


def _read(sha):
    meta = json.loads(authenticated(ROOT / "receipt.json", sha))
    require(
        meta["allow_promotion"] is False and all(meta.get(k) == v for k, v in _binding().items()),
        "paired study changed",
    )
    with np.load(io.BytesIO(authenticated(ROOT / "paired.npz", meta["scores"])), allow_pickle=False) as src:
        require(len(src.files) == len(set(src.files)), "duplicate array")
        tape = dict(src)
    pair = _unpack(tape, N)
    require(
        meta["stats"]["different"] == int(tape["different"].sum())
        and meta["stats"]["represented"] == int((tape["length"][:, 0] > 0).sum()),
        "coverage drift",
    )
    return pair, tape["different"]


def load(sha):
    """Return original and source-blind scores on the same supported slots."""
    return _read(sha)[0]


def changed(sha):
    return _read(sha)[1]


def _input(sha):
    from scripts.discovery import uniform_spelling
    from scripts.discovery.writer_input import CONFIG

    arrays, _ = density._validated_inputs(PREP)
    data = uniform_spelling.load(sha)
    different = _validate(arrays, data, CONFIG)
    stats = _stats(arrays, data, different)
    require(stats["represented"] and stats["different"], "empty traversal intervention")
    return arrays, data, different, stats


def issue(sha, *, after_publication=None):
    import torch

    from scripts.discovery.density_evidence import load_model

    require(not ROOT.exists(), "already issued")
    binding = _binding()
    start = perf_counter()
    with usage.Scope() as scope:
        arrays, data, different, stats = _input(sha)
        base = density.load(BASE)
        model = load_model().requires_grad_(False).to("cuda")
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        ready = perf_counter()
        original, standardized = _pair(model, arrays, data.tokens, data.length, different, base)
        end = perf_counter()
    replay = {}
    for k in CONDITIONS:
        drift = np.abs(original[k][different] - base[k][different])
        replay[k] = dict(
            exact=int((drift == 0).sum()), max=float(drift.max()), rms=float(np.sqrt(np.mean(drift**2)))
        )
    cost = dict(
        wall_s=end - start,
        setup_s=ready - start,
        score_s=end - ready,
        cuda_allocated=torch.cuda.max_memory_allocated(),
        cuda_reserved=torch.cuda.max_memory_reserved(),
        process=usage.process(),
        scope=scope.report(),
    )
    require(_binding() == binding, "code changed during scoring")
    with TemporaryDirectory(dir=ROOT.parent, prefix=".uniform-") as tmp:
        path = Path(tmp)
        paired = {k: np.column_stack((v, standardized[k])) for k, v in original.items()}
        np.savez(path / "paired.npz", different=different, **paired)
        doc = dict(
            **binding,
            spelling=sha,
            stats=stats,
            replay=replay,
            cost=cost,
            scores=file_digest(path / "paired.npz")["sha256"],
        )
        pin = density._publish(path / "receipt.json", doc)
        path.rename(ROOT)
    load(pin)
    print(json.dumps(dict(sha=pin, stats=stats, drift=replay, cost=cost)))
    if after_publication is not None:
        after_publication(model, arrays, data, pin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "issue"))
    parser.add_argument("--sha", required=True, help="Digest of the uniform spelling projection")
    args = parser.parse_args()
    if args.command == "check":
        print(json.dumps(dict(stats=_input(args.sha)[-1], binding=_binding(), cost=usage.process())))
    else:
        issue(args.sha)


if __name__ == "__main__":
    main()
