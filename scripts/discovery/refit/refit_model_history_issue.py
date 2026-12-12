"""Score the frozen historical retrieval heads without opening any answer address."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import refit
from scripts.discovery import panel_ancestry, panel_nested, panel_spectra, refit_spectra
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_catalogue as stream
from scripts.discovery import refit_model_data as data
from scripts.discovery import refit_model_history as history
from scripts.discovery import refit_model_history_fit as fit

ISSUE = fit.ROOT / "issue"
CATALOGUE = "7ba25b150e2454d89ab73dd2e59dd47599ba664841ff5b32e6f7bdb547cda902"
PLAN_PIN = "5f23375ba326ea3a0b3db4ce119f4d8db16785adae2e51021ff40d277b8d3eb0"
STREAM = "3c0ecc9e83012b35d19ee8bf282931671e39648e1c7ac2f1cb4a0373c4de385d"


def restore(raw, pin, device):
    data.require(hashlib.sha256(raw).hexdigest() == pin, "wrong weights")
    states = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    data.require(type(states) is dict and tuple(states) == history.ARMS, "unexpected model arms")
    models = {}
    for name, state in states.items():
        with torch.device("meta"):
            model = history.build(name)
        expected = model.state_dict()
        data.require(
            type(state) is dict
            and state.keys() == expected.keys()
            and all(
                type(t) is torch.Tensor
                and t.shape == expected[k].shape
                and t.dtype == torch.float32
                and torch.isfinite(t).all()
                for k, t in state.items()
            ),
            "invalid model",
        )
        model.load_state_dict(state, strict=True, assign=True)
        models[name] = model.to(device).requires_grad_(False).eval()
    return models


def load(plan, pin):
    raw = (fit.FIT / "fit.json").read_bytes()
    data.require(hashlib.sha256(raw).hexdigest() == pin, "wrong checkpoint")
    proof = json.loads(raw)
    fit.checked_role(proof["binding"])
    parent = panel_ancestry.Parent(**proof["parent"])
    expected = fit.declaration()
    data.require(
        proof["pin"] == PLAN_PIN == plan.plan_sha256(data.TEACHER, **expected)
        and proof["sources"] == fit.sources()
        and tuple(proof["teacher"]) == data.TEACHER
        and proof["allow_promotion"] is False
        and proof["binding"]["pairs"] == data.sha(plan.fit_rows(data.TEACHER))
        and Path(parent.artifact) == expected["output"]
        and Path(parent.receipt) == expected["receipt"],
        "foreign fit",
    )
    digest = panel_ancestry.verify({"history": parent}, **panel_spectra.observed_sources())["history"]
    data.require(digest == proof["weights"], "wrong artifact digest")
    return restore(Path(parent.artifact).read_bytes(), digest, "cuda")


def binding(pin, bank, layout):
    data.require(data.digest(stream.__file__) == STREAM and bank.sha256 == CATALOGUE, "changed catalogue")
    return dict(
        fit=pin,
        issuer=data.digest(__file__),
        sources=fit.sources(),
        arms=list(history.ARMS),
        physical=stream.binding(bank, layout),
        shape=[len(history.ARMS), int(layout.scores[-1])],
        allow_promotion=False,
    )


def queries(models, table, order):
    q = {}
    rows = torch.tensor(order, device=table.indices.device)
    for a in range(0, len(order), data.BATCH):
        sl = slice(a, a + data.BATCH)
        ids, values = table.observations(rows[sl])
        for name, model in models.items():
            logits, z = model.spectrum(ids, values.float())
            retain = (logits,) if name == "joint_m2" else (logits, z)
            if a == 0:
                q[name] = tuple(head.new_empty((len(order), head.shape[1])) for head in retain)
            for output, head in zip(q[name], retain, strict=True):
                output[sl] = head
    return q


def compare(models, queries, span, packed, shifts, *, m2=history.M2):
    """Unpack each representative only once, retaining separate native score laws."""
    bits = refit.unpack(packed, shifts).float()
    short = bits[:, :m2].contiguous()
    result = []
    for name in history.ARMS:
        model = models[name]
        q = queries[name]
        if name == "joint_m2":
            result.append(q[0][span] @ model.candidate(short).T)
        else:
            result.append(model.score(q[0][span], q[1][span], short if name == "v4_m2" else bits))
    return torch.stack(result, dim=1)


@torch.inference_mode()
def score(plan, models, bank, layout, profile):
    spectra = refit_spectra.load().for_fit(plan.rows(0))
    n = len(bank.owners)
    data.require(np.array_equal(spectra.owners, bank.owners), "receiver order changed")
    table = data.Device(data.Inputs(spectra, np.empty((n, 0), np.uint8), np.zeros(n, np.int64), {}))
    q = queries(models, table, layout.order)
    shifts = table.shifts
    del table, spectra
    reader = stream.Stream(bank, layout)
    scores = torch.full((len(history.ARMS), stream.COMPARISONS), torch.nan, device="cuda")
    end = len(bank.bits)
    windows = [(0, end)]
    if profile:
        windows = [(a, a + 64 * stream.TILE) for a in (end // 16, end // 2, 7 * end // 8)]
    timing = []
    for lo, hi in windows:
        torch.cuda.synchronize()
        start = perf_counter()
        for a, b, span, packed in reader.read(lo, hi):
            block = compare(models, q, span, packed, shifts)
            layout.store(scores, block, a, b, span)
        torch.cuda.synchronize()
        timing.append(perf_counter() - start)
    stream.open_bank(CATALOGUE)
    if profile:
        volume = sum(
            np.maximum(0, np.minimum(layout.ends, hi) - np.maximum(layout.starts, lo)).sum()
            for lo, hi in windows
        )
        for row in scores:
            data.require(torch.isfinite(row).sum(dtype=torch.int32).item() == volume, "bad profile coverage")
        return None, timing, reader.read_seconds
    arr = scores.cpu().numpy()
    data.require(all(np.isfinite(row).all() for row in arr), "nonfinite scores")
    return arr, timing, reader.read_seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("profile", "issue"))
    parser.add_argument("--pin", required=True)
    args = parser.parse_args()
    data.require(not ISSUE.exists(), "already issued")
    base.configure()
    with usage.Scope() as scope:
        plan = panel_nested.Plan()
        models = load(plan, args.pin)
        bank, layout = stream.open_bank(CATALOGUE)
        proof = binding(args.pin, bank, layout)
        scores, timing, reads = score(plan, models, bank, layout, args.command == "profile")
    report = dict(
        binding=proof,
        seconds=timing,
        read_seconds=reads,
        process=usage.process(),
        scope=scope.report(),
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    if scores is not None:
        report["scores"] = data.sha(scores)
        raw = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
        with TemporaryDirectory(dir=fit.ROOT, prefix=".issue-") as tmp:
            stage = Path(tmp)
            scores.tofile(stage / "scores.f32")
            (stage / "scores.json").write_bytes(raw)
            stage.rename(ISSUE)
        print("Frozen", hashlib.sha256(raw).hexdigest(), report["scores"])
    print("Timing", timing, reads, report["process"], report["allocated_gib"], report["reserved_gib"])


if __name__ == "__main__":
    main()
