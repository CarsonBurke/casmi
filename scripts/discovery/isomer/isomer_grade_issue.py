"""Freeze query × whole-catalogue scores before the isomer answer lookup.

Only the measured input projection is given to the query encoder. Each structure
tower sees the same cached bits, once per physical candidate for each model.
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
import torch

from casmi import usage
from casmi.inverse import isomer, refit
from scripts.discovery import panel_ancestry, panel_nested, panel_spectra, refit_spectra
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_catalogue as stream
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_isomer_grade_20261211/issue")
ARMS = ("catalogue", "contrast")
BANK = "7ba25b150e2454d89ab73dd2e59dd47599ba664841ff5b32e6f7bdb547cda902"
READER = "930f34bbbbb9f9eff4dac55659096a9e4e7833838e434b1172481abe51b89b4f"


def models_from_bytes(payload, pin, device):
    require(hashlib.sha256(payload).hexdigest() == pin, "changed model bytes")
    states = torch.load(io.BytesIO(payload), weights_only=True, map_location="cpu")
    require(isinstance(states, dict) and tuple(states) == ARMS == isomer.ARMS, "unexpected models")
    models = {}
    for arm, state in states.items():
        with torch.device("meta"):
            model = isomer.Isomer(arm)
        ref = model.state_dict()
        require(
            state.keys() == ref.keys()
            and all(
                type(v) is torch.Tensor
                and v.dtype == torch.float32
                and v.shape == ref[key].shape
                and torch.isfinite(v).all()
                for key, v in state.items()
            ),
            "invalid checkpoint tensors",
        )
        model.load_state_dict(state, strict=True, assign=True)
        models[arm] = model.to(device).requires_grad_(False).eval()
    return models


def load(plan, fit_pin):
    from scripts.discovery import isomer_fit as trainer

    root = trainer.ROOT / "fit"
    decl = trainer.declaration(root)
    raw = (root / "fit.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == fit_pin, "changed fit receipt")
    record = json.loads(raw)
    parent = panel_ancestry.Parent(**record["parent"])
    require(
        record["contract"] == trainer.contract()
        and record["trainer"] == data.digest(trainer.__file__)
        and plan.sha256 == data.PLAN
        and tuple(record["teacher"]) == data.TEACHER
        and record["pin"] == plan.plan_sha256(data.TEACHER, **decl)
        and record["binding"]["pairs"] == data.sha(plan.fit_rows(data.TEACHER))
        and all(record["binding"][key] == value for key, value in data.contract().items())
        and record["binding"]["n"] == 70902
        and record["binding"]["scans"] == 424020
        and record["allow_promotion"] is False
        and Path(parent.artifact) == decl["output"]
        and Path(parent.receipt) == decl["receipt"],
        "unexpected trainer, support or fitting roles",
    )
    digest = panel_ancestry.verify({"inverse": parent}, **panel_spectra.observed_sources())["inverse"]
    require(record["weights"] == digest, "unknown weights")
    return models_from_bytes(Path(parent.artifact).read_bytes(), digest, "cuda")


def binding(fit, bank, layout):
    require(
        data.digest(stream.__file__) == READER and ARMS == isomer.ARMS and bank.sha256 == BANK,
        "changed historical scorer or grouping",
    )
    return dict(
        fit=fit,
        catalogue=bank.sha256,
        previous_reader=READER,
        issuer=data.digest(__file__),
        encoder=data.digest(isomer.__file__),
        sources=data.contract(),
        arms=list(ARMS),
        owners=data.sha(bank.owners),
        groups=data.sha(bank.group),
        representatives=data.sha(bank.rep_start),
        offsets=data.sha(layout.scores),
        n_candidates=int(bank.off[-1]),
        shape=[len(ARMS), int(layout.scores[-1])],
        allow_promotion=False,
    )


def queries(models, table, order):
    """Projection in exactly the archived ragged query order."""
    ids = torch.as_tensor(order, device=table.indices.device)
    d = models[ARMS[0]].log_odds.out_features + models[ARMS[0]].query.out_features
    out = torch.empty((len(ARMS), len(order), d), device=ids.device)
    for lo in range(0, len(order), data.BATCH):
        sl = slice(lo, lo + data.BATCH)
        indices, values = table.observations(ids[sl])
        for j, arm in enumerate(ARMS):
            out[j, sl] = models[arm].spectrum(indices, values.float())[0]
    return out


def compare(q, models, packed, shifts):
    bits = refit.unpack(packed, shifts).float()
    # The bit channels have different norms in the two treatments.
    return torch.stack(tuple(q[j] @ models[arm].candidate(bits).T for j, arm in enumerate(ARMS)), dim=1)


@torch.inference_mode()
def score(plan, models, bank, layout, *, profile):
    spectra = refit_spectra.load().for_fit(plan.rows(0))
    require(np.array_equal(spectra.owners, bank.owners), "wrong receiver axis")
    n = len(bank.owners)
    table = data.Device(data.Inputs(spectra, np.empty((n, 0), np.uint8), np.zeros(n, np.int64), {}))
    q = queries(models, table, layout.order)
    del spectra, table
    shifts = torch.arange(7, -1, -1, device="cuda").byte()
    scores = torch.full((len(ARMS), stream.COMPARISONS), torch.nan, device="cuda")
    reader = stream.Stream(bank, layout)
    end = len(bank.bits)
    windows = [(0, end)]
    if profile:
        windows = [(a, a + 32 * stream.TILE) for a in (end // 16, end // 2, 7 * end // 8)]
    timings = []
    for lo, hi in windows:
        torch.cuda.synchronize()
        started = perf_counter()
        read = reader.read_seconds
        rectangles = tiles = 0
        for a, b, span, packed in reader.read(lo, hi):
            block = compare(q[:, span], models, packed, shifts)
            layout.store(scores, block, a, b, span)
            rectangles += block.numel() // len(ARMS)
            tiles += 1
        torch.cuda.synchronize()
        timings.append(
            dict(
                rows=int(hi - lo),
                seconds=perf_counter() - started,
                reads=reader.read_seconds - read,
                tiles=tiles,
                rectangle=rectangles,
            )
        )
    if profile:
        volume = sum(
            np.maximum(0, np.minimum(layout.ends, b) - np.maximum(layout.starts, a)).sum() for a, b in windows
        )
        require(
            torch.isfinite(scores).sum(dtype=torch.int32).item() == len(ARMS) * volume, "profile coverage"
        )
        return None, timings
    arr = scores.cpu().numpy()
    require(all(np.isfinite(row).all() for row in arr), "incomplete coverage")
    return arr, timings


def write(scores, report):
    ROOT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT.parent, prefix=".issue-") as tmp:
        stage = Path(tmp)
        with (stage / "scores.f32").open("xb") as f:
            f.write(scores)
        report["sha256"] = data.sha(scores)
        (stage / "scores.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        stage.rename(ROOT)
    return data.digest(ROOT / "scores.json")


def tape(pin, fit):
    raw = (ROOT / "scores.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "unknown issued scores")
    doc = json.loads(raw)
    proof = binding(fit, *stream.open_bank(BANK))
    require(proof == doc["binding"], "changed order or issuer")
    path = ROOT / "scores.f32"
    shape = tuple(proof["shape"])
    require(
        path.is_file() and not path.is_symlink() and path.stat().st_size == 4 * np.prod(shape),
        "unexpected score storage",
    )
    array = np.memmap(path, mode="r", dtype="<f4", shape=shape)
    require(data.sha(array) == doc["sha256"], "mismatched issued payload")
    return array


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("profile", "issue"))
    parser.add_argument("--fit", required=True)
    opts = parser.parse_args()
    require(not ROOT.exists() and not ROOT.is_symlink(), "already issued")
    base.configure()
    with usage.Scope() as scope:
        plan = panel_nested.Plan()
        models = load(plan, opts.fit)
        bank, layout = stream.open_bank(BANK)
        proof = binding(opts.fit, bank, layout)
        scores, times = score(plan, models, bank, layout, profile=opts.command == "profile")
        require(proof == binding(opts.fit, *stream.open_bank(BANK)), "changed catalogue or model")
    report = dict(
        binding=proof,
        timings=times,
        usage=usage.process(),
        scope=scope.report(),
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    if scores is not None:
        print("Frozen", write(scores, report), flush=True)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
