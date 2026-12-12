"""Project frozen 38664 conditional logit and outside mass on the released coordinates."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from casmi.inverse import conditional_residual as model
from casmi.inverse import relational, residual_kernel
from scripts.discovery import (
    cleavage_base,
    observed_transfer,
    rel_issue,
    rel_reader_data,
    transfer_fit,
    transfer_prior_lookup,
)
from scripts.discovery import deployment_coordinates as physical
from scripts.discovery import deployment_menu_input as source
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = source.ROOT / "energies"
ARMS = cleavage_base.ARMS
BATCH = 2048


def binding(pin):
    return dict(
        **source.POLICY,
        schema="casmi.deployment.energies.v1",
        coordinates=pin,
        arms=list(ARMS),
        fit=cleavage_base.FIT,
        issuer=data.digest(__file__),
        modules={
            m.__name__: data.digest(m.__file__)
            for m in (
                model,
                relational,
                residual_kernel,
                observed_transfer,
                physical,
                cleavage_base,
                rel_reader_data,
                transfer_fit,
                transfer_prior_lookup,
            )
        },
    )


def restore():
    root = transfer_fit.ROOT / "fit"
    receipt = json.loads(rel_issue._read(root / "fit.json", cleavage_base.FIT, 65536))
    require(
        receipt["teacher"] == [0]
        and receipt["contract"]["upstream"]["role"] == "fit"
        and receipt["contract"]["trainer"] == data.digest(transfer_fit.__file__)
        and Path(receipt["parent"]["artifact"]) == root / "weights.pt",
        "unrecognized transfer fit",
    )
    raw = rel_issue._read(root / "weights.pt", receipt["weights"], 256 << 20)
    return observed_transfer.from_state(torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu"))


def validate(logits, miss, valid):
    used = valid.any(axis=1)
    require(
        valid.dtype == bool
        and logits.shape == (len(ARMS), *valid.shape)
        and miss.shape == logits.shape[:2]
        and np.isneginf(logits[:, ~used]).all()
        and (miss[:, ~used] == 0).all(),
        "unpriced empty deployment menu",
    )
    cleavage_base.validate(logits[:, used], miss[:, used], valid[used])


def decide(models, table, owners, *, batch=BATCH):
    """Use the FIT transfer operator verbatim. Do not invoke its empirical null model on empty sets."""
    bank, cells, params = models
    device = table.scores.device
    shape = (len(ARMS), *table.scores.shape)
    logits = torch.full(shape, -torch.inf, device=device)
    outside = torch.zeros(shape[:2], device=device)
    for rows in owners.split(batch):
        if not len(rows):
            continue
        observed = table.ions[rows]
        take = table.index[rows]
        live = take != 0
        block = SimpleNamespace(codes=table.codes, index=take)
        context = torch.empty((*live.shape, 32), device=device)
        original = model.ion_cells(observed, observed[..., 0] > 0)[:, cells]
        transfer_fit.apply(block, torch.arange(len(rows), device=device), original, bank, context)
        public = table.public[take]
        native = table.scores[rows]
        for i, arm in enumerate(ARMS):
            x = model.design(arm, native, context, public)
            logits[i, rows], outside[i, rows] = model.posterior(x, live, observed, **params[arm])
    return logits.cpu().numpy(), outside.cpu().numpy()


def audit(models, menu, ions, arrays, sid, logits):
    """Compare actual deployed corrections on a systematic, bounded owner sample."""
    chosen = np.linspace(0, len(menu.owners) - 1, num=min(512, len(menu.owners)), dtype=np.int64)
    native = menu.scores[chosen]
    raw = SimpleNamespace(
        sid=menu.sid[chosen],
        native=native,
        scores=native.astype(np.float64),
        groups=np.where(menu.valid[chosen], 0, -1),
    )

    def project(ids):
        ix = np.searchsorted(sid, ids)
        require(np.array_equal(ids, sid[ix]), "uncovered test drawing")
        return arrays["sites"][ix], transfer_prior_lookup.decode(arrays["public"][ix])

    portable = observed_transfer.score(models, ions.values[chosen], {"one": raw}, project, arms=ARMS)["one"]
    live = raw.sid >= 0
    reference = (logits[:, chosen] - native)[:, live]
    actual = portable.delta[:, live]
    np.testing.assert_allclose(reference, actual, atol=2e-5, rtol=1e-6)
    return dict(
        owners=len(chosen), slots=int(live.sum()), max_abs=float(np.abs(actual - reference).max(initial=0))
    )


@torch.inference_mode()
def publish(pin, scope):
    proof = binding(pin)
    require(not ROOT.exists() and not ROOT.is_symlink(), "already published")
    start = perf_counter()
    menu, ions, sid, index, arrays = physical._open(pin, partial=True)
    torch.set_float32_matmul_precision("highest")
    models = restore()
    put = rel_reader_data.upload
    opened = perf_counter()
    codes = rel_reader_data.topology(arrays["sites"])
    for block in codes.split(65536):
        block.copy_(model.unique_codes(block))
    table = SimpleNamespace(
        codes=codes,
        index=put(index),
        ions=put(ions.values),
        scores=put(menu.scores),
        public=put(transfer_prior_lookup.decode(arrays["public"])),
    )
    active = put(np.flatnonzero(menu.valid.any(1)))
    torch.cuda.synchronize()
    decoded = perf_counter()
    logits, miss = decide(models, table, active)
    scored = perf_counter()
    validate(logits, miss, menu.valid)
    parity = audit(models, menu, ions, arrays, sid, logits)
    require(proof == binding(pin), "changed projection semantics")
    with TemporaryDirectory(dir=source.ROOT) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        logits.tofile(stage / "logits")
        miss.tofile(stage / "miss")
        stats = dict(
            open_s=opened - start,
            project_s=decoded - opened,
            score_s=scored - decoded,
            parity=parity,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        )
        doc = dict(
            binding=proof,
            menu=menu.sha256,
            owners=data.sha(menu.owners),
            logits=data.sha(logits),
            miss=data.sha(miss),
            stats=stats,
            usage=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        for item in stage.iterdir():
            item.chmod(0o444)
        stage.rename(ROOT)
    print("Offsets", data.digest(ROOT / "receipt.json"), stats, flush=True)


def receipt(pin):
    require(
        ROOT.absolute() == ROOT.resolve()
        and {p.name for p in ROOT.iterdir()} == {"receipt.json", "logits", "miss"},
        "wrong deployment energy directory",
    )
    doc = json.loads(rel_issue._read(ROOT / "receipt.json", pin, 65536))
    require(doc["binding"] == binding(doc["binding"]["coordinates"]), "changed energy policy")
    return doc


def load(pin, inputs):
    doc = receipt(pin)
    menu = inputs.menu
    require(
        doc["binding"]["coordinates"] == inputs.sha256
        and doc["menu"] == menu.sha256
        and doc["owners"] == data.sha(menu.owners),
        "wrong energy inputs",
    )
    shape = (len(ARMS), *menu.sid.shape)

    def read(name, dimensions):
        blob = rel_issue._read(ROOT / name, doc[name], int(4 * np.prod(dimensions)))
        return np.frombuffer(blob, "<f4").reshape(dimensions)

    logits, miss = read("logits", shape), read("miss", shape[:2])
    validate(logits, miss, menu.valid)
    return cleavage_base.Energies(menu.sha256, pin, *logits, *miss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coordinates", required=True)
    args = parser.parse_args()
    with usage.Scope() as scope:
        publish(args.coordinates, scope)
    print(usage.process(), scope.report())
