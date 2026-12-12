"""Project a single compact physical matrix for both loss interpretations."""

from __future__ import annotations

import json
from dataclasses import fields, replace
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import observed_bank_io as transport
from scripts.discovery import observed_bundle_stage as stage
from scripts.discovery import observed_early as early
from scripts.discovery import observed_early_issue as sweep
from scripts.discovery import observed_early_table as basis
from scripts.discovery import observed_issue as scorer
from scripts.discovery import observed_runtime as runtime
from scripts.discovery import observed_search_fallback_inputs as inputs
from scripts.discovery import observed_transfer, refit_model
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

PIN = "4f666a12a954a0100863f8f6759e34bbd6e2824333994bb279a510e61873c39f"


def variant_layout(bank, intact):
    """One contiguous owner block per treatment, same physical matrix."""
    panel = bank.search
    n = len(panel)
    a, b = intact, panel.sparse
    sparse = (np.r_[a[0], b[0][1:] + a[0][-1]], np.r_[a[1], b[1]], np.r_[a[2], b[2]])
    r = panel.routes
    copy = {f.name: np.tile(getattr(r, f.name), 2) for f in fields(r)}
    copy["owner"][len(r.owner) :] += n
    routes = type(r)(**copy)
    ids = np.asarray([f"{name}/{q}" for name in inputs.TREATMENTS for q in panel.ids])
    both = replace(
        panel,
        ids=ids,
        observed=np.tile(panel.observed, 2),
        unsupported=np.tile(panel.unsupported, 2),
        sparse=sparse,
        ions=inputs.obs.arrays_as_ions(np.tile(panel.ions.values, (2, 1, 1))),
        routes=routes,
    ).validate()
    layout = scorer.Layout(replace(bank, search=both, selected=np.tile(bank.selected, 2)))
    require(
        np.array_equal(layout.offsets[: n + 1], layout.offsets[n:] - layout.offsets[n]),
        "different physical position orders",
    )
    return layout, sparse


def proof():
    return dict(
        schema="casmi.discovery.charge-partition.scores.v1",
        input=PIN,
        projection=inputs.proof(),
        runtime=stage.RUNTIME,
        transfer=stage.TRANSFER,
        basis=basis.prior.FIT,
        issuer=data.digest(__file__),
        modules={
            m.__name__: data.digest(m.__file__)
            for m in (runtime, runtime.refit, scorer, refit_model, basis, early, observed_transfer, transport)
        },
        allow_promotion=False,
    )


def restore():
    doc = stage.MODEL / "receipt.json"
    require(data.digest(doc) == stage.RUNTIME, "different inference receipt")
    weights = json.loads(doc.read_bytes())["weights"]
    reader = runtime.restore(stage.MODEL / "structure.pt", weights)
    path = sweep.ASSETS / "transfer.pt"
    meta = stage.MEMORY / "fit.json"
    require(data.digest(meta) == stage.TRANSFER == basis.prior.FIT, "wrong transfer receipt")
    require(data.digest(path) == json.loads(meta.read_bytes())["weights"], "wrong transfer checkpoint")
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    models = observed_transfer.from_state(state)
    require(
        np.array_equal(models[2]["joint"]["coeff"].cpu().numpy(), basis.load_weights()), "different basis"
    )
    return reader, models


@torch.inference_mode()
def issue(scope):
    start = perf_counter()
    binding = proof()
    bank, intact, _, _ = inputs.load(PIN)
    layout, sparse = variant_layout(bank, intact)
    timing = dict(inputs=perf_counter() - start)
    print("inputs", layout.rows, timing, flush=True)
    t = perf_counter()
    refit_model.configure()
    model, transfer = restore()
    torch.cuda.synchronize()
    timing["restore"] = perf_counter() - t
    t = perf_counter()
    table = early.scalar_table(transfer, bank.search.ions.values)
    q = scorer.encode(model, sparse, layout)
    torch.cuda.synchronize()
    timing["project"] = perf_counter() - t
    reader = scorer.Retiring(transport.Stream(bank, layout), bank.bits)
    z, timing["sweep"] = scorer.sweep(q, model, reader, layout, [(0, layout.rows)])
    price = z[0].view(len(inputs.TREATMENTS), -1).cpu().numpy()
    require(
        np.isfinite(table).all() and np.isfinite(price).all() and not table[:, 0].any(), "nonfinite price"
    )
    timing.update(
        elapsed=perf_counter() - start,
        device_reserved=torch.cuda.max_memory_reserved() / 2**30,
        device_peak=torch.cuda.max_memory_allocated() / 2**30,
    )
    print(timing, flush=True)
    require(proof() == binding, "changed scorer")
    inputs.write(
        "scores", dict(prices=price, table=table), dict(proof=binding, timing=timing, bank=bank.sha256), scope
    )


def load(pin):
    doc, path = inputs.path("scores", pin)
    require(doc["proof"] == proof(), "changed physical scoring path")
    bank, _, correction, selected = inputs.load(PIN)
    layout = scorer.Layout(bank)
    with np.load(path, allow_pickle=False) as arrays:
        z, table = arrays["prices"], arrays["table"]
    require(
        doc["bank"] == bank.sha256
        and table.shape == (len(bank.ids), early.VOCAB)
        and z.shape == (len(inputs.TREATMENTS), layout.offsets[-1]),
        "misaligned physical scores",
    )
    return bank, layout, selected, z, table, correction


if __name__ == "__main__":
    with usage.Scope() as job:
        issue(job)
