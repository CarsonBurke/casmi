"""Remove the active-count term from frozen Stage-A scores at each fingerprint width."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import refit
from scripts.discovery import panel_nested, refit_spectra
from scripts.discovery import refit_model as trainer
from scripts.discovery import refit_model_catalogue as stream
from scripts.discovery import refit_model_data as data
from scripts.discovery import refit_model_history_issue as issuer

FIT = "8b75967f0838d714cee7841d60e71b18e7c955fe174c855d6b5b255bb7a0c56c"
ROOT = Path("data/tmp/discovery_refit_model_density_20261211")
ARMS = ("v4_m2", "center_m2", "cos_m2", "v4_wide", "center_wide", "cos_wide")
SIZES = (2048, 4096, 2048, 1024)


def terms(model, logits, spec, bits, counts, means):
    """The original score, removing within-channel constants, removing all logit evidence."""
    cosine = model.tau_joint() * (spec @ model.encode_mol_fp(bits).T)
    scale, alpha = model.nb_scale(), model.alpha_nb()
    native = cosine + alpha * (scale * (logits @ bits.T))
    correction = alpha * (scale * (means @ counts.T))
    return native, native - correction, cosine


def channels(array, sizes, op):
    return torch.stack([op(x, dim=1) for x in array.split(sizes, dim=1)], dim=1)


def split_queries(q, sizes=SIZES):
    out = {}
    for name, widths in (("v4_m2", sizes[:1]), ("v4_wide", sizes)):
        logits, spec = q[name]
        logits = logits.clamp(-9.21, 9.21)
        out[name] = (logits, spec, channels(logits, widths, torch.mean))
    return out


def compare(models, q, span, bits, sizes=SIZES):
    counts = channels(bits, sizes, torch.sum)
    results = []
    for name in ("v4_m2", "v4_wide"):
        logits, spec, means = q[name]
        local = bits[:, : logits.shape[1]].contiguous()
        active = counts[:, : means.shape[1]].contiguous()
        results.extend(terms(models[name], logits[span], spec[span], local, active, means[span]))
    return torch.stack(results, dim=1)


def binding(bank, layout):
    return dict(
        source=issuer.binding(FIT, bank, layout),
        script=data.digest(__file__),
        arms=list(ARMS),
        sizes=list(SIZES),
        shape=[len(ARMS), stream.COMPARISONS],
        allow_promotion=False,
    )


@torch.inference_mode()
def score(plan, models, bank, layout):
    models = {arm: models[arm] for arm in ("v4_m2", "v4_wide")}
    x = refit_spectra.load().for_fit(plan.rows(0))
    n = len(x.owners)
    data.require(np.array_equal(x.owners, bank.owners), "wrong receiver order")
    table = data.Device(data.Inputs(x, np.empty((n, 0), np.uint8), np.zeros(n, np.int64), {}))
    q = split_queries(issuer.queries(models, table, layout.order))
    shifts = table.shifts
    del x, table
    reader = stream.Stream(bank, layout)
    scores = torch.full((len(ARMS), stream.COMPARISONS), torch.nan, device="cuda")
    torch.cuda.synchronize()
    start = perf_counter()
    for a, b, span, packed in reader.read(0, len(bank.bits)):
        block = compare(models, q, span, refit.unpack(packed, shifts).float())
        layout.store(scores, block, a, b, span)
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    stream.open_bank(bank.sha256)
    result = scores.cpu().numpy()
    data.require(all(np.isfinite(arm).all() for arm in result), "nonfinite score")
    return result, elapsed, reader.read_seconds


def main():
    data.require(not ROOT.exists() and not ROOT.is_symlink(), "already issued")
    trainer.configure()
    with usage.Scope() as scope:
        plan = panel_nested.Plan()
        models = issuer.load(plan, FIT)
        bank, layout = stream.open_bank(issuer.CATALOGUE)
        proof = binding(bank, layout)
        scores, elapsed, reads = score(plan, models, bank, layout)
    report = dict(
        binding=proof,
        seconds=elapsed,
        read_seconds=reads,
        usage=usage.process(),
        scope=scope.report(),
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        scores=data.sha(scores),
    )
    raw = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    with TemporaryDirectory(dir=ROOT.parent, prefix=".history-density-") as tmp:
        stage = Path(tmp)
        scores.tofile(stage / "scores.f32")
        (stage / "scores.json").write_bytes(raw)
        stage.rename(ROOT)
    print("Frozen", hashlib.sha256(raw).hexdigest(), report["scores"], elapsed, reads, report["usage"])


if __name__ == "__main__":
    main()
