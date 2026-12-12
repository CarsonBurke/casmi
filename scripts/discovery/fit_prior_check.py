"""Audit mixed-fold lookup against independent single-route projections on TRAIN."""

import argparse
import json
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import fit_prior, observed_early, refit_model
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


@torch.inference_mode()
def verify(pin):
    start = perf_counter()
    refit_model.configure()
    bank = fit_prior.load(pin)
    rows = np.stack([np.flatnonzero(bank.folds == k)[::67][:257] for k in fit_prior.fit.FOLDS], 1).ravel()
    require(len(rows) == 257 * 4 and not bank.ions.flags.writeable, "different routing geometry")
    result = dict(pin=pin, load_s=perf_counter() - start, rows=data.sha(rows), n=len(rows))
    for k, (memory, _, _) in bank.models.items():
        for arr in (memory.graph, memory.interaction):
            for part in arr.split(128):
                require(part.isfinite().all().item(), f"nonfinite response for fold {k}")
    for arm in fit_prior.fit.train.ARMS:
        source = bank.ions[rows] if arm == "transfer" else None
        actual = fit_prior.scalar_tables(bank, rows, source, arm, tensor=True)
        require(actual.device.type == "cuda" and actual.dtype == torch.float32, "projection left device")
        out = actual.cpu().numpy()
        require(np.isfinite(out).all() and not out[:, 0].any(), "invalid projected values")
        for k, group in bank.models.items():
            mem, active, params = group
            mask = bank.folds[rows] == k
            for key, read in (("coeff", bank.coefficients), ("outside", bank.outside)):
                values = params[arm][key].cpu().numpy()
                require((read(rows, arm)[mask] == values).all(), f"wrong {arm} coefficients at {k}")
            if arm == "transfer":
                w = torch.nn.functional.pad(params[arm]["coeff"], (0, 12))
                group = (mem, active, {"joint": {"coeff": w}})
            ref = observed_early.scalar_table(group, bank.ions[rows[mask]])
            require(np.array_equal(out[mask], ref), f"{arm} scalar scores mismatch at {k}")
        result[arm] = dict(values=data.sha(out), checked=out.size)
    result.update(
        elapsed_s=perf_counter() - start,
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    args = parser.parse_args()
    with usage.Scope() as scope:
        report = verify(args.pin)
    print(json.dumps(dict(**report, usage=usage.process(), scope=scope.report()), allow_nan=False))
