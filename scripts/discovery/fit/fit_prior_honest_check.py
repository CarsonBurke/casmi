"""Independent mixed-route scalar and parameter checks on signed TRAIN observations."""

import argparse
import json
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import fit_prior_honest as prior
from scripts.discovery import observed_early, refit_model
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


@torch.inference_mode()
def check(pin):
    from scripts.discovery import fit_structure_issue_release as release

    start = perf_counter()
    refit_model.configure()
    bank = prior.load(pin)
    require(
        bank.menu == release.FIT and bank.oof == release.OOF and not bank.folds.flags.writeable,
        "unexpected upstream scoring roots",
    )
    rows = np.stack([np.flatnonzero(bank.folds == k)[::67][:257] for k in prior.fit.FOLDS], 1).ravel()
    require(len(rows) == 1028, "wrong sampling plan")
    result = dict(pin=pin, owners=data.sha(bank.owners[rows]), load_s=perf_counter() - start)
    for memory, _, _ in bank.models.values():
        for arr in (memory.interaction, memory.graph):
            for block in arr.split(128):
                require(block.isfinite().all().item(), "invalid memory")
    for arm in prior.fit.policy.ARMS:
        supplied = bank.ions[rows] if arm == "transfer" else None
        array = prior.scalar_tables(bank, rows, supplied, arm, tensor=True)
        require(array.device.type == "cuda" and array.dtype == torch.float32, "unsupported response")
        actual = array.cpu().numpy()
        require(np.isfinite(actual).all() and not actual[:, 0].any(), "bad scalar projection")
        for k, (memory, active, params) in bank.models.items():
            selected = bank.folds[rows] == k
            for field, get in (("coeff", bank.coefficients), ("outside", bank.outside)):
                require(
                    (get(rows, arm)[selected] == params[arm][field].cpu().numpy()).all(),
                    "mixed-role coefficient",
                )
            w = params[arm]["coeff"]
            if arm == "transfer":
                w = torch.nn.functional.pad(w, (0, 12))
            direct = observed_early.scalar_table(
                (memory, active, {"joint": {"coeff": w}}), bank.ions[rows[selected]]
            )
            require(np.array_equal(actual[selected], direct), "wrong per-owner scalar response")
        result[arm] = dict(checked=actual.size, values=data.sha(actual))
    return dict(
        **result, elapsed_s=perf_counter() - start, reserved_gib=torch.cuda.max_memory_reserved() / 2**30
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    args = parser.parse_args()
    with usage.Scope() as scope:
        report = check(args.pin)
    print(json.dumps(dict(**report, usage=usage.process(), scope=scope.report()), allow_nan=False))
