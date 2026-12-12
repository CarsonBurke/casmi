"""Independent CPU consumer. Reject any attempt to open another data release."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

from casmi import usage
from scripts.discovery import fit_projection as fit
from scripts.discovery import refit_model_data as data


def check_prior(inputs):
    device = data.Device(inputs, device="cpu")
    actual = device.prior()
    counts = np.zeros(data.refit.BITS, dtype=np.int64)
    for part in range(0, len(inputs.bits), 2048):
        counts += np.unpackbits(inputs.bits[part : part + 2048], axis=1, bitorder="big").sum(
            0, dtype=np.int64
        )
    expected = torch.logit((torch.tensor(counts, dtype=torch.float32) + 0.5) / (len(inputs.bits) + 1))
    data.require(torch.equal(actual, expected), "wrong orientation or prior")
    return data.sha(counts), data.sha(actual.numpy())


def main():
    base = Path("data").resolve()
    root = fit.ROOT.resolve()
    opened = set()

    def audit(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            path = Path(os.fsdecode(args[0])).resolve()
            if path.is_relative_to(base):
                if path.parent != root:
                    raise RuntimeError(f"unexpected read outside fit release {path}")
                opened.add(path.name)

    sys.addaudithook(audit)
    inputs = fit.load()
    pairs = fit.fit_rows()
    data.require(data.sha(pairs) == inputs.binding["pairs"], "wrong fit role")
    priors = check_prior(inputs)
    print(
        "Fit worker", fit.RECEIPT_SHA, "opened", sorted(opened), "counts and prior", priors, usage.process()
    )


if __name__ == "__main__":
    main()
