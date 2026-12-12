"""Restore just the 42239 raw energies for direct W1 tautomer attribution."""

import json
from pathlib import Path

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import cross_scalar_tautomer as tail
from scripts.discovery.cross_scalar_tautomer import digest, io, physical, query, require, sha

ROOT = Path("data/tmp/discovery_cross_prior_attribution_20261212")
PIN = "65e5bcc4891849c826d29d2b6db61c642372e70be454e725d9bf758cd58d9928"
ALT = "b11c86e697a0b7b246342d241f2c8dc1caf4d03b2e3c787e4a1ad8c0540a1acb"


def source():
    d = json.loads(checked(tail.ROOT / "input.json", PIN).read_bytes())
    sealed = json.loads(checked(tail.ROOT / "prices.json", ALT).read_bytes())
    require(
        sealed["source"] == PIN
        and d["program"] == digest(tail.source.__file__)
        and sealed["program"] == digest(tail.__file__),
        "changed tail",
    )
    return io.load(tail.ROOT / "input.npz", d["payload"]), sealed


@torch.inference_mode()
def run():
    ROOT.mkdir(exist_ok=True)
    x, d = source()
    s = physical.load("w1", tail.PRIMARY)
    physical.reader.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    with query.reader() as engine:
        require(engine.proof["reports"]["history"]["owners"] == sha(s.owners), "changed owner order")
        native = engine(x.bits, x.owner, x.mapping)
    n = len(x.rep)
    error = float(np.abs(native[n:] - s.native[x.owner[n:], x.slot[n:]]).max())
    require(error == d["controls"]["native"], "different contraction")
    return dict(
        source=PIN,
        alternate=ALT,
        input=digest(__file__),
        weights=query.WEIGHTS,
        error=error,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        payload=io.save(ROOT / "native.npz", native=native[:n]),
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        io.publish(ROOT / "native.json", scope, **run())
