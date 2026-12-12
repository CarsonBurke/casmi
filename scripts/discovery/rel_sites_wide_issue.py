"""Run the frozen joint reader on the same ordered positions after expanding drawings."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from casmi import usage
from casmi.inverse import relational
from scripts.discovery import common_e, refit_model, rel_live, rel_reader_fit
from scripts.discovery import rel_sites_wide as wide
from scripts.discovery.refit_model_data import require

ROOT = wide.ROOT / "issue"


def binding(pin, release, fit):
    return dict(
        **wide.binding(release, fit),
        inputs=pin,
        issuer=common_e.sha(__file__),
        policy="joint",
        chunk=rel_live.CHUNK,
    )


@torch.inference_mode()
def scores(model, history):
    """Maintain batch shape and arithmetic so unmodified menus serve as negative controls."""
    device = next(model.parameters()).device
    require(not model.training and device.type == "cuda", "wrong reader or device")
    host, positions = rel_live.packed(history)
    ions, valid, sites, prices, available = (torch.as_tensor(x, device=device) for x in host)
    codes = relational.rooted(sites)
    logits = torch.empty_like(prices)
    miss = torch.empty(len(prices), device=device, dtype=torch.float32)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for first in range(0, len(prices), rel_live.CHUNK):
            batch = slice(first, first + rel_live.CHUNK)
            logits[batch], miss[batch] = model.read(
                ions[batch], valid[batch], codes[batch], prices[batch], available[batch]
            )
    z, m = rel_live.restore(logits[None].cpu().numpy(), miss[None].cpu().numpy(), host[-1], positions)
    return z[0], m[0]


def run(pin, release, fit):
    require(not ROOT.exists(), "existing width tape")
    with usage.Scope() as scope:
        start = perf_counter()
        refit_model.configure()
        proof = binding(pin, release, fit)
        _, history = wide.load(pin, release, fit)
        model = rel_reader_fit.load(fit)["joint"]
        setup = perf_counter() - start
        logits, miss = scores(model, history)
        seconds = perf_counter() - start
        require(proof == binding(pin, release, fit), "changed reader or inputs")
    with TemporaryDirectory(dir=wide.ROOT) as tmp:
        stage = Path(tmp) / "issue"
        stage.mkdir()
        wide.published(
            stage,
            ROOT,
            arrays=dict(logits=logits, miss=miss),
            binding=proof,
            usage=usage.process(),
            scope=scope.report(),
            setup=setup,
            seconds=seconds,
            allocated=torch.cuda.max_memory_allocated() / 2**30,
            reserved=torch.cuda.max_memory_reserved() / 2**30,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--fit", required=True)
    args = parser.parse_args()
    run(args.inputs, args.release, args.fit)
