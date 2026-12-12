"""Project the relational reader and diagnostic interventions on all fixed historical offers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import relational
from scripts.discovery import common_e, refit_model
from scripts.discovery import rel_live_inputs as inputs
from scripts.discovery.refit_model_data import require

ROOT = inputs.ROOT
ISSUE = ROOT / "issue"
INTERVENTIONS = ("sites", "scans")
CHUNK = 256


def policies(arms):
    require(
        len(arms) > 0
        and len(set(arms)) == len(arms)
        and "joint" in arms
        and all(k != inputs.CONTROL and "/" not in k for k in arms),
        "ambiguous live registry",
    )
    return {
        **{arm: (arm, "none") for arm in arms},
        **{f"joint/{mode}": ("joint", mode) for mode in INTERVENTIONS},
    }


def binding(fit, observations):
    from scripts.discovery import rel_reader_fit as reader

    require(
        all(len(v) == 64 and all(c in "0123456789abcdef" for c in v) for v in (fit, observations)),
        "missing source pin",
    )
    return dict(
        issuer=common_e.sha(__file__),
        loader=common_e.sha(reader.__file__),
        reader=common_e.sha(relational.__file__),
        pool=common_e.sha(relational.rel_pool.__file__),
        input_loader=common_e.sha(inputs.__file__),
        observations=observations,
        fit=fit,
        slots=common_e.SLOTS,
        reference=inputs.REFERENCE,
        policies={k: list(v) for k, v in policies(reader.ARMS).items()},
        chunk=CHUNK,
        allow_promotion=False,
    )


def packed(history):
    """Pack in descending Structure order with zero padding, never duplicating a candidate."""
    selected = history.selected()
    available = selected >= 0
    positions = selected[available]
    require(
        np.array_equal(np.sort(positions), np.arange(len(history.prices)))
        and np.array_equal(history.owner[positions], np.nonzero(available)[0]),
        "incomplete owner selection",
    )

    def pad(a):
        x = np.zeros((*selected.shape, *a.shape[1:]), dtype=a.dtype)
        x[available] = a[positions]
        return x

    return (history.values, history.valid, pad(history.sites), pad(history.prices), available), positions


def restore(logits, miss, available, positions):
    require(
        logits.ndim == 3
        and logits.shape[1:] == available.shape
        and logits.shape[:2] == miss.shape
        and logits.dtype == miss.dtype == np.float32
        and np.isneginf(logits[:, ~available]).all()
        and np.isfinite(logits[:, available]).all()
        and np.isfinite(miss).all(),
        "invalid posterior tape",
    )
    out = np.empty((len(logits), len(positions)), np.float32)
    out[:, positions] = logits[:, available]
    return out, miss


@torch.inference_mode()
def scores(models, history, *, chunk=CHUNK):
    require(chunk > 0 and all(not m.training for m in models.values()), "unfrozen or invalid scorer")
    policy = policies(tuple(models))
    device = next(next(iter(models.values())).parameters()).device
    host, positions = packed(history)
    ions, valid, sites, prices, available = (torch.as_tensor(x, device=device) for x in host)
    # The four rooted codes depend on the graph alone. Derive once across all conditions.
    arrays = ions, valid, relational.rooted(sites), prices, available
    n, k = host[-1].shape
    logits = torch.empty((len(policy), n, k), device=device)
    miss = torch.empty((len(policy), n), device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for row, (arm, mode) in enumerate(policy.values()):
            for start in range(0, n, chunk):
                ids = slice(start, start + chunk)
                out, none = models[arm].read(*(x[ids] for x in arrays), intervention=mode)
                require(
                    out.shape == logits[row, ids].shape
                    and none.shape == miss[row, ids].shape
                    and out.dtype == none.dtype == torch.float32,
                    "wrong model signature",
                )
                logits[row, ids] = out
                miss[row, ids] = none
    return restore(logits.cpu().numpy(), miss.cpu().numpy(), host[-1], positions)


def run(fit, observations):
    from scripts.discovery import rel_reader_fit as reader

    require(not ISSUE.exists(), "existing score tape")
    with usage.Scope() as scope:
        start = perf_counter()
        refit_model.configure()
        proof = binding(fit, observations)
        history = inputs.load(observations)
        models = reader.load(fit)
        require(
            tuple(models) == tuple(reader.ARMS)
            and all(next(m.parameters()).is_cuda for m in models.values()),
            "wrong models or device",
        )
        auth = perf_counter() - start
        logits, miss = scores(models, history)
        elapsed = perf_counter() - start
        require(proof == binding(fit, observations), "changed live issuer")
    with TemporaryDirectory(dir=ROOT, prefix=".issue-") as tmp:
        stage = Path(tmp)
        path = stage / "scores.npz"
        np.savez(path, logits=logits, miss=miss)
        doc = dict(
            binding=proof,
            sha256=common_e.sha(path),
            seconds=elapsed,
            auth=auth,
            allocated=torch.cuda.max_memory_allocated() / 2**30,
            reserved=torch.cuda.max_memory_reserved() / 2**30,
            usage=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        stage.rename(ISSUE)
    print(common_e.sha(ISSUE / "receipt.json"), doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--observations", required=True)
    args = parser.parse_args()
    run(args.fit, args.observations)
