"""Supplement the frozen conditional distribution with absolute energy for its one-choice lists."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import rel_completion_branch_single as single
from scripts.discovery.refit_model_data import require

ROOT = single.prices.ROOT.parent / "scale"
PRICES = "1f0f35599680c594cc71cbf389b081be775c8c783867b2540fbfd1e74161d25a"
pilot = single.prices.pilot
ARMS = pilot.ARMS


def binding(singletons):
    return dict(
        source=single.binding(),
        producer=grammar.digest(__file__),
        singletons=singletons,
        probabilities=PRICES,
        allow_evaluation=False,
        allow_promotion=False,
    )


def partition(pin):
    """Absolute log normalizer in the same order as prices.load(PRICES), −inf on empty rosters."""
    doc = json.loads(checked(ROOT / "receipt.json", pin).read_bytes())
    require(doc["binding"] == binding(doc["binding"]["singletons"]), "changed source scales")
    z = single.prices.partition(PRICES)
    with np.load(checked(ROOT / "scale.npz", doc["sha"]), allow_pickle=False) as f:
        question, scale = f["question"], f["scale"]
    require(
        np.array_equal(np.flatnonzero(np.isnan(z).all(1)), question)
        and scale.shape == (len(question), len(ARMS))
        and np.isfinite(scale).all(),
        "incomplete singleton costs",
    )
    z[question] = scale
    return z


def recover(axis, computed, old):
    _, ptr, logp = single.prices.load(PRICES)
    logz = single.prices.partition(PRICES)
    q = axis["questions"]
    require(
        np.array_equal(q, np.flatnonzero(np.diff(ptr) == 1))
        and np.isnan(logz[q]).all()
        and np.array_equal(
            np.sort(np.r_[axis["reused"], axis["earlier"], axis["fresh"]]),
            np.arange(len(axis["users"])),
        ),
        "wrong absolute roster",
    )
    answers = np.empty((len(axis["users"]), len(ARMS)), np.float32)
    answers[axis["reused"]] = logp[axis["position"]] + logz[axis["source"]]
    answers[axis["earlier"]] = old
    answers[axis["fresh"]] = computed
    require(np.isfinite(answers).all(), "missing cost")
    return q, answers[axis["inverse"]]


@torch.inference_mode()
def issue(dst, pin):
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    start = pilot.timing()
    prior = pilot.read("profile", single.prices.PREVIOUS)
    doc, axis = single.load(pin)
    coeff = pilot.coefficients()
    q, route, labels, models, queries, reused = pilot.encode(axis, dst, prior)
    law = pilot.upload(labels)
    loaded = pilot.timing()
    assigned = pilot.upload(axis["users"][axis["earlier"]].astype(np.int64))
    obs = pilot.upload(axis["obs"])
    old = pilot.score(obs[:, :6], obs[:, 6:], law.index_select(0, assigned), coeff)
    measured, spans, projected, error = pilot.stream("single", doc, axis, q, route, models, law, coeff)
    prices, previous = measured.cpu().numpy(), old.cpu().numpy()
    require(error < 1e-4 and len(spans) == doc["selected"], "failed projection")
    priced = pilot.timing()
    del models, q, measured, old
    question, scale = recover(axis, prices, previous)
    np.savez(dst / "scale.npz", question=question, scale=scale)
    return dict(
        sha=grammar.digest(dst / "scale.npz"),
        queries=queries,
        reused=reused,
        singletons=len(question),
        projected=projected,
        channel_error=error,
        setup_s=loaded - start,
        price_s=priced - loaded,
        publication_s=perf_counter() - priced,
        allocated=torch.cuda.max_memory_allocated() / 2**30,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--singletons", required=True)
    args = parser.parse_args()
    require(not ROOT.exists(), "previous absolute price")
    with TemporaryDirectory(dir=ROOT.parent) as folder:
        root = Path(folder) / "release"
        root.mkdir()
        with usage.Scope() as scope:
            stats = issue(root, args.singletons)
        grammar.stamp(
            root / "receipt.json",
            dict(binding=binding(args.singletons), **stats, usage=usage.process(), scope=scope.report()),
        )
        root.rename(ROOT)
    print(stats, usage.process(), scope.report())
