"""Test the exact linear refactor against real drawings and original per-slot decisions."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import observed_early as early
from scripts.discovery import observed_early_stream as stream
from scripts.discovery import observed_early_table as basis
from scripts.discovery import observed_transfer_inputs as inputs
from scripts.discovery import observed_transfer_issue as prior
from scripts.discovery import transfer_prior_lookup
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_observed_bundle_20261212/bundle")
PINS = {
    "graph": "4c2ea090e11b6388e4d6b27b10d51f591d1345c97d74aa7c2210741d47f9975b",
    "identity": "38fb15b8ba6c68c9c40d0369623042b3dd142ab5b80eb474d568fda3b90f8591",
}
TABLE = "6404f877d94b8248ba197ff52fb55673182a8a70ee001859759bb5bc7cc9ff91"


def profile():
    arrays, menus = inputs.load("history", prior.INPUTS["history"])
    table = basis.load("history", TABLE, arrays["ids"])
    weights = basis.load_weights()
    terms = early.public_table(weights[-12:])
    scores = prior.load(basis.TAPE)[0]["history"]["evidence"]
    m = menus["evidence"]
    sample = np.flatnonzero(m.sid[:, 0] >= 0)[::7]
    prices = m.scores[sample]
    live = m.sid[sample] >= 0
    index = np.searchsorted(arrays["physical"], m.sid[sample])
    subset, ids = np.unique(index, return_inverse=True)
    code, count = early.codes(arrays["sites"][subset])
    y = np.empty(index.size, np.float32)
    base = np.arange(0, len(y), 128)
    early.accumulate(y, code, count, table, ids.ravel(), base, base + 128, base, sample)
    estimate = (
        prices
        + (float(weights[0]) - 1) * m.native[sample].astype(float)
        + y.reshape(index.shape)
        + (arrays["public"][index] @ weights[-12:])
    )
    target = scores.cross[-1, sample]
    diff = (estimate - target)[live]
    require(np.allclose(estimate[live], target[live], atol=2e-5, rtol=1e-6), "different ranked logit")
    print("agreement", live.sum(), np.abs(diff).max(), np.std(diff), flush=True)

    def prepare(left, stop):
        return np.arange(stop - left, dtype=np.int64), None

    def consume(left, rows, codes, lengths, public, details):
        n = len(rows)
        base = np.arange(4, dtype=np.int64) * n
        out = np.empty(4 * n, np.float32)
        early.accumulate(
            out,
            codes,
            lengths,
            table,
            rows,
            np.zeros(4, np.int64),
            np.full(4, n),
            base,
            np.arange(4, dtype=np.int64),
        )
        require(np.isfinite(out).all(), "nonfinite profile")
        return len(out)

    def check(left, rows, sites, public, codes, lengths, prices):
        x = torch.from_numpy(sites[::251])
        ref = early.model.unique_codes(early.relational.rooted(x)).numpy().reshape(len(x), -1)
        kept = np.where(np.arange(192) < lengths[::251, None], codes[::251], 0)
        require(np.array_equal(np.sort(ref, 1), np.sort(kept, 1)), "wrong graph representation")
        expected = transfer_prior_lookup.decode(public[::251]) @ weights[-12:]
        require(np.allclose(expected, prices[::251], atol=2e-6, rtol=1e-6), "wrong decoded public values")

    selected = set(np.linspace(5, (stream.N // stream.TILE) - 3, 20, dtype=int))
    start = perf_counter()
    result = stream.stream(
        ROOT, PINS, terms, prepare, consume, workers=grant(), verify=check, selected=selected
    )
    print("stream", result, perf_counter() - start)


if __name__ == "__main__":
    with usage.Scope() as scope:
        profile()
    print(usage.process(), scope.report())
