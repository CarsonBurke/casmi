"""Intervene only on the historical reader's acquisition input, with candidate prices fixed."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import (
    common_e,
    refit_model,
    rel_live,
    rel_reader_fit,
    rel_sites_wide,
    rel_sites_wide_issue,
)
from scripts.discovery import rel_live_inputs as inputs
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_rel_live_swap_20261212")
FIT = "14db37500e09a07444b3409dd954221fc9fe315325ce867cafcfefe44c725e0f"
HISTORY = "094fc5bb85e2c5982a03e7362e9c5334aaf78f43c5f3cf55dce86e406c746eac"
ISSUE = "d3fc1a1992effc71f2dceb1aa941a6580bcd11171d99d0960887c2004ffcfb21"
GRADE = "a79fe921f1399ca04f10476ff65d3f931820c16d119651a1b3088bdb63829253"


def binding():
    proof = json.loads(checked(rel_live.ISSUE / "receipt.json", ISSUE).read_bytes())
    require(proof["binding"] == rel_live.binding(FIT, HISTORY), "changed historical inference")
    return dict(
        issuer=common_e.sha(__file__),
        source=ISSUE,
        joint=proof["binding"],
        raw=inputs.source.RAW_SHA,
        inference=common_e.sha(rel_sites_wide_issue.__file__),
        allow_promotion=False,
    )


def match(strata, masses):
    """Permute whole acquisitions, including repeats. Singleton strata provide no-op controls."""
    groups = defaultdict(list)
    for i, label in enumerate(strata):
        groups[label].append(i)
    donor = np.arange(len(strata))
    changes = np.zeros(len(donor))
    for rows in groups.values():
        if len(rows) == 1:
            continue
        mz = np.asarray([masses[i] for i in rows], dtype=float)
        require(np.isfinite(mz).all() and (mz > 0).all(), "invalid precursor")
        centers = np.log(mz)
        distance = np.abs(centers[None] - centers[:, None]).sum(-1)
        np.fill_diagonal(distance, np.inf)
        src, dst = linear_sum_assignment(distance)
        require((src != dst).all(), "self-pair among exchangeable owners")
        donor[rows] = np.asarray(rows)[dst]
        changes[rows] = distance[src, dst] / mz.shape[1]
    require(np.array_equal(np.sort(donor), np.arange(len(strata))), "donor reused")
    return donor, changes


def assignment(history):
    raw = inputs.source.raw_inputs().partition_by("molecule_id", as_dict=True)
    doc = json.loads(checked(inputs.INPUTS / "receipt.json", HISTORY).read_bytes())
    with np.load(checked(inputs.INPUTS / "overlay.npz", doc["sha256"]), allow_pickle=False) as z:
        names = z["ids"]
    strata, masses = [], []
    for name, x in zip(names, history.values, strict=True):
        # The issuer kept the strongest ion in every scan before adding weaker ones.
        instruments = raw[(inputs.source.base.opaque(name),)]["instrument_type"].to_list()
        head = x[: len(instruments)]
        require(
            np.array_equal(np.sort(head[:, 5]), np.arange(len(instruments)))
            and np.all(head[:, 9] == len(instruments)),
            "unrepresented or duplicate scan",
        )
        ordered = sorted((instruments[int(r[5])], int(r[6]), int(r[7]), int(r[8]), float(r[2])) for r in head)
        strata.append(tuple(row[:-1] for row in ordered))
        masses.append(tuple(row[-1] for row in ordered))
    donor, changes = match(strata, masses)
    return donor, changes, strata


def main():
    require(not ROOT.exists(), "existing acquisition intervention")
    with usage.Scope() as scope:
        start = perf_counter()
        proof = binding()
        refit_model.configure()
        history = inputs.load(HISTORY)
        donor, changes, strata = assignment(history)
        moved = donor != np.arange(len(donor))
        require(moved.any() and not moved.all(), "missing treatment or no-op controls")
        other = replace(history, values=history.values[donor])
        model = rel_reader_fit.load(FIT)["joint"]
        setup = perf_counter() - start
        logits, miss = rel_sites_wide_issue.scores(model, other)
        elapsed = perf_counter() - start
        require(proof == binding(), "changed fit or mapping")
    with TemporaryDirectory(dir=ROOT.parent) as folder:
        stage = Path(folder) / "swap"
        stage.mkdir()
        rel_sites_wide.published(
            stage,
            ROOT,
            arrays=dict(donor=donor, logits=logits, miss=miss),
            binding=proof,
            moved=int(moved.sum()),
            strata=len(set(strata)),
            log_mass_gap_q10_50_90=np.quantile(changes[moved], [0.1, 0.5, 0.9]).tolist(),
            usage=usage.process(),
            scope=scope.report(),
            setup=setup,
            seconds=elapsed,
            allocated=torch.cuda.max_memory_allocated() / 2**30,
            reserved=torch.cuda.max_memory_reserved() / 2**30,
        )


if __name__ == "__main__":
    main()
