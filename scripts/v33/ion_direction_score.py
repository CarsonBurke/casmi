"""One measured observation, two stored candidate graphs, no reference labels.

    scorer = IonDirectionScorer.load()
    signed = scorer.score_pairs(store, rows, spectra, scan_ids)["local_query"]

Positive favors the first candidate. The signed mean is for comparison within
each pair. It is not a calibrated probability or a score on the full slate.
Run this module via cpujob to verify the one-sided adapter on training diagnostics.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.cache import random_access, release_random
from casmi.compile_cache import grant
from casmi.e2s.kpack import PackedSpectra
from casmi.eval.replay import require
from casmi.molstore import MolStore, mol_cache
from casmi.usage import Scope, process
from scripts.v33 import ion_direction as base
from scripts.v33 import ion_direction_fit as fit
from scripts.v33 import ion_direction_paths as paths
from scripts.v33.blind_split import _sha
from scripts.v33.ion_pairs import OUT, SPECTRA
from scripts.v33.ion_teacher import PAIR_SHA, assignment
from scripts.v33.ion_teacher_features import Observations, observations

FIT_SHA = "31d1ac80680258637a7454d44000192a2019289d198e8ac148aa3cd6e71e7fa8"
MODELS = ("local", "paths", "local_query", "paths_query")


def single_inputs(sp, ids):
    """Use an empty second ragged slot. Only these scan IDs are read."""
    obs = observations(sp, ids)
    offsets = np.repeat(obs.off, 2)[1:]
    same = obs.mz[1:] >= obs.mz[:-1]
    boundaries = obs.off[1:-1]
    same[boundaries[(boundaries > 0) & (boundaries < len(obs.mz))] - 1] = True
    require(same.all() and np.isfinite(obs.context).all(), "invalid single-scan inputs")
    return Observations(offsets, obs.mz, obs.weight, obs.context)


def contracts():
    require(_sha(base.REPORT) == fit.BASE and _sha(fit.REPORT) == FIT_SHA, "altered study")
    first = json.loads(base.REPORT.read_bytes())
    second = json.loads(fit.REPORT.read_bytes())
    require(second["parent"] == fit.BASE and first["paths"] == _sha(Path(paths.__file__)), "source mismatch")
    require(
        first["model_sha"] == _sha(base.PARAMETERS) and second["parameters"] == _sha(fit.PARAMETERS),
        "weights mismatch",
    )
    return first, second


class IonDirectionScorer:
    """Bounded CPU inference on molstore rows. An empty observation gives an exact tie."""

    def __init__(self, models):
        self.models = models

    @classmethod
    def load(cls, arms=("local_query",)):
        require(len(arms) > 0 and set(arms).issubset(MODELS), "invalid ion-head selection")
        contracts()
        with np.load(base.PARAMETERS) as original, np.load(fit.PARAMETERS) as continued:
            return cls(
                {arm: fit.load_model(arm, continued if arm.endswith("_query") else original) for arm in arms}
            )

    @torch.inference_mode()
    def score_pairs(self, store: MolStore, rows, spectra: PackedSpectra, scan_ids, batch_pairs=512):
        ids, rows = np.asarray(scan_ids), np.asarray(rows)
        if ids.ndim != 1 or rows.shape != (len(ids), 2) or batch_pairs < 1:
            raise ValueError("supply [N] scan indices and [N,2] graph rows")
        if ids.dtype.kind not in "iu" or rows.dtype.kind not in "iu":
            raise ValueError("integer scan IDs and molecular rows required")
        if not ((ids >= 0) & (ids < len(spectra.off) - 1)).all():
            raise ValueError("scan index out of range")
        result = {k: np.zeros(len(ids), np.float64) for k in self.models}
        for i in range(0, len(ids), batch_pairs):
            sl = slice(i, i + batch_pairs)
            idx = ids[sl].astype(np.int64, copy=False)
            obs = single_inputs(spectra, idx)
            if not len(obs.mz):
                continue
            x = paths.pathways(
                store, rows[sl].astype(np.int64, copy=False).ravel(), spectra, np.repeat(idx, 2), obs
            )
            require(np.isfinite(x).all(), "nonfinite boundary evidence")
            context = torch.from_numpy(obs.context)
            n = np.diff(obs.off[::2])
            q = np.repeat(np.arange(len(n)), n)
            for key, net in self.models.items():
                features = x[:, :, : paths.LOCAL] if key.startswith("local") else x
                logits = base.infer(net, torch.from_numpy(features), context, np.arange(len(q)))
                result[key][sl] = np.bincount(q, weights=logits, minlength=len(n)) / np.maximum(1, n)
        return result


def verify():
    torch.set_num_threads(grant())
    first, second = contracts()
    path = OUT / "pairs.parquet"
    require(_sha(path) == PAIR_SHA, "unexpected study roster")
    pairs = pl.read_parquet(path).filter(pl.col("fold") == 0)
    scans = pairs.select("s", "t").to_numpy().ravel()
    rows = np.repeat(pairs.select("row_x", "row_y").to_numpy(), 2, axis=0)
    store = MolStore(mol_cache())
    spectra = PackedSpectra.load(SPECTRA)
    for a in [spectra.mz, spectra.w, spectra.off, spectra.charge, spectra.precursor_mz, spectra.ce]:
        random_access(a)
    scorer = IonDirectionScorer.load(MODELS)
    outputs = scorer.score_pairs(store, rows, spectra, scans)
    swapped = scorer.score_pairs(store, rows[:64, ::-1], spectra, scans[:64], batch_pairs=11)
    masks = base.judge.strata(pairs, store)
    release_random()
    for arm, margins in outputs.items():
        swap_error = np.abs(margins[:64] + swapped[arm]).max()
        require(swap_error < 1e-5, "graph swap changed signs")
        accuracy = assignment(margins)
        accuracy["single"] += 0.5 * accuracy["ties"]
        for group, mask in masks.items():
            if arm.endswith("_query"):
                expected = second["results"][group][arm.split("_")[0]]["query"]
            else:
                expected = first["results"][group][arm]
            for key in ("single", "exchange", "both"):
                require(float(accuracy[key][mask].mean()) == expected[key], f"{arm} {group} {key} drift")
        print(arm, len(margins), np.mean(accuracy["single"]), float(swap_error), flush=True)


if __name__ == "__main__":
    with Scope() as usage:
        verify()
    print(process(), usage.report())
