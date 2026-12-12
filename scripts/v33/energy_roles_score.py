"""Freeze one-sided local_query evidence for the guarded local held role, including all anchors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.cache import random_access, release_random
from casmi.compile_cache import grant
from casmi.e2s.kpack import PackedSpectra
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.molstore import MolStore, mol_cache
from scripts.v33 import ion_direction_score, response_judge
from scripts.v33.energy_roles import ROOT, audit

HELD = "c61b733316f7a6f5d563b503ec908af22b6a5674200ec3e3706088a6986ade82"
PROOF = "590743d71809e3756e7ba9ff58110d4d0658afa8767ac659784c3b15e311bce6"
SCORES = ROOT / "local_query.npy"


def inputs():
    proof = json.loads(checked(ROOT / "held.json", PROOF).read_bytes())
    require(proof["artifact"]["sha256"] == HELD and proof["role"] == "held", "wrong held proof")
    table = pl.read_parquet(checked(ROOT / "held.parquet", HELD)).filter("eligible")
    require((table["fold"] == 0).all() and len(table) == 11033, "unexpected held population")
    primary = table.filter("selected")
    require(response_judge.roster_sha256(primary) == response_judge.ROSTER, "changed anchors")
    require(
        primary["pair"].is_unique().all() and primary["pair"].n_unique() == table["pair"].n_unique(),
        "missing primary",
    )
    return table


def reference():
    signed = json.loads(checked(audit.V34 / "receipt.json", audit.PROJECTION).read_bytes())
    require(signed["sources"]["fit"] == ion_direction_score.FIT_SHA, "wrong original fit")
    pairs = pl.read_parquet(checked(audit.OUT / "pairs.parquet", audit.PAIR), columns=["fold"])

    def recorded(key):
        return np.load(checked(audit.V34 / key, signed["files"][key]), mmap_mode="r")

    return response_judge.reference_means(
        recorded("off.npy"), recorded("prior.npy"), pairs["fold"].to_numpy() == 0
    )


def issue(table):
    anchor = table["selected"].to_numpy()
    fixed = reference()
    require(fixed.shape == (anchor.sum(), 2), "changed signed controls")
    audit_idx = np.linspace(0, len(fixed) - 1, 128, dtype=int)
    indices = np.r_[np.flatnonzero(~anchor), np.flatnonzero(anchor)[audit_idx]]
    active = table[indices]
    ids = active.select("s", "t").to_numpy().ravel()
    graphs = np.repeat(active.select("row_x", "row_y").to_numpy(), 2, axis=0)
    rng = np.random.default_rng(611223)
    reverse = rng.integers(0, 2, len(ids)).astype(bool)
    graphs[reverse] = graphs[reverse, ::-1]
    order = rng.permutation(len(ids))
    scorer = ion_direction_score.IonDirectionScorer.load(("local_query",))
    store = MolStore(mol_cache())
    spectra = PackedSpectra.load(audit.SPECTRA)
    for col in (spectra.mz, spectra.w, spectra.off, spectra.charge, spectra.precursor_mz, spectra.ce):
        random_access(col)
    raw = scorer.score_pairs(store, graphs[order], spectra, ids[order])["local_query"]
    release_random()
    restored = np.empty(len(raw), float)
    restored[order] = raw
    restored[reverse] *= -1
    restored = restored.reshape(-1, 2)
    require(np.isfinite(restored).all(), "invalid evidence")
    maximum = response_judge.verify_control(restored[-len(audit_idx) :], fixed[audit_idx])
    scores = np.empty((len(table), 2), float)
    scores[anchor] = fixed
    scores[~anchor] = restored[: -len(audit_idx)]
    return scores, maximum


def main():
    scope = usage.Scope()
    torch.set_num_threads(grant())
    require(not SCORES.exists() and not SCORES.with_suffix(".json").exists(), "already issued")
    table = inputs()
    scores, maximum = issue(table)
    np.save(SCORES, scores, allow_pickle=False)
    report = {
        "role": HELD,
        "prior": audit.PROJECTION,
        "fit": ion_direction_score.FIT_SHA,
        "order": "held.filter(eligible)",
        "scorer": receipt.file_digest(Path(ion_direction_score.__file__)),
        "issuer": receipt.file_digest(Path(__file__)),
        "scores": receipt.file_digest(SCORES),
        "parity_128_max_error": maximum,
        "usage": scope.report(),
        "process": usage.process(),
    }
    receipt.write(SCORES.with_suffix(".json"), report)
    print(receipt.file_digest(SCORES.with_suffix(".json")), report)


if __name__ == "__main__":
    main()
