"""Encode each spectrum once. Reuse its exact energy for graph search and scoring."""

from __future__ import annotations

import hashlib
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import refit
from scripts.discovery import (
    catalogue_replay,
    panel_nested,
    refit_model,
    rotation_grade_issue,
    unified_inputs,
)
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import inverse_writer_absent_proxy as fragments
from scripts.discovery import inverse_writer_score as spectra
from scripts.discovery.frontier_real import require
from scripts.discovery.unified_inputs import ROOT

FIT = "00dda81bf0d99128360327022907c3360223cd9ba2590e7e643ac87a4f422afc"
DB = "27bcc3dbd13ce646869c12d533415c137e311db876208ee74f0098f640ded3ee"
QUERIES = "58459fc270d72b2de9fcd5f0e285fc9a3089312bfdb786e6307582c32d472c2c"
ARM = "rot_pair"
SIZE = 392689
TILE = 4096


def network(plan):
    # The training file contains two independent fits in a signed container.
    # Only the paired fit participates in any model call.
    return rotation_grade_issue.load(plan, FIT)["pair"]


def binding():
    return dict(
        fit=FIT,
        arm=ARM,
        db=DB,
        sample=QUERIES,
        allow_promotion=False,
        oracle_inventory=True,
        cap=fragments.CAP,
        code=grammar.digest(__file__),
        spectra=grammar.digest(spectra.__file__),
        loader=grammar.digest(rotation_grade_issue.__file__),
    )


def finite(x):
    low, high = torch.aminmax(x)
    return torch.isfinite(torch.stack((low, high))).all().item()


def embed(model, packed, shifts):
    return model.candidate(refit.unpack(packed, shifts).float())


def check_against_database(owners, formula, model, query, shifts):
    """One pre-existing physical slot per owner, independent of truth or ranking."""
    bank, layout = catalogue_replay.open_bank(catalogue_replay.RECEIPT_SHA)
    ix = np.searchsorted(bank.owners, owners)
    require(
        np.array_equal(bank.owners[ix], owners) and np.array_equal(bank.formula[bank.group[ix]], formula),
        "different catalogue population",
    )
    doc = rotation_grade_issue.read_receipt(rotation_grade_issue.ISSUE / "scores.json", DB)
    proof = doc["binding"]
    require(
        proof["fit"] == FIT
        and proof["arms"] == ["rot_catalogue", ARM]
        and proof["catalogue"] == catalogue_replay.RECEIPT_SHA
        and proof["allow_promotion"] is False,
        "other database policy",
    )
    tape = rotation_grade_issue.fixed.open_prices(rotation_grade_issue.ISSUE, DB, proof)
    expected = tape[1, layout.scores[ix]]
    physical, row = np.unique(layout.starts[ix], return_inverse=True)
    bits = torch.as_tensor(bank.bits[physical], device=query.device)
    candidates = embed(model, bits, shifts)
    price = query @ candidates.T
    got = (
        price[torch.arange(len(query), device=query.device), torch.as_tensor(row, device=query.device)]
        .cpu()
        .numpy()
    )
    diff = np.abs(expected - got)
    print("DB parity", len(expected), float(diff.max()), float(diff.mean()), flush=True)
    require(np.allclose(expected, got, rtol=1e-5, atol=2e-5), "database scale or projection drift")
    return dict(count=len(expected), max_abs=float(diff.max()), mean_abs=float(diff.mean()))


@torch.inference_mode()
def run():
    start = perf_counter()
    owners, formula = unified_inputs.load(QUERIES)
    plan = panel_nested.Plan()
    model = network(plan)
    idx, weight = spectra.observed(plan, owners)
    query, _ = model.spectrum(idx, weight, kernel=refit_model.KERNEL)
    require(finite(query) and query.shape == (len(owners), refit.BITS + refit.HIDDEN), "bad queries")
    shifts = torch.arange(7, -1, -1, device=query.device).byte()
    check = check_against_database(owners, formula, model, query, shifts)
    packed = torch.from_numpy(fragments.verified()).to(query.device)
    require(len(packed) == SIZE, "changed vocabulary")
    score = torch.empty((len(query), SIZE), device=query.device)
    torch.cuda.synchronize()
    ready = perf_counter()
    for lo in range(0, SIZE, TILE):
        sl = slice(lo, lo + TILE)
        score[:, sl] = query @ embed(model, packed[sl], shifts).T
    require(finite(score), "invalid fragment evidence")
    projected = perf_counter()
    q = query.cpu().numpy()
    with (ROOT / "encoded.f32").open("xb") as f:
        f.write(q)
    digest = hashlib.sha256()
    with (ROOT / "fragments.f32").open("xb") as f:
        for part in score.split(64):
            array = part.cpu().numpy()
            digest.update(array)
            f.write(array)
    return dict(
        binding=binding(),
        query=grammar.sha(q),
        fragments=digest.hexdigest(),
        parity=check,
        load_s=ready - start,
        project_s=projected - ready,
        seal_s=perf_counter() - projected,
    )


if __name__ == "__main__":
    refit_model.configure()
    with usage.Scope() as scope:
        doc = run()
    doc.update(usage=usage.process(), scope=scope.report(), reserved=torch.cuda.max_memory_reserved() / 2**30)
    print(doc)
    grammar.stamp(ROOT / "fragments.json", doc)
