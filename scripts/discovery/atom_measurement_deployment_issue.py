"""Bind deployment-only measurements to fine-ion targets without rewriting their arrays."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import chem, usage
from scripts.discovery import atom_measurement_deployment as adapter
from scripts.discovery.atom_measurement_store import digest, require


def check(physical, formula, vocab):
    """Report agreement with the existing assignment. Never change carrier or owner."""
    counts = np.diff(physical.owner_offsets)
    neutral = np.repeat(formula.astype(np.float64) @ chem.ELEMENT_MASSES, counts)
    predicted = np.empty_like(neutral)
    for j, token in enumerate(vocab):
        mask = physical.adduct == j
        predicted[mask] = chem.parse_adduct(token).ion_mz(neutral[mask])
    delta = physical.pmz - predicted
    tolerance = np.maximum(0.002, physical.pmz * 1.0e-5)
    match = np.abs(delta) <= tolerance
    isotope = np.abs(delta * np.abs(physical.charge) - 1.003355) <= tolerance * np.abs(physical.charge)
    missing = ~(physical.ce > 0).any(1)
    any_match = np.logical_or.reduceat(match, physical.owner_offsets[:-1])
    all_match = np.logical_and.reduceat(match, physical.owner_offsets[:-1])
    free = formula[:, chem.ELEMENT_INDEX["N"]] == 0
    groups = dict(
        full=np.ones(len(counts), bool), n_free=free, rich=free & (formula[:, chem.ELEMENT_INDEX["O"]] >= 4)
    )
    summary = {}
    for k, group in groups.items():
        scans = np.repeat(group, counts)
        summary[k] = dict(
            owners=int(group.sum()),
            any_match=int(any_match[group].sum()),
            all_match=int(all_match[group].sum()),
            scans=int(scans.sum()),
            matches=int(match[scans].sum()),
            isotope=int((~match & isotope & scans).sum()),
            missing_ce=int(missing[scans].sum()),
            negative=int((physical.charge[scans] < 0).sum()),
        )
    return summary


def run():
    require(not adapter.ROOT.exists(), "occupied release")
    start = perf_counter()
    proof = adapter.binding()
    files = adapter.authority()
    approved = adapter.deployment_release.load()
    x = adapter.physical(approved)
    ready = perf_counter()
    fine = adapter.decoder(x.owners, files)
    decoded = perf_counter()
    summary = check(x, approved.formula, approved.batch._vocab)
    require(
        summary["n_free"]["owners"] == 3112
        and summary["rich"]["owners"] == 2614
        and summary["full"]["negative"] == 112779
        and proof == adapter.binding(),
        "wrong chemistry or changed program",
    )
    return dict(
        binding=proof,
        issuer=digest(Path(__file__)),
        owners=files["owners"],
        stats=summary,
        max_width=int(np.diff(fine.indptr).max()),
        load_s=ready - start,
        decoder_s=decoded - ready,
        audit_s=perf_counter() - decoded,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = run()
    doc.update(scope=scope.report(), usage=usage.process())
    with TemporaryDirectory(dir=adapter.ROOT.parent) as tmp:
        stage = Path(tmp)
        path = stage / "receipt.json"
        path.write_text(json.dumps(doc, sort_keys=True, indent=2, allow_nan=False) + "\n")
        path.chmod(0o400)
        pin = digest(path)
        stage.rename(adapter.ROOT)
    print(pin, doc, flush=True)
