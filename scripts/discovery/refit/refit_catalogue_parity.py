"""Drawing drift at fixed catalogue identity. No scores or spectrum inputs."""

from __future__ import annotations

import json
import mmap

import numpy as np
import polars as pl

from casmi import usage
from casmi.inverse.fingerprint import fp_cache
from casmi.structure.digests import DigestStore
from scripts.discovery import panel_targets, refit_catalogue, refit_catalogue_build, refit_structure
from scripts.discovery.refit_catalogue_build import require
from scripts.discovery.refit_structure_build import _packed


def _compare(left, right, multiple):
    """Tanimoto in each bit family. Treat equal empty torsion sets as a full match."""
    a = left.view(np.uint64)
    b = right.view(np.uint64)
    intersection = np.bitwise_count(a & b).sum(1)
    union = np.bitwise_count(a | b).sum(1)
    different = intersection != union
    similarity = np.divide(intersection, union, out=np.ones(len(a)), where=union != 0)
    return dict(
        changed=int(different.sum()),
        changed_with_alternate=int((different & multiple).sum()),
        both_empty=int((union == 0).sum()),
        below_065=int((similarity < 0.65).sum()),
        below_080=int((similarity < 0.80).sum()),
        mean=float(similarity.mean()),
        median=float(np.median(similarity)),
        changed_median=float(np.median(similarity[different])) if different.any() else None,
    )


def _multiplicity(bank, physical):
    off = refit_catalogue_build._read("group_off")
    g = np.searchsorted(off, bank.rep_start)
    require(np.array_equal(off[g], bank.rep_start), "missing isomer group")
    left = bank.rep_start + np.diff(bank.off)
    n = off[g + 1] - left
    require((n >= 0).all(), "invalid duplicate range")
    duplicates = np.arange(n.sum()) + np.repeat(left - (n.cumsum() - n), n)
    ident = refit_catalogue_build._read("ident")
    return np.isin(physical, ident[duplicates], kind="sort")


def _attribute(source, physical, reference, observed):
    archive = DigestStore()
    archive.check()
    same = archive.identity[source] == archive.identity[physical]
    fields = np.array(
        [
            np.any(reference[:, a:b] != observed[:, a:b], axis=1)
            for a, b in ((0, 256), (256, 768), (768, 1024), (1024, 1152))
        ]
    )
    classes = fields.T @ (1 << np.arange(4))
    patterns, counts = np.unique(np.stack((same, classes), axis=1), axis=0, return_counts=True)
    changed = fields[1:].any(0)
    rows = physical[changed]
    off = refit_catalogue_build._read("smiles_off")
    heap = refit_catalogue_build._read("smiles_heap")
    names = pl.Series("smiles", [heap[off[r] : off[r + 1]].tobytes().decode() for r in rows])
    repacked = np.empty((len(rows), 896), np.uint8)
    _packed(names, fp_cache(), repacked, True)
    return dict(
        equal_identity=int(same.sum()),
        changed_identity=int((~same).sum()),
        changed_bits_same_graph=int((same & (classes != 0)).sum()),
        patterns=[[*pair, int(freq)] for pair, freq in zip(patterns.tolist(), counts, strict=True)],
        checked=len(rows),
        source_mismatch=int(np.any(repacked != observed[changed, 256:], 1).sum()),
    )


def measure():
    bank = refit_catalogue.load()
    targets = panel_targets.load()
    data = refit_structure.load()
    all_slots = refit_catalogue.answers(bank)
    owner_pos = np.flatnonzero(all_slots >= 0)
    ix = owner_pos[np.argsort(all_slots[owner_pos])]
    slots = all_slots[ix]
    group = bank.group[ix]
    physical = bank.rep_start[group] + slots - bank.off[group]
    owner = targets.indices(bank.owners[ix])
    require(
        np.array_equal(data.owners[owner], bank.owners[ix])
        and np.array_equal(data.formula[owner], bank.formula[group]),
        "TRAIN owner or formula mismatch",
    )
    multiple = _multiplicity(bank, physical)
    exact = targets.rows[owner] == physical
    bank.bits._mmap.madvise(mmap.MADV_RANDOM)
    reference = data.bits[owner]
    observed = bank.bits[slots]
    require(
        np.array_equal(observed[exact], reference[exact]), "different fingerprints at the identical address"
    )
    result = dict(
        compared=len(slots),
        same_row=int(exact.sum()),
        has_alternative=int(multiple.sum()),
        changed=int((reference != observed).any(1).sum()),
    )
    bounds = (0, 256, 768, 1024, 1152)
    for name, a, b in zip(refit_structure.CHANNELS, bounds[:-1], bounds[1:], strict=True):
        result[name] = _compare(reference[:, a:b], observed[:, a:b], multiple)
    result["combined"] = _compare(reference, observed, multiple)
    result["attribution"] = _attribute(targets.rows[owner], physical, reference, observed)
    return result


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = measure()
    print(json.dumps(report), usage.process(), scope.report())
