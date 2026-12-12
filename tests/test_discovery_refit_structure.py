"""Fresh training fixtures only. Never open a real owner table in unit tests."""

import itertools
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from scripts.discovery import panel_targets
from scripts.discovery import refit_structure as r
from scripts.discovery import refit_structure_build as b


class Source:
    def __init__(self, entries, counts=False):
        self.idx = np.array([i for row in entries for i in row], np.uint16)
        self.off = np.cumsum([0, *map(len, entries)])
        self.val = np.ones_like(self.idx, dtype=np.uint8) if counts else None
        self.names = ["CC", "O", "N"][: len(entries)]

    def found(self, names):
        return pl.DataFrame(dict(smiles=self.names, row=np.arange(len(self.names)))).reverse()

    def arrays(self):
        return self.idx, self.val, self.off


def test_csr_bit_order_and_lookup_orientation():
    names = pl.Series(["N", "CC", "O"])
    bits = np.empty((3, 1152), np.uint8)
    n = b._packed(names, Source([[0, 3, 7, 8], [2, 9], [2047]]), bits[:, :256], False)
    assert n == 7
    assert bits[1, 0] == 0b10010001 and bits[1, 1] == 128 and bits[0, 255] == 1
    wide = Source([[0, 4096], [1, 6144], [4095, 6143, 7167]], True)
    wide.val[:] = 42
    assert b._packed(names, wide, bits[:, 256:], True) == 7
    np.testing.assert_array_equal(
        np.flatnonzero(np.unpackbits(bits[0])), [2047, 2048 + 4095, 2048 + 6143, 2048 + 7167]
    )


@pytest.mark.parametrize("entry", [[1, 1], [0, 2048], [3, 2], []])
def test_invalid_csr_cannot_issue(entry):
    with pytest.raises(ValueError, match="CSR|sparse"):
        b._packed(pl.Series(["CC"]), Source([entry]), np.empty((1, 256), np.uint8), False)


def test_missing_coverage_and_zero_count():
    with pytest.raises(ValueError, match="incomplete fingerprint"):
        b._packed(pl.Series(["N"]), Source([[5]]), np.empty((1, 256), np.uint8), False)
    src = Source([[1]], True)
    src.val[0] = 0
    with pytest.raises(ValueError, match="invalid sparse"):
        b._packed(pl.Series(["CC"]), src, np.empty((1, 896), np.uint8), True)


def test_same_formula_refinement_counts_without_pair_matrices():
    formulas = b._formula(pl.Series(["C2H6", "C2H6", "H6C2", "H6C2", "C2H4"]))
    bits = np.zeros((5, 1152), np.uint8)
    bits[0, 0] = 1
    bits[1, 256] = 1
    bits[2, 768] = 1
    summary = b._collisions(formulas, bits)
    assert [r["pairs"] for r in summary.values()] == [6, 3, 1, 0, 0]
    for invalid in ["C2H4+", "C2H4-", "C2H90000", "ZnH2", ""]:
        with pytest.raises(ValueError):
            b._formula(pl.Series([invalid]))


@pytest.fixture
def roster(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    pairs = np.array([[11, 54], [21, 51], [23, 54], [31, 55], [39, 52], [41, 53]], "<u4")
    owners = np.unique(pairs[:, 1])
    monkeypatch.setattr(r.allowed, "OWNERS", len(owners))
    monkeypatch.setattr(r.allowed, "SCANS", len(pairs))
    monkeypatch.setattr(r.allowed, "Allowlist", lambda: SimpleNamespace(pairs=pairs))
    root = Path("bundle")
    root.mkdir()
    monkeypatch.setattr(r, "ROOT", root)
    formula = b._formula(pl.Series(["C2H6", "C2H4", "C3H6", "H2O", "NH3"]))
    bits = np.zeros((5, 1152), np.uint8)
    bits[:, 0] = np.arange(1, 6)
    bits[:, 256] = 7
    bits[:, 768] = 8
    bits[:, 1024] = 9
    names = np.array(["CC", "C=C", "CC=C", "O", "N"], "S157")
    routes = []
    for n in (1, 2):
        for teacher in itertools.combinations(range(5), n):
            clean = pairs[~np.isin(pairs[:, 1] - 51, teacher)]
            routes.append(
                dict(teacher=list(teacher), pairs=r._sha(clean), owners=r._sha(np.unique(clean[:, 1])))
            )
    sha = b._save(root, owners, r._sha(names), formula, bits, routes, {})
    monkeypatch.setattr(r, "RECEIPT_SHA", sha)
    monkeypatch.setattr(panel_targets, "RECEIPT_SHA", "fixture")
    targets = SimpleNamespace(sha256="fixture", owners=owners, smiles=names)
    monkeypatch.setattr(panel_targets, "load", lambda: targets)
    return pairs, targets


@pytest.mark.filterwarnings("ignore:Setting the shape on a NumPy array:DeprecationWarning")
def test_complete_role_consumption_without_held_owners(roster):
    pairs, targets = roster
    src = r.load()
    assert np.array_equal(src.owners, targets.owners)
    assert src.morgan.shape == (5, 256) and src.r3.shape == (5, 512)
    assert src.pair.shape == (5, 256) and src.torsion.shape == (5, 128)
    assert np.allclose(src.mass, src.formula @ r.ELEMENT_MASSES)
    assert not any(a.flags.writeable for a in [src.bits, src.mass, src.owners, src.formula])
    view = src.bits
    view.shape = (5 * 1152,)
    assert src.bits.shape == (5, 1152)
    for n in (1, 2):
        for teacher in itertools.combinations(range(5), n):
            clean = pairs[~np.isin(pairs[:, 1] - 51, teacher)]
            fit = src.for_fit(clean, teacher=teacher)
            assert fit.fit_pairs_sha256 == r._sha(clean)
            loc = np.where(~np.isin(np.arange(5), teacher))[0]
            for name in ("bits", "owners", "formula", "mass"):
                assert np.array_equal(getattr(fit, name), getattr(src, name)[loc])
            with pytest.raises(ValueError, match="already projected"):
                fit.for_fit(pairs)


def test_unauthorized_or_repeated_acquisition_and_overridden_teacher(roster):
    pairs, _ = roster
    src = r.load()
    clean = pairs[pairs[:, 1] != 51]
    for bad in (
        pairs,
        clean[::-1],
        clean[1:],
        np.vstack([clean, clean[-1]]),
        clean[:, ::-1],
        clean.astype("<i8"),
    ):
        with pytest.raises(ValueError):
            src.for_fit(bad, teacher=(0,))
    with pytest.raises(ValueError, match="wrong teacher"):
        src.for_fit(clean, teacher=(1,))
    with pytest.raises(ValueError, match="invalid teacher"):
        src.for_fit(clean, teacher=(False,))


def test_binding_rejects_reordered_external_drawing_or_owner(roster):
    _, target = roster
    target.smiles = target.smiles[::-1]
    with pytest.raises(ValueError, match="target alignment"):
        r.load()
    target.smiles = target.smiles[::-1]
    target.owners = target.owners[::-1]
    with pytest.raises(ValueError, match="target alignment"):
        r.load()


def test_tamper_and_alias_rejection(roster):
    with pytest.raises(ValueError, match="untrusted"):
        r.load("a" * 64)
    name = r.ROOT / r.FILES[0]
    original = name.read_bytes()
    name.write_bytes(original[::-1])
    with pytest.raises(ValueError, match="changed structural"):
        r.load()
    name.unlink()
    other = Path("alias")
    other.write_bytes(original)
    name.symlink_to(other.absolute())
    with pytest.raises(ValueError, match="aliased"):
        r.load()


def test_real_staging_path_is_repository_relative(roster, monkeypatch, tmp_path):
    pairs, targets = roster
    source = r.load()
    monkeypatch.setattr(r, "ROOT", Path("issued"))

    def pack(names, cache, target, counts):
        del names, cache
        target[:] = source.bits[:, 256:] if counts else source.bits[:, :256]
        return 21368590 if counts else 4166657

    monkeypatch.setattr(
        b, "_routes", lambda: [dict(teacher=list(t), pairs=k, owners=o) for k, t, o in source._routes]
    )
    monkeypatch.setattr(
        b, "_literals", lambda: (targets.owners, None, r._sha(targets.smiles), source.formula)
    )
    monkeypatch.setattr(b, "_packed", pack)
    result = b.publish()
    monkeypatch.setattr(r, "RECEIPT_SHA", result["sha"])
    assert np.array_equal(r.load().bits, source.bits)
    with pytest.raises(ValueError, match="already published"):
        b.publish()
