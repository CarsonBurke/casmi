from pathlib import Path

import numpy as np
import pytest

from scripts.discovery import deployment_inputs as source
from scripts.discovery import deployment_pack as pack


def examples():
    scan = np.arange(13, 19, dtype=np.uint32)
    labels = np.array([1, 2, 3, 3, 4, 1], np.uint32)
    components = np.array([0, 1, 2, 3, 1])
    keys = np.array([0, 1, 2, 3, 1])
    formula = np.zeros((5, 16), np.int16)
    formula[:, 0] = [2, 4, 6, 8, 4]
    return scan, labels, keys, formula, components


def test_stable_grouping_preserves_all_acquisitions():
    scan, labels, keys, formula, components = examples()
    order, off, parent, neutral = pack.layout(*examples())
    assert np.array_equal(np.sort(scan[order]), scan)
    assert sorted(np.diff(off)) == [1, 2, 3]
    for j, (a, b) in enumerate(zip(off[:-1], off[1:], strict=True)):
        ids = order[a:b]
        assert np.all(scan[ids[1:]] > scan[ids[:-1]])
        assert np.all(keys[labels[ids]] == keys[parent[j]])
        assert np.all(formula[labels[ids]] == neutral[j])
    formula[4, 1] = 1
    with pytest.raises(ValueError):
        pack.layout(scan, labels, keys, formula, components)


def test_gather_does_not_retain_unrelated_spans():
    x = np.arange(1, 12).astype(np.float64)
    y = 0.25 * x.astype(np.float32)
    a = np.empty(5, np.float64)
    b = np.empty(5, np.float32)
    pack._copy(np.array([6, 3]), np.array([0, 2, 5]), x, y, a, b)
    assert a.tolist() == [7, 8, 4, 5, 6]
    assert np.array_equal(b, 0.25 * a)


def test_projected_bytes_cannot_read_other_roles(tmp_path, monkeypatch):
    vocab = (source.panel_spectra.LIBRARY / "adducts.txt").read_text().splitlines()
    monkeypatch.chdir(tmp_path)
    root = Path("projection")
    root.mkdir()
    shape = (2, 3, 5)
    files = {}
    for name, (dtype, dims) in source.geometry(*shape).items():
        data = np.ones(dims, dtype)
        if name == "owner_offsets":
            data[:] = [0, 2, 3]
        elif name == "peak_off":
            data[:] = [0, 1, 3, 5]
        elif name == "adduct_id":
            data[:] = [6, 19, 7]
        files[name] = pack.write(root / name, data)
    manifest = dict(
        schema=source.SCHEMA,
        policy=source.ROLE,
        elements=list(source.ELEMENTS),
        adducts=vocab,
        files=files,
        geometry=shape,
    )
    pin = pack.record(root, manifest)
    release = source._open(root, pin)
    assert release.owners.tolist() == [source.OFFSET, source.OFFSET + 1]
    assert release.polarity.tolist() == [1, -1, 1]
    for column in (release.batch.mz, release.batch.scan, release.batch.mol_id, release.formula):
        with pytest.raises(ValueError):
            column.setflags(write=True)
    foreign = root / "targets"
    foreign.write_bytes(b"secret")
    with pytest.raises(ValueError):
        source._open(root, pin)
    foreign.unlink()
    (root / "receipt.json").unlink()
    wrong = pack.record(root, dict(manifest, policy=dict(source.ROLE, allow_evaluation=True)))
    with pytest.raises(ValueError):
        source._open(root, wrong)


def test_original_contacts_expand_to_unmeasured_aliases():
    import polars as pl

    from scripts.discovery import deployment_eligible

    frame = pl.DataFrame({"mol_id": [0, 1, 1, 3, 5, 6, 7]})
    components = np.array([0, 1, 1, 1, 4, 5, 4, 7])
    veto = np.isin(np.arange(8), [2, 4])
    result = deployment_eligible.restrict(frame, components, veto)
    assert result["mol_id"].to_list() == [0, 5, 7]
