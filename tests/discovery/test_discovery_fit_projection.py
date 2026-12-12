"""Prove the worker consumes exactly the published fit complement."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.discovery import fit_projection as fit
from scripts.discovery import fit_projection_build as issuer
from scripts.discovery import fit_projection_verify as verifier
from scripts.discovery import refit_model_data as data
from scripts.discovery import refit_spectra as sparse


@pytest.fixture
def published(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(fit, "ROOT", Path("release"))
    rows = np.array([[1, 4], [3, 9], [5, 4], [6, 7]], dtype="<u4")
    arrays = dict(
        owners=[4, 7, 9],
        owner_offsets=[0, 2, 3, 4],
        scan=[1, 5, 6, 3],
        indptr=[0, 1, 3, 4],
        indices=[4, 13, 98, 0],
        values=[1, 0.6, 0.8, 1],
    )
    x = sparse.Spectra(
        *(np.array(arrays[k], dtype=dtype).tobytes() for k, dtype in sparse.TYPES.items()),
        sparse.RECEIPT_SHA,
    )
    binding = dict(
        **data.contract(),
        n=3,
        scans=4,
        nnz=4,
        formulas=2,
        pairs=data.sha(rows),
        owners=data.sha(x.owners),
        keys=hashlib.sha256(b"synthetic-fit-only").hexdigest(),
    )
    monkeypatch.setattr(fit, "_binding", lambda: binding)
    bits = np.arange(3 * data.refit.BITS // 8, dtype=np.uint8).reshape(3, -1)
    inputs = data.Inputs(x, bits, np.array([0, 1, 0], dtype="<i8"), binding)
    pin = issuer._publish(fit.ROOT, rows, inputs)
    monkeypatch.setattr(fit, "RECEIPT_SHA", pin)
    return rows, inputs


def test_read_only_contract_without_loading_other_roles(published, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("worker accessed a whole TRAIN source")

    for mod in (data.panel_targets, data.refit_structure, sparse):
        monkeypatch.setattr(mod, "load", forbidden)
    monkeypatch.setattr(data.panel_nested, "Plan", forbidden)
    monkeypatch.setattr(sparse.allowed, "Allowlist", forbidden)
    monkeypatch.setattr(data, "receiver", forbidden)
    monkeypatch.setattr(data, "fitting", forbidden)
    rows, inputs = published
    loaded = fit.load()
    assert fit.fit_rows().tobytes() == rows.tobytes()
    assert isinstance(loaded, data.Inputs) and loaded.binding == inputs.binding
    assert verifier.check_prior(loaded) == verifier.check_prior(inputs)
    for value in issuer._arrays(fit.fit_rows(), loaded).values():
        with pytest.raises(ValueError):
            value.flags.writeable = True
    loaded.binding.clear()
    assert fit.load().binding == inputs.binding
    with pytest.raises(ValueError, match="occupied"):
        issuer._publish(fit.ROOT, rows, inputs)


def _resign(change):
    path = fit.ROOT / "receipt.json"
    doc = json.loads(path.read_bytes())
    change(doc)
    path.write_text(json.dumps(doc))
    return data.digest(path)


def test_fixed_teacher_and_receipt(published):
    new = _resign(lambda d: d.update(teacher=[1]))
    with pytest.raises(ValueError, match="changed fit projection"):
        fit.load()
    with pytest.raises(ValueError, match="scope"):
        fit._open(fit.ROOT, new)


@pytest.mark.parametrize("field", ["pairs", "owners", "scan", "indices", "bits", "groups", "values"])
def test_substitution(published, field):
    path = fit.ROOT / field
    raw = path.read_bytes()
    path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
    with pytest.raises(ValueError, match="changed fit projection"):
        fit.load()
    if field == "pairs":
        with pytest.raises(ValueError, match="changed fit projection"):
            fit.fit_rows()


@pytest.mark.parametrize("field", ["pairs", "owners", "keys", "sources", "plan"])
def test_wrong_binding_even_with_new_digest(published, field):
    pin = _resign(lambda d: d["binding"].update({field: "changed"}))
    with pytest.raises(ValueError, match="scope"):
        fit._open(fit.ROOT, pin)


@pytest.mark.parametrize(
    ("field", "values", "dtype"),
    [
        ("pairs", [[1, 7], [3, 9], [5, 4], [6, 7]], "<u4"),
        ("scan", [5, 1, 6, 3], "<u4"),
        ("scan", [1, 6, 5, 3], "<u4"),
        ("owners", [4, 9, 7], "<u4"),
        ("indptr", [0, 1, 1, 4], "<i8"),
        ("indices", [4, 13, 13, 0], "<i4"),
        ("values", [1, 0.6, np.nan, 1], "<f4"),
        ("groups", [0, 2, 0], "<i8"),
    ],
)
def test_invalid_orientation_even_with_new_digest(published, field, values, dtype):
    path = fit.ROOT / field
    path.write_bytes(np.array(values, dtype=dtype).tobytes())
    pin = _resign(lambda d: d["files"].update({field: data.digest(path)}))
    with pytest.raises(ValueError):
        fit._open(fit.ROOT, pin)


def test_refuse_extra_files_and_aliases(published):
    foreign = fit.ROOT / "answers"
    foreign.write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="payload"):
        fit.load()
    foreign.unlink()
    path = fit.ROOT / "bits"
    alternate = path.rename("raw")
    path.symlink_to(alternate.absolute())
    with pytest.raises(ValueError, match="aliased"):
        fit.load()
    path.unlink()
    path.hardlink_to(alternate)
    with pytest.raises(ValueError, match="aliased"):
        fit.load()
