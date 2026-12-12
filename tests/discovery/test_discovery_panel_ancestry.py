"""Synthetic files only. No actual training or held-out inputs."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from scripts.discovery import panel_allowlist as training
from scripts.discovery import panel_ancestry as ancestry
from scripts.discovery import panel_spectra as spectra

SOURCES = dict(metadata_sha256=training.METADATA_SHA, structures_sha256=training.STRUCTURES_SHA)
FIT = Path("fit.rows")
ROWS = [(3, 10), (4, 10), (6, 17), (20, 21), (35, 40)]


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _rows(rows):
    return np.asarray(rows, dtype="<u4").tobytes()


@pytest.fixture(autouse=True)
def synthetic(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path("train")
    root.mkdir()
    raw = _rows(ROWS)
    monkeypatch.setattr(training, "ROOT", root)
    monkeypatch.setattr(training, "SCANS", 5)
    monkeypatch.setattr(training, "OWNERS", 4)
    monkeypatch.setattr(training, "PAIRS_SHA", _digest(raw))
    measurements = Path("measurements.json")
    measurements.write_bytes(b'{"blocks":[]}')
    monkeypatch.setattr(spectra, "RELEASE", measurements)
    monkeypatch.setattr(spectra, "RECEIPT_SHA", _digest(measurements.read_bytes()))
    (root / training.PAIRS).write_bytes(raw)
    (root / training.RECEIPT).write_bytes(training._receipt())
    Path("producer.py").write_text("fit()\n")
    FIT.write_bytes(_rows(ROWS[:2]))


def _guard(name, parents=None, roles=None, **kwargs):
    return ancestry.preflight(
        producer=Path("producer.py"),
        output=Path(name),
        roles={"fit": FIT} if roles is None else roles,
        parents={} if parents is None else parents,
        **(SOURCES | kwargs),
    )


def _issue(name, parents=None, roles=None):
    run = _guard(name, parents, roles)
    for name_ in ("fit",) if roles is None else roles:
        run.require_pairs(name_, *run.pairs(name_).T)
    Path(name).write_text(f"fresh weights for {name}")
    return run.seal(Path(name + ".json"))


def _repin(parent, doc):
    raw = ancestry._encode(doc)
    parent.receipt.write_bytes(raw)
    return replace(parent, receipt_sha256=_digest(raw))


def test_actual_sampler_checks_physical_rows_before_reindexing():
    selection = Path("selection.rows")
    selection.write_bytes(_rows(ROWS[2:]))
    guard = _guard("new", roles={"fit": FIT, "selection": selection})
    np.testing.assert_array_equal(guard.pairs("fit"), ROWS[:2])
    with pytest.raises(ValueError):
        guard.pairs("fit").flags.writeable = True
    guard.require_pairs("fit", np.array([4, 3, 3]), np.array([10, 10, 10]))
    with pytest.raises(ValueError, match="outside fit"):
        guard.require_pairs("fit", np.array([3, 6]), np.array([10, 17]))
    with pytest.raises(ValueError, match="unauthorized"):
        guard.require_pairs("fit", np.array([3]), np.array([17]))
    with pytest.raises(ValueError, match="undeclared"):
        guard.require_pairs("donor", np.array([3]), np.array([10]))
    guard.require_pairs("selection", *guard.pairs("selection").T)
    Path("new").write_text("catching a bad batch must not allow publication")
    with pytest.raises(ValueError, match="role check failed"):
        guard.seal(Path("new.json"))


def test_unused_role_never_implicitly_approved():
    selection = Path("selection.rows")
    selection.write_bytes(_rows(ROWS[2:]))
    guard = _guard("new", roles={"fit": FIT, "selection": selection})
    guard.require_pairs("fit", *guard.pairs("fit").T)
    Path("new").write_text("selected outside the verified loader")
    with pytest.raises(ValueError, match="missing physical role checks"):
        guard.seal(Path("new.json"))


@pytest.mark.parametrize("role", sorted(ancestry.ROLES))
@pytest.mark.parametrize("row", [(2, 10), (3, 21), (10, 3)])
def test_foreign_scan_reassigned_owner_or_inverted_columns(role, row):
    FIT.write_bytes(_rows([row]))
    with pytest.raises(ValueError, match="unauthorized"):
        _guard("unsafe", roles={role: FIT})


@pytest.mark.parametrize("raw", [b"", b"x", _rows([ROWS[0]] * 2), _rows(ROWS[::-1]), _rows(ROWS * 2)])
def test_corrupt_role(raw):
    FIT.write_bytes(raw)
    with pytest.raises(ValueError):
        _guard("unsafe")


def test_inner_obligation_includes_all_named_edges_and_roles():
    teacher = _issue("teacher")
    roles = {"calibration": FIT}
    pin = _guard("new", {"teacher": teacher}, roles).input_sha256
    _guard("new", {"teacher": teacher}, roles, expected_input_sha256=pin)
    for p, r in [({}, roles), ({"warm_start": teacher}, roles), ({"teacher": teacher}, {})]:
        with pytest.raises(ValueError, match="input plan"):
            _guard("new", p, r, expected_input_sha256=pin)


def test_diamond_checks_one_shared_ancestor_once(monkeypatch):
    base = _issue("base", roles={"donor": FIT})
    left = _issue("left", {"warm_start": base})
    right = _issue("right", {"teacher": base})
    model = _issue("model", {"writer": left, "inverse": right}, roles={})
    seen = []
    original = hashlib.file_digest

    def count(f, digest):
        seen.append(Path(f.name))
        return original(f, digest)

    monkeypatch.setattr(hashlib, "file_digest", count)
    assert ancestry.verify({"forward": model}, **SOURCES) == {"forward": _digest(model.artifact.read_bytes())}
    for parent in (base, left, right, model):
        assert seen.count(parent.artifact) == 1


@pytest.mark.parametrize("kind", ["role", "code", "weights", "receipt", "missing", "pairs", "measurement"])
def test_tamper_ancestor_after_downstream_seal(kind):
    donor = Path("donor.rows")
    donor.write_bytes(_rows(ROWS[3:]))
    base = _issue("base", roles={"donor": donor})
    teacher = _issue("teacher", {"warm_start": base})
    final = _issue("selected", {"teacher": teacher})
    match kind:
        case "role":
            donor.write_bytes(_rows(ROWS[:2]))  # still authorized yet different
        case "code":
            Path("producer.py").write_text("calibrate()")
        case "weights":
            base.artifact.write_text("other weights")
        case "receipt":
            base.receipt.write_bytes(base.receipt.read_bytes() + b" ")
        case "missing":
            base.receipt.unlink()
        case "pairs":
            (training.ROOT / training.PAIRS).write_bytes(_rows(ROWS[::-1]))
        case "measurement":
            spectra.RELEASE.write_bytes(b"changed")
    with pytest.raises(ValueError):
        ancestry.verify({"forward": final}, **SOURCES)


def test_even_rebound_graph_must_check_all_physical_roles():
    leaf = _issue("leaf")
    outer = _issue("outer", {"teacher": leaf})
    FIT.write_bytes(_rows([(6, 10)]))
    doc = json.loads(leaf.receipt.read_bytes())
    doc["roles"]["fit"]["sha256"] = _digest(FIT.read_bytes())
    leaf = _repin(leaf, doc)
    doc = json.loads(outer.receipt.read_bytes())
    doc["parents"]["teacher"] = leaf.reference()
    outer = _repin(outer, doc)
    with pytest.raises(ValueError, match="unauthorized"):
        ancestry.verify({"writer": outer}, **SOURCES)


def test_cycle_fails_even_before_following_invalid_digest():
    producer = _issue("producer")
    doc = json.loads(producer.receipt.read_bytes())
    doc["parents"]["self"] = producer.reference()
    with pytest.raises(ValueError, match="cycle"):
        ancestry.verify({"model": _repin(producer, doc)}, **SOURCES)


def test_cannot_relabel_a_shared_dependency_as_another_model():
    base = _issue("model")
    other = _issue("other")
    with pytest.raises(ValueError, match="conflicting"):
        _guard("new", {"teacher": base, "warm_start": replace(base, artifact=other.artifact)})
    with pytest.raises(ValueError, match="duplicate direct"):
        _guard("new", {"teacher": base, "warm_start": base})
    with pytest.raises(ValueError, match="wrong ancestry"):
        _guard("new", {"teacher": replace(base, artifact=other.artifact)})
    with pytest.raises(ValueError, match="receipt"):
        _guard("new", {"teacher": replace(base, receipt_sha256=other.receipt_sha256)})


@pytest.mark.parametrize("kind", ["ancestor", "role", "code", "output", "measurement"])
def test_drift_between_preflight_and_release(kind):
    base = _issue("teacher")
    run = _guard("student", {"teacher": base})
    run.require_pairs("fit", *run.pairs("fit").T)
    output = Path("student")
    output.write_text("new output")
    match kind:
        case "ancestor":
            base.artifact.write_text("other teacher")
        case "role":
            FIT.write_bytes(_rows(ROWS[1:3]))
        case "code":
            Path("producer.py").write_text("changed")
        case "output":
            output.write_bytes(base.artifact.read_bytes())
        case "measurement":
            spectra.RELEASE.write_bytes(b"changed")
    with pytest.raises(ValueError):
        run.seal(Path("student.json"))
    assert not Path("student.json").exists()


@pytest.mark.parametrize("kind", ["hardlink", "symlink", "alias_path"])
def test_reject_aliases(kind):
    alias = Path("alias")
    if kind == "hardlink":
        alias.hardlink_to(FIT)
    elif kind == "symlink":
        alias.symlink_to(FIT)
    else:
        alias = Path("train/../fit.rows")
    with pytest.raises(ValueError, match="aliased"):
        _guard("new", roles={"fit": alias})


@pytest.mark.parametrize("field", ["schema", "train", "allow_evaluation", "allow_promotion", "extra"])
def test_reissued_receipt_must_still_match_exact_consumer_policy(field):
    leaf = _issue("leaf")
    doc = json.loads(leaf.receipt.read_bytes())
    doc[field] = True
    with pytest.raises(ValueError, match="wrong ancestry"):
        ancestry.verify({"writer": _repin(leaf, doc)}, **SOURCES)


def test_requires_complete_inputs_and_fresh_output():
    for key in SOURCES:
        with pytest.raises(ValueError, match="namespace"):
            _guard("new", **{key: "0" * 64})
    with pytest.raises(ValueError, match="without training lineage"):
        _guard("new", roles={})
    with pytest.raises(ValueError, match="unknown"):
        _guard("new", roles={"outer_labels": FIT})
    with pytest.raises(ValueError, match="missing producer"):
        ancestry.verify({}, **SOURCES)
    with pytest.raises(ValueError, match="already exists"):
        _guard("fit.rows")
