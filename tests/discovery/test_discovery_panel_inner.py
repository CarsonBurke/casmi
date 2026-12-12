"""Adversarial training with real consumer APIs and wholly synthetic stores."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi import receipt
from scripts.discovery import panel_allowlist as allowed
from scripts.discovery import panel_ancestry as ancestry
from scripts.discovery import panel_inner as inner
from scripts.discovery import panel_inner_folds as folds
from scripts.discovery import panel_spectra as spectra
from scripts.discovery import panel_spectra_issue as issue
from scripts.discovery import panel_training as training

# Owners 1 and 2 are relatives. 3 and 4 form a second family.
OWNERS = np.array([1, 3, 2, 4, 6, 7, 5, 1, 7, 8], dtype="<u4")
GROUPS = np.array([11, 11, 21, 21, 31, 41, 51, 61], dtype="<u4")


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _store(root):
    root.mkdir()
    n = len(OWNERS)
    (root / "adducts.txt").write_text("[M+H]+")
    pl.DataFrame(
        dict(
            mol_id=OWNERS,
            spec_id=np.arange(n)[::-1],
            adduct=["[M+H]+"] * n,
            adduct_id=[0] * n,
            n_peaks=[1] * n,
            lib_id=[1] * n,
            domain_id=[0] * n,
            high_res=[True] * n,
            precursor_mz=100.0 + GROUPS[OWNERS - 1],
        )
    ).write_parquet(root / "meta.parquet")
    np.save(root / "mz.npy", np.arange(n, dtype="<f8"))
    np.save(root / "intensity.npy", np.ones(n, dtype="<f4"))
    np.save(root / "ce.npy", np.ones((n, 6), dtype="<f4"))
    np.save(root / "peak_off.npy", np.arange(n + 1, dtype="<i8"))


@pytest.fixture(autouse=True)
def synthetic(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("CORPUS", "LIBRARY"):
        root = Path(name)
        _store(root)
        monkeypatch.setattr(spectra, name, root)
    monkeypatch.setattr(spectra, "STRUCTURES", Path("inventory"))
    spectra.STRUCTURES.write_bytes(b"synthetic")
    monkeypatch.setattr(spectra, "RELEASE", Path("spectra.json"))
    monkeypatch.setattr(spectra, "ADDUCTS_SHA", _digest(spectra.CORPUS / "adducts.txt"))
    monkeypatch.setattr(spectra, "LIBRARY_META", _digest(spectra.LIBRARY / "meta.parquet"))
    monkeypatch.setattr(spectra, "OWNERS_PER_BLOCK", 3)
    monkeypatch.setattr(allowed, "METADATA_SHA", _digest(spectra.CORPUS / "meta.parquet"))
    monkeypatch.setattr(allowed, "STRUCTURES_SHA", _digest(spectra.STRUCTURES))
    monkeypatch.setattr(allowed, "ROOT", Path("pairs"))
    monkeypatch.setattr(allowed, "SCANS", len(OWNERS))
    monkeypatch.setattr(allowed, "OWNERS", len(GROUPS))
    allowed.ROOT.mkdir()
    rows = allowed.ROOT / allowed.PAIRS
    pairs = np.column_stack([np.arange(len(OWNERS), dtype="<u4"), OWNERS])
    rows.write_bytes(pairs.tobytes())
    monkeypatch.setattr(allowed, "PAIRS_SHA", _digest(rows))
    (allowed.ROOT / allowed.RECEIPT).write_bytes(allowed._receipt())
    approved = allowed.Allowlist()
    projection = spectra._Projection(spectra.CORPUS, approved, spectra.observed_sources())
    monkeypatch.setattr(issue, "SPANS_SHA", projection.coordinates)
    spectra.RELEASE.write_bytes(issue.proof())
    monkeypatch.setattr(spectra, "RECEIPT_SHA", _digest(spectra.RELEASE))
    monkeypatch.setattr(folds.source, "ROLES", Path("labels.npz"))
    ids = np.arange(1, len(GROUPS) + 1, dtype="<u4")
    np.savez(folds.source.ROLES, mol_id=ids, family=GROUPS)
    table = pl.DataFrame(dict(mol_id=ids, family=GROUPS.astype(np.int64)))
    monkeypatch.setattr(folds.source, "FAMILY_SHA", receipt.frame_digest(table))
    monkeypatch.setattr(inner, "ASSIGNMENT_SHA", folds.Allocation().sha256)
    Path("driver.py").write_bytes(Path(__file__).read_bytes())


def _declaration(name, roles, **parents):
    paths = {}
    for role, owners in roles.items():
        path = Path(f"{name}.{role}.rows")
        path.write_bytes(allowed.Allowlist().pairs[np.isin(OWNERS, owners)].tobytes())
        paths[role] = path
    return dict(
        producer=Path("driver.py"),
        output=Path(name),
        receipt=Path(name + ".json"),
        roles=paths,
        parents=parents,
        schedule=tuple(paths),
    )


def _trainer(parents):
    """Remember each synthetic training family using the shared precursor."""

    def train(steps):
        memory, hits = {}, 0
        for parent in parents.values():
            memory.update(json.loads(parent.artifact.read_bytes())["memory"])
        for step in steps:
            for owner, mz in zip(step.batch.mol_id, step.batch.precursor_mz, strict=True):
                category = int(GROUPS[owner - 1])
                if step.role == "selection":
                    hits += memory.get(str(mz)) == category
                else:
                    memory[str(mz)] = category
        raw = json.dumps(dict(memory=memory, hits=hits), sort_keys=True).encode()
        return lambda f: f.write(raw)

    return train


def _previous(declaration):
    parent = training.fit(
        **declaration,
        expected_plan_sha256=training.plan_sha256(**declaration),
        train=_trainer(declaration["parents"]),
    )
    ancestry.verify({"accepted": parent}, **spectra.observed_sources())
    return parent


def _rejected(declaration, split, reason):
    new = dict(declaration, output=Path("fresh"), receipt=Path("fresh.json"))
    pin = inner.plan_sha256(split=split, **new)
    with pytest.raises(ValueError, match=reason):
        inner.fit(
            split=split, **new, expected_plan_sha256=pin, train=lambda _: pytest.fail("trainer invoked")
        )
    assert not Path("fresh.json.training.json").exists()


def test_related_owners_recover_selection_target_under_previous_guards():
    declaration = _declaration("old", {"fit": [1], "selection": [2]})
    fitted = _previous(declaration)
    assert json.loads(fitted.artifact.read_bytes())["hits"] == 1
    _rejected(declaration, inner.Split(1, 0), "selection family")
    clean = _declaration("clean", {"fit": [5], "selection": [2]})
    split = inner.Split(1, 0)
    pin = inner.plan_sha256(split=split, **clean)
    model = inner.fit(**clean, split=split, expected_plan_sha256=pin, train=_trainer({}))
    assert json.loads(model.artifact.read_bytes())["hits"] == 0


@pytest.mark.parametrize("teacher_owner", [1, 2])
def test_cold_child_direct_rows_still_inherit_a_selection_answer(teacher_owner):
    teacher = _previous(_declaration("teacher", {"fit": [teacher_owner]}))
    intermediate = _previous(_declaration("intermediate", {"fit": [7]}, teacher=teacher))
    declaration = _declaration("child", {"fit": [5], "selection": [2]}, warm_start=intermediate)
    fitted = _previous(declaration)
    assert json.loads(fitted.artifact.read_bytes())["hits"] == 1
    _rejected(declaration, inner.Split(1, 0), "selection family")


@pytest.mark.parametrize("role", sorted(ancestry.ROLES))
def test_no_role_in_any_ancestor_may_touch_a_receiving_fold(role):
    inherited = _previous(_declaration("source", {role: [1]}))
    grant = _declaration("old", {"fit": [5]}, teacher=inherited)
    _previous(grant)
    _rejected(grant, inner.Split(0), "receiver family")


def test_ancestor_must_have_clean_selection_even_if_both_roles_are_in_later_fit():
    teacher = _previous(_declaration("teacher", {"fit": [1], "selection": [2]}))
    declaration = _declaration("child", {"fit": [5]}, teacher=teacher)
    _previous(declaration)
    _rejected(declaration, inner.Split(1), "selection family")


def test_reserved_selector_cannot_be_visited_by_an_upstream_prior():
    teacher = _previous(_declaration("teacher", {"prior": [1]}))
    declaration = _declaration("child", {"fit": [7]}, prior=teacher)
    _rejected(declaration, inner.Split(1, 0), "reserved selection")


def test_locally_rebound_receipt_omitting_teacher_disagrees_with_training_recipe():
    teacher = _previous(_declaration("teacher", {"fit": [1]}))
    warm = _previous(_declaration("warm", {"fit": [5]}, teacher=teacher))
    meta = json.loads(warm.receipt.read_bytes())
    assert "teacher" in meta["parents"]
    meta["parents"] = {}
    warm.receipt.write_bytes(ancestry._encode(meta))
    rebound = replace(warm, receipt_sha256=_digest(warm.receipt))
    # The old byte check regards a freshly supplied pin as authoritative.
    ancestry.verify({"warm_start": rebound}, **spectra.observed_sources())
    child = _declaration("child", {"fit": [7]}, warm_start=rebound)
    _rejected(child, inner.Split(0), "recipe differs")


def test_receiver_and_selector_are_independent_from_trainer_role_names():
    declaration = _declaration("test", {"fit": [5], "selection": [2]})
    _rejected(declaration, inner.Split(0), "receiver family")
    _rejected(declaration, inner.Split(1), "undeclared selection")
    _rejected(declaration, inner.Split(1, 2), "outside its fold")
    with pytest.raises(ValueError, match="changed inner plan"):
        inner.fit(
            split=inner.Split(2, 0),
            expected_plan_sha256=inner.plan_sha256(split=inner.Split(1, 0), **declaration),
            **declaration,
            train=_trainer({}),
        )


@pytest.mark.parametrize("receiver,selector", [(0, 0), (0, 5), (-1, 0), (True, 2), (1, 0.0)])
def test_invalid_split(receiver, selector):
    with pytest.raises(ValueError):
        inner.Split(receiver, selector)


def test_reject_changed_family_source_even_under_local_repin(monkeypatch):
    reversed_groups = GROUPS[::-1]
    ids = np.arange(1, len(GROUPS) + 1, dtype="<u4")
    np.savez(folds.source.ROLES, mol_id=ids, family=reversed_groups)
    with pytest.raises(ValueError, match="family projection"):
        inner.Split(0).rows()
    table = pl.DataFrame(dict(mol_id=ids, family=reversed_groups.astype(np.int64)))
    monkeypatch.setattr(folds.source, "FAMILY_SHA", receipt.frame_digest(table))
    with pytest.raises(ValueError, match="family assignment"):
        inner.Split(0).rows()


def _five():
    models, pins = {}, {}
    for i in range(folds.COUNT):
        split = inner.Split(i)
        rows = split.rows()
        declaration = _declaration(f"fold_{i}", {"fit": np.unique(rows["fit"][:, 1])})
        pins[split] = inner.plan_sha256(split=split, **declaration)
        models[split] = inner.fit(
            **declaration, split=split, expected_plan_sha256=pins[split], train=_trainer({})
        )
    return models, pins


def test_all_acquisitions_routed_to_one_family_blind_producer():
    models, pins = _five()
    routes = inner.verify_oof(models, expected_plans=pins)
    observed = np.vstack([route.pairs for route in routes.values()])
    np.testing.assert_array_equal(observed[np.argsort(observed[:, 0])], allowed.Allowlist().pairs)
    for route in routes.values():
        assert not route.pairs.flags.writeable
        learned = json.loads(route.model.artifact.read_bytes())["memory"]
        for owner in route.pairs[:, 1]:
            assert str(100.0 + GROUPS[owner - 1]) not in learned
    assert folds.census()["crossing_families"] == 0


def test_two_families_of_two_and_four_singletons_give_the_exact_owner_risk():
    result = folds.census()
    assert result["owner_only"]["expected_owners"] == pytest.approx(4 * 0.8)
    assert result["owner_only_with_selection"]["expected_owners"] == pytest.approx(4 * 0.6)
    assert result["owner_only"]["expected_scans"] == pytest.approx(5 * 0.8)
    assert result["owner_only_with_selection"]["expected_scans"] == pytest.approx(5 * 0.6)


def test_missing_or_swapped_routes_and_late_changes_fail_before_release():
    models, pins = _five()
    first, second, *_ = models
    with pytest.raises(ValueError, match="incomplete"):
        inner.verify_oof({first: models[first]}, expected_plans={first: pins[first]})
    swapped = models | {first: models[second], second: models[first]}
    with pytest.raises(ValueError, match="wrong model"):
        inner.verify_oof(swapped, expected_plans=pins)
    models[first].artifact.write_bytes(b"stale output")
    with pytest.raises(ValueError):
        inner.verify_oof(models, expected_plans=pins)


def test_blind_dispatch_rejects_contaminated_model_with_its_own_matching_pin():
    models, pins = _five()
    split = inner.Split(0)
    declaration = _declaration("contaminated", {"fit": [1]})
    models[split] = _previous(declaration)
    pins[split] = inner.plan_sha256(split=split, **declaration)
    with pytest.raises(ValueError, match="receiver family"):
        inner.verify_oof(models, expected_plans=pins)
