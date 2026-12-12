import numpy as np
import pytest

from scripts.discovery import prospective_control_check as control


def test_register_rejects_identity_crossing_units_and_forbidden_owners():
    units = np.array([0, 0, 2])
    roots = np.array([1, 1, 2])
    control.check_identity(units, roots, np.array([0]))
    with pytest.raises(ValueError, match="crosses"):
        control.check_identity(units, roots, np.array([1]))
    with pytest.raises(ValueError, match="crosses"):
        control.check_identity(units, np.array([2, 1, 2]), np.array([0]))


def test_raw_projection_keeps_all_source_rows_and_no_other_source():
    status = dict(acquisition_index=np.array([0, 1, 2, 3, 4]), owner=np.array([1, 2, 1, 1, 2]))
    data = dict(parent=np.array([1, 2]), source=np.array([2, 3]), n_scans=np.array([2, 1]))
    raw = np.array([1, 2, 4, 8, 16])
    origin = np.array([2, 3, 2, 3, 2])
    ids, group = control.physical_ids(data, status, raw, origin)
    assert ids.tolist() == [1, 4, 2] and group.tolist() == [0, 0, 1]
    data["n_scans"][0] = 1
    with pytest.raises(ValueError, match="lost"):
        control.physical_ids(data, status, raw, origin)


def test_transitive_donor_collision_vetoes_whole_component():
    # A donor bridges another unit through a direct same-identity edge.
    n = 5
    mz = np.concatenate([np.arange(8.0) + k for k in [0.0, 40.0, 0.0008, 0.0016, 99.0]])
    roots, _ = control.components(
        np.arange(n),
        np.full(n, 234.0),
        np.ones(n, np.int8),
        np.arange(n + 1) * 8,
        mz,
        np.ones(len(mz), np.float32),
    )
    assert roots.tolist() == [0, 1, 0, 0, 4]
    deny = control.quarantine(np.array([0, 1, 0, 1, 2]), roots, 2)
    assert deny.tolist() == [True, True, False]
    with pytest.raises(ValueError, match="crosses"):
        control.quarantine(np.array([0, 1, 1, 1, 2]), roots, 3)


def example():
    n = 10
    return dict(
        parent=np.r_[0, 0, 1, 2, 3, 4, 5, 6, 7, 8],
        unit=np.r_[0, 0, 0, 3, 4, 5, 6, 7, 8, 9],
        family=np.r_[0, 0, 0, 3, 4, 5, 6, 7, 8, 9],
        formula=np.r_[0, 0, 2, 3, 4, 5, 6, 7, 8, 9],
        source=np.r_[2, 3, 3, 2, 2, 3, 3, 2, 2, 2],
        stratum=np.r_[0, 0, 1, 0, 0, 1, 2, 1, 1, 2],
        positive=np.ones(n),
        negative=np.arange(n) % 2,
        n_scans=np.arange(n) + 1,
        extra=np.zeros((n, 5)),
        mass=np.arange(n) + 240.0,
    )


def test_design_uses_equal_owner_probability_and_balances_arms():
    from scripts.discovery import prospective_seal as seal

    data = example()
    for n in (9, 10):
        frame = {k: v[:n] for k, v in data.items()}
        design = seal.allocation(frame, b"q" * 32)
        seal.checked(frame, design)
        p = design["probability"]
        assert np.array_equal(p[:3], [0.125, 0.125, 0.25]) and (p[3:] == 0.5).all()
        assert sum(design["cohort"][:3] >= 0) == 1
        assert sum(design["cohort"] >= 0) == n - 2
        assert all(np.array_equal(design[k], v) for k, v in seal.allocation(frame, b"q" * 32).items())


def test_design_rejects_duplicate_source_or_separated_identity():
    from scripts.discovery import prospective_seal as seal

    for field, replacement in (("unit", 7), ("source", 2)):
        frame = example()
        frame[field][1] = replacement
        with pytest.raises(ValueError, match="identity split"):
            seal.select(frame, b"x" * 32)


def test_tamper_rejects_owner_formula_pair_and_probability():
    from scripts.discovery import prospective_seal as seal

    frame = example()
    for key in ("family", "formula", "pair", "probability", "order"):
        data = {k: v.copy() for k, v in frame.items()}
        design = seal.allocation(data, b"x" * 32)
        a, b = np.flatnonzero(design["cohort"] == 0)[:2]
        if key in data:
            data[key][a] = data[key][b]
        elif key == "probability":
            design[key][a] = 0
        else:
            design[key][a] = design[key][b]
        with pytest.raises(ValueError):
            seal.checked(data, design)


def test_entropy_commitment_reuses_nonce_and_rejects_bad_size(tmp_path):
    from scripts.discovery import prospective_seal as seal

    path = tmp_path / "key"
    assert seal.entropy(path) == seal.entropy(path)
    path.write_bytes(b"x")
    with pytest.raises(ValueError, match="invalid assignment key"):
        seal.entropy(path)


def test_projection_support_and_no_implicit_sensor_projection():
    from scripts.discovery import prospective_seal as seal

    scans = np.array([2, 3, 4, 6] * 2)
    masses = np.array([200.0] * 4 + [500.0] * 4)
    fit = seal.marginal_support(masses, scans)
    assert fit["feasible"] and fit["effective_n"] == pytest.approx(8)
    assert np.allclose(fit["achieved"], [0.5, 3.75, 0.25, 0.5])
    assert not seal.marginal_support(masses, np.ones(8))["feasible"]
    assert not seal.marginal_support(masses + 1200, scans)["feasible"]
    assert seal.design_power(np.ones(375))["0.43"]["mde80"] == pytest.approx(0.0622, abs=0.0001)


def test_no_replacement_or_linked_design_artifact(tmp_path):
    from scripts.discovery import prospective_seal_check as verify

    target = tmp_path / "design.json"
    target.write_text("{}")
    (tmp_path / "private").mkdir(mode=0o700)
    (tmp_path / "private" / "allocation.npz").symlink_to(target)
    with pytest.raises(ValueError, match="unexpected custody"):
        verify.closed(tmp_path, verify.PIN)
    with pytest.raises(ValueError, match="unrecognized"):
        verify.closed(tmp_path, "alternative")
