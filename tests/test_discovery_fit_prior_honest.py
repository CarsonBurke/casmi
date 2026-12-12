from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.discovery import fit_prior_honest as prior
from scripts.discovery import fit_prior_honest_inputs as inputs
from scripts.discovery import fit_prior_honest_train as train


def test_inverse_rejects_mixed_rows_holes_and_duplicates():
    sid = np.array([[4, 5, -1], [5, 9, 4]], np.int32)
    idx = np.array([[1, 2, 0], [2, 3, 1]], np.int32)
    np.testing.assert_array_equal(inputs.distinct(sid, idx, 4), [-1, 4, 5, 9])
    np.testing.assert_array_equal(inputs.distinct(sid[1:], idx[1:], 4), [-1, 4, 5, 9])
    for broken, n in ((idx, 5), (idx, 3), (idx[:, ::-1], 4), (idx % 2, 4)):
        with pytest.raises(ValueError):
            inputs.distinct(sid, broken, n)


def test_donor_uses_only_requested_answers_with_one_outside_label():
    live = np.array([[True, False], [True, True], [False, False]], bool)
    use = np.array([True, False, True])
    y = np.array([0, -7, 2])
    values = inputs.target(y, live, use)
    np.testing.assert_array_equal(values, [0, 2])
    assert values.dtype == np.uint8
    for bad in (-1, 1, 3):
        y[0] = bad
        with pytest.raises(ValueError):
            inputs.target(y, live, use)


def test_donor_files_bound_to_digest_and_correct_roster(tmp_path, monkeypatch):
    path = tmp_path / "donor2.u8"
    monkeypatch.setattr(inputs, "INPUTS", tmp_path)
    owners = np.array([8, 12], np.uint32)
    y = np.array([4, 128], np.uint8)
    pin = inputs.save(path, y)
    doc = {"donors": {"2": dict(owners=inputs.data.sha(owners), values=pin)}}
    a = inputs.donor(doc, 2, owners)
    assert not a.flags.writeable
    np.testing.assert_array_equal(a, y)
    with pytest.raises(ValueError, match="direct targets"):
        inputs.donor(doc, 2, owners[::-1].copy())
    path.chmod(0o644)
    with pytest.raises(ValueError, match="changed training"):
        inputs.donor(doc, 2, owners)
    path.write_bytes(b"zz")
    path.chmod(0o444)
    with pytest.raises(ValueError, match="changed projection"):
        inputs.donor(doc, 2, owners)


def test_prior_rejects_old_release_even_with_same_fold_geometry():
    with pytest.raises(ValueError, match="donor-only"):
        prior.scalar_tables(SimpleNamespace(folds=np.array([1, 2, 3, 4])), np.arange(4))


def test_flag_support_distinguishes_absent_answer_candidates_and_owners():
    x = torch.zeros((4, 2, 12))
    x[0, :, 10] = 1
    x[1, 1, 10] = 1
    x[2, 0, 10] = 1
    x[3, 0, 11] = 1
    report = train.support(x, torch.tensor([0, 0, 2, 0]))
    assert report["flags"][-2:] == ["in_lipidmaps", "in_npatlas"]
    assert report["offered"][-2:] == [4, 1]
    assert report["exposed_owners"][-2:] == [3, 1]
    assert report["reached"][-2:] == [1, 1]


def test_inherited_target_or_scoring_family_prevents_publication():
    axis = SimpleNamespace(
        family=np.arange(5),
        assignment=np.arange(5),
        owners=np.array([1, 4, 5, 7, 8], np.uint32),
        rows=lambda donor: np.array([[12, 5]], np.uint32),
    )
    for forbidden in (1, 2):
        audit = SimpleNamespace(inherited=lambda parent, forbidden=forbidden: np.arange(5) == forbidden)
        with pytest.raises(ValueError, match="ancestor crossed"):
            prior.fit.certify(
                axis,
                np.arange(1, 5),
                1,
                (0, 1, 2),
                None,
                audit,
                dict(owners=inputs.data.sha(axis.owners[2:3])),
                False,
            )
