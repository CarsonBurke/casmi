import numpy as np
import pytest

from casmi.aligned.retriever_fit import admit_recipe, check_checkpoint
from scripts.editsearch.c3_parent_pmi_fit import owner_copy_components, project_roles


def test_owner_copy_closure_connects_all_acquisitions_of_alias_owners():
    # Scan 2 copies scan 1 under a different owner. Scan 4 copies a different
    # acquisition of that alias. Every acquisition of the three owners closes.
    owner = np.array([4, 4, 9, 9, 20, 20, 43])
    mirrors = np.array([0, 1, 1, 3, 3, 5, 6])
    root = owner_copy_components(owner, mirrors)
    assert (root[:6] == root[0]).all()
    assert root[-1] != root[0]
    with pytest.raises(ValueError, match="registered owner"):
        owner_copy_components(owner, mirrors + 2)


def test_role_projection_requires_measured_role_physical_scan_and_clean_owner():
    roles = np.array([1, 4, 1, 1, 3], np.uint8)
    writer_owner = np.array([0, 0, 1, 2, 2])
    bound_scan = np.array([4, 1, 3, 0, 2])
    keep_scan = np.array([True, True, False, True, True])
    blocked_owner = np.array([False, True, False])
    actual = project_roles(roles, writer_owner, bound_scan, np.arange(5), keep_scan, blocked_owner)
    assert actual.tolist() == [True, False, False, True, False]


def test_release_accepts_only_fixed_final_measured_checkpoints():
    admit_recipe({"lossless": True})
    for provenance in ("init", "branch", "synth", "analog_store", "lists", "context", "np_share"):
        with pytest.raises(ValueError, match="from scratch"):
            admit_recipe({"lossless": True, provenance: "forbidden"})
    fit = {"expected_steps": 30, "fit_recipients_sha256": "recipient"}
    state = {"config": {"lossless": True, "sources": 1}, "holdout": "view", "step": 30, "pmi_retriever": fit}
    check_checkpoint(state, fit, "view")
    with pytest.raises(ValueError, match="fixed final EMA"):
        check_checkpoint(state | {"step": 29}, fit, "view")
    with pytest.raises(ValueError, match="fixed final EMA"):
        check_checkpoint(state | {"pmi_retriever": fit | {"fit_recipients_sha256": "other"}}, fit, "view")
