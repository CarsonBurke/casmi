from __future__ import annotations

import json
import os
import signal
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from casmi.core import receipt
from casmi.models.forward import refit
from casmi.models.forward.refit import (
    PreparedFit,
    lease_command,
    physical_rows,
    require_reference_prefix,
    training_rows,
    yield_signal,
)


def test_physical_prefix_binds_both_stable_ids_and_owners():
    corpus = pl.DataFrame({"spec_id": [70, 2, 56], "mol_id": [1, 2, 2]})
    served = pl.concat([corpus, pl.DataFrame({"spec_id": [3], "mol_id": [9]})])
    require_reference_prefix(corpus, served)
    for bad in (served.sort("spec_id"), served.with_columns(pl.lit(0).alias("mol_id")), served.head(2)):
        with pytest.raises(ValueError, match="spectrum prefix"):
            require_reference_prefix(corpus, bad)


@pytest.mark.parametrize("rows", [[1, 1], [2, 1], [0, 3], [-1, 0]])
def test_physical_rows_require_order_range_and_unique_slots(rows):
    with pytest.raises(ValueError, match="physical rows"):
        physical_rows(np.array(rows), 3, "fit")


def test_series_and_external_embargo_remove_both_fit_and_selection():
    owners = np.array([0, 0, 1, 2, 3, 4, 5, 6, 6, 7, 8])
    eligible = np.ones(len(owners), bool)
    eligible[1] = False
    held = np.isin(np.arange(len(owners)), [3, 7])
    outer = np.isin(np.arange(len(owners)), [4, 10])
    fit, select, counts = training_rows(
        eligible, owners, np.array([0, 1, 2, 3]), np.array([8]), np.arange(5), held, outer,
    )
    np.testing.assert_array_equal(np.flatnonzero(fit), [5, 6, 9])
    np.testing.assert_array_equal(select, [0, 2])
    assert counts == {"old_fit_scans": 5, "old_selection_scans": 4, "joint_guard_fit_excluded": 1,
                      "joint_guard_selection_excluded": 1, "zenodo_fit_excluded_additional": 1,
                      "zenodo_selection_excluded_additional": 1}
    with pytest.raises(ValueError, match="selection owners"):
        training_rows(eligible, owners, np.array([0]), np.array([8]), np.arange(5), held, outer)


def test_guarded_checkpoint_requires_exact_provenance_even_if_terminal():
    binding = {"guarded_forward": {"sha256": "fit"}, "trainer_source": {"trainer": "source"}}
    fit = PreparedFit(Path("data"), {}, binding, np.array([1]), np.array([0]))
    fit.require_resume({"batches": 20, "split_binding": binding, "status": "completed"})
    for state in (
        {"batches": 20, "status": "completed"},
        {"batches": 20, "split_binding": {"guarded_forward": {"sha256": "old"}}},
        {"split_binding": binding},
    ):
        with pytest.raises(ValueError, match="different forward refit"):
            fit.require_resume(state)


def test_cooperative_yield_is_deferred_to_the_next_checkpoint_boundary():
    prior = signal.getsignal(signal.SIGUSR1)
    with yield_signal() as requested:
        assert not requested()
        os.kill(os.getpid(), signal.SIGUSR1)
        assert requested()
    assert signal.getsignal(signal.SIGUSR1) == prior


@pytest.fixture
def staged_fit(tmp_path, monkeypatch):
    data = tmp_path / "data"
    prepared = tmp_path / "signed fit"
    prepared.mkdir()

    def bind(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
        return receipt.file_digest(path)

    manifest = {
        "format": refit.FIT_FORMAT, "recipe": {}, "archived_recipe": {"path": "archived.json"}, "data": str(data),
        "guard": {name: bind(data / "bench" / name) for name in (*refit.GUARD_RECEIPTS, refit.WHOLE_SOURCE_RECEIPT)},
        "store_stamps": {}, "corpus_meta": bind(data / "corpus/spectra_store/meta.parquet"),
        "zenodo": {
            "receipt": bind(data / refit.ZENODO_RECEIPT),
            "descriptor": bind(data / "splits/panel_enveda_ext_frozen.parquet"),
        },
        "split_binding": {},
    }
    for name, row in zip(refit.ROW_ARRAYS, (1, 0), strict=True):
        np.save(prepared / name, np.array([row], dtype=np.uint32))
    manifest["outputs"] = {name: receipt.file_digest(prepared / name) for name in refit.ROW_ARRAYS}
    (prepared / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(refit, "recipe", lambda _: {})
    monkeypatch.setattr(refit, "trainer_source", dict)
    return data, prepared, manifest


def test_new_lease_requires_bound_whole_source_guard(tmp_path, staged_fit):
    data, prepared, manifest = staged_fit
    overlay = data / "bench" / refit.WHOLE_SOURCE_RECEIPT
    overlay.write_text("different overlay")
    with pytest.raises(ValueError, match="wfsr-tuebingen-v2"):
        lease_command(prepared, tmp_path / "run", 1, -1)
    manifest["guard"].pop(refit.WHOLE_SOURCE_RECEIPT)
    path = prepared / "manifest.json"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="complete guard receipt set"):
        PreparedFit.open(prepared)
    manifest["format"] = 1
    path.write_text(json.dumps(manifest))
    assert PreparedFit.open(prepared).train.tolist() == [1]
    with pytest.raises(ValueError, match="whole-source guard"):
        lease_command(prepared, tmp_path / "run", 1, -1)
    with pytest.raises(ValueError, match="whole-source guard"):
        refit.run_slice(prepared, tmp_path / "run", 1)


def test_lease_command_is_bounded_and_has_distinct_slice_identities(tmp_path, staged_fit):
    _, prepared, _ = staged_fit
    run = tmp_path / "run"
    first = lease_command(prepared, run, 1, -1)
    second = lease_command(prepared, run, 2, -1)
    assert first[:3] == ["mlq", "submit", "--json"]
    assert first[first.index("--time-limit") + 1] == "900s"
    assert first[first.index("--yield-exit-code") + 1] == "75"
    key = first.index("--idempotency-key") + 1
    assert first[key] != second[key]
    assert ["--prepared", str(prepared), "--run", str(run)] == first[-4:]
