"""A quarantined owner must vanish without changing surviving optimizer assignments."""

import json

import numpy as np
import pytest
import torch

from scripts.posterior import quarantine, repair


def test_quarantine_is_transitive_through_owner_views_and_derived_aliases():
    meta = {
        "truth_key_by_uid": {"a": "A", "b": "B", "d": "D", "x": "X", "y": "Y"},
        "truth_ik14_by_uid": {"a": "A", "b": "A", "d": "D", "x": "D", "y": "Y"},
        "uid_to_family": {"a": "f:A", "b": "f:B", "d": "f:B", "x": "f:X", "y": "f:Y"},
    }
    assert quarantine.owner_closure(meta, {"a"}) == {"a", "b", "d", "x"}
    assert not quarantine.owner_closure(meta, set())


def test_donor_accounting_fails_on_unresolved_and_checks_ik(monkeypatch):
    meta = {
        "truth_key_by_uid": {"u": "C"},
        "truth_ik14_by_uid": {"u": "B"},
        quarantine.DONOR_POOLS[0]: {"u": [("s", 0.9), ("t", 0.1)]},
        quarantine.DONOR_POOLS[1]: {"u": []},
    }
    monkeypatch.setattr(quarantine.chem, "_held_keys", lambda rows: np.array([b"A", b"B"]))
    pools = quarantine.donor_exposures(meta, ["u"])
    assert pools[quarantine.DONOR_POOLS[0]] == {"n": 2, "hits": ["u"]}
    monkeypatch.setattr(quarantine.chem, "_held_keys", lambda rows: np.array([b"", b"B"]))
    with pytest.raises(ValueError, match="unresolved"):
        quarantine.donor_exposures(meta, ["u"])


def test_drop_before_transfer_has_no_trace_of_removed_owners():
    kept, remap = repair.retained(4, [0, 2])
    x = np.array([[999], [1], [888], [2]])
    target = np.array([0, 2, 1, 3])
    a = repair.clean_tensor(x, kept)
    t = repair.clean_tensor(target, kept, target=True)
    assert a.flatten().tolist() == [1, 2, 1]
    assert t.tolist() == [2, 3, -100]
    assert t[remap].tolist() == [-100, 2, -100, 3]
    for bad in ([-1], [4], [1, 1], [2, 0], [], [0, 1, 2, 3]):
        with pytest.raises(ValueError):
            repair.retained(4, bad)


def test_repaired_schedule_preserves_rng_and_every_retained_batch_position(monkeypatch):
    monkeypatch.setattr(repair, "EPOCHS", 2)
    kept, remap = repair.retained(repair.N_TRAIN, repair.EXPECTED_ROWS)
    torch.manual_seed(21)
    actual = repair.matched_batches(torch.from_numpy(remap))
    after = torch.rand(4)
    torch.manual_seed(21)
    iterator = iter(actual)
    for _ in range(repair.EPOCHS):
        perm = torch.randperm(repair.N_TRAIN)
        seen = []
        for ids in perm.split(repair.BATCH):
            rows, visibility = next(iterator)
            expected = torch.rand((repair.BATCH, 1, 1)) > 0.5
            assert torch.equal(visibility, expected)
            assert torch.equal(rows[: len(ids)], torch.from_numpy(remap[ids.numpy()]))
            assert (rows[len(ids) :] == len(kept)).all()
            seen.extend(rows[rows != len(kept)].tolist())
        assert sorted(seen) == list(range(len(kept)))
    assert next(iterator, None) is None
    assert torch.equal(torch.rand(4), after)


def test_repaired_release_cannot_reuse_old_fit(tmp_path, monkeypatch):
    monkeypatch.setattr(repair, "checked_owners", lambda *_: {"n_train": 1802, "n_supported": 1575})
    stale = {"study": "groups", **repair.recipe("groups"), "receipt": "prep"}
    (tmp_path / "train.json").write_text(json.dumps(stale))
    with pytest.raises(ValueError, match="different repair"):
        repair.verify_repair(tmp_path, "prep")


def test_common_support_drops_every_view_of_exposed_identity():
    import polars as pl

    from scripts.posterior.repair_grade import common_mask

    panel = pl.DataFrame({"uid": ["q", "r", "s"], "truth_key": ["A", "A", "B"]})
    assert common_mask(panel, []).all()
    assert common_mask(panel, ["r"]).tolist() == [False, False, True]
    with pytest.raises(ValueError, match="foreign"):
        common_mask(panel, ["z"])


def test_signed_repair_interactions_use_the_matching_control():
    from scripts.posterior.repair_grade import compare

    families = np.arange(80)
    cells = {"v13_C1C2": families < 40, "c3": families >= 40, "v13_C3": families >= 40}
    values = {a: np.full(80, 0.25) for a in repair.GROUPS}
    values.update({"original_" + a: np.full(80, 0.5) for a in repair.GROUPS})
    values["support"][40:] += 0.25
    values["original_support"][40:] += 0.125
    for a in ("v13_oracle", "v13_raw_window", "v32", "full_clear", "source_open_clear"):
        values[a] = values["source_open"]
    report = compare(families, cells, values, draws=64)
    change = report["contrasts"]["(support - source_open) - (original_support - original_source_open)"]
    assert change["v13_C1C2"]["delta"] == 0
    assert change["c3"]["delta"] == 0.125
    assert change["exact"]["delta"] == pytest.approx(0.01875)
