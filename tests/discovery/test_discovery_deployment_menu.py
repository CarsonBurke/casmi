"""Synthetic-only checks of deployment proposal construction."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from casmi import chem
from casmi.e2s.isomers import formula_keys
from scripts.discovery import deployment_menu_input as source
from scripts.discovery import panel_spectra


def test_missing_group_or_hash_collision_does_not_fall_back_to_a_neighbor():
    table = np.zeros((2, len(chem.ELEMENTS)), dtype=np.int16)
    table[:, 0] = [4, 5]
    items = np.r_[table, table[:1] + 1]
    k = formula_keys(table)
    order = np.argsort(k)
    np.testing.assert_array_equal(source.identify(items, table, k[order], order), [0, 1, -1])
    # A structure outside the database could in principle share a table hash.
    np.testing.assert_array_equal(source.identify(table, table[::-1], k[order], order), [-1, -1])
    with pytest.raises(ValueError):
        source.identify(-table, table, k[order], order)


def geometry():
    return (
        np.array([0, -1, 0, 1, 3, 3], np.int32),
        SimpleNamespace(off=np.array([0, 8, 13, 27, 31], np.int64), reps=np.array([6, 3, 8, 4], np.int32)),
        np.array([2, 10, 28], np.int64),
    )


def test_physical_counts_distinguish_alias_slots_unknown_groups_and_block_union(monkeypatch):
    groups, grid, removed = geometry()
    r = source.routes(groups, grid, removed)
    np.testing.assert_array_equal(r.owner, [0, 2, 3, 4, 5])
    np.testing.assert_array_equal(r.visible, [5, 5, 2, 3, 3])
    monkeypatch.setattr(source.observed_bank, "TILE", 4)
    meta = SimpleNamespace(off=np.array([0, 1, 3, 6, 10, 15, 21]))
    check = source.costs(groups, grid, removed, meta)
    # The first inventory uses rows 0..5, the second 6..8, and the last 17..20.
    assert check["tile_bound"] == 5
    assert check["read_bytes_bound"] == 17
    assert check["queries_without_group"] == 1
    assert check["comparisons"] == check["prefixes"] == 18
    assert check["distinct"] == 10
    assert check["alias_slots"] == 5
    empty = source.costs(np.array([-1]), grid, removed, meta)
    assert empty["groups"] == empty["read_bytes_bound"] == empty["prefixes"] == 0
    with pytest.raises(ValueError):
        source.routes(groups, grid, removed[::-1])


def test_registered_adduct_axis_preserved_after_sparse_source_vocabularies():
    names = tuple(f"token{i}" for i in range(22))
    batch = panel_spectra.TrainingBatch(
        scan=np.arange(3),
        mol_id=np.array([3, 3, 4], np.uint32),
        precursor_mz=np.full(3, 100.0),
        adduct_id=np.array([1, 0, 1]),
        lib_id=np.zeros(3),
        domain_id=np.zeros(3),
        high_res=np.ones(3),
        owner_offsets=np.array([0, 2, 3]),
        ce=np.zeros((3, 6)),
        peak_off=np.arange(4),
        mz=np.ones(3),
        intensity=np.ones(3),
        _vocab=(names[6], names[2]),
    )
    mapped = source.canonical(batch, names)
    np.testing.assert_array_equal(mapped.adduct_id, [2, 6, 2])
    assert source.canonical(mapped, names) is mapped
    with pytest.raises(ValueError):
        source.canonical(replace(batch, _vocab=("other", names[2])), names)
    with pytest.raises(ValueError):
        source.canonical(replace(batch, adduct_id=np.array([-1, 1, 0])), names)


def test_measurement_axis_rejects_duplicate_owners_and_interior_padding():
    peaks = np.zeros((2, 96, 16), np.float32)
    peaks[:, 0, 0] = 5
    x = source.Measured(
        np.array([4, 5], np.uint32),
        np.array([2, -1], np.int32),
        np.arange(3),
        np.array([7, 8], np.int32),
        np.ones(2, np.float32),
        peaks,
        "",
    )
    x.check()
    with pytest.raises(ValueError):
        replace(x, owners=np.array([4, 4], np.uint32)).check()
    peaks[1, 2, 0] = 1
    with pytest.raises(ValueError):
        x.check()


def candidate_bank():
    from scripts.discovery import deployment_menu_score as score

    groups, grid, removed = geometry()
    groups = groups[::-1].copy()
    r = source.routes(groups, grid, removed)
    # Physical order skips both uncertified aliases and whole unrequested groups.
    sid = np.array([0, 1, 3, 4, 5, 8, 9, 27, 29, 30], np.int32)
    ids = np.arange(len(groups), dtype=np.uint32) + 30
    bank = SimpleNamespace(
        ids=ids,
        search=SimpleNamespace(routes=r),
        selected=r.active,
        sid=sid,
        group=np.array([0, 1, 3], np.int64),
        off=np.array([0, 5, 7, 10]),
        bits=np.array([[1 << (i % 8)] for i in range(len(sid))], np.uint8),
    )
    return bank, score.Layout(bank)


def test_canonical_menu_refills_repeated_keys_without_removing_other_skeleton_matches():
    from scripts.discovery import deployment_menu as menu

    bank, layout = candidate_bank()
    scores = np.zeros(int(layout.scores[-1]), np.float32)
    skeleton = np.arange(64)
    skeleton[0] = skeleton[1]
    skeleton[3] = skeleton[4]
    keys = np.arange(64).astype("S14")
    keys[0] = keys[1]
    proposals, report = menu.select(bank, layout, scores, skeleton, depth=3, resolve=lambda ids: keys[ids])
    np.testing.assert_array_equal(
        proposals["sid"],
        [[27, 29, 30], [27, 29, 30], [8, 9, -1], [0, 3, 4], [-1, -1, -1], [0, 3, 4]],
    )
    assert report["removed"] == 2
    assert report["comparisons"] == 18
    assert report["retained"] == 14
    scores[3] = np.nan
    with pytest.raises(ValueError):
        menu.select(bank, layout, scores, skeleton, depth=3, resolve=lambda ids: keys[ids])


def test_issuer_matches_per_owner_forward_through_missing_groups_aliases_and_tile_boundaries(monkeypatch):
    import torch

    from casmi.inverse import refit
    from scripts.discovery import deployment_menu_score as score

    bank, layout = candidate_bank()
    np.testing.assert_array_equal(layout.offsets, [0, 3, 6, 8, 13, 13, 18])
    monkeypatch.setattr(refit, "WIDTH", 6)
    monkeypatch.setattr(refit, "BITS", 8)
    monkeypatch.setattr(score, "TRIAL", replace(score.TRIAL, learned=4))
    model = refit.Inverse("joint", bits=8, width=6, hidden=4).eval()
    sparse = SimpleNamespace(
        owners=bank.ids,
        width=6,
        indices=np.arange(6, dtype=np.int32),
        indptr=np.arange(7),
        values=np.ones(6, np.float32),
    )
    packed = torch.from_numpy(bank.bits)

    class Read:
        read_seconds = 0

        def read(self, start, end):
            for a, b, span in layout.tiles(start, end, block=2):
                yield a, b, span, packed[a:b]

    with torch.inference_mode():
        q = score.queries(model, sparse, layout)
        z, _ = score.adaptive_issue.sweep((q,), {"structure": model}, Read(), layout, [(0, 10)])
        for j, owner in enumerate(layout.roster):
            left, right = layout.offsets[owner : owner + 2]
            idx = torch.tensor([[owner]])
            original, _ = model.spectrum(idx, torch.ones(1, 1))
            slots = packed[layout.starts[j] : layout.ends[j]]
            bits = refit.unpack(slots, torch.arange(7, -1, -1).byte()).float()
            literal = (model.candidate(bits) * original).sum(1)
            torch.testing.assert_close(z[0, left:right], literal, atol=2e-5, rtol=1e-6)


def test_immutable_projection_refuses_changed_measurements(tmp_path, monkeypatch):
    from scripts.discovery import deployment_menu_projection as projection

    monkeypatch.setattr(source, "ROOT", tmp_path)
    monkeypatch.setattr(projection, "ROOT", tmp_path / "observations")
    x = source.Measured(
        np.array([1], np.uint32),
        np.array([2], np.int32),
        np.arange(2),
        np.array([1], np.int32),
        np.ones(1, np.float32),
        np.ones((1, 96, 16), np.float32),
        "",
    )
    proof = projection.publish(x, {"owners": 1}, "a" * 64, SimpleNamespace(report=lambda: {}))
    loaded = projection.load(proof)
    np.testing.assert_array_equal(loaded.ions.values, x.peaks)
    assert not loaded.owners.flags.writeable
    (projection.ROOT / "group").write_bytes(b"xxxx")
    with pytest.raises(ValueError):
        projection.load(proof)


def test_labels_preserve_missing_truth_and_refuse_unaccounted_same_skeleton_alternative():
    from scripts.discovery import deployment_menu_labels as labels

    groups, grid, _ = geometry()
    sid = np.array([[1, 0], [-1, -1], [0, 1], [8, 9], [29, 30], [27, 30]], np.int32)
    truth = SimpleNamespace(
        sid=np.array([0, -1, 5, 8, 30, 29], np.int32),
        keys=np.array(["a", "b", "c", "d", "e", "f"], "S14"),
        skeleton=np.array([42, 42, 42, 6, 7, 8], np.uint64),
    )
    skeleton = np.arange(32, dtype=np.uint64)
    skeleton[[0, 1, 5, 8, 30, 29]] = [42, 42, 42, 6, 7, 8]

    def resolve(ids):
        return np.full(len(ids), b"z", "S14")

    target, indexed, count = labels.reconcile(sid, groups, truth, grid, skeleton, resolve=resolve)
    np.testing.assert_array_equal(target, [1, 2, 2, 0, 1, 2])
    np.testing.assert_array_equal(indexed, [True, False, True, True, True, True])
    assert count == 3
    with pytest.raises(ValueError, match="unregistered"):
        labels.reconcile(
            sid, groups, truth, grid, skeleton, resolve=lambda ids: np.full(len(ids), b"c", "S14")
        )
    truth.sid[1] = 0
    with pytest.raises(ValueError):
        labels.reconcile(sid, groups, truth, grid, skeleton, resolve=resolve)


def test_contact_scope_includes_aliases_beyond_supplied_composition_without_padding(monkeypatch):
    from scripts.discovery import deployment_menu_labels as labels

    fit = SimpleNamespace(sid=np.array([[5, -1], [8, 2]], np.int32))
    monkeypatch.setattr(labels.rel_reader_grade, "rotation_rows", lambda f: (np.array([3]), np.array([4])))
    truth = SimpleNamespace(
        owners=np.arange(4),
        alias_offsets=np.array([0, 0, 1, 3, 4]),
        alias_sid=np.array([3, 5, 4, 1], np.int32),
        sid=np.array([-1, 3, -1, 1], np.int32),
    )
    outcome = labels.contacts(truth, fit)
    np.testing.assert_array_equal(outcome["rotation"], [0, 1, 1, 0])
    np.testing.assert_array_equal(outcome["fixed"], [0, 1, 0, 0])
    np.testing.assert_array_equal(outcome["reader"], [0, 0, 1, 0])
    truth.sid[0] = 7
    with pytest.raises(ValueError):
        labels.contacts(truth, fit)
