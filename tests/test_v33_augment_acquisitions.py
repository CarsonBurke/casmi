"""Small, owner-local measured scan and post-export quarantine fixtures."""

import json
from collections import Counter
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch
from test_v33_training_slates import served as served

from scripts.v33 import augment_acquisitions as acq
from scripts.v33 import augment_acquisitions_materialize as material
from scripts.v33 import augment_acquisitions_plan as plan
from scripts.v33 import training_slates as train
from scripts.v33 import training_support as support
from scripts.v33.eval_joint_v33_panel import list_bag_shards, load_bags_and_meta
from scripts.v33.reach_audit import ReachAudit


def _r(i, pmz=100.0, ad="[M+H]+", ce=(20.0,), domain="timstof"):
    return plan.Record(i, pmz, domain, "lab", ad, ce)


def _read(row):
    peaks = 0 if row.sid in {0, 7, 8} else row.sid
    return SimpleNamespace(
        raw_mzs=np.array([23.0, 42.0, 67.0, 75.0]) + peaks,
        raw_ints=np.array([1.0, 0.5, 0.4, 0.3]),
        precursor_mz=row.pmz,
        adduct=row.adduct,
        instrument=row.domain,
        ce_ev=row.ce,
    )


def test_added_scans_exclude_spectral_copies_adduct_relabels_and_step_redundancy():
    base = [_r(0), _r(1, ce=(40.0,))]
    candidates = [
        _r(2, ce=(20.0, 40.0)),  # stepped spectrum repeated by the two singles
        _r(3, ce=(10.0,), domain="orbitrap"),
        _r(4, ce=(20.0,)),  # independent peaks but same known condition
        _r(5, 105.0, ce=(55.0,)),  # same ion species at incompatible mass
        _r(6, ce=(60.0,)),
        _r(7, ce=(90.0,)),  # same peaks as 0 under a new CE
        _r(8, 121.98194, "[M+Na]+"),  # same acquired peaks under an alternate carrier
        _r(9, 97.985, "[M-H]-"),
    ]
    counts = Counter()
    same, alt = plan._alternatives(base, candidates, _read, counts)
    assert [r.sid for r in same] == [0, 1, 6]
    assert [r.sid for r in alt] == [0, 1, 9, 6]
    assert counts["stepped_redundancy"] == 1 and counts["copies_of_existing"] == 2
    assert counts["known_condition_repeat"] == 1


def test_duplicate_new_spectra_cannot_fill_multiple_slots():
    same, alt = plan._alternatives([_r(1)], [_r(0, ce=(30.0,)), _r(7, ce=(40.0,))], _read, Counter())
    assert len(same) == 2 and alt is None


def test_redundancy_requires_all_steps_same_adduct_and_instrument():
    partial = [_r(1, ce=(10.0, 20.0)), _r(2, ce=(10.0,))]
    assert plan._repeats(partial + [_r(3), _r(4)]) == (1, 1)
    assert plan._repeats(partial + [_r(3, domain="orbitrap"), _r(4, ad="[M+Na]+")]) == (0, 0)
    assert plan._repeats([_r(1, ce=()), _r(2, ce=())]) == (0, 0)


def test_existing_alternate_beyond_packing_limit_is_moved_before_any_addition():
    base = [_r(i, ce=(10.0 * i,)) for i in range(1, 5)] + [_r(5, 121.98194, "[M+Na]+")]
    same, alt = plan._alternatives(base, [_r(6)], lambda _: pytest.fail("unneeded I/O"), Counter())
    assert same == base and [r.sid for r in alt] == [1, 2, 3, 5, 4]


def test_measured_allocation_approaches_both_margins_and_preserves_originals():
    records = {i: _r(i) for i in range(40)}
    for k in range(10):
        records[10 + k] = _r(10 + k, 121.98194, "[M+Na]+")
    cases = {f"q{i}": ([i], [i, 20 + i, 30 + i], [i, 10 + i, 20 + i, 30 + i]) for i in range(10)}
    first, count = plan.allocate(cases, records)
    reverse, _ = plan.allocate(dict(reversed(cases.items())), records)
    assert first == reverse
    assert count["pmz_target"] == 3 and count["pmz_available"] == 10
    assert sum(plan._multi([records[i] for i in seq]) for seq in first.values()) == 3
    assert all(seq[0] == cases[q][0][0] for q, seq in first.items())


def test_provenance_and_quarantine_fail_before_source_read(monkeypatch):
    source = pl.DataFrame(
        dict(
            owner_id=[17],
            scan_ids=[[0]],
            scan_precursor_mz=[[100.0]],
            scan_adduct=[["[M+H]+"]],
            scan_ce=[[[20.0]]],
            scan_instrument=[["timstof"]],
            scan_raw_mzs=[[[1.0]]],
            scan_raw_ints=[[[0.5]]],
        )
    )
    monkeypatch.setattr(plan, "_catalogue", lambda _: ({}, {17: [1]}, {}))
    monkeypatch.setattr(plan, "Peaks", lambda _: None)
    with pytest.raises(ValueError, match="other owner"):
        material._regenerate(source, [[0, 42]], set())
    with pytest.raises(ValueError, match="quarantined"):
        material._regenerate(source, [[0, 1]], {"17"})


def test_modified_guard_is_rejected(tmp_path, monkeypatch):
    source = pl.DataFrame(dict(owner_id=[17, 28]))
    monkeypatch.setattr(acq, "ROOT", tmp_path)
    p = tmp_path / "quarantine.json"
    train._write(
        p,
        dict(
            plan_sha256=acq.PLAN, allow_promotion=False, n_eligible=1, n_owners=2, excluded={"17": ["alias"]}
        ),
    )
    monkeypatch.setattr(plan, "GUARD", train._sha(p))
    assert plan.excluded(source) == {"17"}
    p.write_text(p.read_text().replace("17", "28"))
    with pytest.raises(ValueError, match="digest"):
        plan.excluded(source)


@pytest.mark.parametrize("blocked", [{"101", "103"}, {"100", "101"}])
def test_post_issuance_quarantine_preserves_all_owner_accounting(tmp_path, served, blocked):
    panel, split, receipt, *_ = served
    out = tmp_path / "fit"
    out.mkdir()
    guard = support.Quarantine(frozenset(blocked), plan.GUARD)
    counts = train._pack(tmp_path, split, panel, receipt, out, quarantine=guard)
    assert counts["n_train_before_quarantine"] == 2
    assert counts["n_quarantined_nonempty"] == int("100" in blocked)
    assert counts["n_candidates"] == 7 and counts["n_hit"] == counts["n_miss"] == 1
    ledger = pl.read_parquet(out / "reach.parquet")
    assert len(ledger) == 4 and ledger["quarantined"].sum() == 2
    assert ledger["in_fit"].sum() == counts["n_train"] == (2 if "100" not in blocked else 1)
    assert counts["n_train_miss"] == 1
    paths = list_bag_shards([out / "train"])
    audit = ReachAudit(out / "reach_manifest.json", paths, k_total=4)
    for p in paths:
        bags, metadata = load_bags_and_meta([p])
        assert all(b.owner_id not in blocked for b in bags)
        audit.observe(p, bags, metadata)
    if "100" not in blocked:
        assert audit.finish()["n_misses"] == 1


def test_mixed_shard_quarantine_preserves_binding_and_hash(tmp_path, served):
    panel, _, _, raw_bags, raw_meta = served
    labels = [
        train._label(b, m, panel.filter(pl.col("id") == b.owner_id).row(0, named=True), set())
        for b, m in zip(raw_bags, raw_meta, strict=True)
    ]
    binding = {"algo": "synthetic"}
    writer = support.SupportWriter(tmp_path, binding, support.Quarantine(frozenset({"102"}), plan.GUARD))
    path = tmp_path / "train/bags_shard_0000.pt"
    writer.write(path.name, [b for b, _ in labels], [m for _, m in labels])
    ledger = panel.with_columns(pl.Series("n_candidates", [3, 0, 4, 0]), pl.Series("n_hits", [1, 0, 0, 0]))
    manifest = {}
    reach, counts = writer.finish(ledger, manifest)
    kept = torch.load(path, weights_only=False, map_location="cpu")
    assert kept["training_cache"] == binding and [b.owner_id for b in kept["bags"]] == ["100"]
    assert [m["owner_id"] for m in kept["bag_meta"]] == ["100"] and kept["bags"][0].target == 2
    assert manifest["shards"] == {path.name: train._sha(path)} and set(manifest["truth_keys"]) == {"100"}
    assert reach["in_fit"].to_list() == [True, False, False, False] and counts["n_train_hit"] == 1
    # Even an excluded and discarded bag must agree with the full accounting roster.
    ledger[2, "truth_key"] = "Y" * 14
    with pytest.raises(ValueError, match="incomplete training annotations"):
        writer.finish(ledger, {})


@pytest.mark.parametrize("fault", ["blocked-row", "entire-fit"])
def test_quarantine_rejects_bad_issued_rows_and_empty_fit(tmp_path, served, monkeypatch, fault):
    panel, split, receipt, *_ = served
    report = json.loads((tmp_path / "report.json").read_text())
    monkeypatch.setattr(train, "_receipt", lambda *_: (receipt, report))
    blocked = {"100", "102"}
    reason = "all training slates quarantined"
    if fault == "blocked-row":
        blocked.remove("102")
        # Corrupt only a slot on the excluded owner, leaving the eligible rows intact.
        path = tmp_path / "export/issued_keys.parquet"
        rows = pl.read_parquet(path)
        rows[0, "mk"] = "Y" * 14
        rows.write_parquet(path)
        reason = "issued drawings misaligned"
    monkeypatch.setattr(plan, "excluded", lambda _: blocked)
    with pytest.raises(ValueError, match=reason):
        train.publish_pack("vanilla", tmp_path, split, panel, None, {})
    assert not (tmp_path / "packed").exists()


def test_alias_guard_export_has_no_partial_or_policy_override(monkeypatch):
    for args in [
        ["export", "--arm", "vanilla"],
        ["export", "--arm", "control", "--max-queries", "1"],
        ["pack"],
    ]:
        monkeypatch.setattr("sys.argv", ["augment", *args])
        with pytest.raises(SystemExit):
            acq.main()


def test_training_exposure_guard_unions_actual_and_potential_reasons(tmp_path, monkeypatch):
    from scripts.v33 import augment_acquisitions_oof as guard

    def s14(names):
        return np.asarray([name * 14 for name in names], dtype="S14")

    # The retriever does not train on A, B or C as primary real inputs.
    # X's spelling A, distilled key B and possible GeMS alternative C still matter.
    src = pl.DataFrame({"owner_id": [1, 2, 3, 4, 5, 6], "key": [k * 14 for k in "ABCDEF"]}).with_columns(
        pl.col("key").alias("truth_ik14"),
        pl.Series("train_ik14s", [[], [], [], [], ["Z" * 14], []], dtype=pl.List(pl.String)),
        pl.Series("truth_aliases", [[]] * 6, dtype=pl.List(pl.String)),
    )
    pl.DataFrame({"key": ["X" * 14], "train_ik14s": [["A" * 14]]}).write_parquet(
        tmp_path / "structures.parquet"
    )
    monkeypatch.setattr(acq, "STORE", tmp_path / "spectra_store")
    ids = (s14("X"), s14("Y"), s14("K"))
    meta = {
        f"n_{role}_{split}": count
        for role in ("real", "distill", "gems")
        for split, count in (("train", 1), ("heldout", 0))
    }
    monkeypatch.setattr(guard, "_spec_sources", lambda path: (ids, s14("B"), s14("C"), meta, {}))
    monkeypatch.setattr(guard, "resolve_ik14_to_skel", lambda arrays: arrays)
    monkeypatch.setattr(
        guard, "oof_folds_for_skel_and_ik14", lambda k, s, n: np.isin(k, s14("ABCDEF")).astype(int)
    )
    audit = guard.quarantine(src, {"D" * 14}, None)
    assert audit["excluded"] == {
        "1": ["spec_real"],
        "2": ["spec_distill"],
        "3": ["possible_gems"],
        "4": ["forward_alias"],
        "5": ["any_alias_outside_fold"],
    }
    assert audit["n_fit_union"] == 3 and audit["n_eligible"] == 1
    meta["n_real_train"] = 2
    with pytest.raises(ValueError, match="counts"):
        guard.quarantine(src, {"D" * 14}, None)


def test_global_mask_preserves_control_and_removes_added_record_and_redeposits(monkeypatch):
    from casmi.v32 import input as raw
    from scripts.v33 import augment_acquisitions_pair as pair

    q = SimpleNamespace(molecule_id="one", scans=(_read(_r(0)), _read(_r(2))))
    monkeypatch.setattr(raw, "load_test_bags", lambda _: [q])
    src = pl.DataFrame({"id": ["one"], "scan_ids": [[0]], "regime": ["C1"], "truth_key": ["A" * 14]})

    def exclusions(scans, keys, own_rows):
        assert len(scans) == 1 and own_rows == [2] and not keys
        return np.array([2, 3])

    lib = SimpleNamespace(
        n_spec=5,
        spec_orig_row=np.arange(5),
        mol_metric_key=np.array([b"A" * 14]),
        spec_mol=np.zeros(5, dtype=int),
        eval_exclusions=exclusions,
    )
    hidden, counts = pair._additional(src, [[0, 2]], lib, [0, 1])
    assert hidden == [0, 1, 2, 3] and counts == dict(n_new=1, n_c1_remaining=1)
    with pytest.raises(ValueError, match="visible original"):
        pair._additional(src, [[0, 2]], lib, [1])


@pytest.mark.parametrize("arm", ["vanilla", "control", "augmented"])
def test_full_pack_route_shares_eligibility(tmp_path, served, monkeypatch, arm):
    panel, split, receipt, *_ = served
    monkeypatch.setattr(acq, "_bound", lambda expected: (tmp_path, split, panel, None, {}))
    monkeypatch.setattr(plan, "excluded", lambda source: {"100", "101"})
    report = json.loads((tmp_path / "report.json").read_text())
    monkeypatch.setattr(train, "_receipt", lambda *_: (receipt, report))
    save, load, sha = torch.save, torch.load, support._sha
    written, hashed = {}, []

    def save_once(obj, path, **kwargs):
        if getattr(path, "parent", None) and path.parent.name == "train":
            assert path.name not in written
            written[path.name] = [b.owner_id for b in obj["bags"]]
        return save(obj, path, **kwargs)

    def no_output_reads(path, *args, **kwargs):
        if getattr(path, "parent", None) and path.parent.name == "train":
            pytest.fail("reopened a serialized output shard")
        return load(path, *args, **kwargs)

    def count_hashes(path):
        hashed.append(path.name)
        return sha(path)

    monkeypatch.setattr(torch, "save", save_once)
    monkeypatch.setattr(torch, "load", no_output_reads)
    monkeypatch.setattr(support, "_sha", count_hashes)
    stats = acq.pack(arm)
    assert list(written.values()) == [["102"]] and hashed == list(written)
    manifest = json.loads((tmp_path / "packed/reach_manifest.json").read_text())
    assert manifest["ledger_sha256"] == train._sha(tmp_path / "packed/reach.parquet")
    assert list(manifest["shards"]) == list(written)
    assert stats["arm"] == arm and stats["n_train_before_quarantine"] == 2 and stats["n_train"] == 1
    assert stats["n_train_miss"] == 1 and stats["n_train_hit"] == 0
    assert pl.read_parquet(tmp_path / "packed/reach.parquet").height == 4
    with pytest.raises(ValueError, match="existing training output"):
        acq.pack(arm)
