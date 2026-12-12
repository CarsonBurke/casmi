"""Arm A holdout allocation and fail-closed input contracts on simulated metadata."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.v33.blind_split import Owner, _bags, _emit_dev, partition


def _owner(i: int, formula: str, *aliases: str) -> Owner:
    key = chr(i + 64) * 14
    return Owner(key, frozenset([key, *aliases]), formula, i, "C2", (100 + i,))


def _split(owners, **options):
    kwargs = dict(
        forward_keys=set(),
        forward_formulas=set(),
        train_keys=set(),
        train_formulas=set(),
        dev_candidates={},
        inconsistent=set(),
    )
    return partition(owners, **(kwargs | options))


def test_formula_family_transitive_closure_and_order_invariance():
    owners = {
        1: _owner(1, "CO"),
        2: _owner(2, "CO"),
        3: replace(_owner(3, "CO2", "alias"), skeleton=2),
        4: _owner(4, "C2H4", "alias"),
        5: _owner(5, "CH4"),
    }
    expected = {1: "dev", 2: "dev", 3: "dev", 4: "dev", 5: "confirm:novel_formula"}
    assert _split(owners, train_formulas={"CO"}) == expected
    assert _split(dict(reversed(owners.items())), train_formulas={"CO"}) == expected


def test_exposure_quarantine_excludes_dev_and_confirmation():
    owners = {
        1: _owner(1, "A", "fwd"),
        2: _owner(2, "A", "train"),
        3: _owner(3, "B", "reserved"),
        4: _owner(4, "A"),
        5: replace(_owner(5, "A"), skeleton=0),
        6: _owner(6, "C"),
        7: _owner(7, "A"),
    }
    result = _split(
        owners,
        forward_keys={"fwd"},
        train_keys={"train"},
        train_formulas={"A"},
        dev_candidates={4: {"reserved"}},
        inconsistent={6},
    )
    assert result == {
        1: "exclude:forward_alias",
        2: "exclude:ranker_candidate",
        3: "confirm:novel_formula",
        4: "exclude:dev_rival",
        5: "exclude:unresolved_skeleton",
        6: "exclude:unverified_identity",
        7: "dev",
    }


def test_retention_does_not_choose_confirmation_owners():
    owners = {i: _owner(i, f"C{i}") for i in range(1, 20)}
    known = {o.formula for o in owners.values()}
    roles = _split(owners, forward_formulas=known)
    assert set(roles.values()) == {"dev", "confirm:seen_by_forward"}
    retained = {i: {owner.key} for i, owner in owners.items()}
    assert _split(owners, forward_formulas=known, dev_candidates=retained) == roles


def _row(i, owner):
    bag = {"owner_id": str(i), "fold_id": 0, "cand_ik14": (owner.key,), "cand_mc_rows": [i], "target": 0}
    meta = {
        "owner_id": str(i),
        "fold_id": 0,
        "regime": "C2",
        "truth_ik14": owner.key,
        "metric_keys": [owner.key],
        "is_true": np.array([1]),
    }
    return i, bag, meta


def test_development_only_readback_and_tamper_detection(tmp_path: Path):
    owners = {1: _owner(1, "CO"), 2: _owner(2, "CO2")}
    hashes = _emit_dev(tmp_path, (_row(i, o) for i, o in owners.items()), {2})
    inputs = {}
    assert [i for i, _, _ in _bags(tmp_path / "dev", inputs, 0, owners)] == [2]
    path = tmp_path / "dev" / next(iter(hashes))
    assert hashes[path.name] == inputs[str(path)]
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="shard changed"):
        list(_bags(tmp_path / "dev", inputs, 0, owners))


@pytest.mark.parametrize("issue", ["owner", "fold", "identity"])
def test_reject_duplicate_owner_or_invalid_fold_or_target(tmp_path: Path, issue):
    owners = {1: _owner(1, "CO")}
    _, bag, meta = _row(1, owners[1])
    copies = 2 if issue == "owner" else 1
    if issue == "fold":
        meta["fold_id"] = 1
    if issue == "identity":
        meta["metric_keys"] = ["another"]
    torch.save({"bags": [bag] * copies, "bag_meta": [meta] * copies}, tmp_path / "bags_shard_0000.pt")
    with pytest.raises(ValueError, match="duplicate|metadata|target"):
        list(_bags(tmp_path, {}, 0, owners))


@pytest.fixture
def bound_run(tmp_path, monkeypatch):
    import hashlib
    import json

    from scripts.v33 import verify_blind_split as verifier

    def write(name: Path) -> Path:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(str(name).encode())
        return path

    paths = [
        verifier.FORWARD,
        verifier.FORWARD.with_name("config.json"),
        verifier.TRUTHS,
        verifier.TRAIN / "bags_shard_0000.pt",
        verifier.SPECTRA / "off.npy",
    ]
    files = [write(p) for p in paths]
    dev = write(Path("split/dev/bags_shard_0000.pt"))
    manifest = dev.parent.parent / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "inputs_sha256": {str(p): verifier._sha(f) for p, f in zip(paths, files, strict=True)},
                "dev_sha256": {dev.name: verifier._sha(dev)},
            }
        )
    )
    monkeypatch.setattr(verifier, "ARM_A_SHA256", hashlib.sha256(manifest.read_bytes()).hexdigest())
    kwargs = dict(
        forward_ckpt=files[0],
        train_shards=[files[3]],
        val_bags=dev.parent,
        val_shards=[dev],
        spectra_store=files[4].parent,
        train_truth_file=files[2],
        warm_start=False,
        init_split_sha256=None,
    )
    return verifier, kwargs


def test_training_accepts_only_a_bound_initializer(bound_run):
    verifier, kwargs = bound_run
    assert verifier.verify_arm_a_split(**kwargs) == verifier.ARM_A_SHA256
    kwargs.update(warm_start=True)
    with pytest.raises(ValueError, match="initializer"):
        verifier.verify_arm_a_split(**kwargs)
    kwargs.update(init_split_sha256=verifier.ARM_A_SHA256)
    assert verifier.verify_arm_a_split(**kwargs) == verifier.ARM_A_SHA256


def test_default_rejects_unfiltered_val_but_unrelated_training_does_not_need_arm_a(bound_run):
    verifier, kwargs = bound_run
    kwargs["val_bags"] = Path("pretrain_25k/val")
    with pytest.raises(ValueError, match="reserve confirmation"):
        verifier.verify_arm_a_split(**kwargs)
    kwargs["forward_ckpt"] = Path("unrelated/model.pt")
    assert verifier.verify_arm_a_split(**kwargs) is None


@pytest.mark.parametrize("bad", ["manifest", "forward", "truths", "spectra", "train", "val", "extra_train"])
def test_training_rejects_mismatched_split_inputs(bound_run, bad):
    verifier, kwargs = bound_run
    path = {
        "manifest": kwargs["val_bags"].parent / "manifest.json",
        "forward": kwargs["forward_ckpt"],
        "truths": kwargs["train_truth_file"],
        "spectra": kwargs["spectra_store"] / "off.npy",
        "train": kwargs["train_shards"][0],
        "val": kwargs["val_shards"][0],
    }
    if bad == "extra_train":
        kwargs["train_shards"] *= 2
    else:
        path[bad].write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest|manifest|registered"):
        verifier.verify_arm_a_split(**kwargs)
