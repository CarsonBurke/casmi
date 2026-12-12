"""Synthetic Arm A paired replay tests. No project data or GPU required."""

import fcntl
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from scripts.v33 import confirm_pair as pair


@pytest.fixture
def plan(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pair.ROOT.mkdir(parents=True)
    manifest = pair.ROOT / "manifest.json"
    manifest.write_text("{}")
    monkeypatch.setattr(pair, "ARM_A_SHA256", pair._sha(manifest))
    return pair._plan(pair.RUNS / "l", pair.RUNS / "f", 2)


def test_declare_new_runs_once_only(plan):
    run = Path(plan["runs"]["live"])
    run.mkdir(parents=True)
    (run / "best.pt").touch()
    with pytest.raises(ValueError, match="before training"):
        pair.declare(plan)
    (run / "best.pt").unlink()
    pair.declare(plan)
    with pytest.raises(FileExistsError):
        pair.declare(plan)
    with pytest.raises(ValueError, match="directories"):
        pair._plan(run, Path("/different/run"), 2)
    with pytest.raises(ValueError, match="itself"):
        pair._plan(run, run, 2)


def test_lock_and_restart_only_for_same_pair(plan, monkeypatch):
    pair.declare(plan)
    with pair.DECLARATION.open() as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            pair.replay()

    calls = []

    def compare(plan, *, dev):
        assert not dev
        binding = {"plan": plan, "hashes": ["a", "b"]}
        pair._claim_once(binding)
        calls.append(binding)
        if len(calls) == 1:
            raise RuntimeError("interrupted")
        return {"aggregate": {"n_owners": 10}, "binding": binding}

    monkeypatch.setattr(pair, "_compare", compare)
    with pytest.raises(RuntimeError, match="interrupted"):
        pair.replay()
    assert not pair.RECEIPT.exists()
    with pytest.raises(ValueError, match="already claimed"):
        pair._claim_once(calls[0] | {"hashes": ["b", "a"]})
    result = pair.replay()
    assert json.loads(pair.RECEIPT.read_text()) == result
    with pytest.raises(ValueError, match="spent"):
        pair.replay()
    assert len(calls) == 2


def test_changed_split_or_protocol_stops_replay(plan, monkeypatch):
    pair.declare(plan)
    monkeypatch.setattr(pair, "ARM_A_SHA256", "new")
    with pytest.raises(ValueError, match="protocol or split"):
        pair.replay()
    assert not pair.CLAIM.exists()


def _checkpoint(frozen=False, step=20):
    passed = {"passed": True, "status": "ok"}
    swap_head = dict(
        **passed, same_formula_n_pairs=7, overall_auroc=0.5, per_bag_auroc=0.5, same_formula_auroc=0.5
    )
    val = {
        "eval": {"full_total": {"n_bags": 2951, "n_scored": 2951, "mrr25": 0.4}},
        "k_grad_probe_auc": dict(
            **passed,
            probe_auroc=0.5,
            max_auroc_threshold=0.52,
            bf16_tested=True,
            max_abs_diff=0.0,
            hybrid_max_abs_diff=0.0,
            pre_sub_passed=True,
            pre_sub_max_rel_diff=0.001,
            pre_sub_max_rel_limit=0.05,
        ),
        "joint_sf_swap": dict(
            **passed, max_auroc_threshold=0.52, ll_phys=swap_head.copy(), ll_total=swap_head
        ),
        "train_truth_rival_bias": dict(
            **passed, n_compared_bags=8, mean_bag_bias_nats=0.04, max_bias_threshold_nats=0.15
        ),
    }
    audit = dict(
        blind_split_sha256=pair.ARM_A_SHA256,
        train_folds=[1],
        val_folds=[0],
        n_train_bags=5355,
        n_val_bags=2951,
        owner_overlap=0,
        ik14_overlap=0,
        skeleton_checked=True,
        forward_excluded_folds=[0, 1],
        val_exclusion_status="verified_oof_fold_excluded",
        allow_in_sample_forward_train=False,
    )
    history = [
        dict(epoch=1, steps=10, gates_passed=False, failed_gates=["earlier failure"]),
        dict(epoch=2, steps=step, val=val, gates_passed=True, failed_gates=[]),
    ]
    args = dict(
        out_dir=str(pair.RUNS / ("f" if frozen else "l")),
        epochs=2,
        max_steps=0,
        init_joint_ckpt=None,
        mol_store=None,
        freeze_forward=frozen,
        k_grad_truth_policy="label_blind",
        no_identical_numerics=False,
        allow_unverified_forward_ckpt=False,
        allow_in_sample_forward_train=False,
        allow_no_pretrain_truth_audit=False,
        ema_decay=0.99,
    )
    ck = dict(
        training_args=args,
        epoch=2,
        step=step,
        history=history,
        model_state_dict={"w": torch.ones(2)},
        ema_model_state_dict={"w": torch.zeros(2)},
        ema_state_dict={"num_updates": step, "decay": 0.99, "shadow": {"w": torch.zeros(2)}},
        optimizer_state_dict={"lr": 0.1},
        train_truth_ik14s=["train"],
        blind_split_sha256=pair.ARM_A_SHA256,
        joint_cfg={"freeze_forward": frozen, "k_total": 128},
        pairformer_cfg={},
        forward_cfg={},
    )
    summary = dict(
        training_args=args,
        blind_split_sha256=pair.ARM_A_SHA256,
        disjointness_audit=audit,
        final_step=step,
        freeze_forward=frozen,
        history=history,
    )
    return ck, summary


def _save(plan, role, step=20):
    ck, summary = _checkpoint(role == "frozen", step)
    run = Path(plan["runs"][role])
    run.mkdir(parents=True, exist_ok=True)
    torch.save(ck, run / "last.pt")
    (run / "summary.json").write_text(json.dumps(summary))


def test_preflight_requires_matched_updates_and_binds_both_files(plan):
    _save(plan, "live")
    _save(plan, "frozen", step=21)
    with pytest.raises(ValueError, match="unmatched steps"):
        pair._preflight(plan)
    _save(plan, "frozen")
    binding, truths = pair._preflight(plan)
    assert binding["steps"] == [10, 20]
    assert truths == {"train"}
    for role, path in plan["runs"].items():
        for file in ("last.pt", "summary.json"):
            assert pair._sha(Path(path) / file) == binding["hashes"][role][file]


@pytest.mark.parametrize(
    "corruption",
    [
        "wrong_role",
        "old_epoch",
        "warmstart",
        "capped",
        "missing_ema",
        "stale_ema",
        "swapped_ema",
        "history",
        "overlap",
        "split",
        "failed",
        "vacuous",
        "loose",
        "nan",
        "partial_dev",
    ],
)
def test_last_checkpoint_rejects_bad_gates_or_provenance(corruption):
    ck, summary = _checkpoint()
    final = ck["history"][-1]
    val = final["val"]
    if corruption == "wrong_role":
        ck["joint_cfg"]["freeze_forward"] = True
    elif corruption == "warmstart":
        ck["training_args"]["init_joint_ckpt"] = "x.pt"
    elif corruption == "capped":
        ck["training_args"]["max_steps"] = 20
    elif corruption == "old_epoch":
        ck["epoch"] = 1
    elif corruption == "missing_ema":
        ck["ema_model_state_dict"] = None
    elif corruption == "stale_ema":
        ck["ema_state_dict"]["num_updates"] -= 1
    elif corruption == "swapped_ema":
        ck["ema_model_state_dict"] = ck["model_state_dict"]
    elif corruption == "history":
        summary["history"] = []
    elif corruption == "overlap":
        summary["disjointness_audit"]["owner_overlap"] = 1
    elif corruption == "split":
        summary["blind_split_sha256"] = "wrong"
    elif corruption == "failed":
        final["gates_passed"] = False
    elif corruption == "vacuous":
        val["joint_sf_swap"]["ll_phys"]["same_formula_n_pairs"] = 0
    elif corruption == "loose":
        val["k_grad_probe_auc"]["max_auroc_threshold"] = 1.0
    elif corruption == "nan":
        val["train_truth_rival_bias"]["mean_bag_bias_nats"] = np.nan
    elif corruption == "partial_dev":
        val["eval"]["full_total"]["n_scored"] -= 1
    with pytest.raises(ValueError):
        pair._eligibility(ck, summary, "live", 2)


def test_family_graph_keeps_excluded_bridges_and_denies_overlap():
    def owner(i, f, sk):
        return pair.Owner(str(i), frozenset([str(i)]), f, sk, "C2", (i,))

    source = {1: owner(1, "F", 1), 2: owner(2, "F", 2), 3: owner(3, "B", 2), 4: owner(4, "C", 4)}
    roles = {1: "confirm:novel_formula", 2: "exclude:forward_alias", 3: "confirm:seen_by_forward", 4: "dev"}
    assert pair._families(source, roles, False) == {1: 1, 3: 1}
    assert pair._families(source, roles, True) == {4: 4}
    with pytest.raises(ValueError, match="shared family"):
        pair._families(source, roles | {3: "dev"}, False)


def test_cluster_mrr_all_owners_and_ties():
    # IDs 10 and 20 share one family and have opposite effects. Sampling them
    # independently would give a different interval. IDs 40 and 50 are absent.
    families = {10: 1, 20: 1, 30: 2, 40: 2, 50: 2}
    meta = [dict(owner_id=str(i), metric_keys=["t", "r"], is_true=[1, 0]) for i in (20, 30, 10)]
    scores = np.array([[0, 1], [1, 0], [1, 0], [1, 1], [1, 0], [0, 1]], float)
    result = pair._aggregate(families, {10, 20, 30}, meta, scores)
    assert result["n_zero_absent"] == 2
    assert result["n_owners"] == 5
    assert result["live_mrr25"] == 0.45
    assert result["frozen_mrr25"] == 0.4
    assert result["delta_live_minus_frozen"] == pytest.approx(0.05)
    assert result["paired_family_ci95"] == pytest.approx([0.0, 0.25 / 3])
    with pytest.raises(ValueError, match="owners"):
        pair._aggregate(families, {10, 20, 30}, meta[:-1], scores)
    scores[1, 1] = np.nan
    with pytest.raises(ValueError, match="invalid scores"):
        pair._aggregate(families, {10, 20, 30}, meta, scores)


def test_pair_reuses_pack_and_rejects_padding_or_unhidden_target():
    sub = [SimpleNamespace(cand_mc_rows=list(range(k)), target=-1) for k in [2, 1]]
    packed = object()

    def model(sub, ms, spectra, *, prepacked_all):
        assert prepacked_all is packed
        return {
            "ll_total": torch.tensor([[3.0, 2.0], [1.0, torch.nan]]),
            "cand_valid": torch.tensor([[True, True], [True, False]]),
        }

    def bad(*args, **kwargs):
        return model(*args, **kwargs) | {"cand_valid": torch.ones((2, 2), dtype=torch.bool)}

    def run(models):
        return pair._paired_forward(sub, models, None, None, [(sub, packed)])

    np.testing.assert_array_equal(run([model, model]), [[3, 3], [2, 2], [1, 1]])
    with pytest.raises(ValueError, match="different slates"):
        run([model, bad])
    with pytest.raises(ValueError, match="mask differs"):
        run([bad, bad])
    sub[0].target = 1
    with pytest.raises(ValueError, match="mismatched"):
        run([model, model])


def _fake_split(monkeypatch):
    monkeypatch.setattr(pair, "COVERAGE", {"development": (1, 1), "confirmation": (2, 1)})
    roster = pair.SLATES / "owners_selected.parquet"
    query = pair.SLATES / "queries/part-0000000-f0.parquet"
    query.parent.mkdir(parents=True)
    pl.DataFrame(
        {
            "fold_id": [0, 0, 0],
            "mol_id": [10, 11, 12],
            "key": ["u", "v", "w"],
            "train_ik14s": [["u"], ["v"], ["w"]],
            "formula": ["A", "B", "B"],
            "family_id": ["skel:10", "skel:11", "skel:12"],
            "regime": ["C2"] * 3,
            "bag_scan_ids": [[1], [2], [3]],
        }
    ).write_parquet(roster)
    pl.DataFrame({"owner_id": [10, 11, 12], "truth_aliases": [["u"], ["v-alias"], ["w"]]}).write_parquet(
        query
    )
    bags, meta = [], []
    for i, key in ((10, "u"), (11, "v")):
        bags.append(
            dict(
                fold_id=0,
                owner_id=str(i),
                target=0,
                cand_ik14=[key, "x"],
                cand_mc_rows=[i, 99],
                formula_ids=[0, 0],
                scan_ids=[i],
                bag_formula="A" if i == 10 else "B",
            )
        )
        meta.append(
            dict(
                query_id=f"q{i}",
                owner_id=str(i),
                fold_id=0,
                regime="C2",
                metric_keys=[key, "x"],
                truth_ik14=key,
                is_true=[1, 0],
                is_c3=[0, 0],
                smiles=["x", "y"],
                formulas=["A", "B"],
            )
        )
    val = pair.BAGS / "pretrain_25k/val/bags_shard_0000.pt"
    dev = pair.ROOT / "dev/bags_shard_0000.pt"
    for shard, n in ((val, 2), (dev, 1)):
        shard.parent.mkdir(parents=True)
        torch.save({"bags": bags[:n], "bag_meta": meta[:n]}, shard)
    return {
        "inputs_sha256": {str(p): pair._sha(p) for p in (roster, query, val)},
        "roles": {"10": "dev", "11": "confirm:novel_formula", "12": "confirm:novel_formula"},
        "retained_owners": [10, 11],
        "dev_sha256": {dev.name: pair._sha(dev)},
    }, val


def test_roster_replays_only_reserved_rows_and_dev_never_reads_original_val(plan, monkeypatch):
    split, val = _fake_split(monkeypatch)
    families, retained, bags, meta = pair._roster(split, dev=False, train_keys={"train"})
    assert families == {11: 11, 12: 11} and retained == {11}
    assert len(bags) == 1 and [m["owner_id"] for m in meta] == ["11"]
    assert bags[0].target == -1 and bags[0].owner_id == bags[0].bag_formula == ""
    with pytest.raises(ValueError, match="training overlap"):
        pair._roster(split, dev=False, train_keys={"v-alias"})
    val.write_bytes(b"corrupt")
    for _ in range(2):
        dev = pair._roster(split, dev=True, train_keys={"train"})
        assert dev[:2] == ({10: 10}, {10})
    assert not pair.CLAIM.exists() and not pair.RECEIPT.exists()
    with pytest.raises(ValueError, match="shard changed"):
        pair._roster(split, dev=False, train_keys={"train"})
    val.unlink()
    with pytest.raises(ValueError, match="unregistered"):
        pair._roster(split, dev=False, train_keys={"train"})
