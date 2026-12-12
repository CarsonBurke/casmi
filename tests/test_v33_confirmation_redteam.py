"""Check dev-only alias sensitivity against the trainer's rival audit on synthetic data."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from casmi.v33.joint_forward_pairformer import JointBagSpec, audit_train_truth_rival_bias
from scripts.v33 import dev_bias_aliases as audit


def test_valid_formula_evidence_survives_the_same_formula_swap():
    """A pooled swap failure alone does not identify a label leak."""
    import torch

    from casmi.v33.joint_forward_pairformer import audit_joint_same_formula_swap

    # A and B are positional isomers. Their mass alone cannot distinguish them.
    # C and D are other formulas retrieved under alternative mass hypotheses.
    bags = [
        JointBagSpec(np.arange(4), np.array([0, 0, 1, 2]), np.array([i]), target=i, bag_formula="F")
        for i in range(2)
    ]

    class MassOnly(torch.nn.Module):
        def forward(self, batch, ms, spectra, **_):
            # The scorer reads only the scan mass and the mass of each candidate.
            query = spectra[[b.scan_ids[0] for b in batch]]
            candidates = ms[np.stack([b.cand_mc_rows for b in batch])]
            score = -(query[:, None] - candidates).abs()
            return dict(
                ll_phys=score,
                ll_total=score,
                cand_valid=torch.ones_like(score, dtype=torch.bool),
                same_formula=candidates[:, None, :] == candidates[:, :, None],
                target=torch.tensor([b.target for b in batch]),
            )

    result = audit_joint_same_formula_swap(
        MassOnly().eval(),
        bags,
        torch.tensor([100.0, 100.0, 102.0, 103.0]),
        torch.tensor([100.0, 100.0]),
        n_perms=1,
    )
    assert result["ll_phys"]["same_formula_auroc"] == 0.5
    assert result["ll_phys"]["per_bag_auroc"] == round(2.5 / 3, 4)
    assert result["ll_phys"]["overall_auroc"] == round(2.5 / 3, 4)
    assert not result["passed"]


def test_population_expands_only_retained_ranker_and_declared_forward_aliases(tmp_path, monkeypatch):
    import polars as pl
    import torch

    from scripts.v33 import train_joint_v33 as train
    from scripts.v33.blind_split import _sha

    monkeypatch.chdir(tmp_path)
    roster = audit.SLATES / "owners_selected.parquet"
    fit = audit.SLATES / "queries" / "fixture-f1.parquet"
    fit.parent.mkdir(parents=True)
    audit.TRAIN.mkdir(parents=True)
    pl.DataFrame(
        dict(
            fold_id=[0, 1, 1],
            mol_id=[1, 2, 3],
            key=["dev", "fit", "miss"],
            train_ik14s=[["a"], ["b"], ["c"]],
            formula=["F"] * 3,
            regime=["C2"] * 3,
            bag_scan_ids=[[1], [2], [3]],
        )
    ).write_parquet(roster)
    pl.DataFrame(dict(owner_id=[2, 3], truth_aliases=[["alias"], ["unused"]])).write_parquet(fit)
    shard = audit.TRAIN / "bags_shard_0000.pt"
    bag = dict(owner_id="2", fold_id=1, cand_ik14=["decoy", "raw"], cand_mc_rows=[1, 2], target=1)
    meta = dict(
        owner_id="2", fold_id=1, regime="C2", truth_ik14="fit", metric_keys=["decoy", "fit"], is_true=[0, 1]
    )
    torch.save({"bags": [bag], "bag_meta": [meta]}, shard)
    audit.TRUTHS.write_text("base\n")
    monkeypatch.setattr(train, "collect_forward_pretrain_truth_ik14s", lambda _: (set(), []))

    def forward(owners, read):
        assert owners["fold_id"].to_list() == [1, 1]
        read["forward"] = "digest"
        return [10, 20], {"base", "external", "forward_alias"}, set()

    monkeypatch.setattr(audit, "_forward_population", forward)
    inputs = {str(p): _sha(p) for p in [roster, fit, shard]}
    inputs["forward"] = "digest"
    inputs[str(audit.SLATES / "queries" / "unread-f0.parquet")] = "forbidden"
    split = {"inputs_sha256": inputs, "counts": {"train_retained": 1}}
    narrow, expanded = audit._positive_sets(split)
    assert narrow == {"BASE", "RAW"}
    assert expanded == narrow | {"B", "ALIAS", "FIT", "EXTERNAL", "FORWARD_ALIAS"}
    inputs["forward"] = "different"
    with pytest.raises(ValueError, match="different Forward population"):
        audit._positive_sets(split)


@pytest.fixture
def slates():
    bags, meta = [], []
    for i, (raw, keys, formulas) in enumerate(
        [
            ("TRANX", "TRANX", [0, 0, 0, 0, 1]),
            ("TNR", "TNR", [0, 0, 0]),
            ("TUV", "TAV", [0, 0, 0]),
            ("TRA", "TRA", [0, 0, 0]),
        ]
    ):
        bags.append(
            JointBagSpec(
                np.arange(len(raw)),
                np.array(formulas),
                np.array([i]),
                target=0,
                cand_ik14=tuple(raw),
                bag_formula="F",
                owner_id=str(i),
                fold_id=0,
            )
        )
        meta.append(
            dict(
                query_id=str(i),
                owner_id=str(i),
                metric_keys=list(keys),
                smiles=list(keys),
                formulas=formulas,
                is_true=np.arange(len(raw)) == 0,
                is_c3=np.zeros(len(raw), bool),
            )
        )
    physical = np.array([[20, 4, 2, 0, 100], [30, 3, 2, 0, 0], [99, 2, 0, 0, 0], [80, 1, 4, 0, 0]], float)
    valid = np.arange(5)[None, :] < np.array([len(b.cand_mc_rows) for b in bags])[:, None]
    return bags, meta, {"cleared_ll_phys": physical, "cand_valid": valid}


def test_alias_count_and_bias_change_have_identical_score_support(slates):
    bags, meta, scores = slates
    # T and X are registered, but the target and a different formula never count as rivals.
    narrow, expanded = set("TRX"), set("TRXA")
    report = audit.sensitivity(bags, meta, narrow, expanded, scores)
    assert report["n_common_bags"] == 2 and report["n_same_formula_rivals"] == 9
    raw, alias, both = report["definitions"].values()
    # Use the trainer's actual gate without any forward pass.
    stub = SimpleNamespace(training=False, eval=lambda: None, joint_cfg=SimpleNamespace(k_total=128))
    for row, keys in ((raw, narrow), (alias, expanded)):
        base = audit_train_truth_rival_bias(
            stub, bags, None, None, keys, score_override=scores["cleared_ll_phys"]
        )
        for name in ("n_compared_bags", "n_seen_rivals", "n_unseen_rivals"):
            assert row[name] == base[name]
        assert round(row["mean_bag_bias_nats"], 4) == base["mean_bag_bias_nats"]
    assert [x["all_seen_instances"] for x in (raw, alias, both)] == [3, 5, 6]
    assert [x["n_compared_bags"] for x in (raw, alias, both)] == [3, 2, 3]
    assert both["mean_bag_bias_nats"] == pytest.approx((3 - 1 + 2) / 3)
    # Isolate a genuine reclassification effect from changed case mix.
    assert raw["common_bias_nats"] == alias["common_bias_nats"] == both["common_bias_nats"] == 1


def test_metadata_only_mode_never_fabricates_a_bias(slates):
    bags, meta, _ = slates
    report = audit.sensitivity(bags, meta, set(), {"A"})
    assert report["n_common_bags"] == 0
    assert all("mean_bag_bias_nats" not in row for row in report["definitions"].values())


@pytest.mark.parametrize("error", ["scores", "mask", "target", "population"])
def test_dev_alias_audit_rejects_changed_inputs(slates, error):
    bags, meta, scores = slates
    if error == "scores":
        scores["cleared_ll_phys"][0, 1] = np.nan
    elif error == "mask":
        scores["cand_valid"][0, 1] = False
    elif error == "target":
        bags[0] = replace(bags[0], target=2)
    with pytest.raises(ValueError):
        audit.sensitivity(bags, meta, {"R"}, {"A"} if error == "population" else {"R", "A"}, scores)


def test_audit_opens_only_dev_shards_and_hides_labels(slates, monkeypatch):
    from scripts.v33 import eval_joint_v33_panel as panel

    bags, meta, scores = slates
    split = {
        "dev_sha256": {"first.pt": "digest"},
        "roles": {**{str(i): "dev" for i in range(4)}, "4": "confirm:novel_formula"},
        "retained_owners": list(range(5)),
    }
    monkeypatch.setattr(audit, "_verified_split", lambda: split)
    monkeypatch.setattr(audit, "_positive_sets", lambda _: ({"R"}, {"R", "A"}))
    monkeypatch.setattr(audit, "COVERAGE", {"development": (4, 4)})

    def loader(paths):
        assert paths == [audit.ROOT / "dev" / "first.pt"]
        return bags, meta

    monkeypatch.setattr(panel, "load_bags_and_meta", loader)

    def replay(hidden):
        assert len(hidden) == 4
        assert all(b.target == b.fold_id == -1 and not b.owner_id and not b.bag_formula for b in hidden)
        return scores

    report = audit.audit(replay)
    assert report["allow_promotion"] is False
    assert report["sensitivity"]["n_bags"] == 4
    split["roles"]["0"] = "confirm:novel_formula"
    with pytest.raises(ValueError, match="development cohort"):
        audit.audit(replay)
