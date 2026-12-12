"""Falsify shortcuts in paired isomer training. All fixtures are synthetic."""

import hashlib
import json
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch
from test_joint_forward_pairformer_v33 import _make_joint_model
from test_joint_forward_pairformer_v33 import toy_world as toy_world

from casmi.v33.exchange import ExchangeEpoch, ExchangePool, exchange_inputs, exchange_terms
from scripts.v33 import train_joint_v33 as trainer
from scripts.v33.exchange_support import Support


def _meta(bag):
    return {
        "formulas": ["C6H12O2" if idx < 5 else "C5H10O2" for idx in bag.cand_mc_rows],
        "metric_keys": list(bag.cand_ik14),
        "is_true": np.arange(len(bag.cand_mc_rows)) == bag.target,
        "owner_id": bag.owner_id,
    }


def _pool(world):
    pool = ExchangePool(world["packed"])
    for bag in world["bags"]:
        pool.add(bag, _meta(bag))
    return pool


def test_signed_margin_and_gradient_cancel_popularity_and_query_difficulty():
    scores = torch.tensor([[3.0, 2.0], [2.0, 4.0], [4.0, 2.0], [4.0, 3.0]], requires_grad=True)
    cols = [0, 1]
    terms = exchange_terms(scores, cols)
    offset = torch.tensor([[30.0], [-12.0], [10.0], [3.0]]) + torch.tensor([5.0, -2.0])
    shifted = exchange_terms(scores + offset, cols)
    for name in ("margin", "exchange_ce"):
        torch.testing.assert_close(shifted[name], terms[name])
    assert shifted["single_ce"] > terms["single_ce"]
    terms["exchange_ce"].backward()
    g = scores.grad.view(-1, 2, 2)
    assert torch.count_nonzero(g) == 8
    for axis in (1, 2):
        torch.testing.assert_close(g.sum(axis), torch.zeros(2, 2), atol=1e-6, rtol=0.0)


def test_spectrum_exchange_sign_and_identical_or_mass_only_null():
    scores = torch.tensor([[9.0, 0.0], [3.0, 0.0]])
    terms = exchange_terms(scores, [0])
    assert terms["one_sided"] == 1 and terms["both_correct"] == 0
    assert terms["margin"] == 6 and terms["single_ce"] > 1.5
    assert exchange_terms(scores.flip(0), [0])["margin"] == -6
    assert exchange_terms(scores.flip(1), [1])["margin"] == 6
    # Same-formula candidate masses leave only a query-specific offset.
    for null in [scores[[0, 0]], torch.tensor([[5.0, 5.0], [2.0, 2.0]])]:
        t = exchange_terms(null, [0])
        assert t["margin"] == 0 and t["wrong_or_tied"] == 1
        assert float(t["exchange_ce"]) == pytest.approx(np.log(2))
    assert exchange_terms(torch.eye(2), [0])["both_correct"] == 1


def test_balance_is_relative_nll_for_distinct_winners_and_is_assignment_blind():
    scores = torch.tensor([[9.0, 0.0], [3.0, 0.0]])
    assert "balance" not in exchange_terms(scores, [0])
    terms = exchange_terms(scores, [0], include_balance=True)
    assert terms["abs_intercept"] == 6

    def log_distinct(values):
        p = values.double().softmax(dim=1)
        return torch.log(p[0] @ p[1].flip(0))

    centered = scores - scores.mean(dim=0)
    expected = log_distinct(centered) - log_distinct(scores)
    torch.testing.assert_close(terms["balance"], expected.float())
    offset = torch.tensor([[23.0], [-18.0]])
    for alt in (scores.flip(0), scores.flip(1), scores + offset):
        for col in (0, 1):
            changed = exchange_terms(alt, [col], include_balance=True)
            torch.testing.assert_close(changed["balance"], terms["balance"])


def test_balance_gradient_is_only_the_shared_structure_component_of_both_losses():
    scores = torch.tensor([[9.0, 0.0], [3.0, 0.0], [3.0, 1.0], [0.0, 1.0]], requires_grad=True)
    terms = exchange_terms(scores, [0, 1], temperature=2.0, include_balance=True)
    single = torch.autograd.grad(terms["single_ce"], scores, retain_graph=True)[0].view(2, 2, 2)
    grad = torch.autograd.grad(terms["balance"], scores)[0].view(2, 2, 2)
    torch.testing.assert_close(grad, 2 * single.mean(1, keepdim=True).expand_as(grad))
    torch.testing.assert_close(grad[:, 0], grad[:, 1], atol=0, rtol=0)
    torch.testing.assert_close(grad.sum(2), torch.zeros(2, 2), atol=0, rtol=0)


def test_balance_can_recover_one_strong_and_one_losing_direction_without_changing_assignment():
    scores = torch.tensor([[9.0, 0.0], [3.0, 0.0]], requires_grad=True)
    before = exchange_terms(scores, [0], include_balance=True)
    assert before["one_sided"] == 1 and before["both_correct"] == 0
    before["balance"].backward()
    after = exchange_terms(scores.detach() - 4 * scores.grad, [0], include_balance=True)
    assert after["both_correct"] == 1
    assert after["abs_intercept"] < before["abs_intercept"]
    torch.testing.assert_close(after["margin"], before["margin"])


@pytest.mark.parametrize("direction", [1, -1, 0])
def test_no_reward_for_amplifying_already_balanced_or_wrong_reversal(direction):
    scores = (torch.eye(2) * direction * 20).requires_grad_()
    terms = exchange_terms(scores, [0], include_balance=True)
    assert terms["both_correct"] == (direction == 1)
    assert terms["balance"] == 0
    terms["balance"].backward()
    assert torch.count_nonzero(scores.grad) == 0


def test_balance_stays_finite_at_extremes_and_positive_near_zero():
    for v in (1e-5, 1e4):
        scores = torch.tensor([[v, 0.0], [v, 0.0]], dtype=torch.bfloat16, requires_grad=True)
        terms = exchange_terms(scores, [0], include_balance=True)
        assert torch.isfinite(terms["balance"]) and terms["balance"] > 0
        terms["balance"].backward()
        assert torch.isfinite(scores.grad).all() and torch.all(scores.grad[:, 0] > 0)


@pytest.mark.parametrize(
    "field", ["adduct_id", "lib_id", "domain_id", "charge", "ce", "missing_ce", "instrument"]
)
def test_requires_identical_acquisition_including_stepped_energy(toy_world, field):
    x, y = toy_world["bags"][:2]
    sp = toy_world["packed"]
    if field == "instrument":
        y = replace(y, scan_instrument_ids=np.full_like(y.scan_ids, 99))
    elif field in ("ce", "missing_ce"):
        ce = sp.ce.copy()
        if field == "ce":
            ce[y.scan_ids, 1] = 42.0
        else:
            ce[:] = np.nan
        sp = replace(sp, ce=ce)
    else:
        values = getattr(sp, field).copy()
        values[y.scan_ids] += 10
        sp = replace(sp, **{field: values})
    pool = ExchangePool(sp)
    for bag in (x, y):
        pool.add(bag, _meta(bag))
    with pytest.raises(ValueError, match="No acquisition-matched"):
        pool.roster(42)


@pytest.mark.parametrize("case", ["formula", "alias", "issued", "owner", "scan", "row", "miss"])
def test_no_cross_formula_alias_or_shared_observation(toy_world, case):
    x, y = toy_world["bags"][:2]
    x_meta = _meta(x)
    if case == "formula":
        y = replace(toy_world["bags"][2], bag_formula=x.bag_formula, formula_ids=x.formula_ids)
    elif case == "alias":
        x_meta["is_true"][1] = True  # a secondary accepted alias equals y's identity
    elif case == "issued":
        x_meta["issued_keys"] = list(x.cand_ik14)
        x_meta["issued_keys"][0] = y.cand_ik14[0]
    elif case == "owner":
        y = replace(y, owner_id=x.owner_id)
    elif case == "scan":
        y = replace(y, scan_ids=x.scan_ids)
    elif case == "row":
        y = replace(y, cand_mc_rows=x.cand_mc_rows)
    else:
        y = replace(y, target=-1)
    pool = ExchangePool(toy_world["packed"])
    pool.add(x, x_meta)
    pool.add(y, _meta(y))
    with pytest.raises(ValueError, match="No acquisition-matched"):
        pool.roster(1)


def test_pair_construction_strips_labels_and_uses_only_shared_acquisition(toy_world):
    pool = _pool(toy_world)
    pairs = pool.roster(87)
    assert pairs == pool.roster(87) and len(pairs) == 2
    assert len({s.owner for pair in pairs for s in (pair.x, pair.y)}) == 4
    assert {pool.roster(seed)[0].x_col for seed in range(20)} == {0, 1}
    for pair in pairs:
        x, y = exchange_inputs([pair])
        assert x.cand_mc_rows[pair.x_col] == pair.x.row
        assert y.cand_mc_rows[1 - pair.x_col] == pair.y.row
        np.testing.assert_array_equal(x.cand_mc_rows, y.cand_mc_rows)
        for obs in (x, y):
            assert obs.target == -1 and not obs.owner_id and not obs.bag_formula
            assert obs.is_gen is obs.templates is obs.cand_ik14 is None
            assert obs.ctx_feat is obs.cand_phys_extra is None
            assert len(obs.scan_ids) == 1 and obs.formula_ids.tolist() == [0, 0]


@pytest.mark.parametrize("changed", ["key", "formula", "drawing", "none"])
def test_binary_roster_is_distinct_from_mutual_same_graph_coverage(toy_world, changed):
    x, y = toy_world["bags"][:2]
    # x already offers y's answer. Give y one version of x's drawing.
    pool = Support(toy_world["packed"])
    meta = _meta(y)
    if changed != "key":
        meta["metric_keys"][2] = x.cand_ik14[x.target]
    if changed == "formula":
        meta["formulas"][2] = "different"
    if changed != "drawing":
        rows = y.cand_mc_rows.copy()
        rows[2] = x.cand_mc_rows[x.target]
        y = replace(y, cand_mc_rows=rows)
    pool.add(x, _meta(x))
    pool.add(y, meta)
    report = pool.report()
    assert report["matched_owners"] == 2
    assert sum(e["pairs"] for e in report["epochs"]) == 5
    distinct = report["distinct"]
    assert distinct["pairs"] == 1
    assert distinct["mutual_key"] == int(changed != "key")
    assert distinct["mutual_drawing"] == int(changed == "none")
    assert distinct["one_drawing"] == int(changed != "none")


@pytest.mark.parametrize("balance", [False, True])
def test_loss_updates_live_forward_and_judge_with_main_rng_restored(toy_world, balance):
    model = _make_joint_model(len(toy_world["adducts"]), k_grad=1, dropout=0.15).train()
    pool = _pool(toy_world)
    epoch = ExchangeEpoch(pool, seed=45)
    before = torch.get_rng_state()
    kwargs = dict(
        w_single=0.0,
        w_exchange=float(not balance),
        w_balance=float(balance),
        batch_pairs=1,
        temperature=1.0,
        use_bf16=False,
    )
    for processed in [1, 2, 4]:
        epoch.backward(model, toy_world["ms"], toy_world["packed"], processed_bags=processed, **kwargs)
    report = epoch.report()
    assert ("balance" in report) == balance
    assert torch.equal(before, torch.get_rng_state())
    assert report["pairs"] == report["updates"] == report["eligible_pairs"] == 2
    assert report["wrong_or_tied"] + report["one_sided"] + report["both_correct"] == 1
    for module in (model.forward_model, model.pairformer):
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert any(torch.count_nonzero(g) for g in grads)


def test_identical_scan_null_in_real_model(toy_world):
    # Deliberate intervention after matching. No candidate slot or bag index
    # should reveal which side originally owned the substituted measurement.
    model = _make_joint_model(len(toy_world["adducts"]), dropout=0.0).eval()
    pair = _pool(toy_world).roster(2)[0]
    bags = exchange_inputs([pair])
    bags[1] = replace(bags[1], scan_ids=bags[0].scan_ids)
    with torch.no_grad():
        logits = model(bags, toy_world["ms"], toy_world["packed"], clear_priors=True)["ll_phys"]
    torch.testing.assert_close(logits[0], logits[1], atol=1e-6, rtol=0)
    terms = exchange_terms(logits, [pair.x_col])
    assert abs(float(terms["margin"])) < 1e-6
    assert float(terms["exchange_ce"]) == pytest.approx(np.log(2))


def test_chunking_does_not_change_gradient_denominator(toy_world):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(0.25))

        def forward(self, bags, ms, spectra, *, generator, k_grad_override, clear_priors):
            assert k_grad_override == 2 and clear_priors
            data = np.stack([b.cand_mc_rows * b.scan_ids[0] for b in bags])
            return {"ll_phys": torch.tensor(data, dtype=torch.float32) * self.scale}

    def grad(batch_pairs):
        model = Model()
        epoch = ExchangeEpoch(_pool(toy_world), seed=42)
        epoch.backward(
            model,
            toy_world["ms"],
            toy_world["packed"],
            processed_bags=4,
            w_single=0.25,
            w_exchange=0.5,
            w_balance=0.125,
            batch_pairs=batch_pairs,
            temperature=2.0,
            use_bf16=False,
        )
        assert model.scale.grad != 0
        return model.scale.grad

    torch.testing.assert_close(grad(1), grad(2))


def test_shard_loader_requires_aligned_positive_labels_and_skips_misses(toy_world, tmp_path):
    pool = ExchangePool(toy_world["packed"])
    path = tmp_path / "shard.pt"
    x, y = toy_world["bags"][:2]
    torch.save({"bags": [x]}, path)
    assert trainer.load_joint_bags(path)[0].owner_id == x.owner_id
    with pytest.raises(ValueError, match="bag_meta"):
        trainer.load_joint_bags(path, exchange_pool=pool)
    torch.save({"bags": [x], "bag_meta": [_meta(y)]}, path)
    with pytest.raises(ValueError, match="owner mismatch"):
        trainer.load_joint_bags(path, exchange_pool=pool)
    wrong = _meta(x)
    wrong["is_true"][0] = False
    with pytest.raises(ValueError, match="disagrees"):
        pool.add(x, wrong)
    pool.add(replace(y, target=-1), {})
    assert not pool.cells


def test_opt_in_cli_cross_shard_train_epoch_with_partial_accumulation(toy_world, tmp_path):
    x, y, z = toy_world["bags"][:3]
    model = _make_joint_model(len(toy_world["adducts"]))
    fwd = tmp_path / "fwd.pt"
    torch.save(
        {
            "config": asdict(model.forward_model.cfg),
            "weights": model.forward_model.state_dict(),
            "oof_exclusion": {
                "excluded_folds": [3],
                "n_skeleton_folds": 4,
                "ik14_overlap": 0,
                "skel_overlap": 0,
            },
        },
        fwd,
    )
    iso = tmp_path / "iso"
    iso.mkdir()
    keys = [chr(65 + i) * 14 for i in range(10)]
    np.save(iso / "ik14.npy", np.array(keys, dtype="S14"))
    np.save(iso / "skel.npy", np.arange(100, 110, dtype=np.uint64))
    spec = tmp_path / "spec.pt"
    torch.save(toy_world["packed"], spec)
    files = []
    manifest = {"version": 1, "shards": {}, "truth_keys": {}}
    for i, b in enumerate([x, y, z]):
        manifest["truth_keys"][b.owner_id] = keys[b.cand_mc_rows[b.target]]
        if i == 2:
            # Replace the real owner with a different same-formula graph.
            rows = b.cand_mc_rows.copy()
            rows[b.target] = 9
            b = replace(b, cand_mc_rows=rows, target=-1)
        b = replace(b, fold_id=3, cand_ik14=tuple(keys[r] for r in b.cand_mc_rows))
        meta = dict(_meta(b), cand_ik14=b.cand_ik14, issued_keys=b.cand_ik14, query_id=b.owner_id)
        shard = tmp_path / f"train_{i}.pt"
        files.append(str(shard))
        torch.save({"bags": [b], "bag_meta": [meta]}, shard)
        manifest["shards"][shard.name] = hashlib.sha256(shard.read_bytes()).hexdigest()
    manifest_path = tmp_path / "reach_manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    argv = [
        "--forward-ckpt",
        str(fwd),
        "--mol-store",
        str(toy_world["store_dir"]),
        "--spectra-store",
        str(spec),
        "--train-bags",
        *files,
        "--isomers-dir",
        str(iso),
        "--out-dir",
        str(tmp_path / "out"),
        "--k-total",
        "6",
        "--k-grad",
        "6",
        "--max-scans-per-bag",
        "2",
        "--frag-post-dim",
        "16",
        "--d-model",
        "24",
        "--n-layers",
        "1",
        "--n-heads",
        "4",
        "--d-ff",
        "48",
        "--sketch-dim",
        "16",
        "--cand-phys-dim",
        "8",
        "--ctx-dim",
        "8",
        "--max-obs-peaks",
        "12",
        "--max-absent-peaks",
        "4",
        "--batch-size",
        "1",
        "--grad-accum",
        "4",
        "--epochs",
        "1",
        "--device",
        "cpu",
        "--no-bf16",
    ]
    parser = trainer.build_arg_parser()
    defaults = parser.parse_args(argv)
    assert defaults.w_exchange == defaults.w_exchange_single == defaults.w_exchange_balance == 0
    for invalid in ("nan", "-1", "inf"):
        with pytest.raises(ValueError, match="Exchange weights"):
            trainer.main([*argv, "--w-exchange-balance", invalid])
    with pytest.raises(ValueError, match="exchange bags lack aligned observations"):
        trainer.main(
            [
                *argv,
                "--w-exchange-balance",
                "0.125",
                "--reach-manifest",
                str(manifest_path),
                "--max-scans-per-bag",
                "4",
                "--fresh-observations",
            ]
        )
    with pytest.raises(SystemExit):
        parser.parse_args(argv + ["--served-mol-cache", str(tmp_path)])
    result = trainer.main(
        argv
        + [
            "--w-exchange",
            "0.5",
            "--w-exchange-single",
            "0.25",
            "--w-exchange-balance",
            "0.125",
            "--w-outside",
            "1",
            "--reach-manifest",
            str(manifest_path),
        ]
    )
    epoch = result["history"][0]
    assert epoch["steps"] == 1 and epoch["exchange"]["pairs"] == 1
    assert epoch["exchange"]["train_bags"] == 3 and epoch["exchange"]["positives"] == 2
    assert epoch["exchange"]["exchange_ce"] > 0
    assert epoch["exchange"]["single_ce"] > 0 and epoch["l_outside"] > 0
    assert result["disjointness_audit"]["reach_audit"]["n_misses"] == 1
    assert result["training_args"]["w_exchange"] == 0.5
    assert result["training_args"]["w_exchange_balance"] == 0.125
    assert epoch["exchange"]["balance"] >= 0
    checkpoint = torch.load(tmp_path / "out/last.pt", map_location="cpu", weights_only=False)
    assert checkpoint["history"] == result["history"]
    assert checkpoint["joint_cfg"]["w_outside"] == 1
    assert manifest["truth_keys"][z.owner_id] in checkpoint["train_truth_ik14s"]
    assert any("outside_head" in name for name in checkpoint["model_state_dict"])
