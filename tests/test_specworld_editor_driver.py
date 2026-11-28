import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from casmi import receipt
from casmi.specworld import editor
from casmi.specworld.contracts import SpecWorldConfig
from scripts.specworld import train_editor as driver


def test_fit_donor_scan_must_belong_to_signed_measured_owner(tmp_path):
    members = pl.DataFrame({
        "mol_id": [1, 2], "spectra": [[31], [32]], "key": ["A" * 14, "B" * 14], "formula": ["CH4", "C2H6"],
    })
    fit = pl.DataFrame({"qid": [10], "owner": [1], "scans": [[31]], "seed_owners": [[2]], "seed_scans": [[[32]]]})
    path = tmp_path / "fit.parquet"
    fit.write_parquet(path)
    [(query, key)] = driver.verified_fit(path, members)
    assert query.owner == 1 and query.seed_owners == (2,) and query.seed_scans == ((32,),)
    assert key == "A" * 14
    fit.with_columns(seed_scans=pl.Series([[[31]]])).write_parquet(path)
    with pytest.raises(ValueError, match="donor acquisition"):
        driver.verified_fit(path, members)


def test_missing_blind_menu_stays_in_paired_denominator(monkeypatch):
    key = "QTBSBXVTEAMEQO"
    roster = [driver.EditorQuery(1, "np500", (30,), ("C2H4O2",)), driver.EditorQuery(2, "np500", (31,), ())]
    prefix = pl.DataFrame({"qid": [1, 2], "recall_16": [False, False], "recall_48": [False, False]})

    def held_draws(_editor, _backend, group, _generator):
        assert [row.qid for row in group] == [1]
        draws = max(driver.PREFIXES)
        valid = torch.ones((1, draws), dtype=torch.bool)
        rollout = editor.EditorRollout(
            torch.zeros_like(valid, dtype=torch.long), torch.zeros_like(valid, dtype=torch.float32), valid,
            [[key] * draws], [["CC(=O)O"] * draws], torch.zeros_like(valid, dtype=torch.long),
        )
        return rollout, [[key]], [{key}]

    monkeypatch.setattr(driver, "blind_panel", lambda name: (roster, prefix, "truths", {}))
    monkeypatch.setattr(driver, "blind_truth", lambda name, path, ids: np.array([key, "A" * 14]))
    monkeypatch.setattr(driver, "held_draws", held_draws)
    read, _ = driver.read_panel(None, None, "np500", 2, None, np.random.default_rng(0))
    assert read["n"] == 2
    assert read["recall_16"]["treatment"] == .5 == read["pre_novelty_issued_recall"]
    assert read["pre_novelty_mean_unique_issued"] == .5 == read["menu_ceiling"]
    assert read["filled_raw_draw_rate"] == .5
    assert read["inference_ms_per_query"] >= 0


def test_reject_provider_query_misalignment():
    queries = [driver.EditorQuery(1, "np500", (31,), ("CH4",))]
    provider = SimpleNamespace(encode=lambda group: SimpleNamespace(qids=(2,)))
    with pytest.raises(ValueError, match="query identities or order"):
        driver.encode_inputs(provider, queries)


def test_joint_plan_binds_and_forwards_provider_inputs(tmp_path, monkeypatch):
    checkpoint, fit, actions = (tmp_path / name for name in ("joint.pt", "fit.parquet", "menus.parquet"))
    for path in (checkpoint, fit, actions):
        path.write_bytes(path.name.encode())
    provider_path = Path(driver.__file__)
    path = tmp_path / "plan.json"

    def binding(source):
        return {"path": str(source), "digest": receipt.file_digest(source)}

    path.write_text(json.dumps({
        "format": driver.PLAN_FORMAT,
        "upstream": {"joint": binding(checkpoint)},
        "provider": {"module": "scripts.specworld.train_editor", **binding(provider_path)},
        "fit": binding(fit),
        "data": {"menus": binding(actions)},
        "config": asdict(SpecWorldConfig()),
    }))
    plan = driver.load_plan(path)
    module = torch.nn.Linear(2, 2)

    def open_provider(upstream, cfg, device, *, data):
        assert upstream == {"joint": checkpoint}
        assert data == {"menus": actions} and cfg == plan.config and device.type == "cpu"
        return SimpleNamespace(mol_trunk=module)

    monkeypatch.setattr(driver.importlib, "import_module", lambda name: SimpleNamespace(open_editor_data=open_provider))
    backend = driver.open_backend(plan, torch.device("cpu"))
    assert backend.mol_trunk is module
    assert not module.training and not any(parameter.requires_grad for parameter in module.parameters())
    actions.write_bytes(b"changed")
    with pytest.raises(ValueError, match="input digest changed"):
        driver.load_plan(path)


def test_supervision_marginalizes_paths_and_masks_unreachable_query():
    from casmi.chem import metric_key
    from casmi.specworld.editor_graph import ACTION_DIM, EditorAction

    queries = [driver.EditorQuery(q, "fit", (q,), ("C2H6O",)) for q in (1, 2)]
    target, negative = metric_key("CCO"), metric_key("COC")
    rows = [[EditorAction(0, site, 0, smiles, key, (0.,) * ACTION_DIM)
             for site, smiles, key in ((0, "CCO", target), (1, "CCO", target), (2, "COC", negative))]]
    actions = editor.pack_actions(rows * 2, driver.target_tensor(queries, torch.device("cpu")))
    logits = torch.tensor([[0., 1., 3.], [1., 0., 3.]], requires_grad=True)
    inputs = driver.EditorInputs(
        (1, 2), None, SimpleNamespace(h_atom=torch.empty(0)), None, actions,
    )
    encoded = calls = 0

    def encode(observed):
        nonlocal encoded
        assert observed == queries and not torch.is_grad_enabled()
        encoded += 1
        return inputs

    def action_logits(spec, seed, physics, formulas, **bindings):
        nonlocal calls
        assert bindings["actions"] is actions and formulas.shape[:2] == (2, 1)
        calls += 1
        return logits

    loss, reachable = driver.supervised_batch(SimpleNamespace(action_logits=action_logits),
                                              SimpleNamespace(encode=encode), queries, [target, "A" * 14])
    assert encoded == calls == 1 and reachable.tolist() == [True, False]
    torch.testing.assert_close(loss, logits[0].logsumexp(0) - logits[0, :2].logsumexp(0))
    loss.backward()
    assert (logits.grad[0, :2] < 0).all() and logits.grad[0, 2] > 0
    torch.testing.assert_close(logits.grad[1], torch.zeros(3))


def test_fit_prefilter_preserves_signed_denominator_and_episode_order():
    episodes = [(driver.EditorQuery(q, "fit", (q,), ("C2H6O",), owner=q), "A" * 14) for q in range(3)]

    def verified_support(observed):
        assert observed is episodes
        return [True, False, True]

    backend = SimpleNamespace(supervised_support=verified_support)
    kept, reachable = driver.reachable_fit(backend, episodes)
    assert kept == [episodes[0], episodes[2]] and reachable == 2
    assert len(episodes) == 3
    assert driver.reachable_fit(SimpleNamespace(), episodes) == (episodes, None)
    with pytest.raises(ValueError, match="every signed fit episode"):
        driver.reachable_fit(SimpleNamespace(supervised_support=lambda rows: [True]), episodes)
    with pytest.raises(ValueError, match="no signed fit targets"):
        driver.reachable_fit(SimpleNamespace(supervised_support=lambda rows: [False] * 3), episodes)
