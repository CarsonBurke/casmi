from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from casmi.specworld import editor
from casmi.specworld.contracts import EditProposal, JudgeOut, MolBatch, SpecWorldConfig
from scripts.specworld import train_editor as driver


def test_fit_donor_scan_must_belong_to_signed_measured_owner(tmp_path):
    members = pl.DataFrame({
        "mol_id": [1, 2], "spectra": [[31], [32]], "key": ["A" * 14, "B" * 14], "formula": ["CH4", "C2H6"],
    })
    fit = pl.DataFrame({"qid": [10], "owner": [1], "scans": [[31]], "seed_owners": [[2]], "seed_scans": [[[32]]]})
    path = tmp_path / "fit.parquet"
    fit.write_parquet(path)
    [(query, key)] = driver.verified_fit(path, members)
    assert query.seed_owners == (2,) and query.seed_scans == ((32,),)
    assert key == "A" * 14
    fit.with_columns(seed_scans=pl.Series([[[31]]])).write_parquet(path)
    with pytest.raises(ValueError, match="donor acquisition"):
        driver.verified_fit(path, members)


def test_missing_blind_menu_stays_in_paired_denominator(monkeypatch):
    key = "QTBSBXVTEAMEQO"
    roster = [driver.EditorQuery(1, "np500", (30,), ("C2H4O2",)), driver.EditorQuery(2, "np500", (31,), ())]
    prefix = pl.DataFrame({"qid": [1, 2], "recall_16": [False, False], "recall_48": [False, False]})

    def sample(_editor, _backend, group, draws, _generator):
        assert [row.qid for row in group] == [1]
        valid = torch.ones((1, draws), dtype=torch.bool)
        encoded = SimpleNamespace(actions=SimpleNamespace(rows=[[SimpleNamespace(key=key)]]))
        return encoded, editor.EditorRollout(
            torch.zeros_like(valid, dtype=torch.long), torch.zeros_like(valid, dtype=torch.float32), valid,
            [[key] * draws], [["CC(=O)O"] * draws], torch.zeros_like(valid, dtype=torch.long),
        )

    monkeypatch.setattr(driver, "blind_panel", lambda name: (roster, prefix, "truths", {}))
    monkeypatch.setattr(driver, "blind_truth", lambda name, path, ids: np.array([key, "A" * 14]))
    monkeypatch.setattr(driver, "sample", sample)
    read, _ = driver.read_panel(None, None, "np500", SpecWorldConfig(), 2, None, np.random.default_rng(0))
    assert read["n"] == 2
    assert read["recall_16"]["treatment"] == .5 == read["pre_novelty_issued_recall"]
    assert read["pre_novelty_mean_unique_issued"] == .5 == read["menu_ceiling"]


def test_reject_provider_query_misalignment():
    queries = [driver.EditorQuery(1, "np500", (31,), ("CH4",))]
    provider = SimpleNamespace(encode=lambda group: SimpleNamespace(qids=(2,)))
    with pytest.raises(ValueError, match="query identities or order"):
        driver.sample(None, provider, queries, 16, None)


def test_joint_verifier_rejects_generated_source_prior(monkeypatch):
    key = "QTBSBXVTEAMEQO"
    valid = torch.tensor([[True, True]])
    db_key = "A" * 14
    mol = MolBatch(
        torch.zeros(1, 2, 1, 9), valid.unsqueeze(-1), torch.zeros(1, 2, 1, 1, dtype=torch.long),
        torch.zeros(1, 2, 1, 3, dtype=torch.long), valid, torch.zeros(1, 2, dtype=torch.long),
        source_feat=torch.tensor([[[1., 0., 0.], [0., 1., 0.]]]),
    )
    judge = JudgeOut(
        torch.zeros(1, 2), torch.zeros(1, 2), torch.zeros(1), torch.zeros(1), torch.zeros(1, 2, 2),
        torch.zeros(1, 2, dtype=torch.long),
    )
    monkeypatch.setattr(editor, "score_proposals", lambda *args, **kwargs: SimpleNamespace(batch=mol, judge=judge))
    offer = EditProposal([["CC(=O)O"]], torch.zeros(1, 1, dtype=torch.long), torch.zeros(1, 1), valid[:, :1])
    rollout = SimpleNamespace(proposals=lambda cap, incumbent: offer, keys=[[key]], smiles=[["CC(=O)O"]])
    frontier = driver.EditorFrontier(SimpleNamespace(cand_valid=valid[:, :1]), None, None, ((db_key,),))
    provider = SimpleNamespace(mol_trunk=None, frag_physics=None, judge=None)
    inputs = SimpleNamespace(spec=None, frontier=frontier)
    with pytest.raises(ValueError, match="generated candidates carried a DB prior"):
        driver.verify_rollout([driver.EditorQuery(1, "fit", (31,), ("C2H4O2",))], provider, inputs, rollout, 1)
