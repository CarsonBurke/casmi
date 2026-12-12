import sys
from dataclasses import dataclass
from types import ModuleType

import numpy as np
import polars as pl
import pytest

from casmi.chem import ELEMENTS, metric_key
from casmi.denovo.tokens import Vocab
from scripts.editsearch.c3_preference_pack import (
    add_analog_evidence,
    admit_bags,
    choose_donors,
    fit_role_counts,
    join_rewards,
    lock_menu,
    split_fit,
)


def test_admit_bags_checks_owner_role_and_whole_physical_bag():
    bags = pl.DataFrame({
        "qid": [10, 11, 12, 13, 14], "bag_id": [0, 1, 2, 3, 4], "mol_id": [10, 11, 12, 13, 14],
        "split": ["fit"] * 5, "truth_key": ["a", "b", "c", "d", "e"], "truth_formula": ["C3H8O"] * 5,
        "spectra": [[2, 1], [3, 4], [5], [6], [7]],
    })
    owners = pl.DataFrame({
        "mol_id": [10, 11, 12, 13, 14], "pack_mol": [100, 101, 102, 103, 104],
        "metric_key": ["a", "b", "c", "d", "e"], "formula": ["C3H8O"] * 5,
    })
    scans = pl.DataFrame({
        "pack_mol": [100, 100, 101, 101, 102, 103, 105], "spectra": [1, 2, 3, 4, 5, 6, 7],
        "role": [1, 1, 1, 1, 2, 1, 1], "pack_row": [31, 32, 33, 34, 35, 36, 37],
    })
    result = admit_bags(bags, scans, owners, pl.Series(["d"]), np.array([1, 2, 3, 5, 6, 7]), np.array([], np.int64), 2)
    assert result.select("qid", "spectra", "wpack_rows").rows() == [(10, [2, 1], [32, 31])]


def test_lock_menu_uses_native_rows_and_stereo_free_tokens_after_metric_veto():
    queries = pl.DataFrame({
        "qid": [23, 23], "bag_id": [0, 1], "mol_id": [23, 23], "formula": ["C3H8O"] * 2,
        "spectra": [[4], [5, 6]], "metric_key": [metric_key("CCCO")] * 2,
    })
    menu = pl.DataFrame({
        "bag_id": [0, 0, 1, 1, 1, 1, 1, 1], "row": [10, 11, 11, 12, 13, 14, 10, 15],
        "rank": [0, 1, 0, 1, 2, 3, 4, 5],
        "formula": ["C3H8O"] * 7 + ["C3H6O"],
        "key": ["X"] * 8,
    })
    raw = ["CCCO", "COCC", "C(C)OC", "C[C@@H](O)C", "CC(O)C", "CC(C)=O"]
    drawings = pl.DataFrame({"row": [10, 11, 12, 13, 14, 15], "graph_smiles": raw})
    # Veto the owner drawing itself. Bidirectional spellings of the ether collapse into one identity.
    vocab = Vocab.build({"C", "O", "(", ")"})
    admitted, candidates, tokens, _ = lock_menu(
        queries, menu, drawings, pl.Series([metric_key("CCCO")]), vocab, 12, 2, 3, 1,
    )
    assert admitted["bag_id"].to_list() == [1]
    assert candidates["row"].to_list() == [11, 13]
    assert candidates["graph_smiles"].to_list() == ["COCC", "C[C@@H](O)C"]
    assert list(map(vocab.decode, tokens)) == candidates["smiles"].to_list() == ["CCOC", "CC(C)O"]


def test_rewards_bind_exact_keys_and_drop_only_unusable_groups():
    candidates = pl.DataFrame({"qid": [7, 7, 7, 9], "row": [11, 15, 18, 11], "metric_key": ["a", "b", "d", "a"]})
    rewards = candidates.head(2).with_columns(reward=pl.Series([2., 2.])).reverse()
    singleton = candidates.tail(1).with_columns(reward=pl.lit(5.))
    rewards = pl.concat([rewards, singleton])
    matched = join_rewards(candidates, rewards)
    assert matched.select("candidate_at", "reward").rows() == [(0, 2.), (1, 2.)]
    wrong = rewards.with_columns(pl.when(pl.col("qid") == 9).then(pl.lit("b")).otherwise(pl.col("metric_key")).alias("metric_key"))
    with pytest.raises(ValueError, match="outside the frozen"):
        join_rewards(candidates, wrong)
    with pytest.raises(ValueError, match="nonfinite"):
        join_rewards(candidates, rewards.with_columns(reward=pl.lit(np.nan)))


def test_analog_donor_order_excludes_own_key_duplicate_key_and_scan_copies():
    eligible = {1: ("same", {9}), 2: ("other", {7}), 3: ("d", {9}), 4: ("d", {4}), 5: ("e", {3})}
    ids = np.array([-1, 1, 2, 3, 4, 5, 6])
    scores = np.tile([0.8, 0.7], (len(ids), 1))
    chosen = choose_donors((20, "same", [1, 2]), ids, scores, eligible, np.array([0, 7, 8]), 4)
    assert chosen == [(20, 0, 3, "d", .8, .7), (20, 1, 5, "e", .8, .7)]


def test_analog_evidence_uses_partner_native_slot_adapter(monkeypatch, tmp_path):
    from casmi.aligned import wdata

    @dataclass
    class Config:
        context: int = 4
        max_len: int = 162

    class Bucket:
        def __init__(self, length, queries, alone):
            assert (length, queries, alone) == (162, 2, 0)

        def fields(self, cfg):
            assert cfg.context == 4
            return {"c_idx": (np.int64, (2,)), "c_tok": (np.uint8, (2, 4, 4)),
                    "c_formula": (np.int16, (2, 4, len(ELEMENTS))), "c_feat": (np.float32, (2, 4, 4)),
                    "p_analog": (np.float32, (2, 2, 4, 4))}

    analog_module = ModuleType("casmi.aligned.analog_store")
    analog_module.AnalogStore = lambda path: path
    monkeypatch.setitem(sys.modules, analog_module.__name__, analog_module)
    monkeypatch.setattr(wdata, "Bucket", Bucket)

    def fill(layout, ctx, ev, mass, ids, sims, m_sp, sp_off, sp_tok, m_formula, analog):
        assert analog == tmp_path and ctx == ev == 0 and mass > 0.0
        np.testing.assert_array_equal(ids, [1])
        np.testing.assert_allclose(sims, [[.4, .6]])
        assert m_sp.tolist() == [0, 1, 2] and sp_off.tolist() == [0, 3, 6]
        layout["c_tok"][ctx, 0, :3] = sp_tok[3:6]
        layout["c_formula"][ctx, 0] = m_formula[1]
        layout["c_feat"][ctx, 0, :2] = sims[0]
        layout["p_analog"][ctx, 0, 0, 0] = .8

    monkeypatch.setattr(wdata, "fill_analog_slots", fill, raising=False)
    formulas = np.ones((2, len(ELEMENTS)), np.int16)
    for name, arr in {"m_sp": np.array([0, 1, 2]), "sp_off": np.array([0, 3, 6]),
                      "sp_tok": np.array([1, 3, 2, 1, 4, 2], np.uint8), "m_formula": formulas}.items():
        np.save(tmp_path / f"{name}.npy", arr)
    queries = pl.DataFrame({"qid": [4, 5], "pack_mol": [0, 1]})
    slates = pl.DataFrame({"qid": [4], "slot": [0], "pack_mol": [1], "modcos": [.4], "modent": [.6]})
    evidence = {"p_w": np.ones((2, 2))}
    add_analog_evidence(evidence, tmp_path, Vocab.build({"C", "O"}), Config(), formulas, queries, slates, tmp_path)
    assert set(evidence) == {"p_w", "p_analog", "c_tok", "c_formula", "c_feat"}
    assert evidence["c_tok"][0, 0].tolist() == [1, 4, 2, 0]
    assert np.all(evidence["c_tok"][1] == 0) and np.all(evidence["p_analog"][1] == 0)


def test_fit_dev_reserves_transitive_copy_components_before_rewards():
    # The second query shares one copy component with each of its neighbors.
    queries = pl.DataFrame({"qid": list(range(20, 30)), "spectra": [[0], [1, 2], [3], *[[i] for i in range(4, 11)]]})
    copies = np.array([11, 11, 12, 12, 14, 15, 16, 17, 18, 19, 20])
    staged = split_fit(queries.reverse(), copies)
    assert staged.equals(split_fit(queries, copies))
    assert staged["fit_dev"].dtype == pl.Boolean
    assert staged.head(3)["fit_dev"].n_unique() == 1
    assert staged.head(3)["fit_copy_group"].to_list() == [20, 20, 20]
    counts = fit_role_counts(staged)
    assert counts["fit_dev_copy_components"] == 1 and counts["fit_train_copy_components"] == 7
    train = staged.filter(~pl.col("fit_dev"))["spectra"].explode(empty_as_null=False).to_numpy()
    dev = staged.filter("fit_dev")["spectra"].explode(empty_as_null=False).to_numpy()
    assert not np.intersect1d(copies[train], copies[dev]).size
    with pytest.raises(ValueError, match="two independent"):
        split_fit(queries.head(3), copies)


def test_union_copy_groups_rejects_transitive_copy_split():
    from scripts.editsearch.c3_preference_pack import union_copy_groups

    existing = np.asarray([0, 0, 2, 3, 4, 5])
    registered = np.asarray([0, 1, 1, 3, 3, 5])
    result = union_copy_groups(existing, registered)
    assert result.tolist() == [0, 0, 0, 3, 3, 5]


def test_preference_release_resolves_the_signed_physical_panel(tmp_path):
    from casmi import receipt
    from scripts.editsearch.c3_preference_pack import preference_panels

    panel = tmp_path / "panels.json"
    manifest = tmp_path / "manifest.json"
    receipt.write(panel, {"version": 1})
    receipt.write(manifest, {"inputs": {"original/location/panels.json": receipt.file_digest(panel)}})
    assert preference_panels(manifest) == panel
    receipt.write(panel, {"version": 2})
    with pytest.raises(ValueError, match="differs from its receipt"):
        preference_panels(manifest)
