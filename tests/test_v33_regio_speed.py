"""The move optimization must preserve every product before scoring and truncation."""

from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pytest
from rdkit import Chem

from casmi.generate.edits import apply_edit
from casmi.v32 import c3


def _oracle(seed, cache=None):
    return [apply_edit(seed, edit) for edit in c3._MOVE_REGIO_EDITS]


@pytest.mark.parametrize(
    "seed",
    [
        "COc1ccc(C)cc1O",
        "CC(=O)Nc1ccc(OC(C)=O)cc1",
        "CC(C)=CCCOc1ccccc1",
        "CCO[C@H]1O[C@H](CO)[C@@H](O)[C@H](O)[C@@H]1O",
        "Cn1cccc1",
        "[13CH3][C@H](N)C(=O)O",
        "C/C=C\\CC.[Na+]",
        "COC1CCCO1",
        "CC[N+](C)(C)CC",
        "CC(C)(C)C",
        "C=O",
        "c1ccccc1",
        "bad",
    ],
)
def test_ordered_stereo_products_are_identical(seed):
    assert c3._regio_moves(seed, {}) == _oracle(seed)


def test_regio_cache_contains_all_possible_reattachments(monkeypatch):
    call = Mock(wraps=c3.attach)
    monkeypatch.setattr(c3, "attach", call)
    cache = {}
    for seed in ["Cc1ccccc1C", "Cc1ccc(C)cc1"]:
        assert c3._regio_moves(seed, cache) == _oracle(seed)
    # Two symmetry-equivalent cuts on two seeds all give the same stripped toluene.
    assert call.call_count == 1
    assert {"Cc1ccccc1C", "Cc1ccc(C)cc1"} <= cache["methyl", "Cc1ccccc1"]


def test_ranked_seed_order_duplicate_filter_and_first_provenance(monkeypatch):
    seeds = [
        dict(smiles=smi, metric_key=f"seed_{i}", s_ret=0.1 * i, is_c3=i == 3)
        for i, smi in enumerate(["Cc1ccccc1C", "Cc1ccc(C)cc1", "COc1ccccc1", "CCC"])
    ]
    enc = object()
    scorer = Mock()
    scorer.score_fp_u64.side_effect = lambda _, fp: np.arange(len(fp)) % 3
    seen_inputs = []

    def pack(spellings):
        seen_inputs.append(spellings)
        return np.zeros((len(spellings), 32), dtype=np.uint64), None

    monkeypatch.setattr(c3, "pack_fp2048", pack)

    def run():
        seen = {"Cc1ccc(C)cc1"}
        rows = c3.generate_move_regioisomers_for_bag(
            seeds,
            seen_mk=seen,
            mk_fn=lambda s: Chem.MolToSmiles(Chem.MolFromSmiles(s)),
            spec2fp_scorer=scorer,
            spec2fp_enc=enc,
            db_pass1_scores=np.array([0.2, 0.9, 0.1, 1.0]),
        )
        return rows, seen

    actual = run()
    monkeypatch.setattr(c3, "_regio_moves", _oracle)
    assert actual == run()
    assert actual[0]
    assert seen_inputs[0] == seen_inputs[1]
