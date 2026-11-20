"""Search under the F-world's verifier (`casmi.one.fsearch`): expansion, identity and the verifier's batches (CPU)."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import torch
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi.e2s.kpack import PackedSpectra
from casmi.one import fsearch
from casmi.structure.graph import _columns, drawn_graph

SEED = "CC(=O)Oc1ccccc1C(=O)O"  # aspirin
TRUTH = "CC(=O)Oc1cccc(C(=O)O)c1"


def test_expansion_keeps_the_formula_and_is_distinct_by_key():
    qid, prods, cpu = fsearch._expand((7, [SEED, SEED], TRUTH))
    assert qid == 7 and len(prods) > 5 and cpu["cpu_s"] > 0
    keys = [p[1] for p in prods]
    assert len(keys) == len(set(keys))  # two copies of one parent give each product once
    formula = CalcMolFormula(Chem.MolFromSmiles(SEED))
    assert all(CalcMolFormula(Chem.MolFromSmiles(s)) == formula for s, *_ in prods)
    truth_key = fsearch.identity(TRUTH)[0]
    hit = [p for p in prods if p[1] == truth_key]
    assert len(hit) == 1 and hit[0][2] == 1.0  # the meta isomer is one move away and its Tanimoto to itself is 1
    assert all(0 <= p[2] <= 1 for p in prods) and all(len(p[3]) == 13 for p in prods)


def test_products_batch_every_product_with_its_spectra(tmp_path):
    smiles = [SEED, TRUTH, "OC(=O)c1ccccc1O"]
    graphs = [drawn_graph(Chem.MolFromSmiles(s)) for s in smiles]
    cols, lens = _columns(graphs)
    cols["atom_off"], cols["bond_off"] = np.r_[0, np.cumsum(lens["atom_off"])], np.r_[0, np.cumsum(lens["bond_off"])]
    n_spec = 4
    mz = np.concatenate([np.array([65.0, 121.03, 163.04]) + i for i in range(n_spec)])
    PackedSpectra(mz=mz, w=np.full(len(mz), 1 / 3, np.float32), off=np.arange(0, 3 * n_spec + 1, 3), feat=None,
                  adduct_id=np.zeros(n_spec, np.int64), lib_id=np.full(n_spec, 2), domain_id=np.full(n_spec, 2),
                  ce=np.full((n_spec, 6), np.nan, np.float32), precursor_mz=np.full(n_spec, 181.05),
                  charge=np.ones(n_spec, np.int64), carrier_mass=np.full(n_spec, np.nan), carrier_h=np.zeros(n_spec, np.int64),
                  kept=np.ones(n_spec, bool)).save(tmp_path / "spectra")
    spectra = [np.array([0, 1]), np.array([2]), np.array([1, 2, 3])]
    jobs = [(0, np.array([0, 1, 2]))]
    out = list(fsearch.Products(cols, spectra, tmp_path / "spectra", jobs))
    assert len(out) == 1
    b = out[0]
    item = b["item"]
    assert (np.bincount(item[item >= 0], minlength=3) == [2, 1, 3]).all()
    # each slot's spectrum row points at its product's structure row, in the order products were added
    rows = b["spec_row"][item >= 0]
    assert (rows == np.repeat([0, 1, 2], [2, 1, 3])).all()
    assert b["spec_valid"].sum() == 6 and torch.as_tensor(b["peak_valid"]).sum() == 18


def test_arm_scores():
    sims = np.array([.1, .9, .5])
    assert (fsearch._arm_score("oracle", sims, np.random.default_rng(0)) == sims).all()
    r = fsearch._arm_score("random", sims, np.random.default_rng(0))
    assert r.shape == (3,) and ((r >= 0) & (r < 1)).all()


def test_report_scores_reach_rank_and_misses(tmp_path):
    """Four queries: found and first; missed behind a rival; missed though it beats every rival; found tied with one."""
    q = pl.DataFrame({"qid": [1, 2, 3, 4], "truth_ik": ["T1", "T2", "T3", "T4"], "truth_score": [5.0, 5.0, 5.0, 5.0]})
    q.write_parquet(tmp_path / "queries.parquet")
    # A4 is a start (round 0): its stale search-time score (9) yields to the list's (5, a tie with the truth)
    pl.DataFrame({"qid": [1, 3, 4], "ik": ["N1", "N3", "A4"], "score": [3.0, 1.0, 5.0]}).write_parquet(tmp_path / "near_scores.parquet")
    (tmp_path / "verifier").mkdir()
    pl.DataFrame({"qid": [1, 1, 2, 3, 4, 4], "round": [0, 2, 1, 1, 0, 1], "smiles": ["C"] * 6,
                  "ik": ["A1", "T1", "A2", "A3", "A4", "T4"], "score": [4.0, 5.0, 6.0, 2.0, 9.0, 5.0],
                  "sim": [.2, 1.0, .3, .4, .5, 1.0]}).write_parquet(tmp_path / "verifier" / "visited_0.parquet")
    fsearch.report(tmp_path)
    r = json.loads((tmp_path / "report.json").read_text())["verifier"]
    assert r["reach_by_round"] == {"0": 0.0, "1": 0.25, "2": 0.5}
    assert abs(r["rr"] - (1 + 0 + 0 + .75) / 4) < 1e-9
    assert abs(r["rr_if_every_truth_were_found"] - (1 + .5 + 1 + .75) / 4) < 1e-9
    assert r["found_ranked_first"] == 0.5 and r["misses_with_a_rival_ge_truth"] == 0.5


def test_graphs_keep_order_and_mark_refusals():
    out, cpu = fsearch._graphs([SEED, "not a smiles", TRUTH])
    assert out[1] is None and cpu["cpu_s"] >= 0
    assert all(len(g[0]) == 13 for g in (out[0], out[2]))
