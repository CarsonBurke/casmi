"""lab.py: family folds (one stratum is the plain assignment; strata spread each stratum's trained queries evenly
without splitting a family) and the shortlist ordering rule (`order`).

lab.py imports omni-full's casmi, which no longer has the metric-key cache the shared conftest patches; these tests touch
no cache, so run them without it:
    uv run pytest --noconftest tests/scripts/test_ranker_folds.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/ranker"))
lab = pytest.importorskip("lab")


def synthetic(seed: int = 0, n: int = 3000):
    rng = np.random.default_rng(seed)
    fam = rng.zipf(1.6, n) % 900  # heavy-tailed family sizes, as chemistry's series
    # a minority stratum concentrated in its own families (as e180 is), a few families mixed
    strata = np.where(fam % 7 == 0, 2, rng.integers(0, 2, n))
    trained = rng.random(n) < 0.8
    return fam, trained, strata


@pytest.mark.parametrize("seed", [0, 7])
def test_one_stratum_is_the_plain_assignment(seed):
    fam, trained, _ = synthetic()
    plain = lab.family_folds(fam, trained, seed)
    assert (plain == lab.family_folds(fam, trained, seed, strata=np.zeros(len(fam), int))).all()


def test_strata_balance_without_splitting_families():
    fam, trained, strata = synthetic()
    folds = lab.family_folds(fam, trained, 0, strata=strata)
    for f in np.unique(fam):
        assert len(np.unique(folds[fam == f])) == 1
    largest = np.bincount(fam[trained]).max()
    for s in np.unique(strata):
        load = np.bincount(folds[trained & (strata == s)], minlength=lab.FOLDS)
        assert load.max() - load.min() <= largest, (s, load)
    plain = lab.family_folds(fam, trained, 0)
    minority = np.bincount(plain[trained & (strata == 2)], minlength=lab.FOLDS)
    stratified = np.bincount(folds[trained & (strata == 2)], minlength=lab.FOLDS)
    assert np.ptp(stratified) <= np.ptp(minority)


def test_order_rule():
    """Guard first, then dominance within one seed SD on np/pub, boardw only among the undominated."""
    ref, a, b, c = "e-inc@600+2q", "A+2q", "B+2q", "C+2q"
    base = {ref: .50, a: .53, b: .52, c: .60}
    units = {u: {"rr": dict(base)} for u in lab.NP_PUB}
    units["np·non"]["rr"][b] = .495  # B: better elsewhere, within one SD worse here: still not dominated by ref
    units["pub·non"]["rr"][a] = .48  # A: worse than ref by more than one SD on pub·non: nobody dominates it here
    res = {"ref": "e-inc@600", "units": units,
           "guard": {a: {"kind": "gate", "pass": True}, b: {"kind": "gate", "pass": True},
                     c: {"kind": "gate", "pass": False}},
           "mixes": {"boardw": {ref: .5, a: .7, b: .6, c: .9}}}
    sd = {u: .01 for u in lab.NP_PUB}
    got = lab.order(res, sd)
    assert [r["arm"] for r in got if not r["dominated_by"]] == [a, b]  # C fails the guard; A and B undominated
    assert {r["arm"]: r["dominated_by"] for r in got}[ref] == [b]  # B beats ref everywhere within SD and clearly


def test_constraints_sets():
    names = ["log_pc_literature", "prior_pct", "guided_routes", "n_routes", "guided_sim", "ms2_cos"]
    prior = lab.constraints(names, "prior_additive")
    assert prior["interaction_constraints"] == [[0, 1], [2, 3, 4, 5]]
    routes = lab.constraints(names, "routes_additive")
    assert routes["interaction_constraints"] == [[0, 1], [2, 3], [4, 5]]
    assert routes["monotone_constraints"] == [1, 1, 1, 1, 0, 0]
    assert lab.constraints(names, None) == {}


def test_constraints_reach_lightgbm():
    """The sets constrain LightGBM's trees as written: each tree splits within one set, and every set is used
    (names in place of indices read as feature 0, and the trees split on it alone)."""
    import lightgbm as lgb
    names = ["log_pc_literature", "prior_pct", "guided_routes", "n_routes", "guided_sim", "ms2_cos"]
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 6))
    y = x @ np.array([1, 1, 1, 1, 1, 1.0]) + x[:, 2] * x[:, 4] + rng.normal(size=2000)
    params = {"objective": "regression", "verbosity": -1, "num_leaves": 7, "min_data_in_leaf": 20,
              "deterministic": True, "num_threads": 1} | lab.constraints(names, "routes_additive")
    b = lgb.train(params, lgb.Dataset(x, y, feature_name=names), num_boost_round=30)
    def split_features(node: dict) -> set[int]:
        if "split_feature" not in node:
            return set()
        return {node["split_feature"]} | split_features(node["left_child"]) | split_features(node["right_child"])

    per_tree = [split_features(t["tree_structure"]) for t in b.dump_model()["tree_info"]]
    sets = [set(s) for s in params["interaction_constraints"]]
    assert all(any(t <= s for s in sets) for t in per_tree)
    assert set().union(*per_tree) == set(range(len(names)))


def test_cuda_twins_and_devices():
    twins = {k for k in lab.ARMS if k.startswith("g-")}
    assert {"g-inc", "g-m1", "g-fam"} <= twins and not {"g-m1-addprior", "g-m1-addroutes"} & twins  # monotone: CPU only
    for k in twins - {f"g-inc-s{s}" for s in range(3, 8)}:
        assert lab.ARMS[k] == lab.replace(lab.ARMS["e" + k[1:]], device="cuda")
    assert lab.gate_of("g-inc@600") == "cuda" and lab.gate_of("e-inc@600") == "cpu"
    assert lab.gate_of("g-inc&g-inc-s1@600") == "cuda"
    with pytest.raises(ValueError):
        lab.gate_of("e-inc&g-inc@600")
    assert lab.gate_of("n-m1@40") == "cpu"  # the set ranker is gated by the CPU incumbent, e-inc
    with pytest.raises(ValueError):
        lab.gate_of("n-m1&g-inc@40")
    assert lab.predicted_wall(lab.replace(lab.ARMS["g-inc"], rounds=1200)) > lab.predicted_wall(lab.ARMS["g-inc"])


def test_the_live_recipe_stops_at_the_largest_rung_read():
    assert lab.ARMS["e-m1"].rounds == lab.ARMS["g-m1"].rounds == lab.READ_MAX == 600
    assert all(a.rounds <= lab.READ_MAX for k, a in lab.ARMS.items() if k.startswith(("e-", "g-")) and "lr1" not in k)


def test_an_arm_is_read_at_a_named_rung():
    with pytest.raises(ValueError, match="named rung"):
        lab.scores_of("e-m1:mk")
