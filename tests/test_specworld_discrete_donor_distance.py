import numpy as np
import polars as pl

from casmi.e2s import coupling, graphs
from scripts.specworld import evaluate_discrete_donor_distance as audit


def test_packed_graph_coupling_covers_identity_isomers_and_atom_insertion():
    isomer, target = graphs.tensors("COC"), graphs.tensors("CCO")
    permuted = coupling.permuted(target, np.array([2, 1, 0]))
    identity = audit._distance(target, permuted, 3)
    assert identity.same_formula and identity.upper == identity.lower == 0

    cost, _, done = coupling.exact(target, isomer)
    measured = audit._distance(target, isomer, 3)
    assert done and measured.same_formula and measured.lower <= cost == measured.upper
    assert measured.bond_changes and measured.node_changes

    ethane, propane = graphs.tensors("CC"), graphs.tensors("CCC")
    across = audit._distance(ethane, propane, 3)
    assert not across.same_formula and across.unmatched_atoms == 1
    assert across.lower <= 4 == across.upper == across.bond_changes + across.node_changes + 1


def test_topk_bounds_keep_spectral_rank_and_report_paired_hits():
    pairs = pl.DataFrame({
        "owner": [10, 10, 11], "donor_rank": [1, 2, 1],
        "lower": [6, 3, 8], "upper": [15, 4, 8],
    })
    roles = pl.DataFrame({"owner": [10, 11, 12], "key": ["a", "b", "c"]})
    arms = ("formula", "posterior", "full")
    draws = pl.DataFrame({
        "owner": [10, 11, 12] * 3,
        "arm": [arm for arm in arms for _ in range(3)],
        "raw_key": ["", "", "", "", "b", "", "a", "", ""],
        "projected_key": ["", "", "c", "", "b", "c", "a", "b", ""],
    })
    bounds = audit._owner_bounds(roles["owner"], pairs, 2)
    summary = audit._summarize(bounds, audit._exact_hits(roles, draws), arms)
    top1, top2 = summary["top_1"], summary["top_2"]
    assert top1["feasible_minimum_histogram"] == [{"distance": 8, "count": 1}, {"distance": 15, "count": 1}]
    assert top2["feasible_minimum_histogram"] == [{"distance": 4, "count": 1}, {"distance": 8, "count": 1}]
    assert top2["guaranteed_and_possible_within_cut"][1] == {"cut": 4, "guaranteed": 1, "possible": 1}
    bins = {row["bin"]: row for row in top2["exact_at_16_by_feasible_distance_bin"]}
    near = bins["1-4"]
    assert near["owners"] == near["bin_certified_owners"] == 1 and near["optimal_distance_owners"] == 0
    assert near["ladder"]["paired_full_minus_posterior"]["projected"] == {"gained": 1, "lost": 0}
    assert bins["no_donor"]["ladder"]["paired_full_minus_posterior"]["projected"] == {"gained": 0, "lost": 1}
