import polars as pl
import pytest

from scripts.w1_autopsy.collect import _effects
from scripts.w1_autopsy.report import crossed


def test_disjoint_cells_reconstruct_the_exact_gap_and_hold_unsupported_queries():
    w1 = pl.DataFrame({
        "pool": ["np", "pub", "pub"],
        "member": [False, True, True],
        "cls": ["C3", "C2", "C2"],
        "family": [11, 22, 23],
        "supported": [True, True, False],
        "truth_same_key": [False, True, False],
        "any_candidate_exact": [True, True, False],
        "truth_identity_donor": [False, True, False],
        "any_candidate_identity_donor": [True, True, False],
        "full": [.8, 1., 0.],
        "v2": [.3, .5, 0.],
    })
    cells = crossed(w1, ("full", "v2"), (("full", "v2"),))
    assert [c["role"] for c in cells] == ["C3", "C2/sk=T", "C2/sk=F"]
    assert sum(c["supported"] for c in cells) == 2
    assert sum(c["whole_panel_contribution"]["full-v2"] for c in cells) == pytest.approx(1. / 3.)


def test_leave_out_lift_and_same_standalone_are_distinct():
    data = pl.DataFrame({
        "supported": [True] * 2, "family": [4, 5], "full": [.9, .5], "nopop": [.9, .5], "noprov": [.5, .5],
        "v2_norag": [.3, .5], "v2_rag": [.4, .5], "only": [.1, .3], "held": [.4, .6],
    })
    outcome = _effects(data, {"forward": {"drop_full": "held", "drop_nopop": "held",
                                          "standalone_full": "only", "standalone_nopop": "only"}},
                       {"only", "held"})["groups"]["forward"]
    assert outcome["drop_full"]["lost_on_removal"]["delta"] == pytest.approx(.2)
    assert outcome["only_full"]["mrr_at_25"] == pytest.approx(.2)
    assert outcome["only_nopop"] == outcome["only_full"]
