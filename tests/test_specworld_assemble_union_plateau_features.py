import polars as pl
import pytest

from scripts.specworld.assemble_union_plateau_features import _exposure, issuance, right_only


def test_stock_projection_preserves_exact_measured_right_and_nulls_the_entire_wrong_view():
    slate = pl.DataFrame({"qid": [5, 7], "metric_key": ["A" * 14, "B" * 14], "isomer_row": [42, 83]})
    scores = slate.with_columns(right_physics_v5=pl.Series([-1.5, .25]), wrong_physics_v5=pl.Series([0., 83.]))
    result = right_only(scores, slate, "physics_v5")
    assert result["right_physics_v5"].equals(scores["right_physics_v5"])
    assert result["wrong_physics_v5"].null_count() == len(slate)
    assert result.schema["right_physics_v5"] == result.schema["wrong_physics_v5"]
    for invalid in (scores.reverse(), scores.head(1), scores.with_columns(right_physics_v5=pl.lit(None, pl.Float64))):
        with pytest.raises(ValueError, match="fixed K128 slate or have missing values"):
            right_only(invalid, slate, "physics_v5")


def test_plateau_issuance_includes_no_offer_owners_and_guards_conservative_ancestry():
    owners = pl.DataFrame({"qid": [5, 7, 23], "group": ["g5", "g7", "g23"], "family": ["f5", "f7", "f23"]})
    issued = issuance(owners, "stock-checkpoint", formula=True)
    assert issued.rows() == [(5, None, "stock-checkpoint", 0), (7, None, "stock-checkpoint", 0),
                             (23, None, "stock-checkpoint", 0)]
    fit = pl.DataFrame({"group": ["g2", "g2", "g3"], "family": ["f2", "f2", "f3"]})
    assert _exposure(fit, owners, "stock-checkpoint").rows() == [("g2", "f2", "stock-checkpoint"),
                                                               ("g3", "f3", "stock-checkpoint")]
    for identity, value in (("group", "g23"), ("family", "f5")):
        with pytest.raises(ValueError, match="intersects the plateau"):
            _exposure(fit.with_columns(pl.lit(value).alias(identity)), owners, "stock-checkpoint")
