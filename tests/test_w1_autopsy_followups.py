import polars as pl
import pytest

from scripts.w1_autopsy.forward_complement import fuse
from scripts.w1_autopsy.slate_geometry import ACQUISITION, GEOMETRY, RETRIEVAL, split


def test_slate_split_keeps_acquisition_count_separate():
    residue = sorted(GEOMETRY | RETRIEVAL | ACQUISITION)
    archives = {"full": ["fwd_ll", *residue, "prior"], "nopop": ["fwd_ll", *residue], "noprov": ["fwd_ll"]}
    arms, groups = split({"subsets": archives, "archived": list(archives),
                          "feature_groups": {"structure_slate": residue}})
    assert arms["only-geometry"] == sorted(GEOMETRY)
    assert arms["only-retrieval"] == sorted(RETRIEVAL)
    assert arms["nopop-without-geometry"] == ["fwd_ll", *sorted(RETRIEVAL | ACQUISITION)]
    assert arms["nopop-without-retrieval"] == ["fwd_ll", *sorted(GEOMETRY | ACQUISITION)]
    assert arms["noprov-plus-spec-n"] == ["fwd_ll", "spec_n"]
    assert groups["geometry"]["drop_nopop"] == "nopop-without-geometry"


def test_forward_fusion_uses_bag_scale_and_zero_for_missing_or_constant_signal():
    rows = pl.DataFrame({
        "bag_id": [1, 1, 1, 2, 2, 3],
        "score": [3., 1., 2., 10., 14., 7.],
        "fwd": [7., 9., float("nan"), 100., 100., float("inf")],
    })
    actual = fuse(rows, "score", {"fwd": (.5,)})
    assert actual["score"].equals(rows["score"])
    half_std = .5 * (2. / 3.)**.5
    assert actual["v3_plus_fwd_50"].to_list() == pytest.approx([3. - half_std, 1. + half_std, 2., 10., 14., 7.])
