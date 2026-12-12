"""The measured release uses source-specific supervision and immutable 25-slot lists."""

import numpy as np
import polars as pl
import pytest

from scripts.discovery import system_measured as run


def projections():
    prior = np.array([[False, True, False], [True, True, False]])
    roster = pl.Series("molecule_id", ["a", "b", "c"])
    deployed = np.array([[True, True, False], [False, False, True]])
    groups = np.array([0, 1, 0])
    roles = dict(
        queries=np.array(roster.to_list()),
        deployment=deployed,
        matched=deployed[groups],
        group=groups,
        historical=np.array([1, -1]),
    )
    return roles, roster, prior


def test_previous_requires_exact_mask_else_new():
    roles, roster, prior = projections()
    run.verify_roles(roles, roster, prior)
    roles["historical"][1] = 0
    with pytest.raises(ValueError, match="projection mismatch"):
        run.verify_roles(roles, roster, prior)


@pytest.mark.parametrize("case", ["all", "none", "query", "dupe", "shift"])
def test_role_exposure_is_checked_before_weights(case):
    roles, roster, prior = projections()
    if case in ("all", "none"):
        roles["deployment"][1] = case == "all"
    elif case == "query":
        roles["queries"] = roles["queries"][::-1]
    elif case == "dupe":
        roles["deployment"][1] = roles["deployment"][0]
    else:
        roles["matched"][0] = roles["deployment"][1]
    with pytest.raises(ValueError):
        run.verify_roles(roles, roster, prior)


def responses():
    bridges = ["a", "b", "c", "d", "e"]
    site = ["b", "a", "c", "d", "e"]
    rings = ["a", "g"]
    frame = pl.DataFrame(
        dict(
            molecule_id=["q1", "q2"],
            fit_bridge=[bridges, []],
            site_bridge=[site, []],
            fit_ring=[rings, []],
            fit_joint=[["a", "b", "c", "d", "a", "e", "g"], []],
            site_joint=[["b", "a", "c", "d", "a", "e", "g"], []],
            **{k: [0, 0] for k in run.original.issuer.COUNTS},
        )
    )
    return frame, frame["molecule_id"]


def test_ragged_routes_keep_drawings_and_do_not_refill(tmp_path):
    frame, roster = responses()
    proofs, summary = run.publish(tmp_path, frame, roster)
    assert summary["changed"] == 1
    assert summary["parent"] == {"slots": 7, "nonempty": 1, "full": 0}
    assert set(proofs) == {"site.parquet", "parent.parquet"}
    for key, first in [("site", "b"), ("parent", "a")]:
        rows = pl.read_parquet(tmp_path / f"{key}.parquet")
        assert rows["molecule_id"].equals(roster)
        joint, empty = rows["smiles"].to_list()
        assert len(joint) == 25 and joint[0] == first
        assert joint[4:] == ["a", "e", "g"] + [None] * 18
        assert empty == [None] * 25


def test_worker_cannot_hide_empty_queries_or_change_parent_order():
    frame, roster = responses()
    with pytest.raises(ValueError, match="coverage"):
        run.listings(frame.head(1), roster)
    with pytest.raises(ValueError, match="joint"):
        run.listings(frame.with_columns(pl.col("site_joint").alias("fit_joint")), roster)


def test_unsupported_parent_cannot_use_the_global_model(monkeypatch):
    monkeypatch.setattr(run.fit.parent, "group_rows", lambda *args: iter(()))
    with pytest.raises(ValueError, match="unsupported parent"):
        run.fit.train_parent(None, None, None, None, None, None, None, None)
