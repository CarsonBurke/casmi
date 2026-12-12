import hashlib

import pytest

from scripts.discovery import system_supply as supply


def test_overlap_and_concentration_use_recipient_mass():
    before = {2: {"n": 3, "parts": 10}, 4: {"n": 1, "parts": 30}}
    after = {2: {"n": 1, "parts": 10}, "new": {"n": 3, "parts": 20}}
    stats = supply.compare(before, after)
    assert stats["earlier"]["all"]["effective_groups"] == 16 / 10
    assert stats["earlier"]["all"]["means"]["parts"] == 15
    assert stats["current"]["exclusive"]["means"]["parts"] == 20
    assert stats["common_mass"] == 0.25
    assert stats["relative_change"]["parts"] == pytest.approx(1 / 6)


def test_registered_projection_indices_are_distinct_from_table_order():
    parent, sites, mixed, logs, stats = [], [], [], [], []
    for i in range(32):
        fit = {"measured.npz": str(i)}
        parent.append(dict(index=i, owners=100, parts=300 + i, queries=1, fit=fit))
        sites.append(dict(index=i, site=f"s{i}", fit=fit))
        mixed.append(dict(n=1, fit=100, parts=600 + i, signal=str(i), dictionary=f"d{i}"))
        stats.append(dict(owners=50 + i, formulas=40, rivals=120))
        logs.append(dict(index=i, queries=1, owners=50 + i))
    ids = [4, -1, 8, 9, -1, 3, 1, 12]
    groups, views, unseen = [], [], {}
    for j, i in enumerate(ids):
        k = i if i >= 0 else 31
        groups.append(dict(**(parent[k] | sites[k]), donors=100, group=j))
        groups[-1].update(index=i)
        views.append(dict(**mixed[k], queries=1, matched=i >= 0, group=j))
        if i < 0:
            unseen[str(j)] = dict(owners=j, formulas=2, rivals=3)

    def pin(k):
        return supply.PINS[k][2]

    links = dict(historical=ids, queries=[1] * 8, training=pin("fit"), issue=pin("issue"))
    data = dict(
        parent=dict(groups=parent[::-1], release="old", masks="custody"),
        site=dict(groups=sites[::-1], parent=pin("parent"), release="old"),
        mixed=dict(outputs=dict(matched=dict(views=mixed[::-1])), cohort="old", domains="custody"),
        issue=dict(logs=logs, release="old", train=pin("fit")),
        fit=dict(stats=stats, domains="custody"),
        system_donors=dict(historical=ids, per_group=[1] * 8, retained=[100] * 8),
        system_measured=dict(groups=groups, masks=pin("system_donors"), historical=pin("site")),
        system_mixed=dict(views=views, donors=pin("system_donors"), original=pin("mixed")),
        system_fit=dict(**links, masks=pin("system_donors"), unseen=unseen),
    )
    old, current = supply.deployments(data)
    assert current[12] == old[12]
    assert current[12]["supervised"] == 62
    assert current["new_4"]["supervised"] == 4
    views[0]["dictionary"] = "alien"
    with pytest.raises(ValueError, match="historical drift"):
        supply.deployments(data)


def test_tampered_aggregate_is_rejected_before_parsing(tmp_path, monkeypatch):
    monkeypatch.setattr(supply, "ROOT", tmp_path / "result")
    monkeypatch.setattr(supply, "PINS", dict(one=("fake", "report.json", hashlib.sha256(b"{}").hexdigest())))
    root = tmp_path / "discovery_fake_20261211"
    root.mkdir()
    (root / "report.json").write_text("{}")
    assert supply.published() == {"one": {}}
    (root / "report.json").write_text("different")
    with pytest.raises(ValueError, match="changed one"):
        supply.published()


def test_intersection_bounds_include_same_masks_and_empty_distinct_intersections():
    from scripts.discovery.system_supply_overlap import overlap

    a = {0: dict(n=1, x=5), 1: dict(n=2, x=2)}
    b = {0: dict(n=3, x=5), 2: dict(n=1, x=6)}
    combined = overlap(a, b, {"x": 10})
    # The matching pair contributes exactly five for three recipients. The
    # two distinct large masks must share one, while small ones may be disjoint.
    assert combined["identical"] == 3 / 12
    assert combined["expected_intersection"]["x"] == [16 / 12, 36 / 12]
    with pytest.raises(ValueError, match="different size"):
        overlap(a, {0: dict(n=1, x=4)}, {"x": 10})
    with pytest.raises(ValueError, match="cardinality"):
        overlap(a, b, {"x": 5})
