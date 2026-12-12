"""Small synthetic summaries, no model or development inputs."""

import copy
import hashlib
import json

import pytest

from scripts.v35 import evidence_card as card


def test_only_authenticated_nonpromotable_summaries(tmp_path):
    path = tmp_path / "summary.json"

    def put(raw):
        path.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    raw = b'{"allow_promotion":false}'
    assert card.read(path, put(raw)) == {"allow_promotion": False}
    with pytest.raises(ValueError, match="unverified"):
        card.read(path, "0" * 64)
    with pytest.raises(ValueError, match="development"):
        card.read(path, put(b'{"allow_promotion":true}'))
    with pytest.raises(ValueError, match="duplicate"):
        card.read(path, put(b'{"allow_promotion":true,"allow_promotion":false}'))


def test_planning_is_comparison_specific():
    p = card.power(0.01, 4)
    assert p["mde80"] == pytest.approx(0.04841621)
    assert p["power_for_plus_01"] == pytest.approx(0.001349898)
    assert card.power(0, 4) is None
    with pytest.raises(ValueError, match="uncertainty"):
        card.power(float("nan"), 4)


def summary(control="direct"):
    record = {
        "allow_promotion": False,
        "projection": "roster",
        "slots": "a",
        "prior": "b",
        "ancestry": "c",
        "atlas": "d",
        "coverage": {},
        "scope": "dev",
        "metric": "RR",
        "fallback": "keep",
        "receipts": {"model_domains": "a" * 64, "test": "b" * 64},
        "summary": {
            "strict/all/test/full": {
                "control": "direct",
                "vs_control": {"gross_gain": 0.05, "gross_loss": 0.03, "net": 0.02},
            }
        },
        "paired": {
            "critical": 4.0,
            "draws": 8192,
            "counts": {},
            "n_families": 581,
            "scores": {"exact": {}},
            "contrasts": {},
        },
    }
    for surface in ("strict/all", "strict/same_formula", "technical/all"):
        key = surface + "/test/full"
        ref = surface + "/" + control if "/" in control else control
        d = -0.02 if surface == "technical/all" else 0.02
        row = {cell: {"delta": d} for cell in card.CELLS}
        row["strict/partial"]["delta"] = -0.03
        row["exact"] = {
            "delta": d,
            "paired_se": 0.01,
            "ci95": [d - 0.01, d + 0.01],
            "simultaneous95": [d - 0.04, d + 0.04],
        }
        record["paired"]["contrasts"][key + " - " + ref] = row
        record["paired"]["scores"]["exact"].update({key: 0.6 + d, ref: 0.6})
        for cell in card.CELLS:
            scores = record["paired"]["scores"].setdefault(cell, {})
            scores.update({key: 0.6 + row[cell]["delta"], ref: 0.6})
    return record


def test_magnitudes_do_not_overrule_ambiguity_or_sign_instability():
    result = card.contrast(summary(), "test/full", "direct")
    assert result["exact"]["ci95"][0] > 0
    assert result["simultaneous_direction"] == "unresolved"
    assert result["gross"]["net"] == pytest.approx(0.02)
    assert set(result["opposite_point_sign"]) == {"technical/all", "strict/partial"}
    assert "family_deletion_sensitivity_unreported" in result["cautions"]
    assert "point_sign_changes_across_scopes" in result["cautions"]
    json.dumps(result, allow_nan=False)


def test_direct_gross_cannot_be_substituted_for_a_different_control():
    result = card.contrast(summary("model/raw"), "test/full", "model/raw")
    assert result["gross"] is None
    assert "matched_gross_changes_unreported" in result["cautions"]


@pytest.mark.parametrize("broken", ["reference", "interval", "gross", "member", "partial", "pointwise"])
def test_refuse_changed_numerics(broken):
    data = summary()
    p = data["paired"]
    row = p["contrasts"]["strict/all/test/full - direct"]
    if broken == "reference":
        p["scores"]["exact"]["direct"] += 0.1
    elif broken == "interval":
        row["exact"]["simultaneous95"] = [0.01, 0.03]
    elif broken == "gross":
        data["summary"]["strict/all/test/full"]["vs_control"]["net"] = -0.02
    elif broken == "partial":
        row["strict/partial"]["delta"] += 0.02
    elif broken == "pointwise":
        row["exact"]["ci95"] = [0.05, 0.03]
    else:
        row["v13_C1C2"]["delta"] += 0.1
    with pytest.raises(ValueError):
        card.contrast(data, "test/full", "direct")


def test_expansion_checks_prior_family_and_keeps_new_strict_roles():
    old = summary()
    new = copy.deepcopy(old)
    new["receipts"].update(v35_domains="c" * 64, nomination_domains="d" * 64, new="e" * 64)
    for scope in ("technical", "strict", "skeleton", "unseen_formula"):
        for policy in ("all", "same_formula"):
            k = f"{scope}/{policy}"
            new["paired"]["contrasts"][f"{k}/new/arm - {k}/test/full"] = {}
    assert card.new_comparisons(old, new) == (("new/arm", "test/full"),)
    changed = copy.deepcopy(new)
    changed["paired"]["contrasts"].pop("skeleton/all/new/arm - skeleton/all/test/full")
    with pytest.raises(ValueError, match="incomplete placement"):
        card.new_comparisons(old, changed)
    changed = copy.deepcopy(new)
    del changed["receipts"]["new"]
    with pytest.raises(ValueError, match="unbound"):
        card.new_comparisons(old, changed)
    changed = copy.deepcopy(new)
    changed["ancestry"] = "other"
    with pytest.raises(ValueError, match="ancestry"):
        card.verify_extension(old, changed)
    changed = copy.deepcopy(new)
    changed["paired"]["contrasts"].pop("technical/all/test/full - direct")
    with pytest.raises(ValueError, match="noncumulative"):
        card.verify_extension(old, changed)
    changed = copy.deepcopy(new)
    changed["paired"]["contrasts"]["strict/all/test/full - direct"]["exact"]["delta"] += 0.1
    with pytest.raises(ValueError, match="previous exact"):
        card.verify_extension(old, changed)
    changed = copy.deepcopy(new)
    changed["paired"]["contrasts"]["strict/all/test/full - direct"]["strict/partial"]["delta"] += 0.1
    with pytest.raises(ValueError, match="previous diagnostic"):
        card.verify_extension(old, changed)
    changed = copy.deepcopy(new)
    changed["paired"]["scores"]["exact"]["direct"] += 0.1
    with pytest.raises(ValueError, match="previous scores"):
        card.verify_extension(old, changed)
    new["receipts"]["model_domains"] = "replaced"
    with pytest.raises(ValueError, match="receipts"):
        card.verify_extension(old, new)
