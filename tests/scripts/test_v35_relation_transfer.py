"""Synthetic relation curves. No fit, grade, or owner archives are opened."""

import json

import numpy as np
import pytest

from scripts.v35 import relation_transfer as route


def test_closed_comparison_count_and_controls():
    pairs = route.comparisons()
    assert len(set(pairs)) == len(pairs) == 104
    assert route.PRIMARY in [f"{a} - {b}" for a, b in pairs]
    for a, b in pairs:
        if b != "direct":
            assert a.split("/")[:2] == b.split("/")[:2]
    for scope in ("technical", "strict", "skeleton", "unseen_formula"):
        for method in ("all", "same_formula"):
            stem = f"{scope}/{method}/"
            controls = {b for a, b in pairs if a == stem + route.RECYCLED}
            assert controls == {
                "direct",
                stem + route.LOCAL,
                stem + route.PAIRED,
                stem + "v35_domains/full",
                stem + "model_domains/raw",
                stem + "model_domains/conditional",
            }


def test_no_read_until_both_digests_locked(monkeypatch):
    monkeypatch.setattr(route.tapes, "projection", lambda *args: pytest.fail("premature projection"))
    for fit, issue in [(None, "foo"), ("bar", None)]:
        monkeypatch.setattr(route, "FIT", fit)
        monkeypatch.setattr(route, "ISSUE", issue)
        with pytest.raises(ValueError, match="unregistered"):
            route.grade()


def test_relation_fit_contract_binds_grid_arms_weights_and_projection(tmp_path, monkeypatch):
    monkeypatch.setattr(route, "ROOT", tmp_path)
    fit_path = tmp_path / "fit/receipt.json"
    issue_path = tmp_path / "slate/receipt.json"
    for p in (fit_path, issue_path):
        p.parent.mkdir()
    weights = fit_path.with_name("weights.pt")
    weights.write_bytes(b"fixed")
    arms = ["relation_" + k for k in route.ARMS]
    arrays = issue_path.with_name("scores.npz")
    np.savez(arrays, **{k: np.arange(3, dtype=float) for k in arms})
    shared = dict(
        weights=route.slate_inputs.sha(weights), grid_sha=route.tapes.NEURAL_GRID, allow_promotion=False
    )
    fit_path.write_text(
        json.dumps(
            dict(
                **shared,
                schema="casmi.v35.relation.fit.v1",
                role="fit",
                arms=list(route.ARMS),
                sources={"relational.py": "model", "relation_fit.py": "fit"},
                scans=27292,
                slots=139808,
                ions=6403104,
                epochs=10,
                uniform=True,
                budget=2048,
            )
        )
    )
    monkeypatch.setattr(route, "FIT", route.slate_inputs.sha(fit_path))
    meta = dict(
        **shared,
        schema=route.tapes.SCHEMA,
        fit=route.FIT,
        fit_role="fit",
        fit_path=str(fit_path),
        model=route.tapes.FROZEN["model_domains"][1],
        physics=route.PHYSICS,
        projection=route.tapes.PROJECTION,
        forward=route.tapes.FORWARD,
        direction="higher",
        dependencies={"casmi.v35.relational": "model", "scripts.v35.relation_fit": "fit"},
        canonical="physical-bytes-v1",
        permutations=["original", "reverse"],
        weak_order=True,
        max_permutation=dict.fromkeys(route.ARMS, 0.0),
        slots="test",
        arms=arms,
        predictions=route.slate_inputs.sha(arrays),
        scans=2053,
        instances=84107,
        peaks=3245385,
        scored=34615,
        empty=0,
    )

    def read(**overrides):
        issue_path.write_text(json.dumps(meta | overrides))
        monkeypatch.setattr(route, "ISSUE", route.slate_inputs.sha(issue_path))
        return route.relation_scores("test", np.ones(3, bool))

    assert list(read()) == [route.LOCAL, route.PAIRED, route.RECYCLED]
    for change in (
        dict(grid_sha="alternate"),
        dict(arms=arms[::-1]),
        dict(fit_role="held"),
        dict(direction="lower"),
        dict(weak_order=False),
        dict(max_permutation=dict(local=0.0, paired=0.0, recycled=1e-14)),
        dict(fit="other"),
        dict(physics="archived"),
        dict(empty=1),
    ):
        with pytest.raises(ValueError):
            read(**change)
    weights.write_bytes(b"later")
    with pytest.raises(ValueError):
        read()


def _example():
    # Forty two-member families. The last family misses entirely. The first
    # truth has no permitted movement under strict eligibility.
    family = np.repeat(np.arange(40), 2)
    member = np.arange(80) % 2 == 0
    present = family < 39
    owner = np.repeat(np.arange(80), 3)
    key = np.arange(240) % 3
    cells = {k: family < 30 for k in route.POPULATIONS}
    cells.update(v13_C1C2=member, c3=~member, v13_C1=member & (family < 20), v13_C2=member & (family >= 20))
    cells["strict/partial"] = np.arange(80) == 0
    cells["strict/complete"] = (family < 30) & ~cells["strict/partial"]
    c = route.reference.Census(
        start=np.arange(0, 240, 3),
        owner=owner,
        key=key,
        formula=key % 2,
        generated=key > 0,
        truth=(key == 0) & present[owner],
        proposed=present,
        available=present,
        score=3.0 - key,
        family=family,
        weight=np.where(member, 0.85, 0.15) / 40,
        cells=cells,
        outcomes=dict(direct=present.astype(float), v32=present.astype(float), writer=np.zeros(80)),
        slots="synthetic",
    )
    gates = dict(
        technical=np.ones(240, bool),
        skeleton=family[owner] < 35,
        strict=family[owner] < 30,
        unseen_formula=family[owner] < 20,
    )
    gates["strict"][0] = gates["unseen_formula"][0] = False
    local, paired = 1.0 + key, np.array([2.0, 1.0, 3.0])[key]
    values = {
        route.LOCAL: local,
        route.PAIRED: paired,
        route.RECYCLED: c.score,
        "model_domains/raw": local,
        "model_domains/conditional": paired,
        "v35_domains/full": paired,
        "combined_domains/clear_pool": c.score,
    }
    return c, gates, dict(direct_clear=local, direct_library=c.score), values


def test_cumulative_extension_matches_joint_grade_and_preserves_locked_slots():
    c, gates, prior, values = _example()
    old = ("strict/all/combined_domains/clear_pool", "direct_clear")
    pairs = route.comparisons()
    names = dict.fromkeys(k for pair in [old, *pairs] for k in pair)
    outcomes, summary = route.placements(c, c.formula, gates, prior, values, names)
    assert len(summary) == 24
    assert outcomes[old[0]][0] == pytest.approx(1 / 3)  # Locked on its own prior.
    assert outcomes["strict/all/" + route.LOCAL][0] == 1
    assert outcomes["technical/all/" + route.PAIRED][0] == pytest.approx(0.5)
    assert outcomes["technical/same_formula/" + route.PAIRED][0] == pytest.approx(1 / 3)
    assert all((x[-2:] == 0).all() for x in outcomes.values())
    whole = route.judge.intervals(c.family, c.cells, outcomes, [old, *pairs], draws=96)
    name = " - ".join(old)
    previous = {name: whole["contrasts"][name]["exact"]}
    report = route.paired(c, c.cells, outcomes, previous, pairs, draws=96)
    assert report["joint_contrasts"] == 105
    assert report["critical"] == whole["critical"]
    for key, item in report["contrasts"].items():
        assert item == whole["contrasts"][key]
    gross = report["gross"][route.PRIMARY]
    assert gross["wins"] == gross["top1_rescued"] == 59
    assert gross["losses"] == gross["top1_lost"] == 0
    assert gross["net"] == pytest.approx(c.weight[1:60].sum() * 2 / 3)
    assert report["by_population"][route.PRIMARY]["c3"]["wins"] == 30
    previous[name] = previous[name] | dict(delta=-1.0)
    with pytest.raises(ValueError, match="changed delta"):
        route.paired(c, c.cells, outcomes, previous, pairs, draws=96)
