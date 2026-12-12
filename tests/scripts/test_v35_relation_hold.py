"""Synthetic checks of the sealed score handoff and local paired comparison."""

import json

import numpy as np
import pytest

from scripts.v35 import relation_fit, relation_issue
from scripts.v35 import relation_hold as judge


def decisions():
    # Subtracting the first truth would round its distinct challengers into a tie.
    h = np.nextafter(1.0, 2.0)
    baseline = np.array([[-4, 1, h, 0], [3, 2, 1, 0], [1, 3, 0, 0], [2, 2, 0, 0], [2, 0, 2, 0]])
    recycled = np.array([[-4, h, 1, 0], [1, 3, 2, 0], [4, 3, 1, 0], [2, 0, 2, 0], [2, 1, 0, 0]])
    roles = np.arange(6) * 4
    groups = {"ambiguous": np.ones(5, dtype=bool), "clean_ambiguous": np.array([1, 1, 0, 1, 1], bool)}
    reference = roles, roles[:-1], roles[:-1] + 1, baseline.ravel(), np.array([0, 0, 1, 2, 2]), groups
    return reference, dict(local=baseline.ravel(), paired=baseline.ravel(), recycled=recycled.ravel())


def test_tied_credit_ulp_winners_and_component_resampling():
    ref, scores = decisions()
    cells = judge.summarize(*ref, scores, draws=193)
    row = cells["ambiguous"]
    contrast = row["contrasts"]["recycled_minus_local"]
    assert row["components"] == 3 and row["slots"] == 20
    assert row["scores"]["local"]["top_tie"] == 2 / 5
    assert contrast["transitions"] == [[0, 1, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 1]]
    assert contrast["winner_set_changed"] == 5 and contrast["wrong_to_wrong"] == 1
    assert (contrast["top1_rescues"], contrast["top1_harms"]) == (2, 1)
    assert (contrast["top1_credit_gained"], contrast["top1_credit_lost"]) == (1.5, 1)
    assert contrast["rr_gained"] == pytest.approx(0.75)
    assert contrast["rr_lost"] == pytest.approx(2 / 3)
    assert contrast["top1"][0] == pytest.approx(0.1)
    assert row["contrasts"]["paired_minus_local"]["rr"] == [0.0] * 3
    assert row["contrasts"]["recycled_minus_paired"] == contrast
    assert cells["clean_ambiguous"]["contrasts"]["recycled_minus_local"]["top1_rescues"] == 1
    rr = np.array([0, -2 / 3, 0.5, 0, 0.25])
    owners = ref[4]
    draws = np.random.default_rng(412).integers(3, size=(193, 3))
    means = [np.concatenate([rr[owners == key] for key in draw]).mean() for draw in draws]
    np.testing.assert_allclose(contrast["rr"], [rr.mean(), *np.quantile(means, [0.025, 0.975])])
    deleted = [rr[owners != i].mean() for i in range(3)]
    np.testing.assert_allclose(contrast["rr_delete_one"], [min(deleted), max(deleted)])

    def logloss(x):
        return (np.log(np.exp(x.reshape(-1, 4)).sum(1)) - x[::4]).mean()

    assert contrast["nll"][0] == pytest.approx(logloss(scores["recycled"]) - logloss(scores["local"]))


def test_ambiguity_by_raw_rounded_gap_keeps_ties_and_enforces_the_census():
    start = np.array([0, 4, 8, 12, 14])
    raw = np.array([1.00049, 0, -1, -2, 0, 1.00051, -1, -2, 1, 0, 1, 0, 0.5, 0])
    components = np.array([1, 1, 3, 3])
    masks = dict(multi=np.array([1, 1, 1, 0], bool), clean_multi=np.array([0, 0, 1, 0], bool))
    census = dict(multi=(3, 2), clean_multi=(1, 1), ambiguous=(2, 2), clear=(1, 1), clean_ambiguous=(1, 1))
    chosen = judge.cohort(start, raw, components, masks, census)
    assert chosen["ambiguous"].tolist() == [True, False, True, False]
    assert chosen["clean_ambiguous"].tolist() == [False, False, True, False]
    with pytest.raises(ValueError, match="population"):
        judge.cohort(start, raw, components, masks, dict(census, ambiguous=(2, 1)))


def issue(tmp_path, monkeypatch, *, fit_edit=None, issue_edit=None, transform=None):
    """Use the actual frozen producer schema with tiny inert files and no GPU."""
    ref, scores = decisions()
    for key, n in dict(SCANS=5, SLOTS=20, PEAKS=20).items():
        monkeypatch.setattr(judge, key, n)
    fit, held = tmp_path / "fit", tmp_path / "held"
    fit.mkdir()
    held.mkdir()
    weights = fit / "weights.pt"
    weights.write_bytes(b"fixture")
    fit_path = fit / "receipt.json"
    trained = relation_fit.contract()
    trained.update(weights=judge.digest(weights), stats=dict.fromkeys(scores, {}))
    trained.update(fit_edit or {})
    fit_path.write_text(json.dumps(trained))
    fit_sha = judge.digest(fit_path)
    tape = held / "scores.npz"
    np.savez(tape, **(transform(scores) if transform else scores))
    data = dict(start=ref[0], ion_off=np.arange(21), obs=np.zeros((20, 16)), **{"global": np.zeros((20, 4))})

    def inputs(second, *, uniform, grid_sha):
        assert uniform and grid_sha == judge.HELD_GRID
        return data

    monkeypatch.setattr(relation_issue, "HELD_SHAPE", (5, 20, 20))
    monkeypatch.setattr(relation_issue.hold, "held", inputs)
    monkeypatch.setattr(relation_issue.hold, "restore", lambda x, second: x)
    monkeypatch.setattr(relation_issue, "predict", lambda models, data, device: (scores, "a" * 64))
    _, issued = relation_issue.held(None, "cpu")
    issued.update(
        fit=fit_sha,
        fit_role="fit",
        fit_path=str(fit_path),
        weights=trained["weights"],
        grid_sha=judge.FIT_GRID,
        dependencies=relation_issue.dependencies(),
        allow_promotion=False,
        issuer=judge.digest(judge.Path(relation_issue.__file__)),
        scores=judge.digest(tape),
    )
    issued.update(issue_edit or {})
    receipt = held / "receipt.json"
    receipt.write_text(json.dumps(issued))
    monkeypatch.setattr(judge, "reference", lambda: pytest.fail("opened references before authentication"))
    return tmp_path, judge.digest(receipt), fit_sha, judge.fingerprint(judge.sources())


def test_signed_handoff_does_not_use_old_teachers_or_grades(tmp_path, monkeypatch):
    pins = issue(tmp_path, monkeypatch)
    monkeypatch.setattr(judge, "reference", lambda: decisions()[0])
    report = judge.grade(*pins)
    assert report["source_sha"] == pins[-1] and report["issued"] == pins[1]
    assert report["cells"]["ambiguous"]["contrasts"]["recycled_minus_local"]["rr"][0] == pytest.approx(1 / 60)
    assert report["allow_promotion"] is False
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize(
    "edits",
    [
        {"fit_edit": {"sources": {}}},
        {"fit_edit": {"grid_sha": judge.HELD_GRID}},
        {"issue_edit": {"fit": "b" * 64}},
        {"issue_edit": {"verification": "b" * 64}},
        {"issue_edit": {"allow_promotion": 0}},
        {"issue_edit": {"dependencies": {}}},
        {"issue_edit": {"grid": judge.FIT_GRID}},
        {"issue_edit": {"permutations": [0, 1]}},
        {"issue_edit": {"canonical": "positional"}},
        {"issue_edit": {"max_permutation": dict(local=0.0, paired=0.0, recycled=1e-19)}},
        {"transform": lambda x: dict(reversed(x.items()))},
        {"transform": lambda x: dict(x, local=x["local"][:-1])},
        {"transform": lambda x: dict(x, paired=x["paired"].astype(np.float32))},
        {"transform": lambda x: dict(x, recycled=np.full(20, np.nan))},
    ],
)
def test_signed_but_incompatible_receipt_or_scores_rejected_before_join(tmp_path, monkeypatch, edits):
    pins = issue(tmp_path, monkeypatch, **edits)
    with pytest.raises(ValueError):
        judge.grade(*pins)


@pytest.mark.parametrize(
    "path", ["fit/receipt.json", "fit/weights.pt", "held/receipt.json", "held/scores.npz"]
)
def test_post_lock_mutation_never_reaches_answer_join(tmp_path, monkeypatch, path):
    pins = issue(tmp_path, monkeypatch)
    with (tmp_path / path).open("ab") as out:
        out.write(b" ")
    with pytest.raises(ValueError):
        judge.grade(*pins)


def test_source_pin_checked_before_artifacts(tmp_path):
    with pytest.raises(ValueError, match="dependencies"):
        judge.grade(tmp_path, "a" * 64, "b" * 64, "f" * 64)
