"""Signed support guards, conditional metrics and exact-alias attribution."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.discovery import context_grade as g


def tapes():
    live = np.array([[1, 1, 0], [1, 1, 1], [1, 0, 0]], bool)
    base = np.where(live, np.arange(9, dtype=np.float32).reshape(3, 3), -np.inf)
    joint = np.where(live, -base - 2, -np.inf)
    miss = np.array([2, 1, -3], np.float32)
    source = SimpleNamespace(
        transfer=base, transfer_miss=miss, joint=joint, joint_miss=miss + 4, menu="menu", sha256="offset"
    )
    ref = dict(menu="menu", offsets="offset", issue="paid")
    effects = dict(root=1, donor=2, context=3, conditional=4, erased_root=0, erased_donor=1)

    def tape(arms, pin):
        scores = []
        absent = []
        for name in arms:
            if name.endswith("_joint"):
                z, m = joint, miss + 4
            else:
                z, m = base, miss
            change = effects.get(name.removesuffix("_joint"), 1)
            scores.append(z + change)
            absent.append(m + change)
        return SimpleNamespace(
            arms=arms, logits=np.stack(scores), miss=np.stack(absent), sha256=pin, menu="menu"
        )

    return tape(tuple(reversed(g.ARMS)), "new"), "new", tape(g.old.ARMS, "paid"), ref, source, live


def test_unchanged_orders_and_control_pins():
    tape, pin, previous, ref, source, live = tapes()
    merged, checks = g.merge(tape, pin, previous, ref, source, live)
    assert merged.arms == (*tape.arms, "paired", "paired_joint")
    np.testing.assert_array_equal(merged.logits[-2], previous.logits[previous.arms.index("paired")])
    assert checks["donor_positive"] == live.sum()
    assert checks["root_offset"] == 0


@pytest.mark.parametrize("bad", ["arm", "shape", "issue", "miss", "offset", "negative", "outside", "pad"])
def test_tape_integrity(bad):
    tape, pin, previous, ref, source, live = tapes()
    if bad == "arm":
        tape.arms = (*tape.arms[:-1], "variant")
    if bad == "shape":
        tape.logits = tape.logits[:, :1]
    if bad == "miss":
        tape.miss[2, 1] += 1
    if bad == "offset":
        tape.logits[tape.arms.index("root_joint"), 1, 0] += 1
    if bad == "negative":
        i = tape.arms.index("erased_donor")
        tape.logits[i] += 3
        tape.miss[i] += 3
    if bad == "outside":
        tape.logits[0, 1, 1] = -np.inf
    if bad == "pad":
        tape.logits[0, 0, -1] = 0
    if bad == "issue":
        previous.sha256 = "new"
    with pytest.raises(ValueError):
        g.merge(tape, pin, previous, ref, source, live)


def test_conditional_loss_counts_answer_once_and_is_stable():
    row = np.array([2, 0, 0, 3])
    d = np.array([-5000, 0, 0, 5000], float)
    active, metric = g.pair_metrics(row, d, 5)
    assert active.tolist() == [True, False, True, True, False]
    np.testing.assert_allclose(metric[:, 0], [0.5, 0, 1])
    np.testing.assert_allclose(metric[:, 1], [np.log(3), 5000, 0])
    np.testing.assert_allclose(metric[:, 2], [(1 + 0.5 + 1 / 3) / 3, 0.5, 1])
    np.testing.assert_allclose(metric[:, 3], [1 / 3, 0, 1])
    np.testing.assert_allclose(metric[:, 4], [0, -5000, 5000])


def test_pair_summary_averages_owners_tracks_signed_changes():
    before = np.array([[0, 2, 3], [3, 1, 0], [0, 1, 1]], np.float32)
    root = np.array([[3, 1, 0], [0, 1, 3], [2, 1, 0]], np.float32)
    scores = {"root": root, "paired": before, "paired_joint": before}
    left = np.array([0, 0, 3, 6, 6])
    right = np.array([1, 2, 4, 7, 8])
    doc = g.pair_report(scores, np.arange(3), left, right, 64)
    assert doc["scores"]["root"]["pair_auc"] == pytest.approx(2 / 3)
    assert doc["scores"]["paired"]["pair_auc"] == pytest.approx(1 / 3)
    assert doc["turnover"]["root"]["wins"] == 4
    assert doc["turnover"]["root"]["losses"] == 1
    assert doc["matched"]["root - paired"]["pair_auc"]["delta"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        g.pair_report(scores, np.arange(3), left, right[::-1], 0)


def test_top_one_turnover_excludes_absences_and_labels_exact_pairs():
    names = (*g.ARMS, *g.REFERENCE)
    new = np.array([0, 2, 0, 1])
    old = np.array([1, 0, 1, 2])
    target = np.array([0, 0, 0, 3])
    leaders = np.column_stack([old if k in g.REFERENCE else new for k in names])
    metrics = SimpleNamespace(
        names=names, first=leaders, rank=(leaders == target[:, None])[..., None].astype(float)
    )
    cases = SimpleNamespace(right=np.array([1, 5, 7]), masks=dict(exact=np.array([1, 0, 0], bool)))
    out = g.turnover(metrics, np.full(4, 0.25), target, cases, 3)
    expected = out["context"]
    assert expected["changed"] == 4 and expected["lost"] == 1 and expected["rescued"] == 2
    assert expected["rescued_same"] == 2 and expected["rescued_exact"] == 1
    assert expected["lost_same"] == 1 and expected["lost_exact"] == 0
    assert out["root_joint"]["baseline"] == "paired_joint"


def test_full_score_summary_reproduces_frozen_orders_and_weighted_pair_auc():
    ref = {}
    valid = np.ones((4, 3), bool)
    native = np.array([[1, 0, 2], [1, 0, 2], [3, 0, 2], [2, 1, 0]], np.float32)
    target = np.array([0, 2, 1, 3])
    family = np.arange(4)
    tape = SimpleNamespace(
        arms=(*g.ARMS, *g.CONTROL), logits=np.stack([native] * 11), miss=np.zeros((11, 4), np.float32)
    )
    values = g.stats.evaluate(tape, target, native)
    expected = g.stats.summarize(values, family, np.ones(4, bool), draws=32)
    first = np.array([1, 0, 0, 0], bool)
    exact = np.array([1, 0, 0], bool)
    all_mask = np.ones(3, bool)
    witness = SimpleNamespace(
        left=np.array([0, 0, 5]),
        right=np.array([1, 2, 4]),
        masks=dict(same=all_mask, exact=exact),
        strata=dict(exact_alias=first, equal=target % 2 == 0, unique=target == 1),
    )
    ref.update(
        target=g.data.sha(target),
        family=g.data.sha(family),
        positions=int(valid.sum()),
        cells={"all": expected},
        rivals={"same": dict(pairs=3, scores={name: dict(pair_auc=0.75) for name in g.REFERENCE})},
    )
    result, _ = g.summary(
        ref, tape, native, values, target, family, {"all": np.ones(4, bool)}, np.full(4, 0.25), witness, 32
    )
    assert len(result["cells"]["all"]["matched"]) == 66
    assert result["rivals"]["same"]["scores"]["context"]["pair_auc"] == 0.75
    assert result["turnover"]["conditional"]["wins"] == 0
