"""Synthetic full-search menus. No archived predictions, fitted weights or responses."""

import hashlib
from dataclasses import replace

import numpy as np
import pytest

from scripts.discovery import decision_calibration as dc
from scripts.discovery import decision_calibration_fit as train
from scripts.discovery import direct_issue as direct
from scripts.discovery.live_inverse import Observation


def key(i):
    return "K" * 11 + "".join(chr(ord("A") + i // power % 26) for power in (676, 26, 1))


def blank():
    return dc.Calibrator(
        np.zeros((2, len(dc.CONTEXT))), np.zeros(len(dc.CONTEXT)), np.zeros((3, len(dc.LOCAL)))
    )


def tiny(n, writers=0):
    search = [(key(i), -i) for i in range(n)]
    writer = [key(i + n) for i in range(writers)]
    return dc.prepare(search, writer, dict.fromkeys([key(i) for i in range(n + writers)]), primary_count=n)


def population():
    """Same visible evidence in each stratum. Only the two discarded measurements differ."""
    menus, labels, family, expected = {}, {}, {}, {}
    for f in range(3):
        for scenario in range(2):
            keys = [key(100 * f + 40 * scenario + i) for i in range(30)]
            search = list(zip(keys[:27], [0.0] * 25 + [-2.0] * 2, strict=True))
            writer = keys[27:29]
            rows = {k: direct.Evidence(float(i < 5) * 8, 0.0, 0.0, 0.0) for i, k in enumerate(keys[:25])}
            rows.update({k: direct.Evidence(12.0 if scenario else -12.0, 0, 0, 0) for k in keys[25:27]})
            rows.update(dict.fromkeys(writer))
            menu = dc.prepare(search, writer, rows, primary_count=27)
            # Exact conditional counts. Five strong search candidates get a
            # 4:1 advantage per key, writer odds 3:1, pruned odds 1:1.
            h, w, t, u = (40, 80, 60, 20) if scenario else (120, 40, 10, 30)
            truth = keys[:5] * (h // 10) + keys[5:25] * (h // 40)
            truth += writer[:1] * (3 * w // 4) + writer[1:] * (w // 4)
            truth += keys[25:27] * (t // 2) + keys[29:] * u
            assert len(truth) == 200 and menu.widths == (25, 2, 2)
            for i, k in enumerate(truth):
                name = f"{f}.{scenario}.{i}"
                menus[name], labels[name] = menu, k
                family[name] = f
                expected[name] = np.array([h, w, t, u]) / 200
    return menus, labels, family, expected


def test_oof_recovers_probabilities_and_exploits_only_the_discarded_measurement(capsys):
    menus, labels, family, expected = population()
    folds = train.family_split(family, 3)
    treatment = train.crossfit(menus, labels, family, fold=folds, ridge=0.01)
    hidden = train.crossfit(menus, labels, family, fold=folds, ridge=0.01, tail_context=False)
    assert len(treatment.fits) == 3 and set(treatment.purge_counts.values()) == {0}
    conditional = np.array([0.1] * 5 + [0.025] * 20 + [0.75, 0.25, 0.5, 0.5])
    errors = []
    for name, result in treatment.predictions.items():
        errors.append(np.max(np.abs(np.exp(result.log_event) - expected[name])))
        errors.append(np.max(np.abs(np.exp(result.log_given) - conditional)))
        assert np.exp(result.log_key).sum() + np.exp(result.log_event[3]) == pytest.approx(1, abs=1e-12)
    assert max(errors) < 0.01
    p = hidden.predictions
    np.testing.assert_array_equal(p["0.0.0"].log_source, p["0.1.0"].log_source)
    np.testing.assert_allclose(np.exp(p["0.0.0"].log_source), [0.4, 0.3, 0.3], atol=0.001)
    stats = train.grade(treatment.predictions, labels)
    control = train.grade(hidden.predictions, labels)
    assert control["source_nll"] - stats["source_nll"] > 0.04
    assert stats["source_brier"] < control["source_brier"]
    assert stats["absent_brier"] < control["absent_brier"]
    assert stats["outside_brier"] < control["outside_brier"]
    assert stats["identity_nll"] == pytest.approx(control["identity_nll"], abs=1e-12)
    assert stats["full_nll"] == pytest.approx(
        sum(stats[k] for k in ("source_nll", "outside_split_nll", "identity_nll"))
    )
    wrong = {}
    for q, m in menus.items():
        f, s, _ = q.split(".")
        partner = menus[f"{f}.{1 - int(s)}.0"]
        # These two strata differ only in the two omitted retrieval measurements.
        # They are constant within each pruned source, so relative logits coincide.
        wrong[q] = replace(m, context=partner.context)
    issued = {}
    for f, fitted in treatment.fits.items():
        part = {q: wrong[q] for q in wrong if folds[q] == f}
        issued.update(fitted.model.predict(part))
        placebo = hidden.fits[f].model.predict(part)
        for q in part:
            np.testing.assert_array_equal(placebo[q].log_source, hidden.predictions[q].log_source)
    reversed_nll = train.grade(issued, labels)["source_nll"]
    assert reversed_nll > control["source_nll"]
    with capsys.disabled():
        print(
            "synthetic max_error",
            max(errors),
            "source NLL full / hidden / reversed",
            stats["source_nll"],
            control["source_nll"],
            reversed_nll,
        )


def test_duplicate_spellings_cannot_purchase_mass_and_tied_cutoff_survives():
    primary = [(key(i), -min(i, 24) if i < 27 else -i) for i in range(30)]
    writer = [key(29), key(35)]
    evidence = dict.fromkeys([k for k, _ in primary] + writer)
    data = dc.prepare(primary, writer, evidence, primary_count=30)
    reference = direct.shortlist(primary, writer)
    assert data.widths == (28, 1, 2)
    assert data.keys[: data.retained] == reference.keys
    assert data.keys[-2:] == (key(27), key(28))
    assert data.local[27, dc.LOCAL.index("neg_log_search_rank")] == pytest.approx(-np.log(30))
    assert data.local[27, dc.LOCAL.index("shared")] == 1
    variant = dc.prepare(primary[::-1] * 5 + [(key(29), -1000)], writer * 3, evidence, primary_count=30)
    observed = Observation(
        reference, {k: evidence[k] for k in reference.keys}, dict.fromkeys(reference.keys, "C")
    )
    bridge = dc.from_observation(observed, primary, {key(27): None, key(28): None}, primary_count=30)
    for other in (variant, bridge):
        assert other.keys == data.keys
        np.testing.assert_array_equal(other.local, data.local)
        np.testing.assert_array_equal(other.context, data.context)
    with pytest.raises(ValueError, match="Different Direct"):
        dc.from_observation(observed, primary[:-1], {}, primary_count=29)
    with pytest.raises(ValueError, match="retained evidence"):
        dc.from_observation(observed, primary, evidence, primary_count=30)
    with pytest.raises(ValueError, match="retained evidence"):
        dc.from_observation(
            replace(observed, drawings={}), primary, {key(27): None, key(28): None}, primary_count=30
        )


def test_structural_zeros_ragged_batch_joint_mass_and_immutable_scores():
    menus = {"none": tiny(0), "one": tiny(1), "many": tiny(25), "novel": tiny(0, 2), "both": tiny(27, 4)}
    out = blank().predict(menus)
    np.testing.assert_array_equal(np.exp(out["none"].log_event), [0, 0, 0, 1])
    np.testing.assert_allclose(np.exp(out["novel"].log_event), [0, 0.5, 0, 0.5])
    np.testing.assert_allclose(np.exp(out["both"].log_event), [1 / 3, 1 / 3, 1 / 6, 1 / 6])
    np.testing.assert_array_equal(out["one"].log_source, out["many"].log_source)
    assert out["none"].rank() == () and out["novel"].rank() == (key(0), key(1))
    assert out["many"].rank() == tuple(key(i) for i in range(25))
    assert out["both"].rank()[:4] == tuple(key(i) for i in range(27, 31))
    assert key(25) in out["both"].rank(wide=True) and key(25) not in out["both"].rank()
    for q, record in out.items():
        alone = blank().predict({q: menus[q]})[q]
        np.testing.assert_allclose(record.log_key, alone.log_key, atol=1e-12)
        assert not record.log_given.flags.writeable and not record.log_event.flags.writeable
        assert np.exp(record.log_key).sum() + np.exp(record.log_event[-1]) == pytest.approx(1, abs=1e-12)


def test_saturated_logits_remain_finite_in_log_space_and_rank_tail_only_when_open():
    model = blank()
    gate = model.source.copy()
    gate[:, 0] = [-4000, -5000]
    censor = model.censored.copy()
    censor[0] = 1000
    model = replace(model, source=gate, censored=censor)
    forecast = model.predict({"q": tiny(26, 1)})
    p = forecast["q"]
    assert p.rank(wide=True)[0] == key(25)
    assert key(25) not in p.rank()
    assert train.grade(forecast, {"q": key(25)})["wide_rr25"] == 1
    assert train.grade(forecast, {"q": key(25)})["retained_rr25"] == 0
    assert train.grade(forecast, {"q": key(26)})["full_nll"] == pytest.approx(5000)
    assert train.grade(forecast, {"q": key(27)})["full_nll"] == pytest.approx(1000)


def test_zero_measurement_is_distinct_from_unknown_and_missing_is_not_a_negative():
    rows = [(key(0), 1.0), (key(1), 1.0)]
    evidence = {key(0): direct.Evidence(0.0, 0.0, 0.0, 0.0), key(1): None}
    m = dc.prepare(rows, [], evidence, primary_count=2)
    assert m.context[dc.CONTEXT.index("search_retrieval_coverage")] == 0.5
    assert m.context[dc.CONTEXT.index("search_ppm_coverage")] == 0
    np.testing.assert_array_equal(m.local[:, dc.LOCAL.index("has_retrieval")], [1, 0])
    np.testing.assert_array_equal(m.local[:, dc.LOCAL.index("relative_retrieval")], [0, 0])
    with pytest.raises(ValueError, match="union"):
        dc.prepare(rows, [], {key(0): None}, primary_count=2)
    with pytest.raises(ValueError, match="pre-cut"):
        dc.prepare(rows[:1], [], {key(0): None}, primary_count=2)
    with pytest.raises(ValueError, match="physics"):
        dc.prepare([], [key(0)], {key(0): direct.Evidence(0, 0, 0, 0, 0)}, primary_count=0)
    for k in (None, "", "x" * 14):
        with pytest.raises(ValueError):
            train.fit({"q": m}, {"q": k})
    with pytest.raises(ValueError):
        dc.prepare(rows, [], dict.fromkeys(evidence, direct.Evidence(np.nan, 0, 0, 0)), primary_count=2)


def test_mixed_library_folds_purge_siblings_and_never_use_held_labels_or_scaling():
    menus = {name: tiny(3, 1) for name in "abcde"}
    labels = dict(zip(menus, [key(0), key(0), key(3), key(3), key(1)], strict=True))
    family = dict(zip(menus, [1, 1, 2, 3, 4], strict=True))
    library = dict(zip(menus, ["A", "B", "B", "C", "A"], strict=True))
    first = train.crossfit(menus, labels, family, fold=library)
    alternative = dict(menus, b=tiny(32, 5))
    weights = dict.fromkeys(menus, 1.0)
    weights.update(a=500, b=700, e=1000)
    changed = train.crossfit(
        alternative, dict(labels, a=key(700), b=key(700), e=key(700)), family, fold=library, weight=weights
    )
    assert first.purge_counts == {"A": 1, "B": 1, "C": 0}
    assert first.fits["A"].events == {"search": 0, "writer": 2, "pruned": 0, "absent": 0}
    for q in ("a", "e"):
        np.testing.assert_array_equal(changed.predictions[q].log_key, first.predictions[q].log_key)
    with pytest.raises(ValueError, match="family-disjoint"):
        train.crossfit(menus, labels, dict.fromkeys(menus, 1), fold=library)
    with pytest.raises(ValueError):
        train.crossfit(menus, labels, family, fold=dict(library, f="C"))
    with pytest.raises(ValueError):
        train.family_split(dict(family, e=None), 2)


def test_ragged_gradient_matches_literal_loss_with_one_weight_per_owner():
    sizes = np.array([3, 2, 1, 4])
    starts = np.r_[0, sizes.cumsum()]
    picked = np.array([1, 3, 5, 8])
    x = np.sin(np.arange(50).reshape(10, 5))
    weight = np.array([1.0, 2.0, 7.0, 3.5])
    beta = np.linspace(-0.5, 0.8, 5)
    ridge = 0.75

    def scalar(b):
        vals = x @ b
        return 0.5 * ridge * sum(b * b) + sum(
            wi * (np.log(np.exp(vals[a:c]).sum()) - vals[i])
            for a, c, wi, i in zip(starts[:-1], starts[1:], weight, picked, strict=True)
        )

    actual, grad = train._objective(beta, x, sizes, picked, weight, ridge)
    assert actual == pytest.approx(scalar(beta))
    fd = np.array([(scalar(beta + z) - scalar(beta - z)) / 2e-6 for z in 1e-6 * np.eye(5)])
    np.testing.assert_allclose(grad, fd, atol=1e-8)


def test_single_source_fit_conditional_positions_weights_and_absent_only():
    menus = {"a": tiny(1), "b": tiny(1), "empty": tiny(0)}
    labels = {"a": key(0), "b": key(1), "empty": key(8)}
    weights = {"a": 3, "b": 1, "empty": 2}
    f = train.fit(menus, labels, ridge=0.0001, weight=weights)
    assert not np.any(f.model.identity)
    scores = f.model.predict(menus)
    assert np.exp(scores["a"].log_event[0]) == pytest.approx(0.75, abs=0.001)
    assert train.grade(scores, labels, weight=weights)["retained_rr25"] == 0.5
    f = train.fit({"empty": tiny(0)}, {"empty": key(0)})
    assert not np.any(f.model.source) and not np.any(f.model.censored)
    with pytest.raises(ValueError):
        train.fit(menus, labels, weight=dict(weights, empty=0))
    with pytest.raises(ValueError):
        train.fit(menus, labels, ridge=0)


def test_random_ragged_owners_exact_full_log_likelihood_decomposition():
    menus, truth = {}, {}
    for i in range(32):
        n = i % 6 + (25 if i % 2 else 0)
        menus[str(i)] = tiny(n, i % 4)
        count = len(menus[str(i)].keys)
        truth[str(i)] = key((i * 7) % (count + 1))
    result = train.fit(menus, truth)
    pred = result.model.predict(menus)
    costs = []
    for q, p in pred.items():
        k = truth[q]
        costs.append(-p.log_key[p.keys.index(k)] if k in p.keys else -p.log_event[-1])
    assert train.grade(pred, truth)["full_nll"] == pytest.approx(np.mean(costs), abs=1e-12)


def test_packet_roundtrip_binds_feature_units_and_prediction():
    menus = {"first": tiny(5), "second": tiny(32, 2), "last": tiny(9, 2)}
    model = train.fit(menus, dict(first=key(1), second=key(29), last=key(9)), tail_context=False).model
    payload = dc.pack_weights(model)
    digest = hashlib.sha256(payload).hexdigest()
    restored = dc.load_weights(payload, digest)
    assert dc.pack_weights(restored) == payload
    for q, forecast in restored.predict(menus).items():
        np.testing.assert_array_equal(forecast.log_key, model.predict(menus)[q].log_key)
    with pytest.raises(ValueError, match="digest"):
        dc.load_weights(payload + b" ", digest)
    for altered in (
        payload.replace(b"retrieval", b"wrong"),
        payload.replace(b'"depth":25', b'"depth":31'),
        payload.replace(b'"depth":25', b'"depth":23,"depth":25'),
    ):
        with pytest.raises(ValueError, match="contract"):
            dc.load_weights(altered, hashlib.sha256(altered).hexdigest())


def test_empty_menu_adds_no_fictitious_calibration_row():
    menus = {"a": tiny(4), "b": tiny(1, 3), "c": tiny(2, 4)}
    labels = {"a": key(1), "b": key(8), "c": key(5)}
    base = train.fit(menus, labels)
    extended = train.fit(dict(menus, void=tiny(0)), dict(labels, void=key(7)))
    assert dc.pack_weights(base.model) == dc.pack_weights(extended.model)
    assert extended.events["absent"] == base.events["absent"] + 1
