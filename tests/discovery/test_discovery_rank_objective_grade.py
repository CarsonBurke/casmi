"""No data access. Independent arithmetic and fake assignments for the objective grade."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from test_discovery_common_choice_grade import archive, fixture

from casmi import usage
from scripts.discovery import rank_objective_grade as judge


def fake(**updates):
    fields = dict(PRIMARY="full", ARMS=judge.ARMS, PAIRS=judge.PAIRS)
    fields.update(updates)
    return SimpleNamespace(**fields)


def test_only_v8_reaches_design_and_only_registered_contrasts_are_allowed():
    policy = judge.Native(fake(design=lambda menu, tape, raw: raw))
    evidence = object()
    assert policy.design(None, None, {"v8": evidence, "v10_48": object()}) is evidence
    assert len(judge.PAIRS) == len(set(judge.PAIRS)) == 20
    with pytest.raises(ValueError, match="objective registry"):
        judge.Native(fake(PAIRS=(*judge.PAIRS, ("conditional", "direct"))))
    with pytest.raises(ValueError, match="objective registry"):
        judge.Native(fake(PRIMARY="full_rr"))


def ledger():
    masks = dict(
        v13_C1C2=np.array([True, False, False]),
        c3=np.array([False, True, True]),
        writer_only=np.array([False, False, True]),
        np_shared=np.array([False, True, False]),
    )
    masks["all"] = masks["v13_C1C2"] | masks["c3"]
    # One answer tied across ranks 25–26 and one absent answer.
    hit = np.array([True, False, True])
    rr = dict(conditional=np.array([1.0, 0.0, 0.02]), full=np.array([0.5, 0.0, 1.0]))
    paid = dict(conditional=np.array([1.0, 0.0, 0.5]), full=hit.astype(float))
    arms = {
        arm: {k: dict(expected_paid=values[m].sum()) for k, m in masks.items()}
        for arm, values in paid.items()
    }
    return masks, hit, rr, arms, [("full", "conditional")]


def test_exact_ceiling_and_gross_cost_use_paid_tie_probability_and_all_denominators():
    read = judge.opportunity(*ledger())
    assert read["exact"]["ceiling"] == pytest.approx(0.925)
    assert read["all"]["ceiling"] == pytest.approx(2 / 3)
    assert read["np_shared"]["ceiling"] == 0
    masked = read["c3"]["arms"]["conditional"]
    assert masked == pytest.approx(dict(rr=0.01, outside_25=0.25, within_25=0.24, ranking_loss=0.49))
    gross = read["exact"]["gross"]["full - conditional"]
    assert gross == pytest.approx(dict(gain=0.15 * 0.49, cost=0.425, net=0.15 * 0.49 - 0.425))
    for entry in read.values():
        for arm in entry["arms"].values():
            assert arm["rr"] + arm["outside_25"] + arm["within_25"] + entry["unavailable"] == pytest.approx(1)


def test_unavailable_answer_receives_neither_rr_nor_paid_mass():
    masks, hit, rr, arms, pairs = ledger()
    rr["full"][1] = 0.001
    with pytest.raises(ValueError, match="credit outside answer"):
        judge.opportunity(masks, hit, rr, arms, pairs)
    rr["full"][1] = 0
    arms["full"]["np_shared"]["expected_paid"] = 1
    with pytest.raises(ValueError, match="paid credit outside"):
        judge.opportunity(masks, hit, rr, arms, pairs)


def two_axes():
    menu, keys, target, truth, family, axis, active = fixture()
    axes = dict(libraries=axis, panel=np.arange(len(axis)) % 5)
    views = dict(
        v13_C1C2=family < 34,
        c3=family >= 34,
        writer_only=family == 35,
        np_shared=family == 36,
        all=np.ones(len(family), bool),
    )
    direct, native = [
        dict(fits={key: archive(menu, family, fold, active, arm) for key, fold in axes.items()})
        for arm in judge.metrics.CONTROLS
    ]
    old_beta = dict(slopes=dict(constant=0.0), outside=[0.0])
    previous = dict(splits={}, paired={})
    avg = (1 + 0.5 + 1 / 3) / 3
    simple = np.full(active.sum(), avg)
    simple[4] = 0
    owners = menu.owner
    flat = np.where(np.isfinite(menu.fallback), menu.fallback, 0.0)
    issued = judge.system_grade.order(menu.start, keys, flat)[active]
    order_sha = judge.system_grade.sha(issued.astype("S14").tobytes())
    controls = (*judge.metrics.CONTROLS, "conditional")
    for split, fold in axes.items():
        fits = {}
        for label in np.unique(fold):
            held = active & (fold == label)
            train = active & ~np.isin(family, family[held])
            fits[str(label)] = dict(
                train=int(train.sum()),
                test=int(held.sum()),
                purged=int((active & ~held & ~train).sum()),
                train_missing=int(train[4]),
                train_writer=int((train[owners] & truth & (menu.x["direct"][:, 2] == 1)).sum()),
                params={"v8": {"conditional": old_beta}},
            )
        previous["splits"][split] = dict(orders=dict.fromkeys(controls, order_sha), fits=fits)
    previous["paired"]["counts"] = {
        k: dict(n=int((active & mask).sum()), families=len(np.unique(family[active & mask])))
        for k, mask in views.items()
    }
    means = {k: simple[mask[active]].mean() for k, mask in views.items()}
    means["exact"] = 0.85 * means["v13_C1C2"] + 0.15 * means["c3"]
    previous["paired"]["scores"] = {
        k: {f"{split}/{arm}": value for arm in controls for split in axes} for k, value in means.items()
    }

    def fit(data, train, y):
        assert not y[~train[data.owner]].any()
        assert not train.flags.writeable and not y.flags.writeable
        assert train[0] == train[1]
        z = {arm: flat.copy() for arm in judge.ARMS}
        z["full"][~np.isfinite(menu.fallback)] = np.arange(3 * active.sum() + 3) % 3
        return z, dict(conditional=deepcopy(old_beta))

    return (
        fake(fit_partition=fit),
        menu,
        menu,
        keys,
        target,
        truth,
        np.ones_like(truth),
        family,
        axes,
        active,
        views,
        direct,
        native,
        previous,
    )


def test_conditional_reconstitution_and_utility_scale_never_becomes_probability():
    args = two_axes()
    report = judge.grade(*args)
    assert len(report["paired"]["contrasts"]) == 40
    assert "simultaneous95" in report["paired"]["contrasts"][judge.PRIMARY]["exact"]
    for split, detail in report["splits"].items():
        for arm in judge.UTILITY:
            assert "conditional_nll" not in detail["arms"][arm]["all"]
            assert "conditional_writer_mass" not in detail["arms"][arm]["all"]
            assert "margin_change" not in detail["arms"][arm]["all"]
        assert "conditional_nll" in detail["arms"]["conditional"]["all"]
        assert detail["loss"]["all"]["ceiling"] == pytest.approx(63 / 64)
        assert detail["loss"]["exact"]["gross"]["full - conditional"]["net"] == pytest.approx(
            report["paired"]["contrasts"][f"{split}/full - {split}/conditional"]["exact"]["delta"]
        )
    print(usage.process())


def test_digest_fit_and_control_score_drift_fail_closed():
    *_, previous = two_axes()
    axis = "libraries"
    report = deepcopy(previous["splits"][axis])
    for row in report["fits"].values():
        row["params"] = row["params"]["v8"]
    judge.verify_split(axis, report, previous)
    control = report["fits"]["0"]["params"]["conditional"]
    control["slopes"]["constant"] = 1.0
    with pytest.raises(ValueError, match="refit differs"):
        judge.verify_split(axis, report, previous)
    report["orders"]["direct"] = "tampered"
    with pytest.raises(ValueError, match="orders"):
        judge.verify_split(axis, report, previous)
    paired = deepcopy(previous["paired"])
    paired["scores"]["exact"]["panel/canonical/native"] = 7.0
    with pytest.raises(ValueError, match="control drift"):
        judge.verify_controls(paired, previous)


def test_prior_source_binding_uses_full_digest_objects(monkeypatch):
    from pathlib import Path

    bindings = dict(
        raw=judge.prior.V8,
        slots=judge.system_grade.SLOTS,
        trainer=judge.CONTROL,
        judge=judge.receipt.file_digest(Path(judge.prior.__file__)),
        metrics=judge.receipt.file_digest(Path(judge.metrics.__file__)),
    )
    assert bindings["judge"]["sha256"] == judge.JUDGE
    assert bindings["metrics"]["sha256"] == judge.AUDIT
    old = dict(
        bindings=bindings,
        prepared=dict(payload="fixed", design="old"),
        reports=dict(refit="approved"),
    )
    monkeypatch.setattr(judge.prior, "archived", lambda path, digest: old)
    current = dict(payload="fixed", design="new")
    assert judge.verify_previous(current) == "approved"
    for altered in (dict(payload="bad"), dict(payload="fixed", slots=3)):
        with pytest.raises((ValueError, KeyError)):
            judge.verify_previous(altered)
    bindings["judge"]["bytes"] += 1
    with pytest.raises(ValueError, match="changed 37958 inputs"):
        judge.verify_previous(current)
