"""Synthetic physical owners, native training and all directed feature cells."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from test_discovery_panel_inner import _declaration, _previous, _trainer
from test_discovery_panel_inner import synthetic as synthetic

from scripts.discovery import panel_allowlist as allowed
from scripts.discovery import panel_inner as inner
from scripts.discovery import panel_nested as nested
from scripts.discovery import panel_nested_features as features
from scripts.discovery import panel_spectra as spectra
from scripts.discovery import panel_training as training


def _teacher(plan, key):
    return _declaration(nested.name(key), {"fit": np.unique(plan.fit_rows(key)[:, 1])})


def _bank(plan):
    models, pins = {}, {}
    for k in plan.teachers:
        decl = _teacher(plan, k)
        pins[k] = plan.plan_sha256(k, **decl)
        models[k] = plan.fit(k, **decl, expected_plan_sha256=pins[k], train=_trainer({}))
    return plan.verify(models, expected_plans=pins), pins


def _measurements():
    raw = {}
    for batch in spectra.TrainingSpectra():
        raw.update(zip(batch.scan, batch.precursor_mz, strict=True))

    def score(model, rows):
        table = json.loads(model.artifact.read_bytes())["memory"]
        assert not rows.flags.writeable
        return rows, np.array([[str(raw[s]) in table, raw[s]] for s in rows[:, 0]], dtype=np.float64)

    return score


def _pipeline(plan):
    bank, pins = _bank(plan)
    callback = _measurements()
    Path("score.py").write_bytes(Path(__file__).read_bytes())
    scorer = features.Features(bank, producer=Path("score.py"), score=callback, columns=("seen", "pmz"))
    issued = {}
    for cell in plan.cells:
        key = cell.teacher, cell.target
        if key not in issued:
            issued[key] = scorer.issue(*key)
    return scorer, issued, pins


def _arguments(plan, issued, receiver, role):
    parts = {t: issued[k, t] for t, k in plan.targets(receiver, role).items()}
    kwargs = dict(
        receiver=receiver, role=role, parts=parts, expected_scores={t: p.sha256 for t, p in parts.items()}
    )
    if role != "receiver":
        ids = np.unique(plan.ranker_rows(receiver, role)[:, 1])
        keys = np.array([chr(65 + i) * 14 for i in ids], dtype="S14")
        kwargs.update(
            targets=(ids, keys), expected_targets=features.target_pin(plan, receiver, role, ids, keys)
        )
    return kwargs


@pytest.mark.parametrize("select", [False, True])
def test_complete_matrix_then_fresh_ranker_with_all_teachers_as_parents(select):
    splits = tuple(inner.Split(i, (i + 1) % 5 if select else None) for i in nested.FOLDS)
    plan = nested.Plan(splits)
    assert len(plan.teachers) == 15
    assert len(plan.cells) == 25
    scorer, issued, _ = _pipeline(plan)
    assert len(issued) == 25
    allowed_rows = allowed.Allowlist().pairs
    views = {}
    for i in nested.FOLDS:
        roles = ["fit", "selection", "receiver"] if select else ["fit", "receiver"]
        matrices = {role: scorer.assemble(**_arguments(plan, issued, i, role)) for role in roles}
        rows = np.vstack([m.pairs for m in matrices.values()])
        np.testing.assert_array_equal(rows[np.argsort(rows[:, 0])], allowed_rows)
        assert matrices["receiver"].keys is None
        for m in matrices.values():
            assert not m.values[:, 0].any() and not m.values.flags.writeable
        views[i] = matrices
    # Use actual step alignment and selection ancestry, including every teacher.
    rankers, pins = {}, {}
    for split in splits:
        matrices = views[split.receiver]
        targets = {role: m.owners for role, m in matrices.items() if role != "receiver"}
        parents = {k: p for role in targets for k, p in matrices[role].parents.items()}
        decl = _declaration(f"ranker_{split.receiver}", targets, **parents)
        pins[split] = inner.plan_sha256(split=split, **decl)

        def train(steps, matrices=matrices, receiver=split.receiver):
            values = []
            for step in steps:
                x, y = matrices[step.role].for_step(receiver, step)
                with pytest.raises(ValueError, match="receiver"):
                    matrices[step.role].for_step((receiver + 1) % 5, step)
                np.testing.assert_array_equal(x[:, 1], step.batch.precursor_mz)
                expected = [chr(65 + i) * 14 for i in step.batch.owners]
                np.testing.assert_array_equal(y, np.array(expected, dtype="S14"))
                values.extend(y.tolist())
            return lambda f: f.write(b"".join(values))

        rankers[split] = inner.fit(split=split, expected_plan_sha256=pins[split], **decl, train=train)
    routes = inner.verify_oof(rankers, expected_plans=pins)
    for i in nested.FOLDS:
        np.testing.assert_array_equal(routes[i].pairs, views[i]["receiver"].pairs)


def test_global_oof_looks_valid_per_target_and_leaks_every_ranker_receiver():
    plan = nested.Plan()
    scorer, issued, _ = _pipeline(plan)
    # Each diagonal teacher is legal under the earlier single-fold consumer.
    global_models = {inner.Split(i): scorer.teachers.models[i,] for i in nested.FOLDS}
    global_pins = {
        s: inner._pin(s, json.loads(model.receipt.read_bytes())["producer"]["sha256"])
        for s, model in global_models.items()
    }
    inner.verify_oof(global_models, expected_plans=global_pins)
    score = _measurements()
    rejected = 0
    for receiver in nested.FOLDS:
        kwargs = _arguments(plan, issued, receiver, "fit")
        for t in kwargs["parts"]:
            global_part = issued[(t,), t]
            assert not global_part.values[:, 0].any()
            # A second read of the synthetic table recovers all outer categories.
            outer = plan.rows(receiver)
            outer.flags.writeable = False
            assert score(global_models[inner.Split(t)], outer)[1][:, 0].all()
            with pytest.raises(ValueError, match="wrong teacher"):
                scorer.assemble(
                    **(
                        kwargs
                        | dict(
                            parts=kwargs["parts"] | {t: global_part},
                            expected_scores=kwargs["expected_scores"] | {t: global_part.sha256},
                        )
                    )
                )
            rejected += 1
    assert rejected == 20


@pytest.mark.parametrize("case", ["direct", "teacher", "partial", "selector"])
def test_model_fit_rejects_ineligible_or_incomplete_ancestry(case):
    plan = nested.Plan()
    key = (0, 1)
    decl = _teacher(plan, key)
    if case == "direct":
        decl = _teacher(plan, (1,))
    elif case == "teacher":
        decl["parents"]["teacher"] = _previous(_declaration("leak", {"fit": [1]}))
    elif case == "selector":
        decl["roles"]["selection"] = _declaration("local", {"selection": [1]})["roles"]["selection"]
        decl["schedule"] += ("selection",)
    else:
        decl = _declaration("part", {"fit": [5]})
    pin = plan.plan_sha256(key, **decl)
    with pytest.raises(
        ValueError, match="excluded family|exact training complement|without direct selection"
    ):
        plan.fit(key, expected_plan_sha256=pin, **decl, train=lambda _: pytest.fail("bad teacher started"))


def test_swapped_truncated_or_reissued_feature_and_target_data_fail_closed():
    plan = nested.Plan()
    scorer, issued, pins = _pipeline(plan)
    kwargs = _arguments(plan, issued, 0, "fit")
    a, b, *_ = kwargs["parts"]
    part = kwargs["parts"][a]
    for bad in (
        kwargs["parts"][b],
        replace(part, pairs=part.pairs[::-1].copy()),
        replace(part, pairs=part.pairs[:-1], values=part.values[:-1]),
        replace(part, pairs=part.pairs[:, ::-1].copy()),
        replace(part, values=np.full_like(part.values, np.nan)),
        replace(part, values=part.values.astype(np.float32)),
    ):
        with pytest.raises(ValueError):
            scorer.assemble(
                **(
                    kwargs
                    | dict(
                        parts=kwargs["parts"] | {a: bad},
                        expected_scores=kwargs["expected_scores"] | {a: bad.sha256},
                    )
                )
            )
    with pytest.raises(ValueError, match="changed signed"):
        changed = replace(part, values=part.values + 1)
        scorer.assemble(**(kwargs | dict(parts=kwargs["parts"] | {a: changed})))
    with pytest.raises(ValueError, match="menu"):
        scorer.assemble(**(kwargs | dict(parts={a: part})))
    ids, labels = kwargs["targets"]
    with pytest.raises(ValueError, match="owner targets"):
        scorer.assemble(**(kwargs | dict(targets=(ids, labels[::-1].copy()))))
    for rows, keys in (
        (ids[::-1].copy(), labels[::-1].copy()),
        (ids[1:], labels[1:]),
        (ids, np.repeat(labels[:1], len(labels))),
    ):
        with pytest.raises(ValueError, match="owner targets"):
            scorer.assemble(
                **(
                    kwargs
                    | dict(
                        targets=(rows, keys), expected_targets=features.target_pin(plan, 0, "fit", rows, keys)
                    )
                )
            )
    with pytest.raises(ValueError, match="receiver labels"):
        scorer.assemble(**(_arguments(plan, issued, 0, "receiver") | dict(targets=(ids, labels))))
    different = features.Features(
        scorer.teachers, producer=Path("score.py"), score=_measurements(), columns=("pmz", "seen")
    )
    with pytest.raises(ValueError, match="schema"):
        different.assemble(**kwargs)
    with pytest.raises(ValueError, match="reordered"):
        wrong = features.Features(
            scorer.teachers,
            producer=Path("score.py"),
            columns=("seen", "pmz"),
            score=lambda m, rows: (rows[::-1], np.zeros((len(rows), 2))),
        )
        wrong.issue((0, 1), 1)
    with pytest.raises(ValueError, match="scoring implementation"):
        features.Features(
            scorer.teachers, producer=Path("driver.py"), score=_measurements(), columns=("seen", "pmz")
        )
    with pytest.raises(ValueError, match="wrong scoring target"):
        scorer.issue((0, 1), 2)
    models = dict(scorer.teachers.models)
    models[(1,)], models[(0,)] = models[(0,)], models[(1,)]
    with pytest.raises(ValueError, match="wrong nested model"):
        plan.verify(models, expected_plans=pins)
    models[(1,)].artifact.write_bytes(b"new model")
    with pytest.raises(ValueError, match="changed file"):
        scorer.assemble(**kwargs)


def test_teacher_reuse_requires_identical_declared_fit_policy():
    plan = nested.Plan()
    bank, pins = _bank(plan)
    key = (0, 1)
    declaration = _declaration("different", {"fit": np.unique(plan.fit_rows(key)[:, 1])})
    declaration["schedule"] = ("fit", "fit")
    pin = plan.plan_sha256(key, **declaration)
    model = plan.fit(key, **declaration, expected_plan_sha256=pin, train=_trainer({}))
    with pytest.raises(ValueError, match="mixed teacher recipes"):
        plan.verify(dict(bank.models) | {key: model}, expected_plans=pins | {key: pin})


def test_selector_is_in_the_exclusions_of_all_teacher_roles():
    plan = nested.Plan(tuple(inner.Split(i, (i + 1) % 5) for i in nested.FOLDS))
    assert plan.targets(0, "fit")[2] == (0, 1, 2)
    assert plan.targets(2, "fit")[0] == (0, 2, 3)
    assert plan.targets(0, "selection")[1] == plan.targets(0, "receiver")[0] == (0, 1)
    with pytest.raises(ValueError):
        plan.fit_rows((1, 0))
    stats = nested.counts(plan)
    assert stats["shared_fit_pairs"] == allowed.SCANS * 7
    assert stats["naive_fit_pairs"] == allowed.SCANS * 12


# Exercise the legacy in-place header mutation while NumPy still permits it.
@pytest.mark.filterwarnings(
    "ignore:Setting the shape on a NumPy array has been deprecated:DeprecationWarning"
)
def test_after_verification_a_cell_cannot_be_redirected_to_a_legal_global_teacher():
    plan = nested.Plan()
    scorer, issued, _ = _pipeline(plan)
    kwargs = _arguments(plan, issued, 0, "fit")
    # Previously, writing plan.cells here convinced the assembler to accept
    # the signed (1,) diagonal tape instead of the required (0, 1) tape.
    replacement = tuple(
        replace(c, teacher=(1,)) if (c.receiver, c.target) == (0, 1) else c for c in plan.cells
    )
    with pytest.raises((AttributeError, TypeError)):
        plan.cells = replacement
    with pytest.raises((AttributeError, TypeError)):
        plan._selectors = (1, 2, 3, 4, 0)
    with pytest.raises((AttributeError, TypeError)):
        scorer.columns = ("pmz", "seen")
    with pytest.raises(TypeError):
        scorer.teachers.models[(0, 1)] = scorer.teachers.models[(1,)]
    for axis in ("pairs", "owners", "family", "assignment", "scan_fold"):
        array = getattr(plan._a, axis)
        with pytest.raises(ValueError):
            array.flags.writeable = True
        shape = array.shape
        array.shape = (1, -1)
        assert getattr(plan._a, axis).shape == shape
    # Public rows and dictionaries are detached copies.
    plan.targets(0, "fit")[1] = (1,)
    plan.rows(1)[:] = 0
    assert plan.targets(0, "fit")[1] == (0, 1)
    global_part = issued[(1,), 1]
    with pytest.raises(ValueError, match="wrong teacher"):
        scorer.assemble(
            **(
                kwargs
                | dict(
                    parts=kwargs["parts"] | {1: global_part},
                    expected_scores=kwargs["expected_scores"] | {1: global_part.sha256},
                )
            )
        )
    matrix = scorer.assemble(**kwargs)
    with pytest.raises(TypeError):
        matrix.parents["wrong"] = scorer.teachers.models[(1,)]
    matrix.values.shape = (1, -1)
    with pytest.raises(ValueError, match="changed matrix layout"):
        matrix.for_step(0, training.Step("fit", 0, 0, spectra.TrainingSpectra()[1]))
