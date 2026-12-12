"""The publication path and paired grade must agree on every development owner."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi.eval import cumulative as c
from casmi.eval import screen
from scripts.v33 import eval_joint_v33_panel as issuer


@pytest.fixture
def panel(tmp_path, monkeypatch):
    ids = [f"w1:{i:02d}" for i in range(16)]
    i = np.arange(len(ids))
    member = i % 2 == 0
    design = c.Design.build(ids, i // 2, member, draws=129)
    empty = np.zeros(design.draws)
    db = tmp_path / c.ROOT / "history.sqlite"
    db.parent.mkdir(parents=True)
    c.initialize(db, empty)
    monkeypatch.setattr(c, "load_design", lambda _: (design, {}, empty))
    monkeypatch.setattr(issuer, "DATA", tmp_path)
    view = pl.DataFrame(dict(uid=ids, truth_key=["hit"] * len(ids), family=i // 2))
    masks = {"v13_C1C2": member, "c3": ~member}
    cells = {k: view.filter(pl.Series(mask))["uid"].to_list() for k, mask in masks.items()}
    cells["all_1012"] = list(reversed(ids))
    monkeypatch.setattr(screen, "roster", lambda _: (view, masks))
    monkeypatch.setattr(screen, "development_views", lambda _: (view, masks))
    monkeypatch.setattr(screen, "decision_exposure", lambda *_: {"selection_eligible": False})
    reference = (i % 3 == 1).astype(float)
    monkeypatch.setattr(screen, "anchors", lambda *_: {k: reference for k in c.PANEL_REFS})
    # Full screen data and a truth roster independent of is_true.
    rows = (
        view.select(pl.col("uid").alias("qid"))
        .join(
            pl.DataFrame(
                dict(metric_key=["a", "b"], smiles=["C", "N"], issued_key=["hit", "other"], is_true=[1, 0])
            ),
            how="cross",
        )
        .with_columns(formula=pl.lit("F"), is_c3=0, delta_ctx=0)
    )
    canon = tmp_path / "census.parquet"
    rows.rename({"qid": "uid", "issued_key": "mk"}).write_parquet(canon)
    monkeypatch.setattr(screen, "checked", lambda *_: canon)
    monkeypatch.setattr(screen, "N_ROWS", len(rows))

    # Stub the disk input pins and expensive checks unrelated to publication.
    # Retain real parquet grading, anchors, membership, issued IDs and the SQL journal.
    def read(path: Path):
        m, report = json.loads(path.with_suffix(".receipt.json").read_bytes()), json.loads(path.read_bytes())
        return dict(
            receipt=c.digest(path.read_bytes()),
            checkpoint=m["checkpoint"]["sha256"],
            evaluator=m["evaluator"]["sha256"],
            publication=screen._publication(m, report),
            versions={},
            scoring_code={},
            scoring_mode={},
            molecule_generation="A",
            declared_training_exposure={},
            policy=None,
        ), pl.read_parquet(m["oof"]["path"]).rename({"qid": "uid"})

    monkeypatch.setattr(screen, "read_release", read)

    def issue(name, shift=0, *, fail=False, policy=False, json_only=False, custom=None):
        condition = (i + shift) % 5 < 2
        trial = rows.with_columns(
            **{
                k: pl.Series(
                    np.column_stack((np.roll(condition, j), ~np.roll(condition, j))).ravel().astype(float)
                )
                for j, k in enumerate(("ll_total", "ll_phys", "cleared_ll_total", "ll_fwd"))
            }
        ).with_columns(cleared_ll_phys=pl.col("ll_phys"))
        outcomes = {k: issuer.compute_query_metrics(trial, k, ids)["rr"] for k in c.ISSUE_ARMS}
        outcomes["anchor"] = outcomes["ll_fwd"]
        if policy:
            outcomes.update({k: dict.fromkeys(ids, 0.0) for k in c.POLICY})
        inputs = issuer.PanelInputs()
        binding = dict(
            checkpoint={"sha256": name},
            evaluator={"sha256": screen.PINS["evaluator"]},
            shards=[{"sha256": "shard"}],
            spectra=[{"sha256": "spectra"}],
            scoring_code={},
            packer_meta={"sha256": "new"},
            scoring_mode={},
            molecule_store=None,
        )
        report = dict(
            n_rows=len(trial),
            n_bags=len(ids),
            checkpoint=dict(used_ema=True, effective_k_total=2),
            anchor="ll_fwd",
            training_policy=dict(top_k=1) if policy else None,
            validation_gates=dict(failed_gates=["swap"] if fail else [], n_gate_bags=len(ids)),
            all_gates_passed=not fail,
        )
        path = tmp_path / f"{name}.json"
        issuer.publish_diagnostics(
            trial,
            report,
            None if json_only else path.with_suffix(".parquet"),
            path,
            inputs,
            binding,
            cells=custom or cells,
            outcomes=outcomes,
        )
        return path, report["publication"], outcomes

    return SimpleNamespace(
        root=tmp_path,
        ids=ids,
        member=member,
        design=design,
        issue=issue,
        db=db,
        cells=cells,
        reference=reference,
    )


def test_publication_covers_unpaired_failed_and_json_only_runs(panel):
    bad, original, outcomes = panel.issue("failed", fail=True, policy=True, json_only=True)
    assert not bad.with_suffix(".parquet").exists()
    assert json.loads(bad.read_bytes())["publication"] == original
    assert original["panel_publications"] == 1 and original["allow_promotion"] is False
    assert set(original["scores"]) == c.MENUS[c.ISSUE].union(c.POLICY)
    # Exact reruns and adding a tape do not restart or expand this search.
    assert panel.issue("failed", fail=True, policy=True)[1] == original
    _, other, newer = panel.issue("other", shift=2)
    assert other["panel_publications"] == 2
    # Check the full joint max-t adjustment against one single resampling pass.
    joint = {}
    for n, run in enumerate([outcomes, newer]):
        a = {k: np.array([v[uid] for uid in panel.ids]) for k, v in run.items()}
        for k in c.ISSUE_ARMS:
            joint[f"{n}-{k}"] = a[k] - panel.reference
        for k in c.HEADLINES:
            joint[f"{n}-headline-{k}"] = a[k] - a["anchor"]
        if n == 0:
            for k in c.POLICY:
                joint[k] = a[k.removeprefix("policy_")] - a[k]
    _, maximum = panel.design.measure(joint)
    assert other["critical95"] == pytest.approx(np.quantile(maximum, 0.95))


def test_reused_panel_must_be_logged_before_any_disclosure(panel):
    partial = dict(panel.cells, c3=panel.cells["c3"][:-1])
    with pytest.raises(ValueError, match="partial"):
        panel.issue("partial", custom=partial)
    with pytest.raises(ValueError, match="declared roster"):
        panel.issue("partial", custom={"all_1012": ["synthetic"]})
    with pytest.raises(ValueError, match="overlap the cumulative"):
        panel.issue(str(c.ROOT / "posterior"), json_only=True)
    panel.db.unlink()
    for json_only in (True, False):
        with pytest.raises(ValueError, match="missing cumulative"):
            panel.issue("lost", json_only=json_only, fail=True)
    for name in ("partial", "lost"):
        assert not list(panel.root.glob(name + ".*"))
    # An unrelated custom roster causes no false positive, even with the same namespace.
    assert screen.register_publication(panel.root, {}, {}, {"all_1012": ["w1:independent"]}, {}) is None


def test_pair_includes_intervening_attempts_and_rejects_a_rollback(panel):
    a, first, _ = panel.issue("a")
    saved = panel.db.read_bytes()
    panel.issue("unpaired", shift=1, fail=True, json_only=True)
    b, last, _ = panel.issue("b", shift=2)
    _, _, _, bindings = screen.read_pair(panel.root, a, b)
    grade = bindings["trial"]["cumulative"]
    assert grade["panel_publications"] == 3 and grade["comparisons"] == 4
    assert grade["critical95"] >= last["critical95"] >= first["critical95"]
    # Restore an older internally consistent history and replay both inputs,
    # silently dropping the intervening failure. Both keys exist but the chain changed.
    panel.db.write_bytes(saved)
    alternate, again, _ = panel.issue("c", shift=2)
    assert again["comparisons"] == 2
    m = json.loads(b.with_suffix(".receipt.json").read_bytes())
    report = json.loads(b.read_bytes())
    panel.issue("b", shift=2)
    b.write_text(json.dumps(report))
    b.with_suffix(".receipt.json").write_text(json.dumps(m))
    assert last["comparison"] in c.history(panel.root)["runs"]
    with pytest.raises(ValueError, match="missing from this history"):
        screen.read_pair(panel.root, a, b)
    assert c.history(panel.root)["comparisons"] == 3
    screen.read_pair(panel.root, a, alternate)


def test_publication_detects_changed_owner_values_under_a_new_control(panel):
    a, _, _ = panel.issue("a")
    b, _, _ = panel.issue("b", shift=1)
    screen.read_pair(panel.root, a, b)
    other, _, _ = panel.issue("other", shift=2)
    # Same checkpoint, rows, mean, winners and journal key, different owner values.
    tape = b.with_suffix(".parquet")
    frame = pl.read_parquet(tape)
    values = frame["ll_total"].to_numpy().copy().reshape(-1, 2)
    assert not np.array_equal(values[0], values[2])
    values[[0, 2]] = values[[2, 0]]
    frame.with_columns(ll_total=pl.Series(values.ravel())).write_parquet(tape)
    with pytest.raises(ValueError, match="owner grades"):
        screen.read_pair(panel.root, other, b)
    assert c.history(panel.root)["comparisons"] == 4


def test_slot_rebinding_and_legacy_pins(panel):
    a, _, _ = panel.issue("a")
    m = json.loads(a.with_suffix(".receipt.json").read_bytes())
    report = json.loads(a.read_bytes())
    assert screen._publication(m, report)
    for field in ("checkpoint", "scoring_mode", "evaluator"):
        with pytest.raises(ValueError, match="publication"):
            screen._publication(dict(m, **{field: {"sha256": "other"}}), report)
    del m["publication"]
    del report["publication"]
    with pytest.raises(ValueError, match="publication"):
        screen._publication(m, report)
    m["evaluator"]["sha256"] = c.LEGACY_EVALUATOR
    assert screen._publication(m, report) is None


def test_complete_menus_and_fixed_interventions(panel):
    x = panel.reference

    def add(kind, values, control="a", trial="b", **kwargs):
        return c.record(panel.root, panel.ids, panel.member, kind, control, trial, values, **kwargs)

    for kind, values in [
        ("panel", {"ll_total": x}),
        ("raw/foreign", {"rr": x}),
        ("raw/writer", {"wrong": x}),
    ]:
        with pytest.raises(ValueError, match="menu"):
            add(kind, values)
    with pytest.raises(ValueError, match="publication pair"):
        add("panel", dict.fromkeys(c.MENUS["panel"], x))
    added = add("raw/weights", {"rr": x})
    with pytest.raises(ValueError, match="different interventions"):
        add("raw/writer", {"rr": x})
    with pytest.raises(ValueError, match="reverse grade"):
        add("raw/weights", {"rr": x}, "b", "a")
    assert add("raw/weights", {"rr": -x}, "b", "a")["critical95"] == added["critical95"]
    assert add("raw/weights", {"rr": x})["comparisons"] == 2
    assert add("raw/weights", {"rr": x}, "c")["comparisons"] == 3


def test_owner_hash_matches_the_independent_judge_with_ties_aliases_and_a_miss():
    rows = pl.DataFrame(
        dict(
            uid=["a"] * 4 + ["b"],
            metric_key=list("abcde"),
            mk=["hit", "neg", "hit", "neg", "other"],
            formula=["F"] * 5,
            is_true=[1, 0, 1, 0, 0],
            scores=[0.1, 0.3, 0.3, 0.3, 1.0],
        )
    )
    ids = ["a", "b"]
    external = screen.Judge.build(pl.DataFrame(dict(uid=ids, truth_key=["hit", "miss"])), rows)
    expected = external.rr(rows["scores"].to_numpy())
    actual = issuer.compute_query_metrics(rows.rename({"uid": "qid", "mk": "issued_key"}), "scores", ids)[
        "rr"
    ]
    assert expected.tolist() == [0.75, 0.0]
    assert c.grade(expected) == c.grade([actual[uid] for uid in ids])
