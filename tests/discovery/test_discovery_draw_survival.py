"""Miniature synthetic release. No archived tape or answer files."""

import numpy as np
import polars as pl
import pytest

from scripts.discovery import draw_survival as audit
from scripts.discovery import free_resolve as release


def target():
    return audit.Target(0, "CCO", "CCO", "LFQSCWFLJHTTHZ", release.signature("C2H6O"), "np", True)


def issued():
    y = target()
    roster = pl.DataFrame({"molecule_id": ["opaque"]})
    vocab = release.tokens.Vocab.build({"C", "O"})
    routes = pl.DataFrame(
        [
            (0, i, f, 2, n, None)
            for i, (f, n) in enumerate(zip(["C2H6O", "C2H4O", "C2H6O"], release.DRAWS, strict=True))
        ],
        schema=release.ROUTES,
        orient="row",
    )
    ids = np.zeros((1, 256, 10), np.uint8)
    done = np.zeros((1, 256), bool)
    scores = np.zeros((1, 256), np.float32)
    for j, s, score in [
        (0, "COC", 9),
        (79, "OCC", 8),
        (80, "CCO", 11),
        (160, "CCO", 12),
        (239, "COC", 8),
        (240, "COC", 12),
    ]:
        seq = vocab.encode(s)
        ids[0, j, : len(seq)] = seq
        done[0, j] = True
        scores[0, j] = score
    raw = release.Tape(routes, ids, done, scores)
    groups = release.prepare({"test": raw}, vocab)[0]["test"]
    answers = {s: (y.key, "CCO", "C2H6O") for s in ("OCC", "CCO")}
    answers["COC"] = ("LCGLNKUTAGEVQW", "COC", "C2H6O")
    for g in groups.values():
        assert g[0].advance(answers, {}) is None
    frames = release.publish(roster, raw, groups)
    release.validate(frames, roster)
    return raw, frames, roster, {0: y}, vocab


def trial(formula="C2H6O"):
    y = target()
    prefix = {str(i): i for i in range(8)}
    rows = [audit.Draw(i, "COC", y.formula) for i in range(8)]
    rows.append(audit.Draw(9, "OCC", release.signature(formula)))
    return audit.Trial(y, "free", 128, True, 80, len(rows), prefix, rows)


def test_nested_score_winners_origin_and_alias():
    data = issued()
    known = {}
    full, half = audit.project("native", *data, known, {})
    assert full.offered[target().key] == 80
    assert half.offered[target().key] == 79
    assert [d.index for d in half.draws] == [160, 0, 79, 239]
    assert (half.attempts, full.attempts) == (96, 192)
    held = {s: r.key for s, r in known.items()}
    med = audit.outcome(half, known, held, set(), set())
    assert med["published"] and med["canonical"] and med["warm_noncanonical"]
    assert med["noncanonical_only_valid"] and med["best_reprints_canonical"]
    assert not med["canonical_valid"]
    assert audit.outcome(full, known, held, set(), set())["canonical_valid"]


def test_bad_origin_score():
    data = issued()
    data[0].scores[0, 80] += 1
    with pytest.raises(ValueError, match="wrong draw origin"):
        audit.project("native", *data, {}, {})


def test_rank_cutoff_and_no_duplicate_key():
    t = trial()
    y = t.target
    known = {"OCC": audit.Record(y.key, "CCO", y.formula)}
    out = audit.outcome(t, known, {}, set(), set())
    assert out["valid"] and out["lost_at_prefix"] and not out["canonical"]
    assert audit.pending([t], known, {}) == (set(), set())
    t.draws.reverse()
    with pytest.raises(ValueError, match="cutoff"):
        audit.outcome(t, known, {}, set(), set())


def test_formula_cleanup_and_unresolved_upper_bound():
    t = trial("C2H4O")
    y = t.target
    held = {"COC": "different", "OCC": y.key}
    want, off = audit.pending([t], {}, held)
    assert not want and off == {(y, "OCC")}
    out = audit.outcome(t, {}, held, off, set())
    assert out["raw_key"] and out["valid_upper"] and not out["valid"]
    t.draws[-1] = audit.Draw(9, "OCC", y.formula)
    known = {"OCC": audit.Record(y.key, "CCO", release.signature("C2H4O"))}
    rejected = audit.outcome(t, known, held, set(), set())
    assert rejected["lost_at_cleanup"] and not rejected["valid_upper"]


def test_chemistry_zero_cap_and_private_cache(monkeypatch):
    t = trial()
    monkeypatch.setattr(audit, "text_filter", lambda x: x)
    known = {}
    held, budget, unknown, uncertain = audit.audit([t], known, limit=0)
    out = audit.outcome(t, known, held, unknown, uncertain)
    assert budget["new_keys"] == 0 and out["valid_upper"] and not out["valid"]


def test_real_tiny_chemistry_resolved_once_in_the_private_store(monkeypatch):
    t = trial()
    monkeypatch.setattr(audit, "text_filter", lambda x: x)
    known = {}
    held, budget, unknown, uncertain = audit.audit([t, t], known, limit=4)
    assert budget["cold_literals"] == 2 and budget["cold_after_skeleton"] == 1
    assert budget["new_keys"] == 1 and not unknown
    assert audit.outcome(t, known, held, unknown, uncertain)["lost_at_prefix"]
    _, again, _, _ = audit.audit([t], {}, limit=0)
    assert again["new_keys"] == 0


def test_unknown_text_never_rejects_a_candidate(monkeypatch):
    y = target()

    def text(names):
        assert names.to_list() == ["CCO", "COC", "OCC"]
        return np.array([2, 2, 0]), np.array([0, 1, -1])

    monkeypatch.setattr(audit, "composition_rings", text)
    assert audit.text_filter({(y, "OCC"), (y, "COC")}) == {(y, "OCC")}


def test_grade_required_before_issuer(monkeypatch):
    monkeypatch.setattr(release, "bound", lambda p, h: {"allow_promotion": True})
    monkeypatch.setattr(release, "load", lambda _: pytest.fail("tape leaked before grade check"))
    with pytest.raises(ValueError, match="unbound grade"):
        audit.lock()
