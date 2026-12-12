"""Synthetic token tapes and injected records. No chemistry or store calls."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from statistics import median
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from casmi import usage
from casmi.denovo.tokens import BOS, EOS, PAD, Vocab
from scripts.discovery import free_resolve as paired
from scripts.discovery import resolve_blind as single
from scripts.discovery import resolve_fast as fast


def _routes(menus):
    return pl.DataFrame(
        [
            (q, i, menu[i], len(set(menu)), width, None)
            for i, width in enumerate(paired.DRAWS)
            for q, menu in enumerate(menus)
        ],
        schema=paired.ROUTES,
        orient="row",
    )


def _equal(arms, vocab):
    control = paired.prepare(arms, vocab)
    candidate = fast.prepare(arms, vocab)
    assert control == candidate
    assert list(control[1]) == list(candidate[1])
    return control, candidate


def _resolve(monkeypatch, arms, vocab, records, held):
    """Feed both implementations the same literal evidence and signed-key semantics."""
    roster = pl.DataFrame({"molecule_id": [f"q{i:03}" for i in range(len(arms["native"].ids))]})
    held_rows = pl.DataFrame({"smiles": list(held), "key": [k.encode("ascii") for k in held.values()]})
    store = SimpleNamespace(
        held=lambda names: held_rows.filter(pl.col("smiles").is_in(names.implode())),
        add=lambda names, values: None,
    )

    def lookup(s):
        key, canonical, formula = records.get(s, ("", "", ""))
        return (held.get(s, key), canonical, formula) if canonical else ("", "", "")

    def describe(jobs):
        result = {}
        for s, cached, targets in jobs:
            assert held.get(s) == cached
            key, canonical, formula = lookup(s)
            result[s] = (
                (key, canonical, formula) if paired.signature(formula) in targets else ("", "", formula)
            )
        return result, usage.process()

    monkeypatch.setattr(paired, "describe", describe)
    published = []
    for frontiers, targets in _equal(arms, vocab):
        with ThreadPoolExecutor(2) as pool:
            paired.resolve(frontiers, targets, pool, 2, store)
        outputs = {}
        for arm, raw in arms.items():
            groups = frontiers[arm]
            frames = paired.publish(roster, raw, groups)
            paired.validate(frames, roster)
            outputs[arm] = frames
            for suffix, cap in paired.BUDGETS.items():
                winners, _ = single.rank(
                    raw.ids,
                    raw.done & (paired.PREFIX if suffix else True),
                    raw.scores,
                    paired.ROUTE,
                    paired.formulas(raw.routes, len(roster)),
                    lambda rows: [lookup(vocab.decode(row)) for row in rows],
                    cap,
                )
                for actual, expected in zip(groups[suffix], winners, strict=True):
                    assert list(actual.winners.items()) == list(expected.items())
        published.append(outputs)
    old, new = published
    for arm in arms:
        for name, frame in old[arm].items():
            assert frame.write_ipc(None).getvalue() == new[arm][name].write_ipc(None).getvalue()
    return new


def test_closed_and_nested_routes_stable_order_held_negatives_and_rejected_records(monkeypatch):
    vocab = Vocab.build({"C", "O", "N", "(", "[NH4+]"})
    raw = paired.Tape(
        _routes([("C2H6O", "CH4", "H4N"), ("CH4", "H4C", "H2O"), ("?", "H2O", "H2O")]),
        np.zeros((3, 256, 8), np.uint8),
        np.zeros((3, 256), bool),
        np.zeros((3, 256), np.float32),
    )
    records = {
        "C": ("C" * 14, "C", "CH4"),
        "CCO": ("B" * 14, "CCO", "C2H6O"),
        "OCC": ("B" * 14, "CCO", "C2H6O"),
        "COC": ("A" * 14, "COC", "C2H6O"),
        "[NH4+]": ("D" * 14, "[NH4+]", "H4N+"),
        "N": ("E" * 14, "N", "NH3"),
        "O": ("F" * 14, "O", "H2O"),
    }
    # A held key can outlive a rejected spelling. Its presence alone must never admit it.
    held = {"N": "", "C(": "Z" * 14, "CCO": "B" * 14, "OCC": "B" * 14, "O": "S" * 14}
    for q, j, literal, score in (
        (0, 0, "C", 15),
        (0, 1, "CCO", 9),
        (0, 79, "COC", 9),
        (0, 80, "COC", 11),
        (0, 81, "OCC", 10),
        (0, 160, "C", 9),
        (0, 192, "C", 10),
        (0, 239, "[NH4+]", 8),
        (0, 240, "[NH4+]", 9),
        (1, 0, "C(", 18),
        (1, 1, "N", 17),
        (1, 3, "C", -0.0),
        (1, 160, "C", 0.0),
        (1, 223, "C", 1),
        (1, 224, "O", -1),
        (2, 0, "C", 9),
        (2, 160, "O", np.inf),
        (2, 161, "O", np.nan),
    ):
        row = vocab.encode(literal)
        raw.ids[q, j, : len(row)] = row
        raw.ids[q, j, -1] = 255  # ignored after EOS
        raw.done[q, j] = True
        raw.scores[q, j] = score
    out = _resolve(monkeypatch, dict.fromkeys(paired.ARMS, raw), vocab, records, held)
    for frames in out.values():
        assert frames["origins"]["draw"].to_list() == [80, 81, 192, 240, 223, 224]
        assert frames["origins128"]["draw"].to_list() == [1, 79, 160, 239, 3, 224]
        assert frames["counts"]["count"].to_list() == [4, 2, 0]


def test_two_different_arms_saturate_both_caps_and_preserve_alias_order(monkeypatch):
    rng = np.random.default_rng(821)
    alphabet = [f"[{n}C]" for n in range(160)]
    vocab = Vocab.build(set(alphabet))
    records = {s: (chr(65 + n % 23) * 14, "C", "CH4" if n % 9 else "NH3") for n, s in enumerate(alphabet)}
    held = {s: values[0] for s, values in list(records.items())[::4]}
    arms = {}
    for arm in paired.ARMS:
        ids = rng.integers(3, len(vocab.tokens), (4, 256, 1), dtype=np.uint8)
        done = rng.random((4, 256)) > 0.13
        scores = rng.integers(0, 6, (4, 256)).astype(np.float32)
        arms[arm] = paired.Tape(_routes([("CH4", "CH4", "H4C")] * 4), ids, done, scores)
    for frames in _resolve(monkeypatch, arms, vocab, records, held).values():
        assert frames["counts"]["count"].to_list() == [16] * 4
        assert frames["counts128"]["count"].to_list() == [8] * 4


def test_token_zero_specials_fallback_aliases_and_vocabulary_isolation():
    raw = paired.Tape(
        _routes([("CH4", "CH4", "CH4")]),
        np.zeros((1, 256, 5), np.uint8),
        np.zeros((1, 256), bool),
        np.zeros((1, 256), np.float32),
    )
    raw.ids[0, :5] = [[0, 1, 0, 2, 255], [0, 3, 0, 2, 0], [4, 2, 0, 0, 0], [0, 5, 2, 0, 0], [6, 0, 0, 0, 0]]
    raw.done[0, :5] = True
    for atom in ("C", "N"):
        vocab = Vocab((atom, PAD, EOS, BOS, atom + "l", "l", "é"))
        (_, targets), _ = _equal({"free": raw}, vocab)
        assert list(targets) == [atom * 2, atom + "l", "é" + atom * 4]
    with pytest.raises(ValueError, match="validated"):
        fast.prepare({"free": replace(raw, ids=raw.ids.astype(np.uint16))}, vocab)
    raw.ids[0, 1, 1] = 255
    for prepare in (paired.prepare, fast.prepare):
        with pytest.raises(IndexError):
            prepare({"free": raw}, vocab)


def _workload(unique):
    rng = np.random.default_rng(8494)
    vocab = Vocab.build({"C", "O", "N", "1", "=", "(", ")", "Cl", "Br", "[nH]"})
    idx = vocab.index
    shape = (128, 256)
    count = 2 * np.prod(shape)
    pool = rng.choice(np.array([idx[x] for x in "CCCON1=()"], np.uint8), (unique, 72))
    pool[:, 0] = vocab.bos
    pool[::3, 2] = idx["Cl"]
    pool[1::8, 5] = idx["[nH]"]
    pool[np.arange(unique), rng.integers(27, 71, unique)] = vocab.eos
    ids = pool[rng.permutation(count) % unique].reshape(2, *shape, 72)
    arms = {}
    for i, arm in enumerate(paired.ARMS):
        done = rng.random(shape) < 0.995
        scores = rng.integers(-500, 0, shape).astype(np.float32)
        menus = [("C18H24O3", "C19H28O2", "C18H24O3" if q % 2 else "C16H16O5") for q in range(128)]
        arms[arm] = paired.Tape(_routes(menus), ids[i], done, scores)
    return arms, vocab


def _profile(unique):
    arms, vocab = _workload(unique)
    old, new = _equal(arms, vocab)
    print("draws, literal targets", sum(a.done.sum() for a in arms.values()), len(old[1]))
    del old, new
    samples = [[], []]
    for choice in (0, 1, 1, 0) * 2:
        prepare = (paired.prepare, fast.prepare)[choice]
        cpu, wall = process_time(), perf_counter()
        prepare(arms, vocab)
        samples[choice].append((process_time() - cpu, perf_counter() - wall))
    for column, label in enumerate(("CPU", "wall")):
        a, b = (median(item[column] for item in arm) for arm in samples)
        print(f"{label} s {a:.5f} -> {b:.5f} ({a / b:.3f}x)")


if __name__ == "__main__":
    with usage.Scope() as scope:
        _profile(16_384)
        _profile(65_536)
    print(scope.report(), usage.process())
