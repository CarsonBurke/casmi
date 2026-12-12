"""Synthetic contracts for the paired V5 judge. No archives or external labels."""

import json

import numpy as np
import polars as pl
import pytest

from scripts.discovery import free_grade as g

A, B, C, D = (ch * 14 for ch in "ABCD")


def routes(n):
    return pl.DataFrame(
        {
            "qid": np.tile(np.arange(n), 3),
            "route": np.repeat(np.arange(3), n),
            "formula": np.repeat(["CH4", "C2H6", "C3H8"], n),
            "planned_draws": np.repeat(g.DRAWS, n),
        }
    )


def arm(ids, full, half):
    emitted = {"routes": routes(len(ids))}
    for suffix, rows in (("", full), ("128", half)):
        offers, origins = [], []
        for name, owner in zip(ids, rows, strict=True):
            for rank, (key, draw, score) in enumerate(owner, 1):
                route = int(np.searchsorted(g.DRAWS.cumsum(), draw, side="right"))
                offers.append((name, rank, key, "C", ["CH4", "C2H6", "C3H8"][route], 16.0))
                origins.append((name, rank, route, draw, draw - g.FIRST[route], score))
        emitted["counts" + suffix] = pl.DataFrame(
            {
                "molecule_id": ids,
                "count": np.array(list(map(len, rows)), dtype=np.uint16),
            }
        )
        emitted["offers" + suffix] = pl.DataFrame(offers, schema=g.COLUMNS, orient="row")
        emitted["origins" + suffix] = pl.DataFrame(
            origins,
            schema={
                "molecule_id": pl.String,
                "rank": pl.UInt16,
                "route": pl.UInt8,
                "draw": pl.UInt16,
                "route_draw": pl.UInt16,
                "score_cond": pl.Float32,
            },
            orient="row",
        )
    return emitted


def test_opaque_order_partial_coverage_and_true_half_interleaving():
    uid = np.array(sorted(["w1:123", "w1:2", "w1:5:c3"], key=g.opaque, reverse=True))
    ids = np.array(sorted(map(g.opaque, uid)))
    native = arm(
        ids, [[(D, 80, 4), (A, 1, 2), (B, 160, 1)], [], [(C, 240, 1)]], [[(A, 1, 2), (B, 160, 1)], [], []]
    )
    free_rows = [[(A, 191, 8), (C, 239, 8)], [], []]
    result, menu = g.blind(uid, {"free": arm(ids, free_rows, free_rows), "native": native})
    assert result["native"][2, :3].tolist() == [D, A, B]
    assert result["mix"][2, :4].tolist() == [A, B, C, ""]
    assert result["native"][0, 0] == C
    assert (result["mix"][:2] == "").all()
    assert menu["free"][0].tolist() == ["CH4", "C2H6", "C3H8"]
    assert result["free"].shape == result["mix"].shape == (3, 16)


def test_emitted_roster_without_any_success():
    uid = np.array(["w1:2"])
    empty = arm(np.array([g.opaque(uid[0])]), [[]], [[]])
    rows, _ = g.blind(uid, dict.fromkeys(g.ARMS, empty))
    for matrix in rows.values():
        assert (matrix == "").all()


@pytest.mark.parametrize("draw", [80, 159, 192, 223, 240, 255])
def test_half_budget_rejects_any_hidden_draw(draw):
    ids = np.array(["opaque"])
    rows = [[(A, draw, 3)]]
    tables = arm(ids, rows, rows)
    menu = g.menus(tables["routes"], 1)
    assert g.prefix(ids, menu, tables)[0, 0] == A
    with pytest.raises(ValueError, match="budget"):
        g.prefix(ids, menu, tables, True)


@pytest.mark.parametrize(
    ("rows", "reason"),
    [
        ([(A, 2, 3), (B, 1, 3)], "native"),
        ([(A, 0, 1), (B, 1, 2)], "native"),
        ([(A, 0, 2), (B, 0, 1)], "budget"),
        ([(A, 0, 2), (A, 1, 1)], "canonical"),
        ([(A + "A", 0, 1)], "canonical"),
        ([(A, 0, np.nan)], "origin"),
    ],
)
def test_reject_invalid_release_before_truth(rows, reason):
    ids = np.array(["opaque"])
    tables = arm(ids, [rows], [[]])
    with pytest.raises(ValueError, match=reason):
        g.prefix(ids, g.menus(tables["routes"], 1), tables)


def test_routes_counts_and_wrong_composition():
    ids = np.array(["a", "b"])
    tables = arm(ids, [[(B, 224, 8)], []], [[], []])
    repeated = pl.concat([tables["routes"][:-1], tables["routes"][:1]])
    with pytest.raises(ValueError, match="axis"):
        g.menus(repeated, 2)
    menu = g.menus(tables["routes"], 2)
    with pytest.raises(ValueError, match="roster"):
        g.prefix(ids[::-1], menu, tables)
    with pytest.raises(ValueError, match="formula"):
        g.prefix(ids, menu[:, ::-1], tables)


def test_half_order_must_be_possible_on_identical_draws():
    ids = np.array(["abc"])
    full = [[(A, 82, 7), (B, 6, 4)]]
    g.matched_budget(arm(ids, full, [[(B, 6, 4), (A, 8, 3)]]))
    with pytest.raises(ValueError, match="lost"):
        g.matched_budget(arm(ids, full, [[(B, 6, 3)]]))
    with pytest.raises(ValueError, match="better"):
        g.matched_budget(arm(ids, full, [[(A, 8, 9), (B, 6, 4)]]))
    with pytest.raises(ValueError, match="cutoff"):
        g.matched_budget(arm(ids, full, [[(B, 6, 4), (C, 7, 3)]]))
    # A half-budget winner can miss a saturated full K16.
    winners = [(ch * 14, 80 + i, -i) for i, ch in enumerate("ABCDEFGHIJKLMNOP")]
    g.matched_budget(arm(ids, [winners], [[("Z" * 14, 1, -16)]]))


def test_lookup_is_per_owner_and_per_canonical_key():
    uid = np.array(["a", "b", "c"])
    truth = np.array([A, B, C])
    union = pl.DataFrame(
        dict(
            uid=["a", "a", "b", "c"],
            mk=[A, B, A, C],
            search=[True, True, False, True],
            writer512=[True, False, True, False],
            retain=[True, True, True, False],
        )
    )
    proposals = {"native": np.array([[B, C], [B, ""], [C, A]]), "free": np.array([[A], [A], [""]])}
    hits, overlap = g.lookup(uid, union, truth, proposals)
    assert hits["retained"].tolist() == [True, False, False]
    assert hits["historical_union"].tolist() == [True, False, True]
    assert overlap["native"]["search"].tolist() == [1, 0, 1]
    assert overlap["free"]["writer512"].tolist() == [1, 1, 0]
    with pytest.raises(ValueError, match="duplicate"):
        g.lookup(uid, pl.concat([union, union[:1]]), truth, proposals)


def test_answer_join_uses_original_positions_and_checks_formula_owner(tmp_path, monkeypatch):
    # UID order, receipt order and the W1 row axis are all different.
    n = 845
    masked = np.arange(n) >= 607
    ids = np.array([f"w1:{j + 1000}" + (":c3" if masked[j] else "") for j in range(n)])
    identities = np.array([str(i) for i in range(n)])
    qid = 2 * np.roll(np.arange(n), 19)
    panel = pl.DataFrame(
        {
            "uid": ids,
            "qid": qid,
            "truth_key": identities,
            "masked_c3": masked,
            "merged_family": np.arange(n) % 581,
            "v13_writer_only": masked,
            "pool": ["np"] * 99 + ["other"] * 508 + ["np"] * 97 + ["e180"] * 141,
            "v13_cls": ["C1"] * 48 + ["C2"] * 559 + ["C3"] * 238,
        }
    )
    molecules = np.zeros(n * 2, dtype=np.int64)
    molecules[qid] = np.arange(n) + 1000
    w1 = pl.DataFrame({"mol_id": molecules, "formula": [f"C{i}" for i in range(n * 2)]})
    query = tmp_path / "queries.parquet"
    table = tmp_path / "ledger.parquet"
    w1.write_parquet(query)
    panel.reverse().write_parquet(table)
    monkeypatch.setattr(g, "checked", lambda p, _digest: tmp_path / p.name)
    truth, formula, family, cells = g.ledger(ids)
    assert np.array_equal(family, np.arange(n) % 581)
    assert np.array_equal(truth, identities)
    assert np.array_equal(formula, [f"C{i}" for i in qid])
    assert np.array_equal(cells["c3"], masked)
    w1.reverse().write_parquet(query)
    with pytest.raises(ValueError, match="owner drift"):
        g.ledger(ids)


def test_paired_credits_misses_eligibility_and_uncertainty():
    n = 60
    family = np.arange(n)
    # Two discordant owners share a family and always cancel in paired resampling.
    family[1] = family[0]
    cells = {"c3": family < 30, "v13_C1C2": family >= 30}
    p = {k: np.full((n, 16), "", dtype="U14") for k in ("native", "free", "mix")}
    p["native"][0, 0] = A
    p["free"][1, 0] = A
    p["free"][2, :2] = [B, A]
    p["native"][2, :2] = [B, A]
    p["mix"][2, 0] = A
    truth = np.full(n, A)
    formula = np.array(["CH4"] * (n - 1) + [None], dtype=object)
    menus = {k: np.tile(["H4C", "C2H6", "C3H8"], (n, 1)) for k in g.ARMS}
    menus["free"][0, 0] = "H2"
    offered = {k: {} for k in p}
    hit = {k: np.zeros(n, dtype=bool) for k in ("retained", "historical_union", "writer512", "search")}
    output = g.results(p, menus, truth, formula, family, cells, np.zeros(n), hit, offered, draws=256)
    assert output["primary"] == {"delta": 0.0, "ci95": [0.0, 0.0]}
    s = output["summaries"]["c3"]
    assert s["arms"]["ceiling"]["reached"] == 3
    assert s["arms"]["free"]["unsupported"] == 28
    assert s["arms"]["free"]["formula"]["any"] == 29
    assert s["arms"]["mix"]["added"]["retained"] == 1
    assert s["arms"]["free"]["prefix"][1]["reached"] == 1
    assert s["native_only_eligible"] == 1
    assert s["shared_keys"] == 2
    assert s["changes"]["free - native"]["gained"] == s["changes"]["free - native"]["lost"] == 1
    scores = output["paired"]["scores"]
    assert scores["c3"]["free_rr"] == 1.5 / 30
    assert scores["exact"]["native_reach"] == 0.15 * 2 / 30
    json.dumps(output, allow_nan=False)
