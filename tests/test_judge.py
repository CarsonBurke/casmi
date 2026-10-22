"""The judging studies: per-query reciprocal ranks of ranked tables (`casmi.studies.arm_rr`) and the paired
LB-calibrated comparison of systems (`casmi.studies.lb_calibration`), on small synthetic tables."""

import json
import re
import sys

import numpy as np
import polars as pl
import pytest

from casmi.studies import arm_rr, lb_calibration
from casmi.studies.lb_calibration import COMPONENTS, boot_means, component_moments, component_values


def _h(lo: int, hi: int) -> float:
    """sum_{r=lo+1}^{hi} 1/r, ranks beyond 25 contributing 0."""
    return sum(1 / r for r in range(lo + 1, hi + 1) if r <= 25)


def _ranked_rows() -> tuple[list[dict], dict[int, float], dict[int, float]]:
    """Ranked-table rows (deliberately not sorted by qid) and each query's expected RR by hand, for
    `rank_score` and `rank_score_non_np`. Ties are broken uniformly at random: a truth tied with t negatives
    after b better ones is equally likely at ranks b+1 .. b+t+1."""
    rows, rr, rr_clr = [], {}, {}

    def add(qid: int, truth: list[float | None], negs: list[float | None], clr: list[float] | None = None) -> None:
        scores = [*truth, *negs]
        clr = scores if clr is None else clr
        for i, (s, c) in enumerate(zip(scores, clr, strict=True)):
            rows.append({"qid": qid, "ik14": f"K{qid:02d}{i:03d}", "is_true": i < len(truth), "rank_score": s,
                         "rank_score_non_np": c})

    add(0, [0.9], [0.5, 0.1])                 # truth strictly first
    rr[0] = 1.0
    add(1, [0.2], [0.5, 0.4, 0.1])            # two better
    rr[1] = 1 / 3
    add(2, [0.4], [0.5, 0.4, 0.1])            # one better, tied with one: rank 2 or 3
    rr[2] = (1 / 2 + 1 / 3) / 2
    add(3, [0.5, 0.95], [0.9, 0.7])           # two true rows: the best counts, the other never pushes it down
    rr[3] = 1.0
    add(4, [None], [0.3])                     # an unscored truth is last
    rr[4] = 1 / 2
    add(5, [0.0], [1.0] * 30)                 # beyond MAX_RANK
    rr[5] = 0.0
    add(6, [0.5], [1.0] * 23 + [0.5] * 3)     # tie straddling MAX_RANK: ranks 24..27, only 24 and 25 count
    rr[6] = (1 / 24 + 1 / 25) / 4
    add(7, [0.5], [0.5] * 4)                  # all tied: ranks 1..5 equally likely
    rr[7] = _h(0, 5) / 5
    add(8, [], [0.9, 0.1])                    # no truth among the candidates
    rr[8] = float("nan")
    # Cleared scores differ from the plain ones: the truth falls from first to third.
    add(9, [0.9], [0.5, 0.1], clr=[0.1, 0.5, 0.2])
    rr[9] = 1.0
    rr_clr.update(rr)
    rr_clr[9] = 1 / 3
    rows.reverse()  # arm_rr sorts by (qid, ik14) itself
    return rows, rr, rr_clr


def _write_ranked(path, rows):
    pl.DataFrame(rows, schema={"qid": pl.UInt32, "ik14": pl.String, "is_true": pl.Boolean, "rank_score": pl.Float32,
                               "rank_score_non_np": pl.Float64}).write_parquet(path)


def test_arm_rr_is_the_expected_reciprocal_rank_under_random_tie_breaks(tmp_path):
    rows, rr, rr_clr = _ranked_rows()
    _write_ranked(tmp_path / "ranked.parquet", rows)
    got = arm_rr.arm_rr(tmp_path / "ranked.parquet", "W")
    assert got.columns == ["qid", "W", "W_clr"]
    assert got["qid"].to_list() == sorted(rr)
    for col, want in (("W", rr), ("W_clr", rr_clr)):
        np.testing.assert_allclose(got[col].to_numpy(), [want[q] for q in sorted(want)], rtol=1e-12, equal_nan=True)


def test_arm_rr_main_joins_arms_onto_every_query_with_zero_for_missing(tmp_path, monkeypatch, capsys):
    rows, rr, rr_clr = _ranked_rows()
    _write_ranked(tmp_path / "a.parquet", rows)
    # A second arm that ranked a subset of the queries (another pool), every truth first.
    b = [r | {"rank_score": float(r["is_true"])} for r in rows if r["qid"] in (0, 1, 2)]
    _write_ranked(tmp_path / "b.parquet", b)
    n_q = 12  # queries 10 and 11 are in no ranked table
    pl.DataFrame({"pool": ["np"] * n_q}).write_parquet(tmp_path / "queries.parquet")  # qid: the row index
    out = tmp_path / "arms.parquet"
    monkeypatch.setattr(sys, "argv", ["arm_rr", "--arm", f"A={tmp_path / 'a.parquet'}", "--arm", f"B={tmp_path / 'b.parquet'}",
                                      "--queries", str(tmp_path / "queries.parquet"), "--out", str(out)])
    arm_rr.main()
    got = pl.read_parquet(out)
    assert got.columns == ["qid", "A", "A_clr", "B", "B_clr"]
    assert got["qid"].to_list() == list(range(n_q))
    want_a = [0.0 if q not in rr or np.isnan(rr[q]) else rr[q] for q in range(n_q)]
    want_a_clr = [0.0 if q not in rr_clr or np.isnan(rr_clr[q]) else rr_clr[q] for q in range(n_q)]
    np.testing.assert_allclose(got["A"].to_numpy(), want_a, rtol=1e-12)
    np.testing.assert_allclose(got["A_clr"].to_numpy(), want_a_clr, rtol=1e-12)
    assert got["B"].to_list() == [1.0, 1.0, 1.0] + [0.0] * (n_q - 3)
    assert got.null_count().sum_horizontal().item() == 0
    assert "A_clr" in capsys.readouterr().out


# lb_calibration

CELLS = [("np", "C1"), ("pub", "C1"), ("np", "C2"), ("pub", "C2"), ("np", "C3"), ("pub", "C3"), ("e180", "C2"),
         ("e180", "C1")]


def _rr_table(seed: int = 0, per_cell: tuple[int, ...] = (3, 5, 2, 4, 3, 3, 4, 2)) -> tuple[pl.DataFrame, pl.DataFrame]:
    """A `casmi.studies.query_rr`-shaped table (qid, pool, cls, truth_pop, systems) and its queries (qid, pool,
    cls, nn_lib). Systems: `prior`, `base` (with `base_clr` set on some queries only), `same` (identical to
    `base`) and `better` (above `base` on every query, cleared or not)."""
    rng = np.random.default_rng(seed)
    pool = [p for (p, _), n in zip(CELLS, per_cell, strict=True) for _ in range(n)]
    cls = [c for (_, c), n in zip(CELLS, per_cell, strict=True) for _ in range(n)]
    n = len(pool)
    base = rng.uniform(0, 0.8, n)
    base_clr = pl.Series(base * rng.uniform(0, 1, n)).scatter(np.flatnonzero(rng.random(n) < 0.4), None)
    df = pl.DataFrame({
        "qid": np.arange(n, dtype=np.uint32), "pool": pool, "cls": cls, "truth_pop": rng.uniform(0, 10, n),
        "prior": rng.uniform(0, 0.4, n), "base": base, "base_clr": base_clr, "same": base, "same_clr": base_clr,
        "better": base + rng.uniform(0.05, 0.2, n),
    }).with_columns(better_clr=pl.coalesce("base_clr", "base") + 0.1)
    queries = df.select("qid", "pool", "cls", nn_lib=pl.Series(rng.uniform(0.3, 1.0, n)))
    return df, queries


def test_component_values_select_weight_and_clear_by_component():
    df, queries = _rr_table()
    systems = ["base", "better", "prior"]
    values = component_values(df, queries, systems, a=0.0)
    assert len(values) == len(COMPONENTS) and values[COMPONENTS.index("Z")] is None
    by = dict(zip(COMPONENTS, values, strict=True))

    def rows(cond):
        return np.flatnonzero(df.select(cond).to_series().to_numpy())

    hp = pl.col("pool").is_in(["np", "pub"])
    for comp, cond in (("C1", hp & (pl.col("cls") == "C1")), ("C1n", hp & (pl.col("cls") == "C1")),
                       ("C2", hp & (pl.col("cls") == "C2")), ("C2n", hp & (pl.col("cls") == "C2")),
                       ("U", (pl.col("pool") == "e180") & (pl.col("cls") == "C2")), ("C3", hp & (pl.col("cls") == "C3"))):
        r, w, x = by[comp]
        assert sorted(r) == rows(cond).tolist(), comp
        assert np.isclose(w.sum(), 1.0) and (w > 0).all() and x.shape == (len(r), len(systems))

    # Plain components read the systems; cleared ones their `_clr` (falling back to the plain value where
    # clearing changed nothing), and systems without one read themselves.
    for comp, cleared in (("C1", False), ("C1n", True), ("C2", False), ("C2n", True)):
        r, _, x = by[comp]
        sub = df[r]
        base = sub.select(pl.coalesce("base_clr", "base")).to_series() if cleared else sub["base"]
        better = sub["better_clr"] if cleared else sub["better"]
        np.testing.assert_array_equal(x, np.c_[base.to_numpy(), better.to_numpy(), sub["prior"].to_numpy()])

    # U weighs its queries equally; at obscurity 0 the others are pool-balanced: each pool's half shared
    # equally within its (pool, class) cell (np C2: 2 queries, pub C2: 4).
    np.testing.assert_allclose(by["U"][1], 1 / len(by["U"][0]))
    r, w, _ = by["C2"]
    np.testing.assert_allclose(w, np.where(df["pool"].to_numpy()[r] == "np", 0.5 / 2, 0.5 / 4))

    # `c1_pools` restricts C1 alone.
    only_np = dict(zip(COMPONENTS, component_values(df, queries, systems, 0.0, c1_pools=("np",)), strict=True))
    assert sorted(only_np["C1"][0]) == rows((pl.col("pool") == "np") & (pl.col("cls") == "C1")).tolist()
    np.testing.assert_array_equal(only_np["C2"][0], by["C2"][0])


def test_component_values_obscurity_reweights_c2_toward_obscure_truths():
    df, queries = _rr_table()
    systems = ["base"]
    w0 = dict(zip(COMPONENTS, component_values(df, queries, systems, 0.0), strict=True))["C2"][1]
    w1 = dict(zip(COMPONENTS, component_values(df, queries, systems, 1.0), strict=True))["C2"][1]
    assert np.isclose(w1.sum(), 1.0) and not np.allclose(w0, w1)


def test_boot_means_by_hand():
    x = np.array([[1.0, 0.0], [0.0, 1.0]])
    values = [(np.array([0, 2]), np.array([0.25, 0.75]), x)] + [None] * (len(COMPONENTS) - 1)
    counts = np.array([[1, 1, 1], [3, 7, 1], [0, 5, 2]], np.float64)
    m = boot_means(values, counts, 2)
    assert m.shape == (3, len(COMPONENTS), 2)
    np.testing.assert_allclose(m[0, 0], [0.25, 0.75])           # unit counts: the weighted mean
    np.testing.assert_allclose(m[1, 0], [0.5, 0.5])             # 3 * 0.25 against 1 * 0.75
    np.testing.assert_allclose(m[2, 0], [0.0, 1.0])             # row 0 left out of the draw
    assert (m[:, 1:] == 0).all()                                 # components without values stay 0


def test_boot_means_with_unit_counts_are_the_component_means():
    df, queries = _rr_table()
    systems = ["base", "better", "prior"]
    values = component_values(df, queries, systems, 0.5)
    mean, _ = component_moments(values, len(systems))
    m = boot_means(values, np.ones((2, df.height)), len(systems))
    np.testing.assert_allclose(m[0], mean, rtol=1e-12)
    np.testing.assert_allclose(m[1], mean, rtol=1e-12)


def _main(tmp_path, monkeypatch, *extra: str) -> str:
    df, queries = _rr_table()
    df.write_parquet(tmp_path / "rr.parquet")
    queries.write_parquet(tmp_path / "queries.parquet")
    monkeypatch.setattr(sys, "argv", [
        "lb_calibration", "--rr", str(tmp_path / "rr.parquet"), "--queries", str(tmp_path / "queries.parquet"),
        "--alias", "--lb", "prior=0.12", "base=0.33", "--predict", "same", "better", "--reference", "base",
        "--step", "0.25", "--fix", "Z=0", *extra])
    lb_calibration.main()


def _printed_boot(out: str) -> dict[str, list[float]]:
    """The --boot summary lines: system -> [mean, q05, q50, q95, p_gt0] as printed."""
    block = out.split("with query sampling noise", 1)[1].split("\n\n", 1)[0]
    found = {}
    for line in block.splitlines()[1:]:
        m = re.fullmatch(r"\s*(\S+): ([+-]\d\.\d{3})\s+([+-]\d\.\d{3}) / ([+-]\d\.\d{3}) / ([+-]\d\.\d{3})\s+(\d\.\d{2})", line)
        if m:
            found[m[1]] = [float(v) for v in m.groups()[1:]]
    return found


def test_lb_calibration_boot_json_paired_differences(tmp_path, monkeypatch, capsys):
    path = tmp_path / "paired.json"
    _main(tmp_path, monkeypatch, "--boot", "200", "--json", str(path))
    out = capsys.readouterr().out
    got = json.loads(path.read_text())
    assert got["reference"] == "base" and got["boot"] == 200
    assert set(got["paired"]) == {"prior", "same", "better"}
    for v in got["paired"].values():
        assert set(v) == {"mean", "q05", "q50", "q95", "p_gt0"}
        assert v["q05"] <= v["q50"] <= v["q95"] and 0 <= v["p_gt0"] <= 1

    # A system identical to the reference differs by nothing in any draw.
    same = got["paired"]["same"]
    for k in ("mean", "q05", "q50", "q95"):
        assert abs(same[k]) < 1e-12
    # One above it on every query, cleared or not, is above it in every draw (Z, which no system finds, is
    # fixed at 0 so that no composition puts all its weight where they tie).
    better = got["paired"]["better"]
    assert better["p_gt0"] == 1.0 and better["q05"] > 0

    # The JSON holds the printed summary unrounded.
    printed = _printed_boot(out)
    assert set(printed) == set(got["paired"])
    for s, v in got["paired"].items():
        want = [v["mean"], v["q05"], v["q50"], v["q95"]]
        np.testing.assert_allclose(printed[s][:4], want, atol=5e-4 + 1e-12)
        assert abs(printed[s][4] - v["p_gt0"]) <= 5e-3 + 1e-12


def test_lb_calibration_boot_is_deterministic(tmp_path, monkeypatch, capsys):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    _main(tmp_path, monkeypatch, "--boot", "64", "--json", str(a))
    _main(tmp_path, monkeypatch, "--boot", "64", "--json", str(b))
    assert a.read_text() == b.read_text()
    capsys.readouterr()


def test_lb_calibration_json_needs_boot(tmp_path, monkeypatch, capsys):
    with pytest.raises(SystemExit) as e:
        _main(tmp_path, monkeypatch, "--json", str(tmp_path / "x.json"))
    assert e.value.code == 2
    assert "--json needs --boot" in capsys.readouterr().err
    assert not (tmp_path / "x.json").exists()
