"""A1 probe: the known-first reordering, simulated on the frozen eval lists, beside the board's net change.

Known-first (submission 58180352, W1 .484 → .474) issued W1's lists with database identities ahead of generated
ones. On the board this measured net interchange: generated rows' credit minus the uplift that demoting them gives
database truths. Like the registered offline stand-in (ABLATIONS 2026-11-09, "Offline stand-in for two LB probes"),
a row is known when it carries any `casmi.rank.KNOWN` flag; W1's `generated` flag is lineage, not absence (most
C1 truths are reached by generation too). An identity is known if any of its listed rows is.

Two lists. The board probe ran on the .484 served ranking; its per-class stand-in RRs are the registered table,
restated here. `data/eval_lists/v1` holds the weight-2 order over W1's listed rows, before .510 inserts writes
(`issued_key_rank`; the inserted positions are not in v1), recomputed. On each, under the native judge's np/pub class mix, with u the uplift on present (C1/C2)
truths and r W1's RR on absent (C3) truths that known-first removes, the board's net change n identifies

    a = (u − n) / (u + r),   gross generated mass a·r = r·(u − n) / (u + r)

if hidden absent truths are ranked like eval C3. If they are ranked worse (smaller r), the same n means a larger a.
A second board equation is the W1 → .510 step itself (.484 → .510), against the offline step on the same queries
from Astra's joint incumbent ranks (`challenge_native_sim/binding/joint_incumbents_2750/queried.parquet`: `rr_w1`,
`rr510`): +.026 = (1 − a)·k_p·Δ_present + a·k_a·Δ_absent, with k the hidden/eval transfer of RR. With Δ_present
≈ 0 under the judge, it identifies a·k_a; known-first's gross, divided by W1's C3 RR, is a second estimate of it.
The writer yardstick (C3 RR below nearest-library .7) is reported on .510's issued ranks from the same file.

    python .worktrees/macro/scripts/macro/a1_probe.py      # CPU, seconds
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

ROOT = Path("/home/marvin/Documents/repositories/casmi")
LISTS = ROOT / "data/eval_lists/v1"
JOINT = (
    ROOT / "data/tmp/toys_20261119/astra/challenge_native_sim/binding/joint_incumbents_2750/queried.parquet"
)
OUT = ROOT / "data/tmp/macro_20261120/a1"
TOP = 25
CLASS_WEIGHT = {"C1": 0.16, "C2": 0.45, "C3": 0.39}
BOARD = {"known_first": 0.474, "w1": 0.484, "release510": 0.510}
BOARD_NOISE = (
    0.025  # a single public-board difference under about .025 is not resolved (ABLATIONS 2026-11-10)
)
KNOWN = ("in_pubchem", "in_coconut", "in_lotus", "in_library")  # casmi.rank.KNOWN
# Registered offline stand-in on the .484 served ranking (n, w1, known_first) by pool and class; the judge has no e180.
STANDIN_484 = {
    ("np", "C1"): (40, 0.920, 0.922),
    ("np", "C2"): (113, 0.822, 0.851),
    ("np", "C3"): (97, 0.449, 0.000),
    ("pub", "C1"): (136, 0.767, 0.784),
    ("pub", "C2"): (778, 0.747, 0.764),
    ("pub", "C3"): (585, 0.317, 0.000),
}


def identities() -> pl.DataFrame:
    """One row per (query, issued identity) in issued order, with its KNOWN flag and truth flag."""
    r = pl.read_parquet(
        LISTS / "rows.parquet",
        columns=["qid", "source", *KNOWN, "metric_key", "issued_key_rank", "is_true"],
    ).filter(pl.col("source") == "listed", pl.col("issued_key_rank").is_not_null())
    ids = r.group_by("qid", "metric_key").agg(
        pl.col("issued_key_rank").min().alias("rank"),
        pl.any_horizontal(pl.col(c).fill_null(False) for c in KNOWN).any().alias("known"),
        pl.col("is_true").any().alias("truth"),
    )
    assert ids.select(pl.struct("qid", "rank").is_unique().all()).item(), "one identity per issued position"
    return ids


def reciprocal(ids: pl.DataFrame, order: list[str]) -> pl.DataFrame:
    """RR@25 of each query's truth identity under the given sort order (ties impossible: rank is unique)."""
    pos = ids.sort(order).with_columns(pos=pl.int_range(1, pl.len() + 1).over("qid"))
    return pos.filter("truth").select(
        "qid", rr=pl.when(pl.col("pos") <= TOP).then(1 / pl.col("pos")).otherwise(0.0)
    )


def main() -> None:
    q = pl.read_parquet(LISTS / "queries.parquet", columns=["qid", "pool", "cls", "nn_lib", "judge_weight"])
    ids = identities()
    base = reciprocal(ids, ["qid", "rank"]).rename({"rr": "w1"})
    ids = ids.with_columns(novel_last=~pl.col("known"))
    kf = reciprocal(ids, ["qid", "novel_last", "rank"]).rename({"rr": "known_first"})
    truth_db = ids.filter("truth").select("qid", truth_known="known")
    d = (
        q.join(base, on="qid", how="left")
        .join(kf, on="qid", how="left")
        .join(truth_db, on="qid", how="left")
        .with_columns(pl.col("w1", "known_first").fill_null(0.0))
        .with_columns(delta=pl.col("known_first") - pl.col("w1"))
    )
    judged = d.filter(pl.col("judge_weight").is_not_null())

    def wmean(f: pl.DataFrame, col: str) -> float:
        return float((f[col] * f["judge_weight"]).sum() / f["judge_weight"].sum())

    by_class = {}
    for cls in ("C1", "C2", "C3"):
        f = judged.filter(pl.col("cls") == cls)
        by_class[cls] = {
            "queries": f.height,
            "w1": wmean(f, "w1"),
            "known_first": wmean(f, "known_first"),
            "delta": wmean(f, "delta"),
            "truth_issued_known": float(f["truth_known"].fill_null(False).mean()),
            "truth_issued_novel": float((f["truth_known"] == False).fill_null(False).mean()),  # noqa: E712
            "delta_from_novel_truths": float(
                (f["delta"] * f["judge_weight"]).filter(f["truth_known"] == False).sum()  # noqa: E712
                / f["judge_weight"].sum()
            ),
            "delta_from_known_truths": float(
                (f["delta"] * f["judge_weight"]).filter(f["truth_known"].fill_null(False)).sum()
                / f["judge_weight"].sum()
            ),
        }

    def mix(c3: float, key: str) -> float:
        rest = (1 - c3) / (CLASS_WEIGHT["C1"] + CLASS_WEIGHT["C2"])
        return sum(by_class[c][key] * (c3 if c == "C3" else CLASS_WEIGHT[c] * rest) for c in by_class)

    sweep = {
        f"{c3:.2f}": {"w1": mix(c3, "w1"), "delta": mix(c3, "delta")} for c3 in (0.0, 0.1, 0.2, 0.3, 0.39)
    }

    def by_c3_lo() -> float:
        f = judged.filter(pl.col("cls") == "C3", pl.col("nn_lib") < 0.7)
        return wmean(f, "w1")

    joint = pl.read_parquet(JOINT, columns=["qid", "pool", "cls", "nn_lib", "judge_weight", "rr_w1", "rr510"])
    yardstick = (
        joint.filter(pl.col("cls") == "C3")
        .with_columns(band=pl.when(pl.col("nn_lib") >= 0.7).then(pl.lit(">=.7")).otherwise(pl.lit("<.7")))
        .group_by("pool", "band")
        .agg(pl.len().alias("queries"), pl.col("rr_w1").mean(), pl.col("rr510").mean())
        .sort("pool", "band")
        .to_dicts()
    )
    net = BOARD["known_first"] - BOARD["w1"]

    def solve(u: float, r: float) -> dict[str, dict[str, float]]:
        out = {}
        for tag, n in (("point", net), ("noise_lo", net - BOARD_NOISE), ("noise_hi", net + BOARD_NOISE)):
            a = min(max((u - n) / (u + r), 0.0), 1.0)
            out[tag] = {"a": a, "gross_generated_mass": a * r}
        return out

    def present_absent(rows: dict[str, tuple[float, float, float]]) -> tuple[float, float]:
        """(uplift on C1/C2 at the judge's C1:C2 ratio, W1 RR on C3) from per-class (n-weight, w1, known_first)."""
        c12 = CLASS_WEIGHT["C1"] + CLASS_WEIGHT["C2"]
        u = sum(CLASS_WEIGHT[c] / c12 * (rows[c][2] - rows[c][1]) for c in ("C1", "C2"))
        return u, rows["C3"][1] - rows["C3"][2]

    s484 = {}
    for cls in ("C1", "C2", "C3"):
        cells = [v for (pool, c), v in STANDIN_484.items() if c == cls]
        n = sum(v[0] for v in cells)
        s484[cls] = (n, *(sum(v[0] * v[i] for v in cells) / n for i in (1, 2)))
    u484, r484 = present_absent(s484)
    u510, r510 = present_absent({c: (0, by_class[c]["w1"], by_class[c]["known_first"]) for c in by_class})
    jj = joint.filter(pl.col("judge_weight").is_not_null())
    step = {
        c: {k: wmean(jj.filter(pl.col("cls") == c), k) for k in ("rr_w1", "rr510")}
        for c in ("C1", "C2", "C3")
    }
    c12 = CLASS_WEIGHT["C1"] + CLASS_WEIGHT["C2"]
    d_present = sum(CLASS_WEIGHT[c] / c12 * (step[c]["rr510"] - step[c]["rr_w1"]) for c in ("C1", "C2"))
    e180 = joint.filter(pl.col("pool") == "e180", pl.col("cls") == "C3")
    absent = {  # (offline C3 step, W1's C3 RR) if hidden absent truths are like judged np/pub C3 or like e180 C3
        "judge_like": (step["C3"]["rr510"] - step["C3"]["rr_w1"], step["C3"]["rr_w1"]),
        "e180_like": (float(e180["rr510"].mean() - e180["rr_w1"].mean()), float(e180["rr_w1"].mean())),
    }
    gain = BOARD["release510"] - BOARD["w1"]
    gross_kf = {t: v["gross_generated_mass"] for t, v in solve(u484, r484).items()}
    noise = {"point": 0.0, "noise_lo": -BOARD_NOISE, "noise_hi": BOARD_NOISE}
    step_probe = {
        "offline_by_class_judge": step,
        "delta_present": d_present,
        "board_gain": gain,
        **{
            f"a_k_absent_{tag}": {
                "delta_absent": d,
                "from_step": {t: max(gain + e, 0.0) / d for t, e in noise.items()},
                "from_known_first": {t: g / rr for t, g in gross_kf.items()},
            }
            for tag, (d, rr) in absent.items()
        },
    }
    report = {
        "board": {"net": net, "noise": BOARD_NOISE, "lists": ".484 served ranking"},
        "identification": {
            "lists_484_standin": {"uplift_present": u484, "rr_absent": r484, **solve(u484, r484)},
            "lists_weight2_no_inserts": {"uplift_present": u510, "rr_absent": r510, **solve(u510, r510)},
            "absent_ranked_like_c3_below_07": {
                "rr_absent": (r_lo := by_c3_lo()),
                **solve(u484, r_lo),
            },
        },
        "by_class": by_class,
        "judge_mix_sweep_over_c3_share": sweep,
        "step_probe_w1_to_510": step_probe,
        "c3_yardstick": yardstick,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "probe.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
