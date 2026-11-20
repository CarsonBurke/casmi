"""Calibrate the expected change in RR@25 of one write promotion on full .510 issued lists."""

import argparse
import hashlib
import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from math import isfinite
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from casmi.usage import Scope

DATA = Path("data")
MAN = DATA / "eval_lists/v1"
AREA = DATA / "tmp/toys_20261119/astra/challenge_f0_placement"
OUT = AREA / "policy"
ID = ["qid", "metric_key"]
SOURCE = ["qid", "ik14", "source"]
CLASSES = {"C1": 0.16, "C2": 0.45, "C3": 0.39}
GATES = [(0.0, 1.0), (0.25, 0.10), (0.40, 0.05), (0.60, 0.02)]
MIN_GAIN = [0.0, 0.002, 0.005, 0.01, 0.02, 0.05, float("inf")]


def release_order(rows, queries):
    """Replay with frozen serving features alone; validate complete top-25 keys against the separate native replay."""
    from casmi.aligned.serve import INSERT, INTERCEPT, insert_columns
    from casmi.fusion import z

    sys.path.insert(0, str(AREA.parent / "challenge_insert_misses"))
    from read import placement

    listed = rows.filter(pl.col("source") == "listed")
    order = listed.select("qid", "ik14", score="weight2_score", smiles="metric_key")
    group = (
        listed.select("qid", "ik14", "formula", score="w1_score", writer="q_cond")
        .with_columns(b=z("score") + z("writer"))
        .join(queries.select("qid", formula="w1_formula"), on=["qid", "formula"], how="semi")
    )
    made = rows.filter(pl.col("source") == "written").select(
        "qid",
        "ik14",
        "listed",
        "sampled",
        "distinct",
        "admitted50",
        smiles="metric_key",
        place="w_rank",
        writer="q_cond",
        prior="q_prior",
    )
    eligible = (
        insert_columns(made, group.select("qid", "writer", "b"))
        .filter("admitted50")
        .sort("qid", "place")
        .with_columns(
            unlisted_no=pl.int_range(1, pl.len() + 1).over("qid"),
            linear=pl.sum_horizontal([v * pl.col(k) for k, v in INSERT.items()]) + INTERCEPT,
        )
    )
    raw, inserted = placement(order, group.select("qid", "ik14", "b"), eligible, 50, -0.5)
    released = (
        raw.drop_nulls("smiles")
        .rename({"smiles": "metric_key"})
        .join(
            inserted.select("qid", "ik14").with_columns(w=pl.lit(True)),
            on=["qid", "ik14"],
            how="left",
            maintain_order="left",
        )
        .unique(ID, keep="first", maintain_order=True)
        .with_columns(
            source=pl.when(pl.col("w").fill_null(False)).then(pl.lit("written")).otherwise(pl.lit("listed")),
            old_rank=pl.int_range(1, pl.len() + 1, dtype=pl.UInt32).over("qid"),
        )
        .select(*ID, "ik14", "source", "old_rank")
    )
    check = pl.read_parquet(
        AREA / "displacement/chem/native_issued25.parquet", columns=[*ID, "issued_rank"]
    ).rename({"issued_rank": "old_rank"})
    cols = [*ID, "old_rank"]
    if len(released.filter(pl.col("old_rank") <= 25)) != len(check) or len(
        check.join(released, on=cols, how="anti")
    ):
        raise ValueError("Released top 25 fails native key/slot parity")
    deep = pl.read_parquet(
        AREA / "displacement/chem/native_harms_full.parquet", columns=[*ID, "issued_rank"]
    ).rename({"issued_rank": "old_rank"})
    assert deep.join(released, on=cols, how="anti").is_empty()
    return released


BIND_COLUMNS = [
    "qid",
    "ik14",
    "metric_key",
    "source",
    "formula",
    "drawing_id",
    "q_cond",
    "q_drawing_matches_key",
    "w_rank",
    "w1_raw_rank",
    "issued_key_rank",
    "in_library",
    "in_lotus",
    "in_coconut",
    "generated",
    "admitted50",
]


def build_roster(rows, old, queries, f, side=None):
    """Build the blind identity features from physical source rows, complete pre-policy order and frozen scores."""
    # The exact physical row that supplied each issued position also sets its candidate features.
    actual = old.join(rows.select(BIND_COLUMNS), on=[*SOURCE, "metric_key"], validate="1:1")
    w1_head = (
        rows.filter((pl.col("source") == "listed") & pl.col("metric_key").is_not_null())
        .sort("qid", "w1_raw_rank")
        .unique("qid", keep="first")
        .select(*ID, w1_first=pl.lit(True))
    )
    actual = actual.join(w1_head, on=ID, how="left", validate="m:1")
    assert len(actual) == len(old)
    catalogue = (
        rows.filter(pl.col("source") == "listed")
        .select(ID)
        .drop_nulls()
        .unique()
        .with_columns(in_catalogue=pl.lit(True))
    )
    admitted = rows.filter((pl.col("source") == "written") & pl.col("admitted50")).select(
        *ID, "w_rank", "drawing_id", "q_drawing_matches_key"
    )
    admitted = admitted.join(f, on=["qid", "drawing_id"], how="left", validate="m:1").with_columns(
        f=pl.when(pl.col("q_drawing_matches_key")).then(pl.col("f0_sum"))
    )
    writing_leaders = (
        admitted.with_columns(
            first_draw=pl.col("w_rank") == pl.col("w_rank").min().over("qid"),
            best_written_F=pl.col("f") == pl.col("f").max().over("qid"),
        )
        .group_by(ID)
        .agg(pl.col("first_draw", "best_written_F").any())
    )
    actual = actual.join(catalogue, on=ID, how="left", validate="m:1").join(
        writing_leaders, on=ID, how="left", validate="m:1"
    )
    scores = ["f", "q"]
    actual = actual.join(f, on=["qid", "drawing_id"], how="left", validate="m:1").with_columns(
        f=pl.when(pl.col("q_drawing_matches_key")).then(pl.col("f0_sum")),
        q=pl.when(pl.col("q_drawing_matches_key")).then(pl.col("q_cond")),
        written=pl.col("source") == "written",
    )
    if side is not None:
        actual = actual.join(side, on=["qid", "drawing_id"], how="left", validate="m:1").with_columns(
            a=pl.when(pl.col("q_drawing_matches_key")).then(pl.col("q_aprime"))
        )
        scores.append("a")
    # Bounded log-rank, with 1 at the best identity and neutral zero for unavailable channels.
    scorefeat = []
    for s in scores:
        rank = pl.col(s).rank(method="min", descending=True)
        scorefeat.extend(
            [
                rank.over("qid", "formula").alias(s + "_rank"),
                rank.over("qid", "formula", "written").alias(s + "_origin_rank"),
            ]
        )
    actual = actual.with_columns(*scorefeat).join(queries, on="qid", validate="m:1")
    keep = actual.filter((pl.col("old_rank") <= 25) | pl.col("written")).with_columns(
        w1_first=pl.col("w1_first").fill_null(False),
        fused_first=(pl.col("issued_key_rank") == 1).fill_null(False),
        first_draw=pl.col("first_draw").fill_null(False),
        best_written_F=pl.col("best_written_F").fill_null(False),
        movable=pl.col("written") & ~pl.col("in_catalogue").fill_null(False),
        primary_formula=pl.col("formula").eq(pl.col("w1_formula")).fill_null(False),
        np_catalogue=(pl.col("in_lotus") | pl.col("in_coconut")).fill_null(False),
    )
    keep = keep.with_columns(
        agreement=(
            (~pl.col("written") & pl.col("w1_first") & pl.col("fused_first"))
            | (pl.col("written") & pl.col("first_draw") & pl.col("best_written_F"))
        )
    )
    fcols = []

    def feature(name, expr):
        fcols.append(name)
        return expr.cast(pl.Float64).fill_null(0.0).alias(name)

    def lr(s):
        return (1 - pl.col(s).cast(pl.Float64).clip(1, 600).log() / np.log(600)).fill_null(0)

    cols = [
        feature("intercept", pl.lit(1.0)),
        feature("is_written", pl.col("written")),
        feature("at_head", pl.col("old_rank") == 1),
        feature("rank", lr("old_rank")),
        feature("w_rank_old", lr("old_rank") * pl.col("written")),
        feature("release_draw", lr("w_rank")),
        feature("w1_rank", lr("w1_raw_rank")),
        feature("catalogue_rank", lr("issued_key_rank")),
        feature("library", pl.col("in_library")),
        feature("np", pl.col("np_catalogue")),
        feature("is_generated", pl.col("generated")),
        feature("selected_formula", pl.col("primary_formula")),
        feature("agree_head", pl.col("agreement") & (pl.col("old_rank") == 1)),
    ]
    for s in scores:
        cols.extend(
            [
                feature(s + "_observed", pl.col(s).is_finite().fill_null(False)),
                feature(s + "_level", lr(s + "_rank")),
                feature(s + "_in_origin", lr(s + "_origin_rank")),
                feature(s + "_write", lr(s + "_rank") * pl.col("written")),
            ]
        )
    compact = (
        keep.with_columns(*cols)
        .select(*ID, "old_rank", "written", "agreement", "movable", *fcols)
        .sort("qid", "old_rank")
    )
    return compact


def prepare(aprime=False):
    release_cols = ["w1_score", "weight2_score", "listed", "sampled", "distinct", "q_prior"]
    need_release = not (OUT / "release_order.parquet").exists()
    cols = BIND_COLUMNS + release_cols if need_release else BIND_COLUMNS
    rows = pl.read_parquet(MAN / "rows.parquet", columns=cols)
    queries = pl.read_parquet(MAN / "queries.parquet", columns=["qid", "w1_formula"])
    if need_release:
        old = release_order(rows, queries)
        old.write_parquet(OUT / "release_order.parquet")
    else:
        old = pl.read_parquet(OUT / "release_order.parquet")
    f = pl.read_parquet(MAN / "f0_step4737/scores.parquet", columns=["qid", "drawing_id", "f0_sum"])
    side = (
        pl.read_parquet(MAN / "q_aprime_step15000/scores.parquet", columns=["qid", "drawing_id", "q_aprime"])
        if aprime
        else None
    )
    compact = build_roster(rows, old, queries, f, side)
    name = "aprime" if aprime else "emitter"
    compact.write_parquet(OUT / f"{name}_features.parquet")
    return {
        "full_rows": len(old),
        "active_rows": len(compact),
        "query_bags": len(queries),
        "nonempty": old["qid"].n_unique(),
        "issued_prefix_positions": old.filter(pl.col("old_rank") <= 25).height,
        "columns": compact.columns[6:],
    }


class Lists:
    """Observed alternatives and one implicit outside option per acquisition bag."""

    def __init__(self, name):
        tab = pl.read_parquet(OUT / f"{name}_features.parquet")
        self.q = (
            pl.read_parquet(
                MAN / "queries.parquet", columns=["qid", "key", "formula", "pool", "cls", "judge_weight"]
            )
            .join(
                pl.read_parquet(AREA / "public510/frozen_weights.parquet", columns=["qid", "central"]),
                on="qid",
                how="left",
            )
            .sort("qid")
        )
        assert self.q["qid"].to_list() == list(range(len(self.q)))
        self.features = tab.columns[6:]
        self.x = np.ascontiguousarray(tab.select(self.features).to_numpy())
        self.qids = tab["qid"].to_numpy().astype(int)
        self.offset = np.r_[0, np.cumsum(np.bincount(self.qids, minlength=len(self.q)))]
        self.rank = tab["old_rank"].to_numpy()
        self.write = tab["movable"].to_numpy()
        self.agree = tab["agreement"].to_numpy()
        self.key = tab["metric_key"].to_numpy()
        self.true = (
            tab.join(self.q.select("qid", "key"), on="qid", validate="m:1")
            .select(pl.col("metric_key") == pl.col("key"))
            .to_series()
            .to_numpy()
        )
        self.form = self.q["formula"].to_numpy()
        self.label_key = self.q["key"].to_numpy()
        self.source = self.q["pool"].to_numpy()
        self.cls = self.q["cls"].to_numpy()
        self.fold = np.array(
            [
                int.from_bytes(hashlib.blake2s(f.encode(), digest_size=2).digest(), "little") % 2
                for f in self.form
            ]
        )
        # Roster excludes deep catalogue keys. The old complete rank is still needed for the evaluation ledger.
        old = pl.read_parquet(OUT / "release_order.parquet").join(
            self.q.select("qid", metric_key="key"), on=ID, how="semi"
        )
        self.yrank = np.zeros(len(self.q), dtype=int)
        self.ysource = np.full(len(self.q), "absent", dtype=object)
        self.yrank[old["qid"].to_numpy()] = old["old_rank"].to_numpy()
        self.ysource[old["qid"].to_numpy()] = old["source"].to_numpy()
        self.base = reward(self.yrank)
        orig = pl.read_parquet(AREA / "evaluation/query_features.parquet", columns=["qid", "release"]).sort(
            "qid"
        )
        assert np.allclose(self.base, orig["release"].to_numpy(), rtol=0, atol=1e-14)


def reward(r):
    r = np.asarray(r)
    return np.where((r > 0) & (r <= 25), 1 / np.maximum(r, 1), 0.0)


def weights(data, ids):
    w = np.zeros(len(ids))
    for cls, mass in CLASSES.items():
        mask = data.cls[ids] == cls
        donors = np.unique(data.source[ids][mask])
        if not len(donors):
            return None
        for pool in donors:
            take = mask & (data.source[ids] == pool)
            w[take] = mass / (len(donors) * take.sum())
    return w


def fit(data, ids):
    w = weights(data, ids)
    if w is None:
        return None, {}
    weight_by_q = np.zeros(len(data.q))
    weight_by_q[ids] = w
    keep = weight_by_q[data.qids] > 0
    g, active = np.unique(data.qids[keep], return_inverse=True)
    start = np.flatnonzero(np.r_[True, active[:-1] != active[1:]])
    x = np.ascontiguousarray(data.x[keep])
    y = data.true[keep].astype(float)
    ww = weight_by_q[g]
    wr = ww[active]
    target = (wr * y) @ x
    penalty = np.full(x.shape[1], 0.003)
    penalty[0] = penalty[1] = 0.0001

    def objective(b):
        logit = x @ b
        # Bounded features and weak Gaussian penalties keep exp stable; centre on the largest alternative.
        peak = np.maximum(0, np.maximum.reduceat(logit, start))
        probs = np.exp(logit - peak[active])
        den = np.exp(-peak) + np.add.reduceat(probs, start)
        loss = ww @ (peak + np.log(den)) - target @ b + 0.5 * penalty @ (b * b)
        grad = (wr * probs / den[active]) @ x - target + penalty * b
        return loss, grad

    ans = minimize(
        objective,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 160, "ftol": 1e-9, "gtol": 2e-6},
    )
    if not ans.success:
        raise RuntimeError(str(ans.message))
    support = data.q[ids].group_by("pool", "cls").len().sort("pool", "cls").to_dicts()
    return ans.x, {
        "n": len(ids),
        "ess": 1 / (w @ w),
        "cells": support,
        "iterations": ans.nit,
        "coef": dict(zip(data.features, ans.x, strict=True)),
    }


def policy_options(rank, write, agree, keys, prob, *, incumbent_count=None):
    """Best conservative mutation before labels are joined. Indices are local and zero-based."""
    no = dict(candidate=-1, dest=0, pred_gain=0.0, p_selected=0.0)
    n_base = len(rank) if incumbent_count is None else incumbent_count
    head = float(prob[0]) if n_base else 0.0
    common = dict(p_head=head, structural_lock=bool(agree[0]) if n_base else False)
    candidates = np.flatnonzero(write & (rank > 1))
    if not len(candidates):
        return [{**no, **common} for _ in GATES]
    stop = min(25, n_base)
    # With fresh writes, a short baseline has a free slot immediately after its last identity.
    new_tail = incumbent_count is not None and np.any(rank > n_base) and stop < 25
    d = np.arange(1, stop + 1 + int(new_tail))
    # All old ranks 1..25 appear in the roster, even when other catalogue ranks are omitted.
    assert np.array_equal(rank[:stop], d[:stop])
    h = reward(d)
    costs = prob[:stop] * (h[:stop] - reward(d[:stop] + 1))
    prefix = np.r_[0.0, np.cumsum(costs)]
    r = rank[candidates]
    expected = prob[candidates, None] * (h[None, :] - reward(r)[:, None]) - (
        prefix[np.minimum(r - 1, stop), None] - prefix[d - 1][None, :]
    )
    expected = np.where(r[:, None] > d, expected, -np.inf)
    options = []
    for confidence, margin in GATES:
        allowed = (
            (head < confidence) & (prob[candidates] - head > margin) & (not common["structural_lock"])
        ) | (n_base == 0)
        score = expected.copy()
        score[~allowed, 0] = -np.inf
        best = np.max(score)
        if best <= 0:
            options.append({**no, **common})
            continue
        # Candidate order follows old rank; prefer the latest destination if equal for that candidate.
        ri = int(np.flatnonzero(np.max(score, axis=1) == best)[0])
        di = int(np.flatnonzero(score[ri] == best)[-1])
        ci = int(candidates[ri])
        options.append(
            dict(candidate=ci, dest=int(d[di]), pred_gain=float(best), p_selected=float(prob[ci]), **common)
        )
    return options


def rank_band(r):
    return np.select([r == 1, r <= 5, r <= 10, r <= 25], [0, 1, 2, 3], 4)


def move_rank(truth, old, dest, selected):
    if selected:
        return dest
    return truth + int(dest <= truth < old)


def probabilities(features, coef):
    if coef is None or not len(features):
        return np.zeros(len(features))
    v = features @ coef
    b = max(0.0, v.max())
    exp = np.exp(v - b)
    return exp / (np.exp(-b) + exp.sum())


def admission(old_order, query_features, coeff, gate, threshold):
    """Price exactly one action; genuinely new proposal keys may have a virtual original rank beyond 25."""
    if threshold == "abstain":
        threshold = float("inf")
    old_order = list(old_order)
    options = query_features.sort("old_rank")
    ranks = options["old_rank"].to_numpy()
    keys = options["metric_key"].to_numpy()
    if len(set(old_order)) != len(old_order) or len(set(keys)) != len(keys):
        raise ValueError("Duplicate competition identity")
    n = len(old_order)
    native = ranks <= n
    if np.any(ranks < 1) or (
        native.any() and not np.array_equal(np.asarray(old_order)[ranks[native] - 1], keys[native])
    ):
        raise ValueError("Physical roster and .510 order disagree")
    if np.any(ranks[~native] <= max(n, 25)) or len(set(keys[~native]).intersection(old_order)):
        raise ValueError(
            "External additions need unique competition keys and virtual ranks beyond the original list and 25"
        )
    if not np.array_equal(ranks[: min(n, 25)], np.arange(1, min(n, 25) + 1)):
        raise ValueError("The .510 top-25 cost roster is incomplete")
    if len(set(ranks)) != len(ranks):
        raise ValueError("Candidate ranks must be unique")
    p = probabilities(options.select(list(coeff)).to_numpy(), np.fromiter(coeff.values(), dtype=float))
    choice = policy_options(
        ranks, options["movable"].to_numpy(), options["agreement"].to_numpy(), keys, p, incumbent_count=n
    )[gate]
    j = choice["candidate"]
    take = j >= 0 and choice["pred_gain"] > threshold
    return dict(
        action=("promote" if native[j] else "admit") if take else "abstain",
        metric_key=str(keys[j]) if take else None,
        from_rank=int(ranks[j]) if take and native[j] else None,
        to_rank=choice["dest"] if take else None,
        expected_delta_rr=choice["pred_gain"],
        p_head=choice["p_head"],
        p_write=choice["p_selected"],
        protected_head=bool(n and (choice["structural_lock"] or choice["p_head"] >= GATES[gate][0])),
    )


def serve_query(old_order, query_features, coeff, gate, threshold):
    """Return the entire order; unselected external draws cannot take an unoccupied tail slot."""
    choice = admission(old_order, query_features, coeff, gate, threshold)
    out = list(old_order)
    if choice["action"] != "abstain":
        if choice["from_rank"] is not None:
            out.pop(choice["from_rank"] - 1)
        out.insert(choice["to_rank"] - 1, choice["metric_key"])
    return out


def protected_f0_order(
    old_order: Sequence[str],
    incumbent_f0: Mapping[str, float | None],
    edits: Iterable[tuple[str, float | None]],
) -> list[str]:
    """Insert one new identity second if its complete physical F0 beats every incumbent top-25 score.

    Supply competition keys and full native-bag scores for the actual issuing drawings.
    The first blind drawing for each of the first 16 new keys is binding, even if its score is missing.
    Return the entire order so the caller can issue its first 25 keys.
    """
    order = list(old_order)
    seen = set(order)
    if len(seen) != len(order):
        raise ValueError("Duplicate incumbent competition identity")
    if not order:
        return order

    incumbent_scores = [incumbent_f0.get(key) for key in order[:25]]
    if any(score is None or not isfinite(score) for score in incumbent_scores):
        return order

    best_key = None
    best_score = max(incumbent_scores)
    eligible = 0
    for key, score in edits:
        if not key:
            raise ValueError("An edit must have a resolved competition identity")
        if key in seen:
            continue
        seen.add(key)
        if score is None or not isfinite(score):
            return order
        if score > best_score:
            best_key, best_score = key, score
        eligible += 1
        if eligible == 16:
            break

    if best_key is not None:
        order.insert(1, best_key)
    return order


def issued_audit(data, predictions, name):
    src = pl.read_parquet(OUT / "release_order.parquet")
    stock = dict(src.group_by("qid").agg(pl.col("metric_key").sort_by("old_rank")).rows())
    records = []
    for r in predictions.filter(pl.col("arm") != "matched_random").iter_rows(named=True):
        qi = r["qid"]
        original = stock.get(qi, [])
        new = list(original)
        if r["acted"]:
            assert new[r["old_write_rank"] - 1] == r["chosen_key"]
            new.insert(r["dest"] - 1, new.pop(r["old_write_rank"] - 1))
        prefix = new[:25]
        key = data.label_key[qi]
        rr = 1 / (1 + prefix.index(key)) if key in prefix else 0.0
        assert abs(rr - r["rr"]) < 1e-12
        if original and r["protected"]:
            assert original[0] == new[0]
        records.append((qi, r["arm"], prefix))
    pl.DataFrame(records, schema=["qid", "arm", "issued_keys"], orient="row").write_parquet(
        OUT / f"{name}_issued25.parquet"
    )


def infer(data, ids, coef):
    result = []
    for i in ids:
        lo, hi = data.offset[i : i + 2]
        rank, write, keys = data.rank[lo:hi], data.write[lo:hi], data.key[lo:hi]
        p = probabilities(data.x[lo:hi], coef)
        opts = policy_options(rank, write, data.agree[lo:hi], keys, p)
        # Everything before this point depends only on features; truth joins below evaluate fixed decisions.
        truth = data.yrank[i]
        for g, a in enumerate(opts):
            j = a["candidate"]
            if j < 0:
                old, dest = 0, 0
                rr = rnd = float(data.base[i])
                out_rank = int(truth)
            else:
                old, dest = int(rank[j]), a["dest"]
                out_rank = move_rank(truth, old, dest, truth == old)
                rr = float(reward(out_rank))
                allowed = write & (rank > dest) & (rank_band(rank) == rank_band(np.array(old)))
                if dest == 1:
                    allowed &= (p - p[0]) > GATES[g][1]
                eligible = rank[allowed]
                assert rank[j] in eligible
                expected_rank = np.where(
                    eligible == truth, dest, truth + ((dest <= truth) & (truth < eligible))
                )
                rnd = float(reward(expected_rank).mean())
            result.append(
                dict(
                    qid=int(i),
                    gate=g,
                    p_head=a["p_head"],
                    p_selected=a["p_selected"],
                    agreement=a["structural_lock"],
                    gain=a["pred_gain"],
                    old_write_rank=old,
                    dest=dest,
                    chosen_key=keys[j] if j >= 0 else None,
                    rr=rr,
                    random_rr=rnd,
                    new_truth_rank=out_rank,
                )
            )
    return pl.DataFrame(result, infer_schema_length=None)


def choose(data, pred, ids, gates):
    w = weights(data, ids)
    if w is None:
        return 0, float("inf"), []
    records = []
    for g in gates:
        rows = pred.filter(pl.col("gate") == g).sort("qid")
        assert np.array_equal(rows["qid"].to_numpy(), ids)
        gain = rows["gain"].to_numpy()
        actual = rows["rr"].to_numpy() - data.base[ids]
        for threshold in MIN_GAIN:
            take = gain > threshold
            diff = actual * take
            mean = float(w @ diff)
            _, group = np.unique(data.form[ids], return_inverse=True)
            n = len(np.unique(group))
            se = float(np.sqrt(np.sum(np.bincount(group, w * (diff - mean)) ** 2) * n / max(1, n - 1)))
            records.append(
                dict(gate=g, cut=float(threshold), value=mean - se, mean=mean, se=se, actions=int(take.sum()))
            )
    best = max(records, key=lambda x: (round(x["value"], 13), x["cut"], -x["gate"]))
    return best["gate"], best["cut"], records


def apply(pred, gate, cut, name, data):
    x = pred.filter(pl.col("gate") == gate).sort("qid").with_columns(arm=pl.lit(name))
    i = x["qid"].to_numpy()
    acted = x["gain"].to_numpy() > cut
    w = np.where(acted, x["old_write_rank"].to_numpy(), 0)
    dest = np.where(acted, x["dest"].to_numpy(), 0)
    return x.with_columns(
        acted=pl.Series(acted),
        old_write_rank=pl.Series(w),
        dest=pl.Series(dest),
        chosen_key=pl.when(pl.Series(acted)).then("chosen_key"),
        protected=(pl.col("agreement") | (pl.col("p_head") >= GATES[gate][0]))
        & pl.Series(np.diff(data.offset)[i] > 0),
        rr=pl.Series(np.where(acted, x["rr"].to_numpy(), data.base[i])),
        random_rr=pl.Series(np.where(acted, x["random_rr"].to_numpy(), data.base[i])),
        new_truth_rank=pl.Series(np.where(acted, x["new_truth_rank"].to_numpy(), data.yrank[i])),
    )


def train(name):
    data = Lists(name)
    results = []
    held_predictions = []
    fits = {}
    for held in ["np", "pub", "e180"]:
        test = np.flatnonzero(data.source == held)
        tr = np.flatnonzero(
            (data.source != held)
            & ~np.isin(data.form, np.unique(data.form[test]))
            & ~np.isin(data.label_key, np.unique(data.label_key[test]))
        )
        tests = []
        support = []
        for fold in [0, 1]:
            donor = tr[data.fold[tr] != fold]
            val = tr[data.fold[tr] == fold]
            donor = donor[~np.isin(data.label_key[donor], data.label_key[val])]
            assert not set(data.form[donor]) & set(data.form[val])
            coef, info = fit(data, donor)
            support.append(info)
            tests.append(infer(data, val, coef))
        oof = pl.concat(tests, how="vertical_relaxed")
        gated, cut, grid = choose(data, oof, tr, range(len(GATES)))
        _, floor_cut, _ = choose(data, oof, tr, [0])
        coef, final = fit(data, tr)
        pred = infer(data, test, coef)
        held_predictions.append(pred)
        arms = [
            apply(pred, gated, cut, "conditional", data),
            apply(pred, 0, floor_cut, "always_lock", data),
            apply(pred, 2, 0.0, "fixed_threshold_zero", data),
            apply(pred, 0, float("inf"), "shipped_abstain", data),
        ]
        random = arms[0].with_columns(
            arm=pl.lit("matched_random"),
            rr="random_rr",
            new_truth_rank=pl.lit(None, dtype=pl.Int64),
            chosen_key=pl.lit(None, dtype=pl.String),
        )
        results.extend([*arms, random])
        fits[held] = dict(
            n=len(test),
            excluded=int(len(data.q) - len(test) - len(tr)),
            inner=support,
            final=final,
            gate=gated,
            threshold=cut,
            always_lock_threshold=floor_cut,
            grid=grid,
        )
    x = pl.concat(results, how="vertical_relaxed").join(
        data.q.select("qid", "pool", "cls", "formula", "judge_weight", "central"), on="qid"
    )
    baseline = pl.DataFrame(
        {
            "qid": data.q["qid"],
            "baseline": data.base,
            "old_truth_rank": data.yrank,
            "old_source": data.ysource,
        }
    )
    x = x.join(baseline, on="qid").with_columns(net=pl.col("rr") - pl.col("baseline"))
    assert x.filter(
        (pl.col("arm") != "matched_random")
        & pl.col("protected")
        & (pl.col("old_truth_rank") == 1)
        & (pl.col("rr") != 1)
    ).is_empty()
    assert x.filter((pl.col("arm") == "shipped_abstain") & (pl.col("net") != 0)).is_empty()
    issued_audit(data, x, name)
    x.write_parquet(OUT / f"{name}_predictions.parquet")
    all_qids = np.arange(len(data.q))
    gate, cut, grid = choose(
        data, pl.concat(held_predictions, how="vertical_relaxed"), all_qids, range(len(GATES))
    )
    _, all_final = fit(data, all_qids)
    fits["future_queries"] = dict(gate=gate, threshold=cut, final=all_final, grid=grid)
    return fits


def fixtures():
    # A move to 25 evicts its old occupant, charging the full boundary penalty.
    rank = np.arange(1, 27)
    write = rank == 26
    agree = np.zeros(26, bool)
    q = np.r_[np.repeat(0.01, 24), 0.01, 0.02]
    for o in policy_options(rank, write, agree, rank, q):
        j = o["dest"]
        new = np.insert(np.delete(rank, 25), j - 1, 26)
        diff = q @ (reward(np.argsort(new) + 1) - reward(rank))
        assert abs(o["pred_gain"] - diff) < 1e-12
    assert move_rank(25, 26, 25, False) == 26 and move_rank(50, 26, 25, False) == 50
    rank = np.array([1, 2, 3])
    write = np.array([False, False, True])
    p = np.array([0.2, 0.1, 0.6])
    a = policy_options(rank, write, np.zeros(3, bool), rank, p)
    assert a[0]["dest"] == 2 and a[1]["dest"] == 1
    assert all(o["dest"] == 2 for o in policy_options(rank, write, np.array([True, False, False]), rank, p))
    assert all(
        o["dest"] != 1
        for o in policy_options(rank, write, np.zeros(3, bool), rank, np.array([0.7, 0.02, 0.25]))
    )
    assert all(
        o["candidate"] < 0 for o in policy_options(rank, np.zeros(3, bool), np.zeros(3, bool), rank, p)
    )
    feature = pl.DataFrame(
        {
            "old_rank": [1, 2, 3],
            "metric_key": ["a", "b", "c"],
            "written": [False, False, True],
            "movable": [False, False, True],
            "agreement": [False] * 3,
            "score": [0.0, -2.0, 1.0],
        }
    )
    assert serve_query(["a", "b", "c"], feature, {"score": 1.0}, 2, 0.0) == ["c", "a", "b"]
    assert serve_query(["a", "b", "c"], feature, {"score": 1.0}, 0, 0.0) == ["a", "c", "b"]
    assert serve_query(["a", "b", "c"], feature, {"score": 1.0}, 2, float("inf")) == ["a", "b", "c"]
    extra = feature.with_columns(old_rank=pl.Series([1, 26, 27]), movable=pl.Series([False, True, True]))
    assert serve_query(["a"], extra, {"score": 1.0}, 0, 0.0) == ["a", "c"]
    assert serve_query(["a"], extra, {"score": 1.0}, 0, "abstain") == ["a"]
    assert admission(["a"], extra, {"score": 1.0}, 0, 0.0)["from_rank"] is None
    return {"passed": True}


def reliability(frame):
    """Descriptive calibration on already fixed out-of-source decisions."""
    records = []
    a = frame.filter(pl.col("arm") == "conditional").sort("qid")
    for pool in ["all", "np", "pub", "e180"]:
        b = a if pool == "all" else a.filter(pl.col("pool") == pool)
        r = b["old_truth_rank"].to_numpy()
        h = b["p_head"].to_numpy()
        d = b["net"].to_numpy()
        g = b["gain"].to_numpy()
        moved = b["acted"].to_numpy()
        for name, w in [
            ("uniform", np.ones(len(b))),
            ("native_judge", b["judge_weight"].fill_null(0).to_numpy()),
        ]:
            for measure, v, truth, active, cuts in [
                (
                    "head_probability",
                    h,
                    r == 1,
                    np.ones(len(b), bool),
                    [-0.0001, 0.25, 0.40, 0.60, 0.80, 1.001],
                ),
                ("promoted_expected_RR_gain", g, d, moved, [-0.0001, 0.002, 0.005, 0.01, 0.02, 0.05, 1.001]),
            ]:
                for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
                    m = (v >= lo) & (v < hi) & active & (w > 0)
                    if m.any():
                        records.append(
                            dict(
                                source=pool,
                                weight=name,
                                measure=measure,
                                lo=lo,
                                hi=hi,
                                n=int(m.sum()),
                                predicted=float(np.average(v[m], weights=w[m])),
                                observed=float(np.average(truth[m], weights=w[m])),
                            )
                        )
    return pl.DataFrame(records)


def report(name):
    x = pl.read_parquet(OUT / f"{name}_predictions.parquet")
    tables = []
    ranks = []
    protect = []
    for arm in x["arm"].unique().sort():
        a = x.filter(pl.col("arm") == arm).sort("qid")
        cells = {
            "all": np.ones(len(a), bool),
            "excluding_three_exact_training_scan_mirrors": ~np.isin(a["qid"].to_numpy(), [2478, 2524, 2735]),
        }
        pools = a["pool"].to_numpy()
        classes = a["cls"].to_numpy()
        for pool in ["np", "pub", "e180"]:
            cells[pool] = pools == pool
            for cls in CLASSES:
                cells[f"{pool}_{cls}"] = (pools == pool) & (classes == cls)
        for cls in CLASSES:
            cells[cls] = classes == cls
        for part, mask in cells.items():
            for wn, w0 in [
                ("uniform", np.ones(len(a))),
                ("native_judge", a["judge_weight"].fill_null(0).to_numpy()),
                ("central_public", a["central"].fill_null(0).to_numpy()),
            ]:
                region = mask & (w0 > 0)
                n = region.sum()
                base = dict(arm=arm, cell=part, weight=wn, n=int(n))
                if not n:
                    tables.append(base)
                    continue
                b = a.filter(pl.Series(region))
                w = w0[region] / w0[region].sum()
                d = b["net"].to_numpy()
                _, g = np.unique(b["formula"].to_numpy(), return_inverse=True)
                mass = np.bincount(g, weights=w)
                diff = np.bincount(g, weights=w * d)
                rng = np.random.default_rng(523)
                m = len(mass)
                boots = []
                for _ in range(8):
                    p = rng.integers(m, size=(256, m))
                    boots.extend(diff[p].sum(axis=1) / mass[p].sum(axis=1))
                lo, hi = np.percentile(boots, [2.5, 97.5])
                r = b["old_truth_rank"].to_numpy()
                moved = b["acted"].to_numpy()
                locked = b["protected"].to_numpy()
                row = dict(
                    **base,
                    formulas=m,
                    effective_n=float(1 / (w @ w)),
                    baseline=float(w @ b["baseline"].to_numpy()),
                    rr=float(w @ b["rr"].to_numpy()),
                    delta=float(w @ d),
                    ci_low=float(lo),
                    ci_high=float(hi),
                    gross_gain=float(w @ d.clip(0)),
                    gross_loss=float(w @ (-d).clip(0)),
                    up=int((d > 0).sum()),
                    down=int((d < 0).sum()),
                    promotions=int(moved.sum()),
                    head_overtakes=int((b["dest"] == 1).sum()),
                    protected=int(locked.sum()),
                    old_correct_heads=int((r == 1).sum()),
                    protected_correct_heads=int((locked & (r == 1)).sum()),
                    correct_heads_lost=int(((r == 1) & (d < 0)).sum()),
                    new_correct_heads=int(((r != 1) & (b["rr"].to_numpy() == 1)).sum()),
                )
                tables.append(row)
                if part not in ["all", "np", "pub", "e180"]:
                    continue
                for group, rr in [
                    ("absent", r == 0),
                    ("1", r == 1),
                    ("2–5", (r >= 2) & (r <= 5)),
                    ("6–10", (r >= 6) & (r <= 10)),
                    ("11–24", (r >= 11) & (r <= 24)),
                    ("25", r == 25),
                    ("26+", r > 25),
                ]:
                    for source in ["listed", "written", "absent"]:
                        f = rr & (b["old_source"].to_numpy() == source)
                        if f.any():
                            ranks.append(
                                dict(
                                    **base,
                                    rank_group=group,
                                    source=source,
                                    eligible=int(f.sum()),
                                    gains=int((f & (d > 0)).sum()),
                                    harms=int((f & (d < 0)).sum()),
                                    gain=float(w @ (f * d.clip(0))),
                                    displacement=float(w @ (f * (-d).clip(0))),
                                )
                            )
                for is_prot in [True, False]:
                    f = locked == is_prot
                    if f.any():
                        protect.append(
                            dict(
                                **base,
                                locked=is_prot,
                                eligible=int(f.sum()),
                                correct_old_heads=int((f & (r == 1)).sum()),
                                moves=int((f & moved).sum()),
                                head_overtakes=int((f & (b["dest"].to_numpy() == 1)).sum()),
                                delta=float(w @ (d * f)),
                                gross_loss=float(w @ (f * (-d).clip(0))),
                            )
                        )
    dest = OUT / name
    dest.mkdir(exist_ok=True)
    reliability(x).write_csv(dest / "reliability.tsv", separator="\t")
    for label, t in [("summary", tables), ("displacement", ranks), ("protection", protect)]:
        pl.DataFrame(t, infer_schema_length=None).write_csv(dest / f"{label}.tsv", separator="\t")
    return {"rows": len(x), "cells": len(tables)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fixtures", "prepare", "evaluate", "report"])
    parser.add_argument("--aprime", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    name = "aprime" if args.aprime else "emitter"
    with Scope(whole=True, interval=0.1) as scope:
        if args.mode == "fixtures":
            result = fixtures()
        elif args.mode == "prepare":
            result = prepare(args.aprime)
        elif args.mode == "evaluate":
            result = train(name)
        else:
            result = report(name)
    result["usage"] = scope.report()

    def encode(obj):
        if isinstance(obj, dict):
            return {k: encode(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [encode(v) for v in obj]
        return "abstain" if isinstance(obj, float) and not np.isfinite(obj) else obj

    (OUT / f"{name}_{args.mode}.json").write_text(
        json.dumps(encode(result), indent=2, allow_nan=False) + "\n"
    )
    print(args.mode, name, result["usage"]["cpu_s"])


if __name__ == "__main__":
    main()
