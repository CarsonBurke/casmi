"""Family-disjoint development replay of Writer V5 and v32 search arbitration.

Run under cpujob via python -m scripts.discovery.arbitrate. The estimator sees
only a numeric choice design. Keys bind issued proposals before the external
judge supplies training targets and grades out-of-fold predictions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from casmi.eval.replay import paired, require, roster
from casmi.eval.screen import PINS, anchors
from casmi.eval.transfer import checked
from casmi.metric import MAX_RANK, grouped_rr, place
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.posterior.domains import _design
from scripts.v33.masked_policy import opaque

DATA = Path("data")
ROOT = DATA / "tmp/discovery_20261211"
WRITER = ROOT / "raw-v5-offers"
RELEASE = "bc7e722b36bea61ad8dd2b40dcf9bfd04816b0324f89cfc1764ecb4f08fb0998"
MANIFEST = "54727b31aa5a339bc1a372526a6482d998121e543257db9f3ddee8568bfeb51f"
DECODE = "18a1b4b9852d90974641e081a4d2b41b04cf07e3a8bf93f14f435e62b53ed909"
FEATURES = (
    "search_rank",
    "search_gap",
    "writer",
    "writer_rank",
    "shared",
    "shared_rank",
    "writer_margin",
    "writer_mass",
    "writer_agreement",
)
OUTSIDE = ("outside", "outside_margin", "outside_mass")
GLOBAL = FEATURES[:6]
CONTRASTS = [
    ("gate", "v32"),
    ("gate", "equal"),
    ("gate", "global"),
    ("gate", "v13_oracle"),
    ("gate", "v13_raw_window"),
    ("global", "v32"),
    ("library", "v32"),
    ("library", "gate"),
]


def bind_writer(ids, counts, offers):
    """Fail even on a missing empty response. Counts never enter feature construction."""
    mapping = pl.DataFrame({"uid": ids, "molecule_id": [opaque(u) for u in ids]}).sort("molecule_id")
    require(
        mapping["molecule_id"].n_unique() == len(ids)
        and mapping["molecule_id"].equals(counts["molecule_id"])
        and counts.schema["count"] == pl.UInt16
        and counts["count"].null_count() == 0,
        "wrong response roster",
    )
    n = counts["count"].to_numpy().astype(np.int64)
    require(n.max() <= 16 and n.sum() == len(offers), "wrong response counts")
    require(
        np.array_equal(offers["molecule_id"].to_numpy(), np.repeat(mapping["molecule_id"].to_numpy(), n))
        and np.array_equal(
            offers["rank"].to_numpy(), np.arange(1, len(offers) + 1) - np.repeat(n.cumsum() - n, n)
        )
        and offers.schema["rank"] == pl.UInt16,
        "wrong proposal order",
    )
    require(
        offers["metric_key"].null_count() == 0
        and offers["metric_key"].str.contains("^[A-Z]{14}$").all()
        and not offers.select("molecule_id", "metric_key").is_duplicated().any(),
        "bad writer key",
    )
    return offers.select(
        pl.Series("uid", np.repeat(mapping["uid"].to_numpy(), n)),
        pl.col("metric_key").alias("mk"),
        pl.col("rank").alias("writer_rank"),
    )


def read_writer(ids):
    receipt = json.loads(checked(WRITER / "receipt.json", RELEASE).read_bytes())
    require(
        receipt["version"] == 1
        and receipt["decoder"] == DECODE
        and receipt["decode"]["manifest"] == MANIFEST,
        "unregistered decoder",
    )

    def read(name, columns):
        return pl.read_parquet(checked(WRITER / name, receipt["outputs"][name]["sha256"]), columns=columns)

    return bind_writer(
        ids,
        read("counts.parquet", ["molecule_id", "count"]),
        read("offers.parquet", ["molecule_id", "metric_key", "rank"]),
    )


@dataclass
class Choices:
    start: np.ndarray
    owner: np.ndarray
    retain: np.ndarray
    x: np.ndarray
    outside: np.ndarray
    base: np.ndarray
    writer: np.ndarray
    equal: np.ndarray

    def judge(self, truth, scores):
        rr = np.nan_to_num(grouped_rr(self.start, truth, scores), nan=0.0)
        y = np.maximum.reduceat(np.where(truth, scores, -np.inf), self.start)
        above, tied = place(scores, y[self.owner])
        first = np.isfinite(y) & ~np.logical_or.reduceat(above, self.start)
        top1 = first / np.maximum(1, np.add.reduceat(tied.astype(int), self.start))
        return rr, top1


def design(ids, search, writer):
    """Build the numeric experiment before joining any answer or family identifiers."""
    require(
        search.columns == ["uid", "mk", "score"] and writer.columns == ["uid", "mk", "writer_rank"],
        "unexpected input",
    )
    require(
        not any(search.null_count().row(0)) and search["score"].is_finite().all(), "invalid search proposal"
    )
    search = search.group_by("uid", "mk").agg(pl.col("score").max())
    require(search["uid"].unique().sort().equals(ids), "missing search list")
    rows = (
        search.join(writer, on=["uid", "mk"], how="full", coalesce=True, validate="1:1")
        .sort(["uid", "score", "mk"], descending=[False, True, False], nulls_last=True)
        .with_columns(
            rank=pl.col("score").rank("average", descending=True).over("uid"),
            exclusive=pl.when(pl.col("writer_rank").is_null())
            .then(pl.col("score"))
            .rank("min", descending=True)
            .over("uid"),
        )
    )
    sizes = rows.group_by("uid", maintain_order=True).len()
    require(sizes["uid"].equals(ids), "changed roster after joining proposals")
    n = sizes["len"].to_numpy().astype(np.int64)
    start = n.cumsum() - n
    owner = np.repeat(np.arange(len(n)), n)
    s = rows["score"].to_numpy()
    sr = rows["rank"].to_numpy()
    wr = rows["writer_rank"].to_numpy().astype(float)
    offered = np.isfinite(wr)
    shared = offered & np.isfinite(s)
    novel = offered & ~shared
    retain = offered | (rows["exclusive"].to_numpy() <= MAX_RANK)
    # Score concentration is invariant to query-specific logit offsets. The
    # runner-up of a singleton is set to the same score, yielding no margin.
    runner = s[start + (np.add.reduceat(np.isfinite(s).astype(int), start) > 1)]
    margin = np.log1p(s[start] - runner)
    gap = np.where(np.isfinite(s), s[start][owner] - s, 0)
    prefix = np.isfinite(s) & (np.arange(len(s)) - start[owner] < MAX_RANK)
    mass = np.log(np.add.reduceat(np.exp(-gap) * prefix, start))
    agreement = np.add.reduceat(np.where(shared, 1 / (sr * wr), 0), start)
    w_decay = -np.log(np.where(offered, wr, 1))
    x = np.column_stack(
        [
            -np.log(np.where(np.isfinite(sr), sr, 1)),
            -np.log1p(gap),
            novel,
            novel * w_decay,
            shared,
            shared * w_decay,
            novel * margin[owner],
            novel * mass[owner],
            novel * agreement[owner],
        ]
    )
    outside = np.column_stack([np.ones(len(n)), margin, mass])
    votes = np.nan_to_num(1 / sr) + np.nan_to_num(1 / wr)
    votes = np.where(np.logical_or.reduceat(offered, start)[owner], votes, s)
    require(np.isfinite(x).all() and np.isfinite(votes).all(), "invalid proposal data")
    return rows["mk"].to_numpy(), Choices(start, owner, retain, x, outside, s, 1 / wr, votes)


def fit(x, outside, start, y):
    """Regularized conditional logit. Unrepresented targets train the outside event."""
    count = np.diff(np.r_[start, len(x)])
    g = np.repeat(np.arange(len(start)), count)
    absent = 1 - np.add.reduceat(y.astype(float), start)
    require(len(start) == len(outside) and absent.min() >= 0, "invalid target")
    design_y = np.r_[x.T @ y, outside.T @ absent]

    def objective(beta):
        score = x @ beta[: x.shape[1]]
        miss = outside @ beta[x.shape[1] :]
        peak = np.maximum(miss, np.maximum.reduceat(score, start))
        p = np.exp(score - peak[g])
        q = np.exp(miss - peak)
        z = q + np.add.reduceat(p, start)
        loss = (peak + np.log(z)).sum() - design_y @ beta + 0.5 * (beta @ beta)
        grad = np.r_[x.T @ (p / z[g]), outside.T @ (q / z)] - design_y + beta
        return loss, grad

    # Strict search order for exclusive keys, monotone decay with writer rank.
    lower = {0: 1e-3, 1: 0.0, 3: 0.0, 5: 0.0}
    result = minimize(
        objective,
        np.zeros(len(design_y)),
        jac=True,
        bounds=[(lower.get(i), None) for i in range(len(design_y))],
        method="L-BFGS-B",
        options={"ftol": 1e-12},
    )
    require(result.success and np.isfinite(result.x).all(), f"fit failed: {result.message}")
    return result.x


def crossfit(d, truth, families, split, *, gate):
    """Predict every query once, purging related owners even across fold boundaries."""
    names = FEATURES if gate else GLOBAL
    k = len(names)
    fitted = {}
    score = np.full(len(d.x), np.nan)
    for label in np.unique(split):
        held = split == label
        train = ~np.isin(families, families[held])
        require(held.any() and train.any() and not (train & held).any(), "bad split")
        keep = train[d.owner] & d.retain
        n = np.add.reduceat(keep.astype(int), d.start)[train]
        require(n.min() > 0, "training query lost")
        beta = fit(d.x[keep, :k], d.outside[train], n.cumsum() - n, truth[keep])
        test = held[d.owner]
        score[test] = d.x[test, :k] @ beta[:k]
        fitted[str(label)] = dict(
            test=int(held.sum()),
            train=int(train.sum()),
            purged=int((~held & ~train).sum()),
            coefficients=dict(zip(names + OUTSIDE, beta.tolist(), strict=True)),
        )
    require(np.isfinite(score).all(), "unscored candidates")
    empty = ~np.logical_or.reduceat(np.isfinite(d.writer), d.start)
    return np.where(empty[d.owner], d.base, score), fitted


def stability(rr, top, arm, held):
    def tally(mask):
        result = {"n": int(mask.sum())}
        for label, target in (("rr", rr), ("top1", top)):
            delta = (target[arm] - target["v32"])[mask]
            result[label] = dict(
                mean=float(delta.mean()),
                wins=int((delta > 1e-10).sum()),
                losses=int((delta < -1e-10).sum()),
            )
        return result

    return {k: tally(mask) for k, mask in held.items()}


def contributions(d, truth, cells, rr):
    """Partition gains after ranking, with the same denominator for every part."""
    search = np.logical_or.reduceat(truth & np.isfinite(d.base), d.start)
    writer = np.logical_or.reduceat(truth & np.isfinite(d.writer), d.start)
    parts = {
        "search_only": search & ~writer,
        "writer_only": writer & ~search,
        "both": search & writer,
        "neither": ~search & ~writer,
    }
    delta = rr["gate"] - rr["v32"]
    return {
        name: {
            key: dict(
                n=int((mask & part).sum()),
                contribution=float(delta[mask & part].sum() / mask.sum()),
            )
            for key, part in parts.items()
        }
        for name, mask in cells.items()
    }


def run():
    panel, masks = roster(DATA)
    frame, exact_ids = _design(DATA, panel, masks)
    exact = masks["v13_C1C2"] | masks["c3"]
    group = frame[exact_ids]["family"].to_numpy()
    library = frame[exact_ids]["library"].to_numpy()
    rows = panel.filter(pl.Series(exact))
    ids = rows["uid"]
    path = DATA / "tmp/v32_full_run_20261211/slates/eval_1012_v13cond/panel_meta.json"
    meta = json.loads(checked(path, PINS["panel_meta"]).read_bytes())
    folds = np.array([meta["uid_to_fold"][u] for u in ids])
    require(len(ids) == 845 and np.unique(group).size == 581 and set(folds) == set(range(5)), "changed split")
    search = (
        pl.scan_parquet(checked(DATA / "tmp/reach_vs_order_20261211/v32_rows.parquet", PINS["issued_keys"]))
        .filter((pl.col("is_alt_precursor_hyp") == 0) & pl.col("uid").is_in(ids.implode()))
        .select("uid", "mk", "score")
        .collect()
    )
    keys, d = design(ids, search, read_writer(ids))
    truth = keys == rows["truth_key"].to_numpy()[d.owner]
    del keys, search
    rr, top, fits = {}, {}, {}
    for name, raw in [("v32", d.base), ("writer", d.writer), ("equal", d.equal)]:
        rr[name], top[name] = d.judge(truth, raw)
    for name, axis in [("global", folds), ("gate", folds), ("library", library)]:
        scores, fits[name] = crossfit(d, truth, group, axis, gate=name != "global")
        rr[name], top[name] = d.judge(truth, scores)
    refs = {k: v[exact] for k, v in anchors(DATA, panel).items()}
    require(np.allclose(rr["v32"], refs.pop("v32"), atol=1e-7, rtol=0), "changed incumbent grades")
    rr.update(refs)
    cells = {k: masks[k][exact] for k in ("all", "v13_C1", "v13_C2", "v13_C1C2", "c3", "v13_C3")}
    result = paired(group, cells, rr, CONTRASTS, draws=8192)
    test_sets = {
        **cells,
        **{f"fold_{f}": folds == f for f in np.unique(folds)},
        **{f"library_{lib}": library == lib for lib in np.unique(library)},
    }
    result.update(
        stability={
            name: stability(rr, top, name, test_sets) for name in ("global", "equal", "gate", "library")
        },
        top1={k: {name: float(v[m].mean()) for name, v in top.items()} for k, m in cells.items()},
        top1_gain=paired(group, cells, top, [("gate", "v32")], draws=8192)["contrasts"]["gate - v32"],
        contributions=contributions(d, truth, cells, rr),
        fits=fits,
        writer_release=RELEASE,
        n_writer_queries=int(np.logical_or.reduceat(np.isfinite(d.writer), d.start).sum()),
        n_keys=len(d.x),
        training_support=int(d.retain.sum()),
        anchor=PINS["issued_keys"],
        program=file_digest(Path(__file__)),
        scope="Historical development. Upstream fits are fixed. Eight V5 fit scans meet the later copy predicate.",
        allow_promotion=False,
        usage=process(),
    )
    return result


if __name__ == "__main__":
    result = run()
    with (ROOT / "arbiter.json").open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
    for name in ("exact", "v13_C1", "v13_C2", "c3"):
        print(name, result["scores"][name], result["contrasts"]["gate - v32"][name])
    print(result["usage"])
