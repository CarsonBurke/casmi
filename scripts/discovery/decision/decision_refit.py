"""Change only the generated versus member ordering on the archived W1 release.

No fitted SlotFill, Arm1, Arm2 or historical final scores are consumed.
The fixed proposal set and the Stage-A release still include the old writer.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import process
from scripts.discovery.historical_exposure_stats import ROOT, SHA
from scripts.discovery.incumbent_terms import CONTROL
from scripts.discovery.incumbent_transfer import LANES, SLATES, SLOTS

SLATE = Path("data/tmp/reach_vs_order_20261211/v13_slates.parquet")
DEST = Path("data/tmp/decision_refit_20261211")
K = 25
READS = ("f0", "a", "q", "pmi", "s2")
FEATURES = ("rank_advantage", "written", *READS, *(f"{r}_available" for r in READS))
ARMS = ("release", "equal", "pooled", "held")
COMPARISONS = (("pooled", "held"), ("held", "release"), ("held", "equal"))
RIDGE = 0.02


def archive_inputs(qids):
    """Project the unpriced offer set and join only pre-calibration evidence."""
    ids = pl.Series(qids, dtype=pl.Int64).implode()
    join = ["qid", "lane", "ik14", "member", "written"]
    source = (
        pl.scan_parquet(checked(SLATE, SLATES))
        .filter((pl.col("variant") == "ship_raw") & pl.col("qid").is_in(ids))
        .select(*join, "mk")
        .collect()
    )
    parts = []
    pins = {str(SLATE): SLATES, str(ROOT / "ledger.parquet"): SHA}
    for lane, (sa, sb) in enumerate(zip(LANES, CONTROL, strict=True)):
        a = SLOTS / f"lane{lane}-v7fix_oof-actual/slot_fill.parquet"
        b = SLOTS.parents[2] / f"control-lane-{lane}.parquet"
        pins[str(a)] = sa
        pins[str(b)] = sb
        slots = (
            pl.scan_parquet(checked(a, sa))
            .filter(pl.col("qid").is_in(ids))
            .with_columns(lane=pl.lit(lane, pl.Int8))
            .select(*join, "release", "f0", "a", "q", "prior")
            .collect()
        )
        original = (
            pl.scan_parquet(checked(b, sb))
            .filter(pl.col("qid").is_in(ids))
            .select("qid", "ik14", s2="stage2_score")
            .collect()
        )
        parts.append(slots.join(original, on=["qid", "ik14"], how="left", validate="1:1"))
    rows = source.join(pl.concat(parts), on=join, how="left", validate="1:1")
    require(
        rows.height == source.height
        and rows["release"].null_count() == 0
        and rows.filter(~pl.col("written"))["s2"].null_count() == 0,
        "missing Stage-A evidence",
    )
    return rows, pins


@dataclass(frozen=True)
class Heads:
    keys: np.ndarray
    generated: np.ndarray
    rank: np.ndarray
    offset: np.ndarray
    mixed: np.ndarray
    design: np.ndarray

    def targets(self, truth):
        """Training labels exist only for two-sided decisions with a reachable answer."""
        require(len(truth) == len(self.offset) and all(k and len(k) == 14 for k in truth), "bad truth keys")
        hit = self.keys == np.asarray(truth, dtype="S14")[:, None]
        require((hit.sum(axis=1) <= 1).all(), "duplicate judged key")
        return (hit & self.generated).any(axis=1), self.mixed & hit.any(axis=1)

    def issue(self, correction):
        """Stable ties preserve release order. No labels enter ordering."""
        require(correction.shape == self.offset.shape and np.isfinite(correction).all(), "bad correction")
        score = -np.log(self.rank) + correction[:, None] * self.generated
        order = np.argsort(-score, axis=1, kind="stable")[:, :K]
        return np.take_along_axis(self.keys, order, axis=1)


def build_heads(qids, source):
    """One canonical key in at most one source. Preserve even owners with no surviving rows."""
    index = pl.DataFrame({"qid": qids}).with_row_index("i")
    require(
        len(qids) == index["qid"].n_unique()
        and not any(source.select("qid", "written", "member", "ik14", "release").null_count().row(0))
        and source["release"].is_finite().all(),
        "invalid raw-window offers",
    )
    ordered = (
        source.join(index, on="qid", how="left", validate="m:1")
        .with_columns(h=pl.col("written") | ~pl.col("member"), pmi=pl.col("q") - pl.col("prior"))
        .sort(["i", "release", "ik14"], descending=[False, True, False])
    )
    require(not ordered["i"].null_count(), "foreign query ID")
    resolved = ordered.filter(pl.col("mk").is_not_null() & (pl.col("mk") != ""))
    require((resolved["mk"].str.len_bytes() == 14).all(), "invalid canonical key")
    unique = resolved.unique(["i", "mk"], maintain_order=True, keep="first").with_columns(
        rank=pl.int_range(1, pl.len() + 1).over("i"), local=pl.int_range(1, pl.len() + 1).over("i", "h")
    )
    heads = unique.filter(pl.col("local") <= K)
    n = len(qids)
    keys = np.zeros((n, 2 * K), dtype="S14")
    generated = np.zeros_like(keys, dtype=bool)
    rank = np.full(keys.shape, np.inf)
    i = heads["i"].to_numpy()
    j = heads.select(pl.int_range(0, pl.len()).over("i")).to_series().to_numpy()
    keys[i, j] = heads["mk"].to_numpy().astype("S14")
    rank[i, j] = heads["rank"].to_numpy()
    generated[i, j] = heads["h"].to_numpy()
    leaders = heads.filter(pl.col("local") == 1)
    rows = leaders["i"].to_numpy()
    h = leaders["h"].to_numpy().astype(np.int64)
    evidence = np.full((n, 2, len(READS)), np.nan)
    evidence[rows, h] = leaders.select(READS).to_numpy()
    written = np.zeros(n)
    written[rows[h == 1]] = leaders["written"].to_numpy()[h == 1]
    mass = np.column_stack([(1 / rank * (generated == kind)).sum(1) for kind in (False, True)])
    mixed = (mass > 0).all(1)
    offset = np.zeros(n)
    offset[mixed] = np.log(mass[mixed, 1] / mass[mixed, 0])
    advance = np.zeros(n)
    for kind, sign in ((False, 1), (True, -1)):
        top = np.where(generated == kind, rank, np.inf).min(1)
        advance[mixed] += sign * np.log(top[mixed])
    available = np.isfinite(evidence).all(1)
    diff = np.subtract(
        evidence[:, 1], evidence[:, 0], out=np.zeros_like(available, dtype=float), where=available
    )
    design = np.column_stack([advance, written, diff, available])
    require(design.shape == (n, len(FEATURES)) and np.isfinite(design).all(), "invalid source features")
    counts = {
        "offers": len(source),
        "unkeyed": len(source) - len(resolved),
        "duplicate": len(resolved) - len(unique),
        "cross_source_aliases": int(
            (resolved.group_by("i", "mk").agg(pl.col("h").n_unique())["h"] > 1).sum()
        ),
        "within_source_tail": len(unique) - len(heads),
        "empty": int((mass.sum(1) == 0).sum()),
        "two_sided": int(mixed.sum()),
    }
    return Heads(keys, generated, rank, offset, mixed, design), counts


def fit(x, base, y):
    """Regularized Bernoulli likelihood with a known release log odds offset.

    Standardization and all sufficient statistics are local to the training rows.
    Return coefficients in the original feature units so a replay needs no fit data.
    """
    require(set(np.unique(y)) == {0, 1} and x.shape[0] == len(base) == len(y), "training needs two sources")
    center = x.mean(0)
    scale = x.std(0)
    scale = np.where(scale > 1e-10, scale, 1.0)
    design = np.column_stack([np.ones(len(y)), (x - center) / scale])
    penalty = np.r_[0.0, np.full(x.shape[1], RIDGE)]
    beta = np.zeros(design.shape[1])

    def loss(b):
        z = base + design @ b
        return np.mean(np.logaddexp(0, z) - y * z) + 0.5 * np.dot(b * penalty, b)

    for _ in range(40):
        p = expit(base + design @ beta)
        g = design.T @ (p - y) / len(y) + penalty * beta
        if np.max(np.abs(g)) < 1e-8:
            raw = beta[1:] / scale
            return np.r_[beta[0] - center @ raw, raw]
        hessian = design.T @ ((p * (1 - p))[:, None] * design) / len(y) + np.diag(penalty)
        step = np.linalg.solve(hessian, g)
        old = loss(beta)
        for half in range(24):
            proposed = beta - step / (2**half)
            if loss(proposed) <= old + 1e-14:
                beta = proposed
                break
        else:
            raise RuntimeError("nondecreasing decision loss")
    raise RuntimeError("failed source fit")


def crossfit(x, offset, y, eligible, families, qids):
    """Predict each question once, excluding its complete merged family before fitting."""
    n = len(x)
    require(
        all(z.shape == (n,) for z in (offset, y, eligible, families, qids))
        and len(np.unique(qids)) == n
        and eligible.dtype == bool,
        "different fold rosters",
    )
    design = np.column_stack([np.ones(n), x])
    log = {}

    def estimate(label, train, test):
        b = fit(x[train], offset[train], y[train])
        log[label] = {
            "train": int(train.sum()),
            "generated": int(y[train].sum()),
            "training_qids_sha256": hashlib.sha256(np.sort(qids[train]).astype("<i8").tobytes()).hexdigest(),
            "coefficients": b.tolist(),
        }
        return design[test] @ b

    pooled = estimate("pooled", eligible, np.ones(n, bool))
    held = np.full(n, np.nan)
    for family in np.unique(families):
        test = families == family
        train = eligible & ~test
        require(not np.any(families[train] == family), "family in training")
        held[test] = estimate(str(family), train, test)
    require(np.isfinite(held).all(), "incomplete held predictions")
    return {"release": np.zeros(n), "equal": -offset, "pooled": pooled, "held": held}, log


def summarize(families, cells, rr, nll, eligible, draws=8192):
    """Use a shared merged-family bootstrap across arms, endpoints and populations."""
    unique, inverse = np.unique(families, return_inverse=True)
    n = len(unique)
    count = np.random.default_rng(20261211).multinomial(n, np.full(n, 1 / n), size=draws).astype(float)
    result = {}
    for endpoint, values, active in (("rr25", rr, np.ones(len(families), bool)), ("nll", nll, eligible)):
        scores = {}
        stats = {}
        for name, mask in cells.items():
            ids = mask & active
            totals = np.zeros((n, len(ARMS) + 1))
            np.add.at(totals, inverse[ids], np.column_stack([np.ones(ids.sum()), values[ids]]))
            samples = np.vstack([totals.sum(0), count @ totals])
            scores[name] = np.divide(
                samples[:, 1:],
                samples[:, :1],
                where=samples[:, :1] > 0,
                out=np.full_like(samples[:, 1:], np.nan),
            )
            stats[name] = {"owners": int(ids.sum()), "families": int(len(np.unique(families[ids])))}
        if endpoint == "rr25":
            scores["exact"] = 0.85 * scores["members"] + 0.15 * scores["masked"]
            stats["exact"] = {"owners": len(families), "families": n}
        for name, means in scores.items():
            empty = ~np.isfinite(means).all(1)
            require(not empty[0], f"missing {endpoint}/{name} support")
            contrasts = {}
            for a, b in COMPARISONS:
                delta = means[:, ARMS.index(a)] - means[:, ARMS.index(b)]
                contrasts[f"{a}-{b}"] = {
                    "delta": float(delta[0]),
                    "ci": np.quantile(delta[1:], [0.025, 0.975]).tolist() if not empty.any() else None,
                }
            stats[name].update(
                point=dict(zip(ARMS, means[0].tolist(), strict=True)),
                empty_replicates=int(empty.sum()),
                contrasts=contrasts,
            )
        result[endpoint] = stats
    return result


def main():
    population = pl.read_parquet(
        checked(ROOT / "ledger.parquet", SHA),
        columns=["uid", "qid", "merged_family", "masked_c3", "pool", "truth_key"],
    )
    qids = population["qid"].to_numpy()
    families = population["merged_family"].to_numpy()
    masked = population["masked_c3"].to_numpy()
    pool = population["pool"].to_numpy()
    cells = {
        "members": ~masked,
        "masked": masked,
        "NP97": masked & (pool == "np"),
        "Enveda141": masked & (pool == "e180"),
    }
    require(
        tuple(int(c.sum()) for c in cells.values()) == (607, 238, 97, 141)
        and len(np.unique(families)) == 581,
        "different historical population",
    )
    source, pins = archive_inputs(qids)
    heads, counts = build_heads(qids, source)
    truth = population["truth_key"].to_numpy()
    labels, eligible = heads.targets(truth)
    shifts, fits = crossfit(heads.design, heads.offset, labels, eligible, families, qids)
    rr, nll = [], []
    for arm in ARMS:
        fixed = np.where(heads.mixed, shifts[arm], 0.0)
        top = heads.issue(fixed)
        rr.append((top == truth.astype("S14")[:, None]) @ (1 / np.arange(1, K + 1)))
        z = heads.offset + fixed
        nll.append(np.logaddexp(0, z) - labels * z)
    report = summarize(families, cells, np.column_stack(rr), np.column_stack(nll), eligible)
    out = population.select("uid", "qid", "merged_family", "masked_c3", "pool").with_columns(
        eligible=eligible,
        target=pl.Series(labels).set(pl.Series(~eligible), None),
        initial_odds=heads.offset,
        **{f"rr_{name}": val for name, val in zip(ARMS, rr, strict=True)},
        **{f"shift_{name}": np.where(heads.mixed, val, 0.0) for name, val in shifts.items()},
    )
    DEST.mkdir(exist_ok=True, parents=True)
    path = DEST / "audit.parquet"
    out.write_parquet(path)
    report.update(
        inputs=pins,
        counts=counts,
        selection_eligible=False,
        scope="Only the interleaving correction is held. Historical candidate and reader exposures remain.",
        features=["intercept", *FEATURES],
        ridge=RIDGE,
        fit_log=fits,
        usage=process(),
        audit_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    (DEST / "report.json").write_text(json.dumps(report, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("inputs", "fit_log")}, allow_nan=False))


if __name__ == "__main__":
    main()
