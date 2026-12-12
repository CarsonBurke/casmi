"""Screen v32 search tails for possible top-25 entrants under the frozen Direct linear rule.

The original 34,615 scores and feature centers stay fixed. Additional rows never
supply writer-specific terms. Candidate selection runs before the external judge.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit

from casmi.chem import morgan_cache, pack_morgan
from casmi.eval.replay import paired, require, roster
from casmi.eval.screen import ANCHOR_SHA, PINS
from casmi.eval.transfer import checked
from casmi.metric import MAX_RANK, TIE_RTOL, grouped_rr
from casmi.usage import process
from scripts.discovery import choice, choice_attribution, choice_inputs, choice_observations
from scripts.posterior.domains import _design
from scripts.posterior.prepare import CANON, INPUTS, SCORE, SPLIT, TEST

ROOT = Path("data/tmp")
SCALE = np.array([4.0, 0.10, 55.0, 0.12, 5.0, 3.0, 4.0])
KNOWN = [0, 4, 5, 6]
LATENT = [1, 2, 3]
PHYSICAL = ["log_L_E", "log_p_ppm", "log_p_iso"]


def subset_limits(logits):
    """Maximum binary-bit sum and best soft Tanimoto over all nonempty fingerprints."""
    x = np.asarray(logits, float)
    require(x.ndim == 2 and np.isfinite(x).all(), "nonfinite bit logits")
    p = np.sort(expit(x.clip(-20, 20)), axis=1)[:, ::-1]
    common = np.cumsum(p, axis=1)
    pop = np.arange(1, p.shape[1] + 1)
    return np.maximum(x, 0).sum(1), (common / (pop + p.sum(1, keepdims=True) - common)).max(1)


def coefficients(fits, fold):
    w = np.array([fits[str(i)]["weights"]["direct"][:16] for i in fold])
    require(np.isfinite(w).all() and w.shape == (len(fold), 16), "invalid Direct parameters")
    return w


def align(ids, d, keys):
    def tape(path, names):
        return pl.read_parquet(checked(ROOT / path, INPUTS[path]), columns=names)

    raw = tape(CANON, ["uid", "metric_key", "mk", "score", "is_alt_precursor_hyp"])
    idx = np.flatnonzero(~d.retain)
    target = pl.DataFrame({"uid": ids.gather(d.owner[idx]), "mk": keys[idx]}).with_row_index("slot")
    reps = (
        raw.filter(is_alt_precursor_hyp=0)
        .join(target, on=["uid", "mk"], how="inner", validate="m:1")
        .sort(["slot", "score", "metric_key"], descending=[False, True, False])
        .unique("slot", keep="first", maintain_order=True)
        .rename({"uid": "query_id"})
    )
    k = ["query_id", "metric_key"]
    drawn = tape(
        f"{SPLIT}/{TEST}/assembled_candidates.parquet",
        k + ["s_ret", "log_p_ppm", "log_p_iso", "is_c3", "formula", "route", "smiles"],
    )
    phys = tape(f"{SCORE}/oof_{TEST}.parquet", k + ["log_L_E"])
    result = (
        reps.join(drawn, on=k, how="left", validate="1:1")
        .join(phys, on=k, how="left", validate="1:1")
        .sort("slot")
    )
    require(np.array_equal(result["score"].to_numpy(), d.base[idx]), "wrong search winner")
    require(np.array_equal(result["mk"].to_numpy(), keys[idx]), "changed tail keys")
    require(np.isfinite(result.select("s_ret", *PHYSICAL).to_numpy()).all(), "missing tail values")
    return result


def max_observations(o, features):
    values = np.where(np.isfinite(features), features, -np.inf)
    out = np.maximum.reduceat(values, o, axis=0)
    require(np.isfinite(out).all(), "missing normalizer")
    return out


def tail_interval(origins, raw, owners, beta, centers, bound):
    """Return fixed Direct terms and inclusive lower/upper residual bounds for every unseen row."""
    require(np.isfinite(raw).all() and np.isfinite(origins).all(), "invalid tail evidence")
    require(not origins[:, 2:6].any(), "tail is search-only")
    fixed = np.sum(origins[:, :2] * beta[owners, :2], axis=1)
    for idx, col in enumerate(KNOWN):
        z = np.arcsinh((raw[:, idx] - centers[owners, col]) / SCALE[col])
        fixed += 0.5 * beta[owners, 6 + col] * z
    # The archived retrieval includes the bit sum with positive slope.
    # Use separate independent intervals when sharper constraints cannot be certified.
    cosine, low, high, tan = bound
    floor = np.column_stack((-cosine, low, np.zeros_like(low)))
    ceiling = np.column_stack((cosine, high, tan))
    gains = beta[:, 7:10] * 0.5
    lo = gains * np.arcsinh((floor - centers[:, LATENT]) / SCALE[LATENT])
    hi = gains * np.arcsinh((ceiling - centers[:, LATENT]) / SCALE[LATENT])
    return fixed, fixed + np.minimum(lo, hi).sum(1)[owners], fixed + np.maximum(lo, hi).sum(1)[owners]


def cutoff(starts, score):
    """Anything below this conservative cutoff loses even with tie tolerance."""

    def nth(z):
        return np.partition(z, -MAX_RANK)[-MAX_RANK] if len(z) >= MAX_RANK else -np.inf

    thresholds = np.array([nth(x) for x in np.split(score, starts[1:])], dtype=float)
    # The lowest key with positive expected RR may itself tie rank 25.
    # Include anything that can tie that key and further dilute its credit.
    for _ in range(2):
        thresholds -= TIE_RTOL / (1 - TIE_RTOL) * np.maximum(1, abs(thresholds))
    return thresholds


@dataclass
class Inputs:
    ids: pl.Series
    keys: np.ndarray
    d: object
    tab: pl.DataFrame
    menu: object
    tail: pl.DataFrame
    direct: np.ndarray
    centers: np.ndarray
    enc: dict
    indices: np.ndarray
    bounds: tuple
    fits: dict
    folds: np.ndarray


def inputs():
    ids, d, keys, tab, _ = choice_inputs.inputs()
    receipt = json.loads(checked(choice.base.ROOT / "choice.json", choice_attribution.PRIMARY).read_bytes())
    for mod, item in zip(
        (choice.choice_model, choice_inputs, choice_observations), receipt["sources"], strict=True
    ):
        checked(Path(mod.__file__), item["sha256"])
    with np.load(checked(choice_observations.TARGET, choice.OBSERVED)) as archive:
        observed = dict(archive)
    require(
        observed["slots"].item() == choice_observations.slot_hash(tab["uid"], keys[d.retain]), "bad slots"
    )
    menu = choice.choice_model.menus(d, tab.select("log_p_ppm", "log_p_iso", "log_L_E").to_numpy(), observed)
    direct = observed["direct"][:, :4].astype(float)
    centers = max_observations(menu.start, np.column_stack((direct, tab.select(PHYSICAL).to_numpy())))
    tail = align(ids, d, keys)
    path = ROOT / "v32_full_slates_20261211/spec2fp_query_cache_1012q.npz"
    with np.load(checked(path, choice_observations.ENC)) as archive:
        enc = dict(archive)
    mapping = {int(k): i for i, k in enumerate(enc["mol_ids"])}
    idx = np.array([mapping[int(uid.split(":")[1])] for uid in ids])
    # Add float32 roundoff room to cover the cached dot products. No learned cutoff.
    x = enc["z_rank"][idx]
    best, tan = subset_limits(x)
    worst = np.minimum(x.astype(float), 0).sum(1)
    eps = 2 * x.shape[1] * np.finfo(np.float32).eps
    cosine = np.linalg.norm(enc["z_spec"][idx], axis=1).astype(float)
    bounds = (cosine + eps, worst * (1 + eps), best * (1 + eps), tan + eps)
    search = np.isfinite(d.base[d.retain])
    require(
        np.allclose(direct[search, 0], tab["s_ret"].to_numpy()[search], atol=3e-5, rtol=0), "inverse drift"
    )
    meta = json.loads(checked(ROOT / f"{SPLIT}/{TEST}/panel_meta.json", PINS["panel_meta"]).read_bytes())
    folds = np.array([meta["uid_to_fold"][u] for u in ids])
    return Inputs(
        ids, keys, d, tab, menu, tail, direct, centers, enc, idx, bounds, receipt["full"]["fits"], folds
    )


def screen(data, axis, splits):
    menu, d = data.menu, data.d
    score = choice_attribution.reconstruct(menu, splits, data.fits[axis], "direct")
    weights = coefficients(data.fits[axis], splits)
    ix = np.flatnonzero(~d.retain)
    q = d.owner[ix]
    fixed, low, high = tail_interval(
        d.x[ix, :6], data.tail.select("s_ret", *PHYSICAL).to_numpy(), q, weights, data.centers, data.bounds
    )
    # Verify that the same expressions enclose all already scored exclusive rows.
    exclusive = ~np.isfinite(d.writer[d.retain])
    vals = np.column_stack((data.direct[:, 0], data.tab.select(PHYSICAL).to_numpy()))
    old_fixed, old_low, old_high = tail_interval(
        menu.x["direct"][exclusive, :6],
        vals[exclusive],
        menu.owner[exclusive],
        weights,
        data.centers,
        data.bounds,
    )
    fb = np.isfinite(menu.fallback)
    validate = ~fb[exclusive]
    actual = score[exclusive][validate]
    require(np.all((old_low[validate] <= actual) & (actual <= old_high[validate])), "invalid score bound")
    fitted = menu.x["direct"][exclusive, 7:10] * weights[menu.owner[exclusive], 7:10]
    reconstructed = old_fixed + fitted.sum(axis=1)
    require(np.allclose(reconstructed[validate], actual, rtol=0, atol=1e-12), "feature order changed")
    low = np.where(fb[menu.start[q]], d.base[ix], low)
    high = np.where(fb[menu.start[q]], d.base[ix], high)
    may_enter = high >= cutoff(menu.start, score)[q]
    return dict(score=score, fixed=fixed, low=low, high=high, possible=may_enter, weights=weights)


def sharp_upper(sret, logits, center, beta, tau, coefficient):
    """Maximize all three remaining terms together over every possible nonempty bit set.

    Given sret, the three contributions increase with predicted bit sum and
    matched probability. The top L logits maximize both at every popcount L.
    Beyond both the best soft overlap and best bit sum all other L are dominated.
    """
    require(tau > 0 and coefficient > 0, "encoder slopes")
    require(beta[0] <= 0 and min(beta[1:]) >= 0, "nonmonotone coefficients")
    x = np.sort(np.asarray(logits, float))[::-1]
    bits = x.cumsum()
    p = expit(x.clip(-20, 20))
    hits = p.cumsum()
    soft = hits / (np.arange(1, len(x) + 1) + p.sum() - hits)
    stop = 1 + max(np.argmax(soft), np.argmax(bits))
    values = 0.5 * beta[1] * np.arcsinh((bits[:stop] - center[1]) / SCALE[2])
    values += 0.5 * beta[2] * np.arcsinh((soft[:stop] - center[2]) / SCALE[3])
    cosine = (sret[:, None] - coefficient * bits[None, :stop]) / tau
    bound = values + 0.5 * beta[0] * np.arcsinh((cosine - center[0]) / SCALE[1])
    # Sum and sorted-sum can differ by the order of arithmetic in float64.
    return bound.max(1) + 1e-10


def inverse_evidence(sret, fp, logits, tau, coefficient):
    """Compute the two sufficient statistics on sparse active bits, without a learned model call."""
    row, bit = np.nonzero(np.unpackbits(fp, axis=1, bitorder="big"))
    n = len(sret)
    pop = np.bincount(row, minlength=n)
    require(n == len(fp) and (pop > 0).all(), "empty fingerprint")
    x = np.asarray(logits, float)
    p = expit(x.clip(-20, 20))
    bits = np.bincount(row, weights=x[bit], minlength=n)
    overlap = np.bincount(row, weights=p[bit], minlength=n)
    return np.column_stack(((sret - coefficient * bits) / tau, bits, overlap / (pop + p.sum() - overlap)))


def owner_groups(owners):
    for group in np.split(np.arange(len(owners)), np.flatnonzero(np.diff(owners)) + 1):
        if len(group):
            yield owners[group[0]], group


def sharp_screen(data, rec):
    d, enc = data.d, data.enc
    ix = np.flatnonzero(~d.retain)
    q = d.owner[ix]
    upper = rec["fixed"].copy()
    sr = data.tail["s_ret"].to_numpy()
    for i, g in owner_groups(q):
        upper[g] += sharp_upper(
            sr[g],
            enc["z_rank"][data.indices[i]],
            data.centers[i, LATENT],
            rec["weights"][i, 7:10],
            enc["tau_joint"][0],
            enc["nb_coeff"][0],
        )
    fb = np.isfinite(data.menu.fallback[data.menu.start[q]])
    upper = np.where(fb, d.base[ix], upper)
    rec["upper"] = upper
    rec["active"] = upper >= cutoff(data.menu.start, rec["score"])[q]
    require(np.isfinite(upper).all(), "invalid screen")


def tail_fingerprints(names):
    fp = np.zeros((len(names), 256), dtype=np.uint8)
    archive = checked(ROOT / "v32_full_run_20261211/fp_cache_eval_1012_v13cond.npz", choice_observations.FP)
    with np.load(archive, allow_pickle=True) as a:
        index = pl.DataFrame(dict(smiles=a["smiles"].tolist())).with_row_index("fp")
        rows = names.to_frame().join(index, on="smiles", how="left", maintain_order="left", validate="m:1")
        take = rows["fp"].cast(pl.Int64).fill_null(-1).to_numpy()
        ok = take >= 0
        fp[ok] = a["fp_u8"][take[ok]]
    extra = names.filter(pl.Series(~ok))
    cache = morgan_cache()
    fresh = len(extra.unique()) - len(cache.found(extra))
    if len(extra):
        mapped = cache.rows(extra, workers=1)
        ind, _, offsets = cache.arrays()
        fp[~ok] = pack_morgan(ind, offsets, mapped).view(np.uint8)
    return fp, dict(rows=len(names), phase1=int(ok.sum()), extra=len(extra), new=fresh)


def issued(data, records):
    for rec in records.values():
        sharp_screen(data, rec)
    chosen = np.logical_or.reduce([r["active"] for r in records.values()])
    ix = np.flatnonzero(~data.d.retain)
    q = data.d.owner[ix]
    sub = np.flatnonzero(chosen)
    fp, stats = tail_fingerprints(data.tail["smiles"].gather(sub))
    scores = data.tail["s_ret"].to_numpy()
    inv = np.empty((len(fp), 3))
    enc = data.enc
    for i, g in owner_groups(q[sub]):
        inv[g] = inverse_evidence(
            scores[sub[g]], fp[g], enc["z_rank"][data.indices[i]], enc["tau_joint"][0], enc["nb_coeff"][0]
        )
    require(np.isfinite(inv).all(), "missing direct evidence")
    z = 0.5 * np.arcsinh((inv - data.centers[q[sub]][:, LATENT]) / SCALE[LATENT])
    for rec in records.values():
        score = rec["fixed"][sub] + np.sum(z * rec["weights"][q[sub], 7:10], axis=1)
        fb = np.isfinite(data.menu.fallback[data.menu.start[q[sub]]])
        score[fb] = data.d.base[ix[sub[fb]]]
        require((score <= rec["upper"][sub]).all(), "upper bound violated")
        rec["extension"] = np.full(len(ix), np.nan)
        rec["extension"][sub] = score
    old = np.isfinite(data.d.base[data.d.retain]) & ~np.isfinite(data.d.writer[data.d.retain])
    cos = (data.tab["s_ret"].to_numpy()[old] - enc["nb_coeff"][0] * data.direct[old, 2]) / enc["tau_joint"][0]
    stats["anchor_cosine_max_error"] = float(np.max(abs(cos - data.direct[old, 1])))
    require(stats["anchor_cosine_max_error"] < 1e-6, "encoder disagreement")
    stats["max_new_cosine"] = float(abs(inv[:, 0]).max(initial=0))
    require(stats["max_new_cosine"] <= 1.00001, "invalid reconstructed cosine")
    return stats


def rank_candidates(owner, values):
    """Minimum rank including all exact ties."""
    require(np.isfinite(values).all(), "nonfinite nominations")
    if not len(owner):
        return np.empty(0, int)
    order = np.lexsort((-values, owner))
    ordered = owner[order]
    pos = np.arange(len(order))
    first = np.maximum.accumulate(np.where(np.r_[True, np.diff(ordered) != 0], pos, 0))
    new = np.r_[True, (np.diff(ordered) != 0) | (np.diff(values[order]) != 0)]
    ranks = np.empty(len(order), int)
    ranks[order] = 1 + np.maximum.accumulate(np.where(new, pos, 0)) - first
    return ranks


def grade(data, rec, target, weights):
    d = data.d
    owners = d.owner[~d.retain]
    truth = target[~d.retain]
    lost = owners[truth]
    offer = np.full(len(target), np.nan)
    offer[d.retain] = rec["score"]

    def score(extra):
        offer[~d.retain] = extra
        return np.nan_to_num(grouped_rr(d.start, target, offer), nan=0)

    base = score(np.nan)
    upper = score(np.where(truth, rec["upper"], np.nan))
    require((upper >= base).all(), "negative upper bound")
    actual = rec["extension"]
    srank = rank_candidates(owners, d.base[~d.retain])
    brank = rank_candidates(owners, rec["upper"])
    policies = {"full": np.ones(len(owners), bool)}
    for route, ranks in [("search", srank), ("bound", brank)]:
        for k in (8, 32, 128):
            policies[f"{route}{k}"] = ranks <= k
    rr = {"baseline": base, "oracle": upper}
    results = {}
    threshold = cutoff(data.menu.start, rec["score"])[owners]
    for label, choices in policies.items():
        picked = rec["active"] & choices
        require(np.isfinite(actual[picked]).all(), "absent tail scores")
        new = score(np.where(picked, actual, np.nan))
        require((new <= upper + 1e-12).all(), "lost upper bound")
        rr[label] = new
        results[label] = dict(
            budget=int(choices.sum()),
            evaluated=int(picked.sum()),
            can_enter=int((picked & (actual >= threshold)).sum()),
            exposed_truths=int(choices[truth].sum()),
            possible_truths=int(picked[truth].sum()),
            reached_top25=int((new[lost] > 0).sum()),
            wins=int((new > base).sum()),
            losses=int((new < base).sum()),
            gain=float(weights @ np.maximum(0, new - base)),
            cost=float(weights @ np.maximum(0, base - new)),
        )
    details = dict(
        search_depth=srank[truth].tolist(),
        bound_depth=brank[truth].tolist(),
        best_rr=upper[lost].tolist(),
        extension_rr=rr["full"][lost].tolist(),
        upper_gap=(rec["upper"] - threshold)[truth].tolist(),
    )
    return rr, results, details


def run():
    data = inputs()
    panel, masks = roster(choice.base.DATA)
    frame, qids = _design(choice.base.DATA, panel, masks)
    subset = masks["v13_C1C2"] | masks["c3"]
    require(data.ids.equals(panel.filter(pl.Series(subset))["uid"]), "issue roster changed")
    libs = frame[qids]["library"].to_numpy()
    records = dict(panel=screen(data, "panel", data.folds), libraries=screen(data, "libraries", libs))
    coverage = issued(data, records)
    print(coverage, process(), flush=True)
    parent = checked(ROOT / "reach_vs_order_20261211/per_query.parquet", ANCHOR_SHA)
    source = pl.read_parquet(
        parent, columns=["uid", "truth_key", "raw_ppm", "pool", "rr_ship_raw", "rr_ship_oracle"]
    ).sort("uid")
    require(
        panel["uid"].equals(source["uid"]) and panel["truth_key"].equals(source["truth_key"]),
        "population mismatch",
    )
    population = source.filter(pl.Series(subset))
    targets = data.keys == population["truth_key"].to_numpy()[data.d.owner]
    tail = targets[~data.d.retain]
    omitted = data.d.owner[~data.d.retain][tail]
    cells = {k: v[subset] for k, v in masks.items()}
    member = cells["v13_C1C2"]
    require((len(omitted), member[omitted].sum()) == (24, 20), "wrong loss projection")
    weights = np.where(member, 0.85 / member.sum(), 0.15 / (~member).sum())
    cells.update(
        np97=(population["pool"].to_numpy() == "np") & ~member,
        e180_masked=(population["pool"].to_numpy() == "e180") & ~member,
    )
    rr, stats, details = {}, {}, {}
    for k, rec in records.items():
        scores, policies, info = grade(data, rec, targets, weights)
        rr.update({f"{k}_{a}": s for a, s in scores.items()})
        stats[k] = policies
        details[k] = info
    contrasts = [(a, a.split("_")[0] + "_baseline") for a in rr if not a.endswith("_baseline")]
    report = paired(frame[qids]["family"].to_numpy(), cells, rr, contrasts, draws=8192)
    for k, reference in [("panel", 0.7872088699190891), ("libraries", 0.778124568496229)]:
        require(abs(report["scores"]["exact"][k + "_baseline"] - reference) < 1e-10, "control drift")
    lost = (
        data.tail.filter(pl.Series(tail))
        .select("query_id", "mk", "is_c3", "route", "formula")
        .hstack(population[omitted].select("pool", "raw_ppm", "rr_ship_raw", "rr_ship_oracle"))
    )
    for k, detailed in details.items():
        lost = lost.hstack(pl.DataFrame({k + "_" + field: arr for field, arr in detailed.items()}))
    lost = lost.with_columns(member=pl.Series(member[omitted]))
    root = ROOT / "shortlist_20261211"
    root.mkdir(exist_ok=True)
    report.update(
        scope="Adaptive diagnostic. Historical fitted controls. No model selection or production claim.",
        allow_promotion=False,
        policies=stats,
        coverage=coverage,
        choice=choice_attribution.PRIMARY,
        anchors=ANCHOR_SHA,
        observations=choice.OBSERVED,
        usage=process(),
    )
    with (root / "report.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    lost.write_parquet(root / "omitted.parquet")
    print(report["scores"]["exact"], stats, report["usage"])


if __name__ == "__main__":
    run()
