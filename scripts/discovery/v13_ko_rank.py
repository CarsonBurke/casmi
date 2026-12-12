"""Where the shipped two-Forward ranker drops information. Frozen, exposed panels only."""

from __future__ import annotations

import argparse
import gc
import json
from collections import Counter
from dataclasses import replace

import numpy as np
import polars as pl

from casmi import usage
from casmi.eval.replay import require
from scripts.discovery.v13_ko_rank_inputs import N, load, readers, without_f5
from scripts.kaggle.v13_replay import TREECROSS, score_by_owner

ENGINES = ("e2e_score", "e2e_v2_score", "tc_rag", "tc_v3_norag", "fwd45_eff", "fwd6_eff")
EPS = 1e-10


def possible_scalar(intercept, residual):
    """Can row 0 weakly outrank every rival for any shared nonnegative multiplier?"""
    need = intercept[1:] - intercept[0] - EPS
    gain = residual[0] - residual[1:]
    if np.any((gain == 0) & (need > 0)):
        return False
    up, down = gain > 0, gain < 0
    lo = np.max(need[up] / gain[up], initial=0.0)
    hi = np.min(need[down] / gain[down], initial=np.inf)
    return lo <= hi


def ruled_out(intercept, covered, n, weight):
    """Sufficient impossibility even with arbitrary new evidence on the same rows.

    n is the number of finite listed rows in the formula (including nonmembers).
    Before clipping a vector of sample z scores has norm sqrt(n-1) and zero
    sum. The pair contrast has norm sqrt(2), an individual contrast to an
    uncovered neutral row has norm sqrt(1-1/n) after centering.
    """
    magnitude = min(4.0, (n - 1) / np.sqrt(n)) if n else 0.0
    pair = min(8.0, np.sqrt(2 * max(0, n - 1)))
    diff = np.where(covered[0] & covered[1:], pair, (covered[0] | covered[1:]) * magnitude)
    return np.any(intercept[1:] - intercept[0] > weight * diff + EPS)


def strict_wins(values, truth):
    """Per-engine strict wins with an observed truth and at least one observed rival."""
    a = np.max(np.where(np.isfinite(values[truth]), values[truth], -np.inf), axis=0, initial=-np.inf)
    b = np.max(np.where(np.isfinite(values[~truth]), values[~truth], -np.inf), axis=0, initial=-np.inf)
    eligible = np.isfinite(a) & np.isfinite(b)
    return eligible, eligible & (a > b + EPS)


def source_rr(truth, keys):
    """Rows in descending final order for one source, keeping the first issued alias."""
    hit = np.flatnonzero(truth)
    if len(hit) == 0:
        return 0.0
    n = len(set(keys[: hit[0]]))
    return 1.0 / (n + 1) if n < 25 else 0.0


def tie_counts(slots, mod, final):
    """Test the strict-position assumption behind the member bounds."""
    members = (
        slots.select("qid", "formula", "release", "member", "written")
        .with_columns(mod["__u_member"])
        .filter(pl.col("member") & ~pl.col("written"))
    )
    win = (
        slots.select("qid")
        .with_columns(pl.Series("s", final))
        .sort(["qid", "s"], descending=[False, True])
        .group_by("qid")
        .agg(
            head=pl.col("s").head(2).n_unique() == 1,
            cutoff=(pl.len() > 25) & (pl.col("s").slice(24, 2).n_unique() == 1),
        )
    )
    return dict(
        duplicate_member_positions=int(members.select("qid", "release").is_duplicated().sum()),
        within_utility_ties=int(members.select("qid", "formula", "__u_member").is_duplicated().sum()),
        tied_heads=int(win["head"].sum()),
        tied_cutoffs=int(win["cutoff"].sum()),
    )


def summary(arm, slots, mod, hyp_score, no_hyp, design, engines, final, judge):
    member = (slots["member"] & ~slots["written"]).to_numpy()
    written = slots["written"].to_numpy()
    keys, raw = (judge.keys[c].to_numpy() for c in ("key", "ik14"))
    owner = np.searchsorted(judge.targets["qid"].to_numpy(), slots["qid"].to_numpy())
    truth = judge.targets["truth_key"].to_numpy()[owner] == keys
    formula = slots["formula"].to_numpy()
    q_physics = mod["__p_phys_q"].to_numpy()
    member_u = mod["__u_member"].to_numpy()
    release = slots["release"].to_numpy()
    x = np.full(len(slots), np.nan)
    x[~written] = design["p_phys"]
    residual = np.zeros(len(slots))
    residual[~written] = design["resid_phys"]
    intercept = member_u - arm.w_phys * residual
    cov = np.isfinite(x)
    stats = (
        slots.select("qid", "formula")
        .with_columns(pl.Series("count", cov.astype(np.int32)), pl.Series("r", np.abs(residual)))
        .group_by("qid", "formula")
        .agg(pl.sum("count"), pl.max("r"))
        .filter(pl.col("count") > 0)
    )
    counts = Counter(
        slots=len(slots),
        writes=int(written.sum()),
        members=int(member.sum()),
        listed_hyp=int((~member & ~written).sum()),
        covered=int(cov.sum()),
        hyp_covered=int((~member & cov).sum()),
        groups=len(stats),
        single_observation=int((stats["count"] == 1).sum()),
        two_observations=int((stats["count"] == 2).sum()),
        zero_signal=int((stats["r"] < EPS).sum()),
        neutral_covered=int((cov & (np.abs(residual) < EPS)).sum()),
        writer_evidence=int((written & np.isfinite(q_physics)).sum()),
        hyp_physics_moves=int((np.abs(hyp_score - no_hyp) > EPS).sum()),
    )
    matrix = np.column_stack((engines, q_physics))
    support = np.zeros((2, matrix.shape[1]), int)
    wins = np.zeros_like(support)
    losses = Counter()
    engine_losses = Counter()
    source_bound = []
    mass = []
    order = np.lexsort((raw, -final, owner))
    for ix in np.split(order, np.flatnonzero(np.diff(owner[order])) + 1):
        m, h = ix[member[ix]], ix[~member[ix]]
        correct = truth[ix[0]]
        counts["aliases"] += int(len(set(keys[ix])) < len(ix))
        counts["multi_truth"] += int(truth[ix].sum() > 1)
        counts["member_truth"] += int(truth[m].any())
        counts["hyp_truth"] += int(truth[h].any())
        counts["written_truth"] += int((truth[h] & written[h]).any())
        counts["hyp_wins"] += int(not member[ix[0]])
        mass.append(np.exp(final[ix]).sum())
        bound = max(source_rr(truth[a], keys[a]) for a in (m, h))
        source_bound.append(bound)
        if m.size:
            counts["formula_slot_changed"] += int(release[m].max() != mod["release"][int(m[0])])
        local = matrix[ix]
        jointly = np.isfinite(local).all(axis=1)
        for j, keep in enumerate((np.ones(len(ix), bool), jointly)):
            measured, top = strict_wins(local[keep], truth[ix[keep]])
            support[j] += measured
            wins[j] += top
            if top[:-1].any():
                counts[f"any_{j}"] += 1
                counts[f"any_blend_{j}"] += int(top[-1])
                counts[f"any_final_{j}"] += int(correct)
                counts[f"blend_or_final_{j}"] += int(top[-1] or correct)
        any_reader = strict_wins(local, truth[ix])[1][:-1].any()
        if correct:
            counts["correct"] += 1
            continue
        if not truth[ix].any():
            why = "absent"
        elif bound == 1.0:
            why = "source"
        elif truth[m].any() and truth[h].any():
            why = "both"
        elif truth[h].any():
            why = "hyp"
            # A listed hypothesis gets at most ±3.5 times its fitted coefficient.
            radius = 3.5 * arm.hyp_phys_weight * np.isfinite(q_physics[h])
            if (no_hyp[h] + radius)[truth[h]].max() < (no_hyp[h] - radius)[~truth[h]].max() - EPS:
                counts["hyp_bound"] += 1
        else:
            peers = m[formula[m] == formula[m[0]]]
            if not truth[peers].any():
                why = "formula"
            else:
                why = "within"
                possible = replacement = False
                n = int(cov[ix[formula[ix] == formula[m[0]]]].sum())
                for candidate in peers[truth[peers]]:
                    idx = np.r_[candidate, peers[~truth[peers]]]
                    possible |= possible_scalar(intercept[idx], residual[idx])
                    replacement |= not ruled_out(intercept[idx], cov[idx], n, arm.w_phys)
                counts["scalar_impossible"] += int(not possible)
                counts["replacement_impossible"] += int(not replacement)
                counts["reader_scalar_impossible"] += int(any_reader and not possible)
                counts["reader_replacement_impossible"] += int(any_reader and not replacement)
                measured, won = strict_wins(np.column_stack((q_physics[peers], x[peers])), truth[peers])
                counts["pair_supported"] += int(measured.all())
                counts["pair_query_win"] += int(won[0])
                counts["pair_formula_win"] += int(won[1])
                counts["pair_changed"] += int(won[0] != won[1] and measured.all())
        losses[why] += 1
        engine_losses[why] += int(any_reader)
    return {
        "ties": tie_counts(slots, mod, final),
        "counts": counts,
        "failure": losses,
        "engine_lead_losses": engine_losses,
        "comparable": support.tolist(),
        "truth_leaders": wins.tolist(),
        "source_oracle": np.mean(source_bound),
        "total_mass_p10_p50_p90": np.quantile(mass, [0.1, 0.5, 0.9]).tolist(),
    }


def paired_isolation(name, raw, judge, variants, sf, corrected_ko):
    """Check both readers on original and corrected tapes, isolating owner coverage effects."""
    expected = {
        "h1": [(0.5576687497545101, 0.5578124431117832)] * 2,
        "np500": [(0.8336820390106296, 0.836247741728964), (0.8351307838931981, 0.836334231411863)],
    }
    owner = np.searchsorted(judge.targets["qid"].to_numpy(), raw["qid"].to_numpy())
    for policy, rows, grades in zip(
        ("original", "corrected"), (raw.drop(TREECROSS.values()), raw), expected[name], strict=True
    ):
        stats, isolated = {}, []
        for arm, (module, bundle), target in zip(("v13", "ko"), variants, grades, strict=True):
            slots = rows if arm == "v13" else without_f5(rows)
            if policy == "corrected" and arm == "ko":
                base, alone, groups = corrected_ko
            else:
                base = module.score_bundle(slots, bundle, sf)[0]
                alone, groups = score_by_owner(module, slots, bundle, sf)
            reference = judge.grade(base)
            require(abs(reference.rr.mean() - target) < 1e-12, f"pair mismatch {arm} {policy}")
            # Direct one-owner check for the largest observed displacement.
            worst = owner == owner[np.abs(base - alone).argmax()]
            one = module.score_bundle(slots.filter(pl.Series(worst)), bundle, sf)[0]
            np.testing.assert_allclose(one, alone[worst], rtol=0, atol=1e-10)
            isolated.append(judge.grade(alone))
            stats[arm] = dict(signatures=groups, **isolated[-1].compare(reference))
        stats["KO_vs_parent"] = isolated[1].compare(isolated[0])
        print(name, policy, "isolated", json.dumps(stats), flush=True)


def measure(name, module, bundle, sf, *, corrected_parent=None):
    corrected = corrected_parent is not None
    raw, judge, _ = load(name, corrected=corrected)
    slots = without_f5(raw)
    a, b = bundle.arm1_within_formula, bundle.arm2_cross_channel
    require(a.additive_phys and a.centered_hyp_phys and not a.score_written_hyp_phys, "unexpected Arm1")
    require(not a.cross_formula_member and a.w_pq_ood == 0 and a.alpha_q == 1, "unexpected member score")
    mod, first, m, _ = a.apply_to_slots(slots, sf)
    final, _ = b.score(mod, first, m)
    base = judge.grade(final)
    target = {"h1": 0.5578124431117832, "np500": 0.836247741728964, "live8": 0.7886904761904763}
    if corrected:
        target["np500"] = 0.836334231411863
    require(abs(base.rr.mean() - target[name]) < 1e-12, "replay mismatch")
    inert = mod.with_columns(__u_member=0.0, __p_phys_q=0.0, __g_c2=0.0)
    erased = b.score(inert, first, m)[0]
    np.testing.assert_allclose(erased, final, rtol=0, atol=1e-12)
    results = {"base": base.rr.mean(), "erase_fields_max": float(np.abs(erased - final).max())}
    for field in ("w_phys", "hyp_phys_weight"):
        variant = replace(a, **{field: 0.0})
        tmp, score, alt_m, _ = variant.apply_to_slots(slots, sf)
        alt = b.score(tmp, score, alt_m)[0]
        results["remove_" + field] = judge.grade(alt).compare(base)
        if field == "w_phys":
            np.testing.assert_allclose(alt_m, m, rtol=0, atol=1e-12)
        else:
            no_hyp = alt_m
            results["max_hyp_change"] = np.nanmax(np.abs(m - no_hyp))
        del tmp
    effective = module.add_bilat_forward_column(slots, group=["qid"])
    engines = effective.select(*ENGINES).to_numpy()
    del effective
    results["engine_support"] = np.isfinite(engines).sum(axis=0).tolist()
    results["complete"] = int(np.isfinite(engines).all(axis=1).sum())
    alone, groups = score_by_owner(module, slots, bundle, sf)
    results["isolation"] = dict(
        signatures=groups,
        changed=int((np.abs(alone - final) > EPS).sum()),
        max_change=np.abs(alone - final).max(),
        **judge.grade(alone).compare(base),
    )
    design = a._design_listed(slots.filter(~pl.col("written")))
    require(not design["resid_w5"].any(), "unexpected legacy writer")
    results.update(summary(a, slots, mod, m, no_hyp, design, engines, final, judge))
    print(name, json.dumps(results), flush=True)
    if corrected:
        del mod, design, engines, inert
        paired_isolation(name, raw, judge, (corrected_parent, (module, bundle)), sf, (final, alone, groups))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corrected",
        action="store_true",
        help="Apply the verified TreeCross reader and compare both archived releases in isolation",
    )
    args = parser.parse_args()
    with usage.Scope() as scope:
        parent, (module, bundle), weights = readers()
        for panel in ("h1", "np500") if args.corrected else N:
            measure(panel, module, bundle, weights, corrected_parent=parent if args.corrected else None)
            gc.collect()
    print(usage.process(), scope.report())
