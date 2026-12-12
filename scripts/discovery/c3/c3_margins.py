"""Fixed winner and full-roster controls for the signed Direct development issue.

Read complete frozen slots and selectors before answers. No fitting, policy
selection or owner rows in the aggregate release.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi import metric, receipt, usage
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from scripts.discovery import c3_survival as old
from scripts.discovery import direct_issue, system_grade, system_reach
from scripts.v34 import slate_prior as prior

OUT = old.TMP / "discovery_c3_margins_20261211/receipt.json"
PREVIOUS = "07157b22b82eff56aefc18281eb7a015395f0167bd4b207d1bdcd1a5ce3b951e"
GROUPS = {
    "search": (0, 1),
    "intercept": (2, 4),
    "native_rank": (3, 5),
    "inverse": (6, 7, 8, 9, 13, 14),
    "physics": (10, 11, 12, 15),
}
EVIDENCE = (10, 15)


@dataclass(frozen=True)
class Contest:
    start: np.ndarray
    owner: np.ndarray
    answer: np.ndarray
    has: np.ndarray
    target: np.ndarray
    rival: np.ndarray
    won: np.ndarray

    @classmethod
    def bind(cls, start, owner, keys, score, truth):
        """Use the actual panel leader or, if it wins, the strongest alternative."""
        n = len(start)
        sizes = np.diff(np.r_[start, len(owner)])
        require(
            np.all(sizes >= 2)
            and len(truth) == n
            and len(owner) == len(keys) == len(score)
            and np.array_equal(owner, np.repeat(np.arange(n), sizes))
            and np.isfinite(score).all(),
            "broken owner segments",
        )
        answer = keys == truth[owner]
        freq = np.add.reduceat(answer.astype(int), start)
        require(np.all(freq <= 1), "multiple target slots")
        has = freq == 1
        # The dummy target on absences is never charged as an observed contest.
        target = start.copy()
        target[has] = np.flatnonzero(answer)
        order = np.lexsort((keys, -score, owner))
        won = has & (order[start] == target)
        rival = order[start + won.astype(int)]
        return cls(start, owner, answer, has, target, rival, won)

    def difference(self, values):
        return values[self.target] - values[self.rival]

    def standings(self, score):
        """Pair crossing, expected top-one and expected capped RR on precisely the same slots."""
        require(score.shape == self.answer.shape and np.isfinite(score).all(), "invalid score intervention")
        above, level = metric.place(score, score[self.target][self.owner])
        strictly_beat = self.has & ~(above | level)[self.rival]
        better = np.add.reduceat(above.astype(int), self.start)
        tied = np.add.reduceat((level & ~self.answer).astype(int), self.start)
        return dict(
            pair=strictly_beat,
            strict=self.has & (better == 0) & (tied == 0),
            one=(self.has & (better == 0)) / (1 + tied),
            rr=metric.expected_rr(better, tied) * self.has,
        )


def aggregate_terms(data):
    t = data["terms"]
    require(sorted(sum(GROUPS.values(), ())) == list(range(t.shape[1])), "omitted Direct column")
    group = {k: t[:, cols].sum(1) for k, cols in GROUPS.items()}
    group["fallback"] = data["fallback"]
    np.testing.assert_allclose(sum(group.values()), data["direct"], atol=1e-11, rtol=0)
    return group


def evidence_state(data, weight):
    """Distinguish unobserved physical inputs from measured maxima and a raw search fallback."""
    selected = data["is_search"]
    writer = data["channel"] == 2
    shared = data["channel"] == 1
    fallback = ~np.logical_or.reduceat(writer | shared, data["start"])[data["owner"]]
    terms = data["terms"]
    require(
        np.array_equal(selected, ~writer)
        and not terms[fallback].any()
        and not terms[writer][:, [0, 1, 10, 11, 12, 15]].any()
        and not terms[~shared][:, [4, 5, 14, 15]].any()
        and not terms[~writer][:, [2, 3, 13]].any()
        and not data["fallback"][~fallback].any(),
        "structurally missing input contributes a term",
    )
    # Search E is asinh((E - best observed E)/5). Zero is the measured
    # maximum only on a measured, non-fallback slot with an active weight.
    active = selected & ~fallback & (weight[:, 10] != 0)
    return dict(
        fallback=fallback,
        missing=writer,
        measured_max=active & (terms[:, 10] == 0),
        measured_below=active & (terms[:, 10] != 0),
        inactive=selected & ~fallback & ~active,
    )


def check_packets(meta, data, ids):
    """Independently bind each weighted slot to the saved receiver fold, never the deployment mean."""
    from scripts.v34 import slate_prior_inputs as source

    selected = source.slate_judge_inputs.panel_folds(ids)
    require(prior.array_sha(selected) == meta["selectors"]["panel"], "changed panel fold assignment")
    packet = source.arbitrate.ROOT / "direct_issue/full_panel.json"
    model = json.loads(checked(packet, prior.PACKETS["panel"]).read_bytes())
    require(model["features"] == list(direct_issue.DIRECT), "changed packet feature order")
    w = np.array(model["direct"])
    weight = w[selected[data["owner"]]]
    state = evidence_state(data, weight)
    origin = data["origin"].copy()
    origin[state["fallback"]] = 0.0
    np.testing.assert_allclose(origin * weight[:, :6], data["terms"][:, :6], atol=1e-13, rtol=0)
    # Check all raw inverse columns independently of the logged weighted terms.
    with np.load(checked(source.choice_observations.TARGET, prior.OBSERVATIONS), allow_pickle=False) as tape:
        require(tape["slots"].item() == meta["slots"], "wrong inverse support")
        raw = tape["direct"][:, :4].astype(float)
    inv = 0.5 * np.arcsinh(
        (raw - np.maximum.reduceat(raw, data["start"], axis=0)[data["owner"]]) / [4.0, 0.10, 55.0, 0.12]
    )
    inv[state["fallback"]] = 0.0
    inverse = np.column_stack((inv, inv[:, 0] * origin[:, 2], inv[:, 0] * origin[:, 4]))
    cols = GROUPS["inverse"]
    np.testing.assert_allclose(inverse * weight[:, cols], data["terms"][:, cols], atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        data["terms"][:, 10] * weight[:, 15] * origin[:, 4],
        data["terms"][:, 15] * weight[:, 10],
        atol=1e-12,
        rtol=0,
    )
    return state, dict(
        selectors=meta["selectors"],
        features=model["features"],
        fold_counts=np.bincount(selected).tolist(),
        weights=w.tolist(),
        slot_state={k: int(v.sum()) for k, v in state.items()},
    )


def upstream(search, parts, data, group):
    """Split nonlinear changes over all raw primary keys. The held roster cannot change."""
    from scripts.v34 import prior_limits_decompose as split
    from scripts.v34 import prior_limits_upstream as source
    from scripts.v35.pooled_terms import split_search

    require(not parts["c1"].any() and split.TERMS == "CGHL", "different upstream terms")
    raw = search.issue(np.arange(len(data["start"])))[2][0]
    k = source.PACKETS.index("panel")
    np.testing.assert_allclose(raw[k], data["direct"], atol=1e-11, rtol=0)
    bank = split.corners(search, parts)[:, k].copy()
    np.testing.assert_allclose(bank[8], data["direct_clear"], atol=1e-11, rtol=0)
    residual = float(np.abs(bank[-1] - data["direct"]).max())
    # Addition order can break raw rank ties. Keep actual published full values.
    bank[-1] = data["direct"]
    other = group["intercept"] + group["native_rank"] + group["inverse"] + group["physics"]
    allocated = split_search(bank, other)
    np.testing.assert_allclose(
        sum(allocated.values()), group["search"] + group["fallback"], atol=1e-11, rtol=0
    )
    removed = {c: bank[15 ^ (1 << j)] for j, c in enumerate(split.TERMS)}
    return (
        allocated,
        removed,
        dict(
            raw_rows=len(search.score),
            primary_keys=len(search.raw_start) - 1,
            max_actual_error=float(np.abs(raw[k] - data["direct"]).max()),
            max_expanded_error=residual,
        ),
    )


def bind():
    """Only authenticated predictions and inputs enter this stage."""
    from scripts.v34 import prior_limits_upstream as source

    meta, data, search, _, parts = source.load_search()
    _, uid, rankings = system_grade.read_release(system_reach.POLICY)
    slots = pl.read_parquet(
        checked(old.TMP / "wide_rank_20261211/full_held.parquet", system_reach.UNION),
        columns=["uid", "mk", "retain"],
    ).filter("retain")
    keys = slots["mk"].to_numpy()
    require(
        source.METHOD == system_grade.PRIOR
        and meta["slots"] == system_grade.SLOTS == system_reach.slot_digest(slots)
        and np.array_equal(uid[data["owner"]], slots["uid"].to_numpy())
        and all(
            np.array_equal(system_grade.order(data["start"], keys, data[k]), rankings[k])
            for k in system_grade.CONTROLS
        ),
        "historical Direct replay mismatch",
    )
    state, packet = check_packets(meta, data, pl.Series("uid", uid))
    group = aggregate_terms(data)
    split, removed, check = upstream(search, parts, data, group)
    return uid, keys, data, state, group, split, removed, dict(packet=packet, upstream=check)


def populations(panel, c, data, base):
    prior_rr = panel["rr_ship_raw"].to_numpy()
    masked = panel["masked_c3"].to_numpy()
    member = ~masked
    np_owner = panel["pool"].to_numpy() == "np"
    e_owner = panel["pool"].to_numpy() == "e180"
    fixed = masked & c.has & ~c.won
    same = fixed & (c.difference(data["formula_id"]) == 0)
    catalogue = ~data["generated"][c.rival]
    channel = data["channel"][c.target]
    shared = fixed & (channel == 1)
    exclusive = masked & c.has & (channel == 2)
    v13_ahead = (prior_rr - base["rr"]) > 1e-10
    groups = dict(
        members=member,
        members_np=member & np_owner,
        members_pub=member & (panel["pool"].to_numpy() == "pub"),
        c3=masked,
        np=masked & np_owner,
        e180=masked & e_owner,
        same=same,
        same_np=same & np_owner,
        same_e180=same & e_owner,
        same_catalogue=same & catalogue,
        same_catalogue_np=same & catalogue & np_owner,
        shared_loss_np=shared & np_owner,
        shared_loss_e180=shared & e_owner,
        writer_only=exclusive,
        writer_only_np=exclusive & np_owner,
        writer_only_e180=exclusive & e_owner,
        v13_ahead_np=v13_ahead & masked & np_owner,
        v13_ahead_e180=v13_ahead & masked & e_owner,
    )
    previous = json.loads(checked(old.OUT, PREVIOUS).read_bytes())["report"]
    for name in ("c3", "np", "e180"):
        include = groups[name]
        expected = previous[name]
        require(
            int(include.sum()) == expected["n"]
            and int(sum(include & c.has)) == expected["support"]["retained"]
            and int(sum(include & c.won)) == expected["support"]["issued_1"]
            and int(sum(include & same)) == expected["total"]["same_formula_lost"]
            and int(sum(include & same & catalogue)) == expected["total"]["same_formula_db_won"]
            and int(sum(include & exclusive)) == expected["origins"]["v5_only"]["n"]
            and abs(base["rr"][include].mean() - expected["expected_mrr"]) < 1e-12,
            "disagrees with 37623",
        )
    return groups


def change(base, alternative, include, has):
    """A fixed pair can reverse even though some third key remains above the answer."""
    lost = include & has & (base["one"] == 0)
    defended = include & base["strict"]
    reversed_pair = lost & alternative["pair"]
    success = lost & alternative["strict"]
    require(np.all(~success | reversed_pair), "lead without beating former winner")
    delta = alternative["rr"][include] - base["rr"][include]
    return dict(
        pair_reversed=int(reversed_pair.sum()),
        new_strict_first=int(success.sum()),
        pair_conceded=int((defended & ~alternative["pair"]).sum()),
        strict_first_lost=int((defended & ~alternative["strict"]).sum()),
        expected_first_change=float((alternative["one"][include] - base["one"][include]).sum()),
        rr_delta=float(delta.mean()),
        rr_up=int((delta > 1e-10).sum()),
        rr_down=int((delta < -1e-10).sum()),
    )


def location(x):
    return dict(
        mean=float(x.mean()),
        median=float(np.median(x)),
        positive=int((x > 1e-10).sum()),
        negative=int((x < -1e-10).sum()),
    )


def summarize(include, c, state, terms, group, allocated, base, controls, prior_rr):
    use = include & c.has
    require(use.any(), "empty comparison")
    a, r = c.target[use], c.rival[use]

    def diff(x):
        return x[a] - x[r]

    gap = diff(sum(group.values()))
    learned = {k: diff(x) for k, x in group.items()}
    margin_by_term = diff(terms)
    np.testing.assert_allclose(sum(learned.values()), gap, rtol=0, atol=1e-11)
    base_rr = base["rr"][include]
    external = prior_rr[include]
    return dict(
        n=int(include.sum()),
        compared=int(use.sum()),
        first=int((include & c.won).sum()),
        strict_first=int((include & base["strict"]).sum()),
        lost=int((use & (base["one"] == 0)).sum()),
        margin=location(gap),
        terms={k: location(x) for k, x in zip(direct_issue.DIRECT, margin_by_term.T, strict=True)},
        additive={k: location(v) for k, v in learned.items()},
        upstream={k: location(diff(v)) for k, v in allocated.items()},
        evidence={k: dict(answer=int(v[a].sum()), rival=int(v[r].sum())) for k, v in state.items()},
        intercept_cost_exceeds_inverse_magnitude=int((-learned["intercept"] > abs(learned["inverse"])).sum()),
        rr=float(base_rr.mean()),
        v13_raw=float(external.mean()),
        v13_ahead=int((external > base_rr + 1e-10).sum()),
        gap_to_v13_on_retained=float((prior_rr[use] - base["rr"][use]).sum()),
        removal={k: change(base, v, include, c.has) for k, v in controls.items()},
    )


def evaluate(c, data, state, group, allocated, removed, panel):
    base = c.standings(data["direct"])
    groups = populations(panel, c, data, base)
    controls = {k: c.standings(score) for k, score in removed.items()}
    for k, x in group.items():
        if k != "fallback":
            controls[k] = c.standings(data["direct"] - x)
    for i, key in enumerate(direct_issue.DIRECT):
        controls[key] = c.standings(data["direct"] - data["terms"][:, i])
    controls["effective_E"] = c.standings(data["direct"] - data["terms"][:, EVIDENCE].sum(1))
    controls["library_packet"] = c.standings(data["direct_library"])
    names = (
        set(removed)
        | set(group) - {"fallback"}
        | set(direct_issue.DIRECT)
        | {"effective_E", "library_packet"}
    )
    require(names == controls.keys() and len(names) == 27, "ambiguous intervention")
    by_scope = {
        name: summarize(
            m, c, state, data["terms"], group, allocated, base, controls, panel["rr_ship_raw"].to_numpy()
        )
        for name, m in groups.items()
    }
    weights = np.where(groups["members"], 0.85 / 607, 0.15 / 238)
    mix = float(weights @ base["rr"])
    require(abs(mix - 0.787209) < 1e-6 and int(groups["members"].sum()) == 607, "wrong Direct baseline")
    return dict(
        mix=mix,
        mixed_change={k: float(weights @ (v["rr"] - base["rr"])) for k, v in controls.items()},
        scopes=by_scope,
    )


def run():
    uid, keys, data, state, group, allocated, removed, audit = bind()
    panel = (
        pl.scan_parquet(checked(old.TMP / "discovery_upstream_loss_20261211/owners.parquet", old.UPSTREAM))
        .filter(pl.col("uid").is_in(pl.Series(uid).implode()))
        .select("uid", "truth_key", "pool", "masked_c3", "rr_ship_raw")
        .sort("uid")
        .collect()
    )
    require(
        np.array_equal(panel["uid"].to_numpy(), uid)
        and panel["truth_key"].n_unique() == 845
        and not any(panel.null_count().row(0)),
        "changed development roster",
    )
    c = Contest.bind(data["start"], data["owner"], keys, data["direct"], panel["truth_key"].to_numpy())
    return dict(audit=audit, **evaluate(c, data, state, group, allocated, removed, panel))


def main():
    require(not OUT.exists(), "refusing to replace an existing margin audit")
    with usage.Scope(whole=True) as scope:
        analysis = run()
    doc = dict(
        schema="casmi.discovery.c3-margins.v1",
        population="845 exposed W1 development owners",
        allow_promotion=False,
        source=dict(
            survival=PREVIOUS,
            policy=system_reach.POLICY,
            slots=system_grade.SLOTS,
            direct=system_grade.PRIOR,
            upstream=old.UPSTREAM,
            weights=prior.PACKETS,
            primary=prior.PRIMARY,
            observations=prior.OBSERVATIONS,
            union=system_reach.UNION,
        ),
        convention="answer minus strongest other key in original panel Direct order",
        groups=GROUPS,
        script=receipt.file_digest(Path(__file__)),
        usage=dict(scope=scope.report(), process=usage.process()),
        **analysis,
    )
    json.dumps(doc, allow_nan=False)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    receipt.write(OUT, doc)
    print(
        json.dumps(
            dict(digest=receipt.file_digest(OUT), usage=doc["usage"], audit=analysis["audit"]["upstream"])
        )
    )
    print(json.dumps(analysis["mixed_change"]))


if __name__ == "__main__":
    main()
