"""Signed inference and retrospective logit constraints. Never fits or issues a new ranking."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from casmi.eval.replay import require

SHA = "93f37a467566975bbb2574e0896d71949e46fa35388ef06265498f1c14e52da7"
EPS = 1e-10


def interval(margin, direction):
    """Open positive scales where the answer beats EVERY same-group rival.

    Normalization cancels for two slots in the same formula group. Cross-group
    rivals can only make this necessary condition more restrictive.
    """
    require(margin.shape == direction.shape and np.isfinite([margin, direction]).all(), "bad constraints")
    rise = direction > 0
    fall = direction < 0
    if (margin[direction == 0] <= 0).any():
        return np.inf, -np.inf
    return (
        float(np.max(-margin[rise] / direction[rise], initial=0.0)),
        float(np.min(-margin[fall] / direction[fall], initial=np.inf)),
    )


def bound(base, edge, raw, slope):
    """Upper bounds against each rival. Answer is the first slot in this local view.

    All rows use the same normalized distribution over the columns of edge.
    Maximizing each pair separately is optimistic. For any common partner x,
    0.5 * |asinh(a - x) - asinh(b - x)| <= asinh(|a - b| / 2).
    """
    n = len(base)
    require(n > 0 and edge.shape == (len(slope), n, n) and raw.shape == (n, len(slope)), "edge shape")
    pair = base[0] - base[1:]
    contributions = np.einsum("c,cij->ij", slope, edge)
    best_partner = np.max(contributions[0] - contributions[1:], axis=1)
    # The sign of each feature gap is monotone in its own channel.
    upper = np.maximum(np.arcsinh((raw[0] - raw[1:]) / 2) * slope, 0).sum(1)
    require((upper + EPS >= best_partner).all(), "asinh bound violated")
    return pair + best_partner, pair + upper


def mass_possible(logits, group, target):
    """Within fixed groups, a winner can take at most its group mass.

    Every other group must assign at least its average mass to one of its
    slots. A singleton (unsupported or fixed) is its own group.
    """
    order = np.argsort(group)
    labels, first, counts = np.unique(group[order], return_index=True, return_counts=True)
    masses = np.logaddexp.reduceat(logits[order], first)
    here = labels == group[target]
    return bool((masses[here] > (masses - np.log(counts))[~here]).all())


def score_range(base, edge, slope, focal):
    """Outer bounds on a formula-normalized logit under any attention.

    The independent extrema for all opponents need not be attained together.
    """
    n = len(base)
    require(edge.shape == (len(slope), n, n) and 0 <= focal < n, "wrong normalized group")
    values = np.einsum("c,cij->ij", slope, edge)
    gaps = base[:, None] - base[focal] + (values - values[focal])
    mass = np.logaddexp.reduce(base)
    return (
        mass - np.logaddexp.reduce(gaps.max(axis=1)),
        mass - np.logaddexp.reduce(gaps.min(axis=1)),
    )


def describe(a):
    a = np.asarray(a)
    if not len(a):
        return None
    return dict(mean=float(a.mean()), quartiles=np.quantile(a, [0.25, 0.5, 0.75]).tolist())


@dataclass(frozen=True)
class Read:
    menu: object
    keys: np.ndarray
    target: np.ndarray
    family: np.ndarray
    use: np.ndarray
    truth: np.ndarray
    cells: dict
    generated: np.ndarray
    channel: np.ndarray
    base: np.ndarray
    direct_terms: np.ndarray
    field: object
    updated: np.ndarray
    terms: np.ndarray
    weights: np.ndarray
    raw: np.ndarray
    credits: dict
    checks: int


def signed():
    from casmi.receipt import file_digest
    from scripts.discovery import (
        anchor,
        canonical,
        choice_attribution,
        density_grade,
        free_pricing,
        origin_density,
        origin_tilt,
        rival_field,
        system_grade,
        uniform_grade,
        uniform_spelling,
    )
    from scripts.discovery import rival_field_grade as issue
    from scripts.v34 import slate_prior

    def load(path, sha):
        return json.loads(system_grade.verified_bytes(path, sha), object_pairs_hook=system_grade.unique)

    archive = load(issue.ROOT / "receipt.json", SHA)
    require(
        archive["allow_promotion"] is False
        and archive["schema"] == "casmi.discovery.rival-field.v1"
        and archive["binding"]
        == dict(
            receipt=issue.PIN,
            grade=issue.GRADE,
            projection=uniform_spelling.PREP_SHA,
            archive=choice_attribution.PRIMARY,
            slots=system_grade.SLOTS,
            policy=issue.system_reach.POLICY,
            code=file_digest(Path(issue.__file__)),
            model=file_digest(Path(rival_field.__file__)),
            programs={k.__name__: v for k, v in issue.PINS.items()},
        ),
        "37838 binding",
    )
    ref = archive["reports"]["refit"]
    canonical_ref = load(canonical.ROOT / f"grade_{issue.PIN}.json", issue.GRADE)["reports"]["refit"]
    ids, keys, menu, designs, codes, meta = issue.prepare()
    require(meta == archive["prepared"], "different frozen design")
    field = designs[0][0]
    del designs
    raw, _ = rival_field.evidence(canonical.load(issue.PIN)[2], menu.fallback)
    history, _ = anchor.controls()
    prior = slate_prior.load(system_grade.PRIOR)
    require(
        np.array_equal(menu.owner, prior["owner"])
        and np.array_equal(menu.start, prior["start"])
        and np.array_equal(menu.x["direct"][:, :6], prior["origin"]),
        "candidate alignment",
    )
    target, truth, family, axes, modes, cells = free_pricing.population(ids, keys, menu)
    routes = uniform_grade.routes(ids, keys, menu, truth, target, prior)
    use, axis = modes["refit"], axes["libraries"]
    require(
        use.sum() == 839
        and len(np.unique(family[use])) == 578
        and not np.isin(family[use], family[~use]).any()
        and [(use & cells[k]).sum() for k in ("writer_only", "np_shared", "c3", "v13_C1C2")]
        == [31, 69, 235, 604],
        "wrong exposure exclusions",
    )
    direct = history["refit"]["fits"]["libraries"]
    models = ref["fits"]["libraries"]
    density_grade.check_splits(direct, {k: v["outer"] for k, v in models.items()}, axis, family, use)
    base = choice_attribution.reconstruct(menu, axis, direct, "direct")
    attribution = np.zeros_like(menu.x["direct"])
    terms = np.zeros_like(raw)
    weights = np.zeros((len(axis), raw.shape[1]))
    updated = base.copy()
    features = field.pool(field.weights(base))
    for name in np.unique(axis[use]):
        train, held, _ = origin_density._partition(family, axis, use, name)
        out = models[str(name)]
        inner = axes["panel"]
        expected = {
            str(i): origin_density._partition(family, inner, train, i)[2] for i in np.unique(inner[train])
        }
        require(out["inner"] == expected, "inner exclusion counts differ")
        at = held[menu.owner] & np.isnan(menu.fallback)
        attribution[at] = menu.x["direct"][at] * np.array(direct[str(name)]["weights"]["direct"])[:16]
        model = origin_tilt.Tilt(**out["models"]["field"]["model"])
        require(model.origins == (0,), "unexpected pooled slope")
        weights[held] = np.array(model.shared) + model.deviations[0]
        selected, starts, block = field.local(held)
        indices = field.slots[selected]
        terms[indices] = features[selected] * weights[menu.owner[indices]]
        updated[indices] = origin_tilt.apply(model, starts, block, base[indices], features[selected])
    slots = field.slots
    norm = updated[slots] - base[slots] - terms[slots].sum(1)
    require(
        np.allclose(
            (attribution.sum(1) + np.nan_to_num(menu.fallback))[use[menu.owner]],
            base[use[menu.owner]],
            atol=EPS,
            rtol=0,
        )
        and np.allclose(norm, norm[field.start[field.group]], atol=EPS, rtol=0)
        and np.allclose(
            np.logaddexp.reduceat(base[slots], field.start),
            np.logaddexp.reduceat(updated[slots], field.start),
            atol=EPS,
            rtol=0,
        ),
        "wrong reconstructed contrasts",
    )
    same = density_grade.formula_mask(menu, truth, codes)
    checks = 0
    scores = {"libraries/direct": base, "libraries/field": updated, "spelling/canonical/native": raw[:, 0]}
    credits = {k: density_grade.credit(menu, truth, same, v) for k, v in scores.items()}
    control, new, native = credits.values()
    delta = np.add.reduceat(np.where(truth, base - updated, 0), menu.start)
    for k, row in density_grade.summary(credits, cells, use).items():
        for name, summary in row.items():
            old = canonical_ref if name.startswith("spelling/") else ref
            for item, v in summary.items():
                if old is canonical_ref and item == "same":
                    continue  # 37820 used historical formula labels instead of actual vectors.
                require(abs(old["summary"][k][name][item] - v) < EPS, "historical aggregate drift")
                checks += 1
        mask = cells[k] & use
        movement = density_grade.contrast(new, control, mask)
        expected = ref["changes"][issue.PRIMARY][k]
        require(movement.keys() == expected.keys(), "wrong contrast")
        for field_name, value in movement.items():
            a, b = value, expected[field_name]
            if isinstance(value, dict):
                a, b = [a["saved"], a["lost"]], [b["saved"], b["lost"]]
            require(np.allclose(a, b, rtol=0, atol=EPS), "changed credited movement")
            checks += 1
        require(
            abs(delta[mask].mean() - ref["stats"]["libraries/field"]["delta_nll_per_owner"][k]) < EPS,
            "wrong likelihood change",
        )
        checks += 1
    require(native.first[use & cells["writer_only"]].sum() == 13, "different native control")
    return Read(
        menu,
        keys,
        target,
        family,
        use,
        truth,
        cells,
        routes.generated,
        routes.origin,
        base,
        attribution,
        field,
        updated,
        terms,
        weights,
        raw,
        credits,
        checks,
    )


def constraints(read, rival):
    """Count constraints only. No altered logits or answer-dependent order is issued."""
    menu, f, base, post = read.menu, read.field, read.base, read.updated
    group = -np.arange(1, len(base) + 1)
    group[f.slots] = f.group
    mass, attn, compression, scale, upper, gap = np.full((6, len(menu.start)), np.nan)
    first = np.r_[menu.start, len(menu.owner)]
    stop = np.r_[f.start, len(f.slots)]
    shift = read.terms.sum(1)
    cross_bound = np.full(len(menu.start), np.nan)

    def limits(slot, q):
        idx = group[slot]
        if idx < 0:
            return base[slot], base[slot]
        a, b = stop[idx : idx + 2]
        rows = f.slots[a:b]
        offset = f.edge_start[a]
        k = len(rows)
        edge = f.contrasts[:, offset : offset + k * k].reshape(f.contrasts.shape[0], k, k)
        (focal,) = np.flatnonzero(rows == slot)
        lo, hi = score_range(base[rows], edge, read.weights[q], focal)
        require(lo - EPS <= post[slot] <= hi + EPS, "normalized score outside attention envelope")
        return lo, hi

    for t in np.flatnonzero(read.truth & read.use[menu.owner]):
        q = menu.owner[t]
        owner = slice(first[q], first[q + 1])
        mass[q] = mass_possible(base[owner], group[owner], t - owner.start)
        if group[t] != group[rival[q]]:
            cross_bound[q] = limits(t, q)[1] - limits(rival[q], q)[0]
        if group[t] < 0:
            continue
        left, right = stop[group[t] : group[t] + 2]
        rows = f.slots[left:right]
        take = np.argsort(rows != t, kind="stable")
        local = rows[take]
        x = read.raw[local]
        w = read.weights[q]
        i = f.edge_start[left]
        k = len(rows)
        edge = f.contrasts[:, i : i + k * k].reshape(len(w), k, k)[:, take][:, :, take]
        require(local[0] == t and (group[local] == group[t]).all(), "wrong opponents")
        best, loose = bound(base[local], edge, x, w)
        margin = base[t] - base[local[1:]]
        direction = shift[t] - shift[local[1:]]
        require(
            np.allclose(post[t] - post[local[1:]], margin + direction, rtol=0, atol=EPS)
            and (margin + direction <= best + EPS).all(),
            "bad within-formula identity",
        )
        attn[q] = best.min()
        compression[q] = loose.min()
        scale[q], upper[q] = interval(margin, direction)
        gap[q] = np.min(margin + direction)
    return group, mass, attn, compression, scale, upper, gap, cross_bound


def offset_bound(start, owner, truth, scores, writer, use, groups):
    """Necessary conditions for a single common shift of writer-only slots.

    The first rescued writer must lead within its own channel. Any shared
    shift big enough for that must already consume at least the minimum
    nonwriter headroom below. Uses strict scores, separate from expected ties.
    """
    require(np.isfinite(scores).all() and writer.dtype == truth.dtype == bool, "invalid offset inputs")
    require(
        np.array_equal(owner, np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(owner)])))
        and (np.add.reduceat(truth.astype(int), start) <= 1).all(),
        "wrong competing slots",
    )

    def maximum(mask):
        return np.maximum.reduceat(np.where(mask, scores, -np.inf), start)

    correct = maximum(truth)
    rival = maximum(~truth)
    w = maximum(writer & ~truth)
    outside = maximum(~writer & ~truth)
    candidates = use & np.logical_or.reduceat(writer & truth, start) & (correct < rival)
    can_lead = candidates & (correct > w)
    gaps = outside[can_lead] - correct[can_lead]
    out = dict(
        writer_deficits=int(candidates.sum()),
        own_channel_leads=int(can_lead.sum()),
        minimum_gap=None,
        gaps=describe(gaps),
    )
    if not len(gaps):
        return out
    lower = float(gaps.min())
    require(lower > 0, "nonpositive leader deficit")
    out["minimum_gap"] = lower
    heads = use & (correct > rival) & np.logical_or.reduceat(truth & ~writer, start) & np.isfinite(w)
    out["controls"] = {}
    for label, mask in groups.items():
        room = correct[heads & mask] - w[heads & mask]
        out["controls"][label] = dict(
            heads=len(room),
            headroom=describe(room),
            unavoidable=int((room <= lower).sum()),
            writer_leads=int((can_lead & mask).sum()),
        )
    return out


def audit(read):
    from scripts.discovery.c3_margins import GROUPS, Contest

    menu, base, post = read.menu, read.base, read.updated
    old = Contest.bind(menu.start, menu.owner, read.keys, base, read.target)
    new = Contest.bind(menu.start, menu.owner, read.keys, post, read.target)
    require(np.array_equal(old.answer, read.truth), "answer alignment")
    d, q, n = read.credits.values()
    g, mass, attn, compression, scale, upper, gap, cross_bound = constraints(read, new.rival)
    t, r, u = old.target, old.rival, new.rival
    start = old.difference(base)
    advance = old.difference(post - base)
    replacement = post[u] - post[r]
    end = new.difference(post)
    require(
        (replacement >= -EPS).all() and np.allclose(start + advance - replacement, end, atol=EPS, rtol=0),
        "inconsistent leader gaps",
    )
    native = old.difference(read.raw[:, 0])
    components = {label: old.difference(read.direct_terms[:, j].sum(1)) for label, j in GROUPS.items()}
    components["fallback"] = old.difference(np.nan_to_num(menu.fallback))
    delta = old.difference(read.terms)
    components.update(
        {s: v for s, v in zip(("N", "F", "P", "N_tok", "F_tok", "P_tok"), delta.T, strict=True)}
    )
    components["normalizer"] = advance - delta.sum(1)
    require(
        np.allclose(sum(components.values())[read.use], (start + advance)[read.use], atol=EPS, rtol=0),
        "missing terms",
    )
    writer = read.cells["writer_only"]
    members = read.cells["v13_C1C2"]
    c3 = read.cells["c3"]
    cases = {
        "writer": writer,
        "writer_native_first": writer & (n.first == 1),
        "writer_other": writer & (n.first != 1),
        "writer_rr_gain": writer & (q.rr > d.rr),
        "writer_e180": read.cells["e180_writer_only"],
        "np_shared_not_first": read.cells["np_shared"] & (d.first == 0),
        "c3_not_first": c3 & (d.first == 0),
        "c3_first": c3 & (d.first == 1),
        "member_first": members & (d.first == 1),
        "member_not_first": members & (d.first == 0),
    }

    def summarize(mask):
        use = read.use & old.has & mask
        if not use.any():
            return None
        finite = np.isfinite(attn)
        feasible = (scale < upper) & finite
        rising = (upper > np.maximum(1, scale)) & finite
        below = (start < -EPS) & use

        def count(flag):
            return int((flag & use).sum())

        def stats(x):
            return describe(x[use & np.isfinite(x)])

        return dict(
            n=int(use.sum()),
            families=len(np.unique(read.family[use])),
            first=[float(a.first[use].sum()) for a in (d, q, n)],
            paid=[float(a.paid[use].sum()) for a in (d, q)],
            wins=count(q.rr > d.rr),
            harms=count(q.rr < d.rr),
            old_catalogue=count(~read.generated[r]),
            new_catalogue=count(~read.generated[u]),
            old_channel=np.bincount(read.channel[r[use]].astype(int), minlength=3).tolist(),
            old_same_group=count(g[t] == g[r]),
            new_same_group=count(g[t] == g[u]),
            old_pressure=stats(start),
            advance=stats(advance),
            replacement=stats(replacement),
            final=stats(end),
            switch=count(r != u),
            improvement=count(advance > EPS),
            receding=count(advance < -EPS),
            closer=count(end > start + EPS),
            passed_old=count(below & (start + advance > EPS)),
            fraction_closed=describe(advance[below] / -start[below]),
            under_half=count(below & (advance < -0.5 * start)),
            near=count((end < 0) & (end >= -1)),
            native_margin=stats(native),
            native_known=count(np.isfinite(native)),
            native_positive=count(native > EPS),
            native_help=count((native > EPS) & (advance > EPS)),
            native_wrong_update=count((native > EPS) & (advance < -EPS)),
            component_means={k: float(v[use].mean()) for k, v in components.items()},
            positive_components={k: count(v > EPS) for k, v in components.items()},
            pressure=dict(
                fixed_mass_blocks=count(mass == 0),
                mutable=count(finite),
                peers_block=count(gap < -EPS),
                attention_blocks=count(attn < -EPS),
                transform_blocks=count(compression < -EPS),
                best_attention_gap=stats(attn),
                within_group_gap=stats(gap),
                feasible_scale=count(feasible),
                feasible_larger=count(rising),
                needs_above_one=count(rising & (scale > 1)),
                scale_with_mass=count(rising & (mass == 1)),
                attention_or_mass_blocks=count((attn < -EPS) | (mass == 0)),
                cross_rival_blocks=count(cross_bound < -EPS),
                all_attention_blocks=count((attn < -EPS) | (mass == 0) | (cross_bound < -EPS)),
                needed_scale=describe(scale[use & rising & (scale > 1)]),
                bounded_above=count(feasible & np.isfinite(upper)),
                finite_upper=describe(upper[use & feasible & np.isfinite(upper)]),
                direction_loses=count(finite & (upper <= scale)),
            ),
        )

    results = {key: summarize(mask) for key, mask in cases.items()}
    controls = dict(member=members, masked=c3, native_writer=writer & (n.first == 1))
    for name, values in (("direct", base), ("field", post)):
        results[name + "_offset"] = offset_bound(
            menu.start, menu.owner, read.truth, values, read.channel == 2, read.use, controls
        )
    return results


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    from casmi.usage import Scope, process

    with Scope(interval=0.1) as scope, threadpool_limits(limits=1):
        state = signed()
        release = audit(state)
    print(
        json.dumps(
            dict(checks=state.checks, report=release, usage=process(), scope=scope.report()), allow_nan=False
        )
    )
