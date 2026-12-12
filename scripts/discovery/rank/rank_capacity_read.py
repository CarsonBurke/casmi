"""Bound common-choice ranking capacity on the existing development grade. Aggregates only."""

from __future__ import annotations

import json
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from casmi import metric, receipt, usage
from casmi.eval.transfer import checked
from scripts.discovery import common_choice as model
from scripts.discovery import common_choice_grade as grade
from scripts.discovery import rank_capacity as cap
from scripts.discovery import rank_capacity_witness as witness
from scripts.discovery.rank_capacity import require

ROOT = Path("data/tmp/discovery_rank_capacity_20261211")
PIN = "3fc2351ba6ae56b7fae9edd21266969cbae0e67af5f35b3b90d7caeac86da2ea"
MODEL = "bd115abab225d733c756a56da3f50f466d59fb2bf09f37a4ea98fd791fe76cfe"
JUDGE = "9f44553eceb05b85546872e9bd06f5cbd2d566e8bfca40261664b0bc302540fd"
METRICS = "28c46fd775fe858db714f32a94021f07561aff5b47490db79d4ce585a30cb887"
ARM = "conditional"


def panel():
    """Freeze the original numerical projection before restoring any primary labels."""
    for module, pin in ((grade, JUDGE), (grade.metrics, METRICS), (model, MODEL)):
        checked(Path(module.__file__), pin)
    ids, keys, menu, both, formula, _, meta = grade.prepare(grade.Matched(model), grade.V8)
    doc = grade.archived(grade.ROOT / "receipt.json", PIN)
    require(
        doc["schema"] == "casmi.discovery.common-choice-grade.v1"
        and doc["bindings"]["trainer"] == MODEL
        and doc["bindings"]["raw"] == grade.V8
        and all(doc["prepared"][k] == v for k, v in meta.items()),
        "different design or input tape",
    )
    held = doc["reports"]["refit"]
    library = held["splits"]["libraries"]
    d = both["v8"]
    x = d.x[ARM]
    names = d.names[ARM]
    require(
        len(names) == len(set(names)) == 29 and names[6] == "retrieval" and names[22] == "common_e",
        "unexpected feature layout",
    )
    _, truth, family, axes, modes, cells = grade.free_pricing.population(ids, keys, menu)
    active = modes["refit"]
    q = d.owner
    truth = truth & active[q]
    views = {k: v[active] for k, v in cells.items()}
    weights, _ = grade.metrics.contribution_masks(views)
    info = np.zeros(len(active))
    info[active] = weights
    member = cells["v13_C1C2"] & active
    writer = cells["writer_only"] & active
    require(
        active.sum() == 839
        and len(np.unique(family[active])) == 578
        and truth.sum() == 787
        and member.sum() == 604
        and writer.sum() == 31
        and np.add.reduceat(truth.astype(int), d.start).max() == 1,
        "unexpected target coverage",
    )
    lib = axes["libraries"]
    fixed = np.isfinite(menu.fallback)
    require(np.array_equal(fixed, fixed[d.start][q]), "fallback not constant throughout owner")
    seeds = []
    z = np.zeros(len(truth))
    for label in np.unique(lib[active]):
        fit = library["fits"][str(label)]
        selected = active & (lib == label)
        train = active & ~np.isin(family, family[selected])
        require(fit["test"] == selected.sum() and fit["train"] == train.sum(), "split changed")
        params = fit["params"]["v8"][ARM]["slopes"]
        require(set(params) == set(names), "missing feature weight")
        beta = np.array([params[k] for k in names])
        scores = np.where(fixed, menu.fallback, x @ beta)
        z[selected[q]] = scores[selected[q]]
        seeds.append(beta)
    ranked = grade.system_grade.order(d.start, keys, z)[active]
    require(
        grade.system_grade.sha(ranked.astype("S14").tobytes()) == library["orders"][ARM], "paid order drift"
    )
    rr = np.nan_to_num(metric.grouped_rr(d.start, truth, z))
    point = held["paired"]["scores"]["exact"]["libraries/" + ARM]
    require(abs(info @ rr - point) < 1e-12, "RR drift")
    return dict(
        x=x,
        owner=q,
        start=d.start,
        active=active,
        truth=truth,
        formula=formula,
        member=member,
        writer=writer,
        weight=info,
        lib=lib,
        fallback=menu.fallback,
        held=z,
        seeds=np.stack(seeds),
        rr=rr,
        point=point,
        design=meta["design"],
    )


def local(d, q, n):
    """Classify owners with exact witnesses for both answers to the feasibility problem."""
    modes = {mode: np.zeros(n, np.int8) for mode in ("free", "signed")}
    for i in np.unique(q):
        ids = np.flatnonzero(q == i)
        if d.alias[ids].any():
            continue
        if d.feasible(ids, signed=True):
            modes["free"][i] = modes["signed"][i] = 1
        else:
            if d.feasible(ids):
                modes["free"][i] = 1
            elif d.circuit(ids) is not None:
                modes["free"][i] = modes["signed"][i] = -1
            if modes["free"][i] != -1 and d.circuit(ids, signed=True) is not None:
                modes["signed"][i] = -1
    return modes


def search(d, p, q, eligible):
    """Discover conflicts. Choice of pool affects tightness, never validity."""
    a, b = d.truth, d.other
    same = p["formula"][a] == p["formula"][b]
    category = d.x[:, 2] * 2 + d.x[:, 4]
    homogeneous = (category[a] == category[b]) & same
    margin = p["held"][a] - p["held"][b]
    rng = np.random.default_rng(412)
    groups = np.unique(p["lib"][p["active"]])
    weights = p["weight"]
    proofs = {}
    seen = np.zeros(len(weights))
    counts = dict(attempts=0, verified=0)

    def discover(mask, signed=False, breadth=512):
        ids = np.flatnonzero(mask & eligible[q])
        if not len(ids):
            return None
        noise = rng.gumbel(size=len(ids))
        cost = margin[ids] + 0.3 * np.log1p(seen[q[ids]]) - noise
        if len(ids) > breadth:
            take = np.argpartition(cost, breadth - 1)[:breadth]
            ids = ids[take]
        counts["attempts"] += 1
        candidate = d.circuit(ids, signed=signed, cost=rng.random(len(ids) + signed * len(d.extra)))
        if candidate is None:
            return None
        counts["verified"] += 1
        rows, _ = candidate
        comparisons = rows[rows < d.n]
        key = tuple(sorted(map(int, rows)))
        owners = np.unique(q[comparisons])
        if key not in proofs:
            proofs[key] = dict(
                ids=comparisons,
                signs=bool((rows >= d.n).any()),
                library=len(np.unique(p["lib"][owners])) == 1,
                homogeneous=bool(homogeneous[comparisons].all()),
                members=bool(p["member"][owners].all()),
                masked=bool((~p["member"][owners]).all()),
                writer=bool(p["writer"][owners].all()),
                nonlinear=d.breaks(candidate, 6, 22),
                size=len(owners),
            )
            seen[owners] += 1
        return owners

    all_edges = np.ones(d.n, bool)
    masks = [all_edges, homogeneous, p["member"][q], (~p["member"])[q], p["writer"][q]]
    by_library = [p["lib"][q] == label for label in groups]
    # Greedy disjoint supports are useful even without optimizing their packing.
    for mask in masks + by_library:
        unused = np.ones(len(weights), bool)
        for _ in range(55):
            if time.process_time() > 66:
                break
            ids = discover(mask & unused[q], breadth=1100)
            if ids is None:
                break
            unused[ids] = False
    for i in range(1800):
        if time.process_time() > 75:
            break
        m = i % 12
        if m in (0, 1, 2, 3):
            mask = homogeneous
        elif m < 7:
            mask = by_library[(i // 12 * 3 + m) % len(groups)]
        elif m == 7:
            mask = p["member"][q]
        elif m == 8:
            mask = (~p["member"])[q]
        elif m == 9:
            mask = p["writer"][q]
        else:
            mask = all_edges
        discover(mask, signed=(i // 12) % 4 == 3, breadth=(224, 512, 840)[(i // 12) % 3])
    counts.update(unique=len(proofs))
    return list(proofs.values()), counts


def summarize(p, d, q, modes, proofs, search_counts):
    active = p["active"]
    hit = np.logical_or.reduceat(p["truth"], p["start"])
    fixed = np.isfinite(p["fallback"][p["start"]]) & active & hit
    variable = hit & ~fixed
    miss = active & ~hit
    aliases = np.bincount(q[d.alias], minlength=len(active))
    weight = p["weight"]
    # Exact class weights keep upper-bound arithmetic independent of the solver.
    fractions = [Fraction(17, 20 * 604) if m else Fraction(3, 20 * 235) for m in p["member"]]
    fixed_loss = float(weight[fixed] @ (1 - p["rr"][fixed]))
    lost = float(weight[miss].sum())
    floor = 1 - lost - fixed_loss
    duplicate_loss = float(sum(fractions[i] * cap.tie_loss(int(aliases[i])) for i in np.flatnonzero(aliases)))
    masks = dict(all=active, member=p["member"], masked=active & ~p["member"], writer=p["writer"])
    cells = {}
    for name, mask in masks.items():
        cells[name] = dict(
            n=int(mask.sum()),
            reachable=int((hit & mask).sum()),
            fixed=int((fixed & mask).sum()),
            duplicate=int(((aliases > 0) & mask).sum()),
            missing_loss=float(weight[miss & mask].sum()),
            rank_loss=float(weight[hit & mask] @ (1 - p["rr"][hit & mask])),
            held_first=int(((p["rr"] == 1) & mask).sum()),
            lost_individually_feasible=int((mask & (p["rr"] < 1) & (modes["signed"] == 1)).sum()),
        )
    out = dict(
        held=p["point"],
        lost_proposals=lost,
        fixed_loss=fixed_loss,
        reachable_ceiling=1 - lost,
        duplicate_loss=duplicate_loss,
        aliases=int(aliases.sum()),
        cells=cells,
        search=search_counts,
    )
    modes_out = {}
    for key, flags in modes.items():
        masks_movable = variable & (aliases == 0)
        local_loss = float(weight[flags == -1].sum() / 4)
        chosen = [c for c in proofs if key == "signed" or not c["signs"]]
        results = {}
        for scope in ("global", "library"):
            use = [c for c in chosen if scope == "global" or c[scope]]
            # The same owner's local impossibility is already charged in local_loss.
            use = [c for c in use if (flags[q[c["ids"]]] != -1).all()]
            edges = [c["ids"] for c in use]
            k = cap.min_failures(edges, q, deadline=98)
            loss = float(cap.packed_loss(edges, q, fractions, deadline=98))
            nfail = k + int((flags == -1).sum()) + int((aliases > 0).sum())
            # Integrality implies at least k failures, each costing at least
            # one quarter of the smallest owner weight in these supports.
            if k:
                loss = max(loss, k * 0.25 * min(weight[np.unique(q[np.concatenate(edges)])]))
            upper = floor - duplicate_loss - local_loss - loss
            results[scope] = dict(
                circuits=len(use),
                cross_owner_loss=loss,
                strict_errors=nfail,
                max_rr=upper,
                rank_loss_fraction=(floor - upper) / (floor - p["point"]),
                total_loss_fraction=(1 - upper) / (1 - p["point"]),
            )
        modes_out[key] = dict(
            feasible=int((flags == 1).sum()),
            infeasible=int((flags == -1).sum()),
            unknown=int(((flags == 0) & masks_movable).sum()),
            local_loss=local_loss,
            **results,
        )
    out["bounds"] = modes_out
    scopes = {}
    for scope in ("all", "homogeneous", "library", "members", "masked", "writer"):
        cases = [c for c in proofs if not c["signs"] and (scope == "all" or c[scope])]
        scopes[scope] = dict(
            proofs=len(cases),
            smallest=min((c["size"] for c in cases), default=None),
            product_breaks=sum(c["nonlinear"] for c in cases),
            strict_errors=cap.min_failures([c["ids"] for c in cases], q, deadline=98),
            disjoint_from_held_errors=sum(bool((p["rr"][q[c["ids"]]] == 1).all()) for c in cases),
        )
    out["conflicts"] = scopes
    return out


def run():
    p = panel()
    print("verified design and held orders", usage.process(), flush=True)
    owner = p["owner"]
    truth = p["truth"]
    y = np.maximum.reduceat(np.where(truth, np.arange(len(truth)), -1), p["start"])
    rivals = np.flatnonzero(~truth & (y[owner] >= 0) & ~np.isfinite(p["fallback"]))
    q = owner[rivals]
    d = cap.Differences(p["x"], y[q], rivals)
    solve = witness.seek(p, d, p["seeds"])
    print("global witness", solve, usage.process(), flush=True)
    modes = local(d, q, len(y))
    aliases = np.bincount(q[d.alias], minlength=len(y)) > 0
    eligible = (~aliases) & (modes["free"] != -1)
    print(
        "local counts",
        {k: [int((v == 1).sum()), int((v == -1).sum())] for k, v in modes.items()},
        usage.process(),
        flush=True,
    )
    proofs, counts = search(d, p, q, eligible)
    print("exact certificates", counts, usage.process(), flush=True)
    summary = summarize(p, d, q, modes, proofs, counts)
    require(
        solve["optimized"]["rr"] <= summary["bounds"]["signed"]["global"]["max_rr"] + 1e-12,
        "contradictory score bounds",
    )
    require(
        summary["held"] <= summary["bounds"]["signed"]["library"]["max_rr"] + 1e-12,
        "contradictory library bounds",
    )
    summary.update(witness=solve, design=p["design"])
    return summary


def main():
    require(not ROOT.exists(), "existing diagnostic")
    with usage.Scope() as scope, threadpool_limits(limits=1):
        report = run()
    report.update(
        schema="casmi.discovery.rank-capacity.v1",
        allow_promotion=False,
        grade=PIN,
        source={
            f.name: receipt.file_digest(f)
            for f in (Path(__file__), Path(cap.__file__), Path(witness.__file__))
        },
        usage=usage.process(),
        scope=scope.report(),
    )
    data = json.dumps(report, sort_keys=True, allow_nan=False)
    ROOT.mkdir()
    file = ROOT / "report.json"
    with file.open("x") as out:
        out.write(data)
    print(receipt.file_digest(file), report["usage"], report["bounds"])


if __name__ == "__main__":
    main()
