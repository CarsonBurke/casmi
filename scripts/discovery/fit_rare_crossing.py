"""FIT-only physical overlap and rare-answer survival under the two signed offer policies."""

from __future__ import annotations

import json

import numpy as np
from scipy.special import logsumexp

from casmi import usage
from scripts.discovery import fit_rare as rare
from scripts.discovery import fit_rare_grade as supplied
from scripts.discovery import fit_rare_issue as issue
from scripts.discovery import fit_rare_raw as raw
from scripts.discovery import fit_routes, fit_routes_menu, fit_routes_target, fit_routes_tiles, rel_bank
from scripts.discovery import fit_routes_menu_issue as mapping
from scripts.discovery import fit_structure_issue as source
from scripts.discovery import fit_structure_issue_grade as judge
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

TARGET = "e1318749f12aba56675e38067a2a32d94372f51f361aca1f921d6102261511c8"
CONDITIONAL = "5bf040e31213cf92e4bdb8ce65afcae18b9b89adef872df039cea17f648e7f85"
PHYSICAL = "a67358bf626330e0b847277807654bd736d10b62e78941f937bf80ff9fbd335c"
TOL = 5e-4
LIPID = 1 << rare.LIPID


def align(left, right):
    """Join only identical owner × physical row pairs. Padding never participates."""
    n, k = left.shape
    require(left.shape == right.shape and k < 32768, "different slot axes")
    a = np.full((n, k), -1, np.int16)
    b = np.full_like(a, -1)
    for begin in range(0, n, 2048):
        s = slice(begin, begin + 2048)
        joined = np.column_stack((left[s], right[s]))
        order = joined.argsort(axis=1, kind="stable")
        ids = np.take_along_axis(joined, order, axis=1)
        i, j = np.nonzero((ids[:, 1:] >= 0) & (ids[:, 1:] == ids[:, :-1]))
        old, new = order[i, j], order[i, j + 1] - k
        require((old < k).all() and (new >= 0).all(), "duplicate physical identity")
        a[i + begin, old] = new
        b[i + begin, new] = old
    return a, b


def comparison(old, new, tape, matched, group):
    """Compare all shared flags and the complete price, including formula terms."""
    total = mismatches = changed_group = lipid = 0
    peak = native = absolute = lipid_peak = 0.0
    for start in range(0, len(matched), 2048):
        i, j = np.nonzero(matched[start : start + 2048] >= 0)
        i += start
        h = matched[i, j]
        flags = tape.flags[i, j]
        marked = (flags & LIPID) != 0
        total += len(i)
        lipid += int(marked.sum())
        mismatches += int(np.sum(flags != new.flags[i, h]))
        changed_group += int(np.sum(group[i] != new.groups[i, h]))
        native = max(native, float(np.max(np.abs(old.scores[i, j] - new.native[i, h]), initial=0)))
        price = tape.prices[i, j] + new.log_mass[i, h] + new.adjustment[i, h]
        err = np.abs(price - new.scores[i, h])
        peak = max(peak, float(err.max(initial=0)))
        absolute += float(err.sum())
        lipid_peak = max(lipid_peak, float(err[marked].max(initial=0)))
    require(total > 0, "no shared prices")
    return dict(
        shared=total,
        flag_mismatch=mismatches,
        group_mismatch=changed_group,
        native_max=native,
        price_max=peak,
        price_mae=absolute / total,
        lipid_shared=lipid,
        lipid_max=lipid_peak,
        passed=not mismatches and not changed_group and peak <= TOL and native < 1e-4,
    )


def targets(menu, labels):
    hit = labels.target < menu.sid.shape[1]
    sid = np.full(len(hit), -1, np.int32)
    i = np.flatnonzero(hit)
    sid[i] = menu.sid[i, labels.target[i]]
    require(np.array_equal(sid >= 0, hit), "answer on padding")
    return sid


def partition(folds, values):
    """Obtain disjoint sums for every source, without double-counting repeated slots of one owner."""
    result = []
    for f in range(1, 5):
        use = folds == f
        result.append({k: x[use].sum(0).tolist() for k, x in values.items()})
    return result


def weighted(menu, prices, flags, mate, labels, folds, common, raw_axis=False):
    """Sum conditional mass and membership by side of the crossing and by donor fold."""
    n, k = flags.shape
    total = np.empty(n)
    for start in range(0, n, 2048):
        s = slice(start, start + 2048)
        total[s] = logsumexp(np.where(menu.sid[s] >= 0, prices[s].astype(float), -np.inf), axis=1)
    i, j = np.nonzero(flags)
    code = flags[i, j]
    hit = labels.target < k
    price = prices[i, j].astype(float)
    conditional = np.exp(price - total[i])
    pre = np.exp(price - menu.mass[i, 0]) if raw_axis else None
    out = {}
    for key, use in (("shared", mate[i, j] >= 0), ("exclusive", mate[i, j] < 0)):
        entries = i[use]
        bits = rare.BITS[code[use]]
        p = conditional[use, None] * bits
        slot_is_answer = j[use] == labels.target[entries]
        fields = dict(
            slots=bits.astype(np.int64),
            answers=(bits * slot_is_answer[:, None]).astype(np.int64),
            conditional=p,
            given_hit=p * hit[entries, None],
            given_common_hit=p * common[entries, None],
            answer_probability=p * slot_is_answer[:, None],
        )
        if raw_axis:
            fields["precut_kept"] = pre[use, None] * bits
        out[key] = partition(folds[entries], fields)
    return out


def formula_addresses(old, new, projection):
    """Map supplied inventories into signed owner routes before and after pruning."""
    bank = old.bits.bank
    grid = fit_routes.observed_search.catalogue()
    first = bank.rep_start[bank.group]
    known = np.searchsorted(grid.off, first)
    require(np.array_equal(grid.off[known], first), "unresolved true inventories")
    require(projection == fit_routes_tiles.SOURCE, "different raw incidence")
    columns = mapping.inputs()
    # Binary-search a disjoint sorted interval per owner without enumerating all route IDs.
    end = columns["counts"].cumsum(dtype=np.int64)
    start = end - columns["counts"]
    lo, hi = start.copy(), end.copy()
    while (lo < hi).any():
        mid = (lo + hi) // 2
        advance = columns["group"][np.minimum(mid, len(columns["group"]) - 1)] < known
        lo = np.where(advance & (lo < hi), mid + 1, lo)
        hi = np.where(advance, hi, mid)
    emitted = (lo < end) & (columns["group"][np.minimum(lo, len(columns["group"]) - 1)] == known)
    route = np.where(emitted, lo, -1)
    same = new.groups == known[:, None]
    retained = same.any(1)
    require(
        np.all(~retained | emitted) and not (same & (new.branches != route[:, None])).any(),
        "original formula not on stated branch",
    )
    return known, route, retained, len(columns["group"])


def omitted_adjustment(proposal, n):
    """Only open the small signed column needed for an offered but entirely pruned formula."""
    root = fit_routes_tiles.ROOT
    receipt = root / "receipt.json"
    require(
        root.resolve() == root.absolute()
        and not receipt.is_symlink()
        and data.digest(receipt) == proposal["plan"],
        "different branch plan",
    )
    doc = json.loads(receipt.read_bytes())
    path = root / "margin.npy"
    require(
        doc["binding"] == fit_routes_tiles.binding()
        and not path.is_symlink()
        and data.digest(path) == doc["files"][path.name],
        "different branch masses",
    )
    log_mass = np.load(path, allow_pickle=False, mmap_mode="r")
    require(log_mass.shape == (n,) and log_mass.dtype == np.float64, "wrong formula mass axis")
    adjustment = mapping.nominate.sweep.products.load_values(proposal["products"], proposal["projection"], n)
    return log_mass, adjustment


def bounds(scores, codes, logz, price, code, shifts, current):
    """Conditional rank bounds from all retained alternatives and interval-censored omitted mass.

    Work in units of the stored unpruned partition. An omitted known target
    consumes at least its low price in every marginal it belongs to. For the
    other unobserved scores disallow any pattern that cannot reach the target
    even from the old cutoff. Contributions above the target are also bounded
    by the total mass in each bit or its complement, without independence.
    """
    k = len(scores)
    total = float(logz[0])
    w = np.exp(scores - total)
    retained = np.r_[w.sum(), w @ rare.BITS[codes]]
    lower, upper = raw.marginals(logz[None], retained[None], np.array([False]))
    old_value = np.exp(price - total)
    tolerance = 0.0 if current < k else TOL
    low, high = old_value * np.exp([-tolerance, tolerance])
    require(low > 0, "unrepresentable target price")
    if current == k:
        require(low <= w[-1], "omitted answer above cutoff")
        membership = np.r_[1.0, rare.BITS[code]]
        lower = np.maximum(0, lower - membership * high)
        upper -= membership * low
        upper[:, 1:] = np.minimum(upper[:, 1:], upper[:, :1])
        require((lower <= upper).all(), "answer exceeds omitted source mass")
    else:
        require(price == scores[current] and code == codes[current], "different incumbent")
    moved = scores + shifts[codes]
    answer = price + shifts[code]
    outside = np.arange(k) != current
    lo = 1 + int((outside & (moved > answer + tolerance)).sum())
    hi = 1 + int((outside & (moved >= answer - tolerance)).sum())
    # Smallest original weight capable of overtaking, separately for each 6-bit pattern.
    need = low * np.exp(shifts[code] - shifts)
    budgets = np.column_stack((upper[0, 0] - lower[0, 1:], upper[0, 1:]))
    allowed = need <= min(w[-1], upper[0, 0])
    for bit in range(6):
        allowed &= need <= budgets[bit, raw.BITS[:, bit].astype(int)]

    def count(budget, pattern):
        if not pattern.any():
            return 0
        return min(k, int(np.floor(budget / need[pattern].min())))

    possible = count(upper[0, 0], allowed)
    for j in range(6):
        on = raw.BITS[:, j]
        possible = min(possible, count(budgets[j, 0], allowed & ~on) + count(budgets[j, 1], allowed & on))
    return dict(
        change=float(shifts[code]),
        margin_vs_original_cut=float(answer - scores[-1]),
        margin_vs_retained_cut=float(answer - moved.min()),
        retained_rank=[lo, hi],
        rank_capped_k_plus_one=[lo, min(k + 1, hi + possible)],
        status="outside" if lo > k else "inside" if hi + possible <= k else "unresolved",
        initial_mass=old_value,
        other_tail_lipid_upper=float(upper[0, 1 + rare.LIPID]),
    )


def cases(old, new, tape, before, after, group, branch, retained, routes, proposal):
    n, k = new.sid.shape
    i = np.arange(n)
    a, b = before.target, after.target
    initial = (a < k) & ((tape.flags[i, np.minimum(a, k - 1)] & LIPID) != 0)
    final = (b < k) & ((new.flags[i, np.minimum(b, k - 1)] & LIPID) != 0)
    mask = initial | final
    removed = fit_routes.search.exclusions([])
    if (mask & ~retained & (branch >= 0)).any():
        masses, additions = omitted_adjustment(proposal, routes)
    result = []
    for row in np.flatnonzero(mask):
        prior, found = int(a[row]), int(b[row])
        sid = old.sid[row, prior] if initial[row] else new.sid[row, found]
        f = int(tape.folds[row])
        record = dict(
            owner=int(old.owners[row]),
            sid=int(sid),
            fold=f,
            supplied=bool(initial[row]),
            raw=bool(final[row]),
            formula_offered=bool(branch[row] >= 0),
            formula_kept=bool(retained[row]),
            banned=bool(sid in removed),
        )
        result.append(record)
        if initial[row]:
            record["native_supplied_rank"] = prior + 1
        if final[row]:
            record["raw_rank"] = found + 1
            record["native_margin_vs_supplied_cut"] = float(new.native[row, found] - old.scores[row, -1])
        if branch[row] < 0 or record["banned"]:
            continue
        if retained[row]:
            col = int(np.flatnonzero(new.groups[row] == group[row])[0])
            mass, adjustment = new.log_mass[row, col], new.adjustment[row, col]
        else:
            mass, adjustment = masses[branch[row]], additions[branch[row]]
        if initial[row]:
            record["reconstructed"] = float(tape.prices[row, prior] + mass + adjustment)
        if final[row]:
            price, code = new.scores[row, found], new.flags[row, found]
        else:
            price, code = record["reconstructed"], tape.flags[row, prior]
        require(new.valid[row, -1], "expected full competition on lipid cases")
        record.update(
            flags=int(code),
            formula_log_mass=float(mass),
            adjustment=float(adjustment),
            price=float(price),
            original_margin=float(price - new.scores[row, -1]),
            alternatives={
                arm: bounds(
                    new.scores[row],
                    new.flags[row],
                    new.mass[row],
                    price,
                    code,
                    tape.shifts[f - 1, rare.ARMS.index(arm)],
                    found,
                )
                for arm in ("partial", "lipid_zero")
            },
        )
    return result


def reference(name, pin):
    path = issue.ROOT / name
    require(not path.is_symlink() and data.digest(path) == pin, "changed previous grade")
    return json.loads(path.read_bytes())


def audit():
    old_grade = reference("grade.json", CONDITIONAL)
    new_grade = reference("raw.json", PHYSICAL)
    tape, doc = issue.load(supplied.PIN)
    old = source.load_fit()
    before = judge.attach(old)
    after = fit_routes_target.load(TARGET)
    new = fit_routes_menu.load(after.menu)
    proposal = json.loads((fit_routes_menu.ROOT / "receipt.json").read_bytes())["binding"]["proposal"]
    require(
        old.role == new.role == "fit"
        and new.sha256 == new_grade["menu"] == raw.MENU
        and old.sha256 == doc["menu"] == proposal["donor_menu"]
        and proposal["prior"] == issue.FIT
        and old_grade["tape"] == new_grade["tape"] == supplied.PIN
        and old_grade["targets"] == before.sha256 == doc["targets"]
        and new_grade["targets"] == after.sha256
        and data.sha(old.owners) == doc["owners"]
        and np.array_equal(old.owners, new.owners)
        and np.array_equal(before.indexed, after.indexed)
        and np.array_equal(before.family, after.family)
        and np.array_equal(tape.folds, after.folds)
        and not tape.shifts[:, 0].any()
        and not tape.flags[~old.valid].any(),
        "different prices, observations or outcome authority",
    )
    left, right = align(old.sid, new.sid)
    first, second = targets(old, before), targets(new, after)
    answer = rel_bank.sids(old.bits.bank, rel_bank.answers(old.bits.bank))
    require(
        np.all((first < 0) | (first == answer)) and np.all((second < 0) | (second == answer)),
        "alternative metric representative",
    )
    common = (first >= 0) & (second >= 0)
    require(
        np.array_equal(left[common, before.target[common]], after.target[common])
        and np.array_equal(right[common, after.target[common]], before.target[common])
        and np.all(left[(first >= 0) & ~common, before.target[(first >= 0) & ~common]] == -1)
        and np.all(right[(second >= 0) & ~common, after.target[(second >= 0) & ~common]] == -1),
        "inconsistent physical answer crossing",
    )
    group, branch, kept, n = formula_addresses(old, new, proposal["projection"])
    proof = comparison(old, new, tape, left, group)
    require(proof["passed"], f"crossing mismatch {proof}")
    folds = tape.folds
    pre = np.exp(new.mass[:, 1:].astype(float) - new.mass[:, :1]).clip(0, 1)
    counts = partition(
        folds,
        dict(
            supplied=(first >= 0),
            raw=(second >= 0),
            common=common,
            formula_offered=(branch >= 0),
            formula_kept=kept,
            exits=(first >= 0) & ~common,
            entries=(second >= 0) & ~common,
            shared_slots=(left >= 0).sum(1),
            supplied_slots=old.valid.sum(1),
            raw_slots=new.valid.sum(1),
            precut=pre,
            precut_exposed=np.isfinite(new.mass[:, 1:]),
        ),
    )
    a = weighted(old, tape.prices, tape.flags, left, before, folds, common)
    b = weighted(new, new.scores, new.flags, right, after, folds, common, raw_axis=True)
    for summary, truth, expected in (
        (a, old_grade["reached"], old_grade["summary"]["original"]["mass_if_reached"]),
        (b, new_grade["support"]["reached"], new_grade["support"]["expected_given_hit"]),
    ):
        rows = summary["exclusive"] + summary["shared"]
        require(
            np.array_equal(np.sum([r["answers"] for r in rows], axis=0), truth)
            and np.allclose(np.sum([r["given_hit"] for r in rows], axis=0), expected, atol=1e-7, rtol=0),
            "could not reproduce signed grade",
        )
    require(np.allclose(pre.sum(0), new_grade["support"]["expected"], atol=1e-7, rtol=0), "wrong raw masses")
    return dict(
        schema="casmi.fit.rare.crossing.v1",
        references=[CONDITIONAL, PHYSICAL],
        supplied=supplied.PIN,
        raw=TARGET,
        fit=issue.FIT,
        fields=doc["binding"]["fields"],
        receiver_folds=[1, 2, 3, 4],
        reconstruction=proof,
        checks=dict(price=TOL, marginal=raw.SENSITIVITY),
        counts=counts,
        supplied_mass=a,
        raw_mass=b,
        lipid=cases(old, new, tape, before, after, group, branch, kept, n, proposal),
        sources={
            m.__name__: data.digest(m.__file__)
            for m in (
                supplied,
                raw,
                source,
                issue,
                rare,
                mapping,
                judge,
                fit_routes_target,
                fit_routes_menu,
            )
        },
        producer=data.digest(__file__),
        allow_promotion=False,
        allow_evaluation=False,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        report = audit()
    report.update(usage=usage.process(), scope=scope.report())
    path = issue.ROOT / "crossing.json"
    payload = json.dumps(report, indent=2, allow_nan=False)
    with path.open("x") as f:
        f.write(payload)
    path.chmod(0o444)
    print("crossing", data.digest(path), report["usage"], report["scope"])
    print(report["reconstruction"])
    for f in range(4):
        print("fold", f + 1, report["counts"][f])
