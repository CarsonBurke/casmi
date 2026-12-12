"""Aggregate unlabelled high-density edits under identical support and precursor controls."""

from time import perf_counter

import numpy as np

from casmi import chem, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import analog_memory_quartets as quartets
from scripts.discovery import analog_memory_visible_verify as verify
from scripts.discovery import inverse_writer as io
from scripts.discovery import observed_issue_rank as identities
from scripts.discovery import observed_physical_products as menu
from scripts.discovery.frontier_real import require
from scripts.discovery.rotation_grade_issue import read_receipt

PIN = "0d0ecb777b377821814cbb3e36b4f363532a563bf496785b98fdeb8b801c0f18"
QUARTETS = "c51906cd9120eb481709e017ba492edd3364daeedbeef2cce93936fa7acb148d"
rank, screen = verify.rank, verify.screen
catalogue = verify.scan.source.catalogue
LEVELS = np.array([2, 3, 4, 5, 6, 8, 10, 12, 16, 20])


def binding():
    return dict(
        visible=PIN,
        comparison=QUARTETS,
        offers=menu.PRODUCTS,
        law=quartets.binding(),
        key_tables=identities.KEY_TABLES,
        identities=io.digest(identities.__file__),
        producer=io.digest(__file__),
        formula=catalogue.PINS["formula_key"],
        axis=catalogue.PINS["formula_group"],
        thresholds=LEVELS.tolist(),
        promotion=False,
        labels=False,
    )


def aliases(doc, rows, x, grid):
    """Certify potential catalogue contacts among the four-or-more parent hypotheses."""
    sk = rows["skeleton"]
    listed = rows["listed"].copy()
    active = np.unique(rows["slots"][x["counts"][:, -1] >= 4])
    check = active[~listed[active]]
    raw = verify.raw(doc, rows)
    words = verify.export.literals(raw, rows["offset"], check, grant())
    invalid = np.zeros(len(listed), bool)
    invalid[check] = [not s for s in words]
    used = np.flatnonzero(rows["ambiguous"])
    keys = chem.metric_keys([words[i] or None for i in np.searchsorted(check, used)], workers=grant())
    invalid[used] |= keys == b""
    if len(used):
        for name, pin in identities.KEY_TABLES.items():
            require(catalogue.sha(catalogue.ISO / (name + ".npy")) == pin, "changed catalogue alias table")
        table = catalogue._read("skel")
        db, _ = verify.contacts.contacts(table[: grid.off[-1]], np.unique(sk[used]))
        group = np.searchsorted(grid.off, db, side="right") - 1
        keep = (db < grid.off[group] + grid.reps[group]) & ~np.isin(
            db, verify.proof.observed_search.exclusions("test")
        )
        require(keep.sum() == doc["audit"]["db"], "changed alias inventory")
        listed[used] = np.isin(keys, identities.witnesses(db[keep]))
    return (listed | invalid)[rows["slots"]], dict(
        checks=len(check),
        invalid=int(invalid.sum()),
        resolved=len(used),
        blocked=int((listed & ~rows["listed"]).sum()),
    )


def visible_mass(q, x):
    counts = x["counts"][:, -1]
    ptr, key, mass, _ = rank.kernel.representatives(
        x["path"], x["request"], q["eq"], q["skeleton"], q["score"], q["sid"], x["legal"], counts
    )
    _, ix, freq = np.unique(key, return_inverse=True, return_counts=True)
    pair = np.bincount(
        np.repeat(np.arange(len(counts)), np.diff(ptr)), weights=1.0 / freq[ix.ravel()], minlength=len(counts)
    )
    require(np.allclose(mass, x["opportunity"][:, -1], atol=1e-8, rtol=1e-6), "incoherent physical exposure")
    four, six = quartets.law.disjoint(ptr, key, len(q["eq"]), counts, pair)
    return quartets.law.gains(mass, pair, four, six)[0]


def previous():
    doc = read_receipt(quartets.ROOT / "receipt.json", QUARTETS)
    require(doc["binding"] == quartets.binding(), "incompatible support")
    with np.load(checked(quartets.ROOT / "prices.npz", doc["sha"]), allow_pickle=False) as f:
        at, four, six = f["position"], f["four"], f["six"]
    _, rows = rank.load(quartets.order.projection.PIN)
    pos = rows["order"]
    listed = np.empty(len(pos), bool)
    listed[pos] = ~np.isfinite(rows["scores"][quartets.PAIR])
    gain = np.zeros(len(pos), np.float64)
    gain[pos[at]] = quartets.law.gains(rows["power"][at], rows["pair"][at], four, six)[0]
    return listed, gain


def data(grid, q, x, key, index):
    positions = np.flatnonzero(x["counts"][:, -1] >= 2)
    owner = np.searchsorted(x["ptr"][1:], positions, side="right")
    request = x["request"][x["path"][positions]]
    eq = q["eq"][request]
    groups = np.searchsorted(grid.off, q["sid"][eq], side="right") - 1
    formula = grid.formula[groups].astype(np.int16) + verify.scan.source.law.DELTA[q["shift"][eq]]
    target = catalogue.formula_keys(formula)
    lookup = np.minimum(np.searchsorted(key, target), len(key) - 1)
    mapped = np.where(key[lookup] == target, index[lookup].astype(np.int64), -1)
    known = mapped >= 0
    require(np.array_equal(formula[known], grid.formula[mapped[known]]), "formula key collision")
    high = np.full(len(q["ptr"]) - 1, -np.inf)
    np.maximum.at(high, np.repeat(np.arange(len(high)), np.diff(q["ptr"])), q["evidence"])
    near = q["evidence"][request] >= high[owner] - np.log(10.0)
    return positions, owner, mapped, near


def compare(x, q, grid, info, menus, receipt, listed, gain, mapped):
    key, index = map(catalogue._read, ("formula_key", "formula_group"))
    j, owner, groups, near = data(grid, q, x, key, index)
    count = x["counts"][j, -1]
    require(np.array_equal(count >= 4, gain[j] > 0), "changed quartet support")
    selected, total = {}, 0
    for role, record in info.items():
        n = record["n"]
        m = menus[role]["products"]
        require(receipt["roles"][role]["owners"] == record["roster"] and len(m.sid) == n, "owner mismatch")
        subset = (owner >= total) & (owner < total + n)
        local = owner[subset] - total
        total += n
        width = np.int64(len(grid.formula)) + 1
        known = groups[subset] >= 0
        subset_groups = (np.arange(n, dtype=np.int64)[:, None] * width + m.groups)[m.valid]
        measured = known & np.isin(local * width + groups[subset], subset_groups, kind="sort")
        active = count[subset]
        log_gain = gain[j[subset]]
        strong = log_gain >= np.log(2.0)
        matched = near[subset]
        issued = ~listed[j[subset]]
        permitted = ~mapped[j[subset]]
        scope = dict(
            total=active > 0,
            listed=~issued,
            absent=issued,
            absent_with_formula=issued & known,
            absent_other_formula=issued & known & ~measured,
            absent_no_formula=issued & ~known,
            absent_measured=issued & measured,
            absent_measured_near=issued & measured & matched,
            absent_no_formula_near=issued & ~known & matched,
            absent_near=issued & matched,
            absent_strong=issued & strong,
            absent_strong_near=issued & strong & matched,
            absent_strong_near_measured=issued & strong & matched & measured,
        )
        if role == "test":
            # Below four the alias screen was not acquired.
            eligible = permitted & (active >= 4)
            scope.update(
                verified_high=eligible,
                verified_high_near=eligible & matched,
                verified_strong=eligible & strong,
                verified_strong_near=eligible & strong & matched,
                verified_strong_measured=eligible & strong & measured,
                verified_strong_near_measured=eligible & strong & measured & matched,
            )
        stat = {}
        for name, subset_mask in scope.items():
            hist = np.bincount(active[subset_mask], minlength=LEVELS.max() + 1)
            owner_peak = np.zeros(n, np.int32)
            np.maximum.at(owner_peak, local[subset_mask], active[subset_mask])
            stat[name] = dict(
                positions=hist[::-1].cumsum()[::-1][LEVELS].tolist(),
                owners=(owner_peak[:, None] >= LEVELS).sum(0).tolist(),
                max_count=int(owner_peak.max()),
                max_log=float(log_gain[subset_mask].max(initial=0)),
            )
        selected[role] = dict(n=n, observed=int(m.valid.any(1).sum()), groups=stat)
    require(total == len(x["ptr"]) - 1, "incomplete comparison panel")
    return selected


def issue():
    start = perf_counter()
    doc, rows = verify.load(PIN)
    _, x = screen.load(verify.PIN)
    _, q = screen.selected.load(screen.PIN)
    grid = verify.proof.observed_search.catalogue()
    menus, receipt = menu.gate.load(menu.PRODUCTS)
    checked_ids, report = aliases(doc, rows, x, grid)
    resolved = perf_counter()
    new = compare(
        x,
        q,
        grid,
        dict(test=dict(n=400, roster=doc["owners"])),
        menus,
        receipt,
        rows["listed"][rows["slots"]],
        visible_mass(q, x),
        checked_ids,
    )
    older, before = verify.proof.support.load(verify.proof.PIN)
    _, requests = verify.scan.source.load(verify.scan.PIN)
    listed, gain = previous()
    previous_reports = compare(before, requests, grid, older["roles"], menus, receipt, listed, gain, listed)
    return dict(
        binding=binding(),
        alias=report,
        results=dict(**new, **previous_reports),
        alias_s=resolved - start,
        census_s=perf_counter() - resolved,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        doc = issue()
    doc.update(scope=scope.report(), process=usage.process())
    print({k: v for k, v in doc.items() if k not in ("binding", "results")})
    for role, stats in doc["results"].items():
        print(role, stats["n"], stats["groups"]["absent"], stats["groups"]["absent_strong_near"])
    io.stamp(verify.ROOT / "support.json", doc)
