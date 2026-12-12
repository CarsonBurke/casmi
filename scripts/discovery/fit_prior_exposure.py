"""FIT-only audit of 38539's inherited exclusion rule. No weights or predictions exported."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from casmi import metric, usage
from scripts.discovery import (
    isomer_support_issue as first,
)
from scripts.discovery import (
    rel_bank,
    rel_issue,
    rel_issue_release,
    rotation_plan,
    rotation_support,
)
from scripts.discovery.rotation_plan import EPOCHS, require

TRANSFER = Path("data/tmp/discovery_transfer_residual_20261212")
TRANSFER_PIN = "68664e894da21229aa3a7d6ced33d394cc4d43e75e16f49399e398b914cce123"
OOF = Path("data/tmp/discovery_rel_oof_20261212/fit.json")
SCHEDULE = "6be220c52d91adb6e553250fa92af2f69de9332055be6f6f9fae66a7a92b70e2"
K = first.K


def read(path, pin):
    raw = path.read_bytes()
    require(not path.is_symlink() and first._sha(np.frombuffer(raw, np.uint8)) == pin, "changed receipt")
    return raw


def assignments(bank, lex):
    """Read only the 70,902 FIT assignment bytes. No panel-wide declarations or evaluation labels."""
    receipt = json.loads(read(TRANSFER / "fit/fit.json", TRANSFER_PIN))["contract"]
    require(receipt["upstream"]["menu"] == rel_issue_release.FIT, "different menus")
    fold = np.frombuffer(read(TRANSFER / "fold.u8", receipt["folds"]), np.uint8)
    route = (fold >= 3).astype(np.uint8)
    doc = json.loads(read(OOF, rel_issue_release.OOF))
    spec = doc["contract"]
    require(
        spec["owners"] == first._sha(bank.owners)
        and np.array_equal(np.unique(fold), np.arange(1, 5))
        and spec["routes"] == first._sha(route)
        and spec["teachers"] == [[0, 1, 2], [0, 3, 4]]
        and spec["epochs"] == EPOCHS
        and len(doc["fits"]) == 2,
        "wrong role",
    )
    group = np.argsort(lex)[bank.group]
    budgets = []
    for i, fit in enumerate(doc["fits"]):
        train = route != i
        sched = fit["schedule"]
        require(
            fit["binding"]["owners"] == first._sha(bank.owners[train])
            and fit["binding"]["groups"] == first._sha(group[train].astype("<i8"))
            and sched["rotation"] == rotation_support.RECEIPT_SHA
            and sched["rotation_schedule"] == SCHEDULE,
            "wrong complementary producer",
        )
        budgets.append(sched["without_sharing"])
    return fold, route, budgets


def draw(bank, slots, exclude, groups, *, verify=False):
    """Replay selected formulas only. Return epochs per compact catalogue slot, padded by one zero."""
    native = np.diff(bank.off)[groups]
    offset = np.r_[0, native.cumsum()]
    origin = np.full(len(bank.formula), -1, np.int64)
    require(np.all(native > 0) and len(np.unique(groups)) == len(groups), "invalid draw groups")
    origin[groups] = offset[:-1]
    take = exclude & (slots >= 0) & (origin[bank.group] >= 0)
    g = bank.group[take]
    holes = np.sort(slots[take] - bank.off[g] + origin[g])
    formula = bank.formula[groups]
    x = SimpleNamespace(formula=formula, **first.sample(formula, bank.rep_start[groups], native, holes))
    order, extra = rotation_plan.sample(x, holes)
    if verify:
        require(
            first._sha(holes) == rotation_support.EXCLUDED_SHA
            and first._sha(x.address) == first.SAMPLE_SHA
            and first._sha(order) == rotation_support.ORDER_SHA
            and first._sha(extra) == rotation_support.ADDRESS_SHA,
            "different exclusion set or catalogue draws",
        )

    # Rotation is a cyclic k-window. Every entry sees floor(24*k / size)
    # full cycles, and a prefix gets one extra hit. The first k entries are
    # permuted within the first draw only, which cannot change that count.
    offsets, _, tail = rotation_plan.geometry(x)
    k = np.diff(x.off)
    size = np.diff(offsets)
    epochs = np.zeros(int(bank.off[-1]) + 1, np.uint8)
    physical = np.concatenate((x.address, extra))
    for start in range(0, len(groups), 1024):
        stop = min(start + 1024, len(groups))
        a, b = offsets[start], offsets[stop]
        idx = np.repeat(np.arange(start, stop), size[start:stop])
        local = np.arange(a, b) - offsets[idx]
        ordinal = order[a:b].astype(np.int64)
        source = np.where(ordinal < k[idx], x.off[idx], tail[idx] - k[idx]) + ordinal
        absolute = physical[source] - x.rep_start[idx] + bank.off[groups[idx]]
        cycles, remainder = np.divmod(EPOCHS * k[idx], size[idx])
        epochs[absolute] = cycles + (local < remainder)
    require(
        np.count_nonzero(epochs) == len(order)
        and not epochs[slots[exclude]].any()
        and not epochs[-1]
        and np.array_equal(np.add.reduceat(epochs[:-1], bank.off[:-1], dtype=np.int64)[groups], EPOCHS * k),
        "wrong physical contact count",
    )
    return epochs


def population(bank, slots, train):
    """Count formulas once per training role, including absent answers and exhausted groups."""
    n = np.diff(bank.off)

    def count(mask):
        return np.bincount(bank.group[mask], minlength=len(n))

    direct = count(train & (slots >= 0))
    held = count(~train & (slots >= 0))
    scores, fits = count(~train), count(train)
    q = n - direct
    p = q - held
    require((p >= 0).all(), "inconsistent witness counts")
    supported = fits > 0
    affected = supported & (held > 0)
    k = np.minimum(q, K)
    m = np.minimum(p, K)
    omitted = held / np.maximum(q, 1)
    advantage = np.where(
        p > 0, np.log(np.maximum(q, 1) / np.maximum(k, 1)) - np.log(np.maximum(p, 1) / np.maximum(m, 1)), 0
    )
    old = np.minimum(p, K * EPOCHS)
    new = np.minimum(q, K * EPOCHS)
    seen = np.where(supported, new * omitted, 0)
    report = dict(
        supported_owners=int(scores[supported].sum()),
        exposed_answers=int(held[supported].sum()),
        formulas=int(affected.sum()),
        fits=int(fits.sum()),
        affected_fits=int(fits[affected].sum()),
        empty_fits=int(fits[affected & (p == 0)].sum()),
        changed_weight_fits=int(fits[(advantage > 0) & (p > 0)].sum()),
        total_log_weight_increase=float(fits @ advantage),
        max_log_weight_increase=float(advantage[supported].max(initial=0)),
        sum_omitted_mass=float(fits @ omitted),
        expected_first_contacts=float((k * omitted)[supported].sum()),
        expected_rotated_contacts=float(seen.sum()),
        expected_distinct_comparisons=float(fits @ seen),
        expected_comparisons=float(EPOCHS * (fits @ (k * omitted))),
        actual_budget=int(EPOCHS * (fits @ m)),
        strict_budget=int(EPOCHS * (fits @ k)),
        all_negatives=int(scores @ n - held.sum()),
        supported_negatives=int((scores * n - held)[supported].sum()),
        actual_eligible_negatives=int((scores * p)[supported].sum()),
        strict_eligible_negatives=int((scores * q - held)[supported].sum()),
        actual_sampled_negatives=int((scores * old)[supported].sum()),
        strict_sampled_positions=int((scores * new)[supported].sum()),
    )
    return report, supported, affected, p


def filtered_rr(scores, answer, allowed):
    """Keep the original retained menu. Lost answers and empty rows have zero credit."""
    live = answer & allowed
    truth = scores[np.arange(len(scores)), answer.argmax(1)]
    above, tied = metric.place(scores, truth[:, None])
    better = (above & allowed).sum(1)
    equal = (tied & allowed & ~answer).sum(1)
    return metric.expected_rr(better, equal) * live.any(1)


def compare(bank, slots, route, which, actual, nominated, prices):
    """No use of outcomes to select model, threshold or candidate. Count both fixed contact masks."""
    train = route != which
    rows = np.flatnonzero(~train)
    g = bank.group[rows]
    result, supported, affected, p = population(bank, slots, train)
    strict = draw(bank, slots, train, np.flatnonzero(affected))
    t = np.where(affected[g], strict[slots[rows]], 0)
    n_train = np.bincount(bank.group[train], minlength=len(p))
    result.update(
        drawn_answers=int((t > 0).sum()),
        comparisons=int(n_train[g] @ t),
        distinct_comparisons=int(n_train[g] @ (t > 0)),
        strict_sampled_negatives=result["strict_sampled_positions"] - int((t > 0).sum()),
    )
    owner = np.zeros_like(actual)
    found = slots >= 0
    owner[slots[found]] = 1 + train[found].astype(np.uint8)
    counts = {}
    masks = ("all", "top25", "best_wrong", "wrong_leader")
    cells = {k: np.zeros((2, len(p)), np.int64) for k in masks}
    arm_rr = np.zeros((len(rows), 3))
    for start in range(0, len(rows), 2048):
        block = slice(start, start + 2048)
        ids, group = rows[block], g[block]
        sid, z = nominated[ids], prices[ids]
        valid = sid >= 0
        slot = np.where(valid, sid + (bank.off[group] - bank.rep_start[group])[:, None], -1)
        own = (slot == slots[ids, None]) & valid
        eligible = supported[group, None] & valid
        old = (actual[slot] > 0) & eligible
        new = np.where(affected[group, None], strict[slot] > 0, old)
        state = owner[slot]
        require(not (old & (state > 0)).any() and not (new & (state == 2)).any(), "excluded rival sampled")
        for col, keep in enumerate((valid, valid & ~old, valid & ~new)):
            arm_rr[block, col] = filtered_rr(z, own, keep)
        neg = valid & ~own
        rank = np.arange(z.shape[1])
        best = rank == neg.argmax(1)[:, None]
        for key, mask in zip(masks, (neg, neg & (rank < 25), neg & best, neg & (rank == 0)), strict=True):
            use = mask & eligible
            for label, flag in (
                ("positions", mask),
                ("supported", use),
                ("other_held", use & (state == 1)),
                ("direct", use & (state == 2)),
                ("eligible", use & (state == 0)),
                ("actual", use & old),
                ("strict", use & new),
                ("changed", use & (old != new)),
            ):
                name = f"{key}_{label}"
                counts[name] = counts.get(name, 0) + int(flag.sum())
            # Same draw across both routes and all owners of this formula.
            np.add.at(cells[key][0], group, (use & (state == 0)).sum(1))
            np.add.at(cells[key][1], group, (use & old).sum(1))
        for name, flag in (
            ("retained", own),
            ("contacts_retained", own & new),
            ("contacts_leader", own & new & (rank == 0)),
            ("correct_leader", own & (rank == 0)),
            ("true_supported", own & eligible),
        ):
            counts[name] = counts.get(name, 0) + int(flag.sum())
    require(
        np.all(arm_rr[:, 1] >= arm_rr[:, 0])
        and counts["all_supported"]
        == counts["all_direct"] + counts["all_other_held"] + counts["all_eligible"],
        "invalid menu accounting",
    )
    return result | counts, rows, t, arm_rr, cells, p


def suppression(cells, p):
    """Compare actual contact to uniform exposure at the observed formula mix."""
    eligible, contact = cells[:, p > EPOCHS * K]
    expected = eligible * (EPOCHS * K / p[p > EPOCHS * K])
    n = int((eligible > 0).sum())
    require(n >= 2 and expected.sum() > 0, "no informative compositions")
    ratio = contact.sum() / expected.sum()
    se = np.sqrt(n / (n - 1) * np.sum((contact - ratio * expected) ** 2)) / expected.sum()
    return dict(
        formulas=n,
        eligible=int(eligible.sum()),
        actual=int(contact.sum()),
        expected=float(expected.sum()),
        ratio=float(ratio),
        cluster_se=float(se),
    )


def run():
    menu = rel_issue.load_fit()
    bank = menu.bits.bank
    slots = rel_bank.answers(bank)
    lex = np.unique(bank.formula, axis=0, return_index=True)[1]
    fold, route, budgets = assignments(bank, lex)
    actual = draw(bank, slots, np.ones(len(slots), bool), lex, verify=True)
    require(not actual[slots].any(), "training contact with omitted answers")
    contacts = np.zeros(len(route), np.uint8)
    rr = np.zeros((len(route), 3))
    total = {}
    cells = {}
    for i in (0, 1):
        info, rows, t, values, bins, p = compare(bank, slots, route, i, actual, menu.sid, menu.scores)
        require(info["actual_budget"] == budgets[i], "changed training interaction count")
        contacts[rows], rr[rows] = t, values
        for key, value in info.items():
            total[key] = (
                total.get(key, 0) + value if not key.startswith("max_") else max(value, total.get(key, 0))
            )
        for key, counts in bins.items():
            cells[key] = cells.get(key, 0) + counts
        print("route", i, "held contacts", info["drawn_answers"], "of", info["exposed_answers"])
    print("totals", json.dumps(total, sort_keys=True))
    print("per_fit_omitted", total["sum_omitted_mass"] / total["fits"])
    print("per_draw_omitted", total["expected_comparisons"] / total["strict_budget"])
    print("per_fit_log_weight_increase", total["total_log_weight_increase"] / total["fits"])
    print("contact epochs", np.bincount(contacts).tolist())
    print(
        "exposure compared with matched formula", json.dumps({k: suppression(c, p) for k, c in cells.items()})
    )
    for name, mask in (
        ("all", fold > 0),
        *((f"fold{i}", fold == i) for i in range(1, 5)),
        ("drawn", contacts > 0),
        ("not_drawn", contacts == 0),
    ):
        print(
            name,
            int(mask.sum()),
            int((contacts[mask] > 0).sum()),
            "RR@25 actual / global mask / strict mask",
            rr[mask].mean(0).round(8).tolist(),
        )


if __name__ == "__main__":
    with usage.Scope() as scope:
        run()
    print(usage.process(), scope.report())
