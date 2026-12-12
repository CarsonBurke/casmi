"""Check incremental reach of signed branch proposals. Never return labels to a proposer."""

import argparse

import numpy as np

from casmi import chem, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.inverse import completion_raw_export as export
from scripts.discovery import valence_exchange_score as stage
from scripts.discovery import writer_balanced_grade as grade
from scripts.discovery import writer_frontier
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

src = stage.src


def rank(n, owner, hit, values):
    """Highest ranked metric-key witness, paying ties in issued order. Aliases spend slots."""
    result = np.zeros(n, np.int32)
    if len(owner):
        order = np.lexsort((-values, owner))
        keys = owner[order]
        positions = np.arange(len(keys)) - np.searchsorted(keys, keys) + 1
        winners = hit[order]
        who, keep = np.unique(keys[winners], return_index=True)
        result[who] = positions[winners][keep]
    return result


def run(pin):
    root = src.ROOT
    lock = read_receipt(root / "prices.json", pin)
    require(lock["code"] == digest(stage.__file__) and not lock["promotion"], "foreign reader")
    doc, x = stage.ledger(lock["proposals"])
    prices = src.io.load(root / "scores.npz", lock["scores"]).native
    require(prices.shape == x.mode.shape and np.isfinite(prices).all(), "missing scores")
    raw = np.memmap(checked(root / "proposals" / "data", doc["data"]), mode="r", dtype=np.int32)
    require(len(raw) == x.off[-1], "incomplete certificates")
    role = src.ROLE
    previous = read_receipt(src.io.ROOT / role / "grade.json", writer_frontier.GRADES[role])
    db, support, p = grade.issue.sealed(role, src.transfer.PRICES)
    y, _ = grade.judge.prev.openings(role, db)
    family, keys, known, _, sk = grade.labels.receivers(role)
    require(
        previous["pin"] == src.transfer.PRICES
        and previous["owners"] == doc["owners"] == sha(db.owners)
        and previous["family"] == sha(family)
        and previous["truth"] == sha(keys)
        and np.array_equal(known, y["known"]),
        "foreign control",
    )
    hits, audit = grade.target(db, support, sk, keys)
    live = np.isfinite(p.external)
    baseline = (hits & live).any(1)
    require(
        audit == previous["match"] and (baseline & y["mask_unindexed"]).sum() == 25, "different incumbents"
    )
    owner = np.repeat(x.rows, np.diff(x.ptr))
    idx = np.flatnonzero((x.sk == 0) | (x.sk == sk[owner]))
    words = export.literals(raw, x.off, idx, grant())
    resolved = chem.metric_keys([word or None for word in words], workers=grant())
    exact = np.zeros(len(owner), bool)
    exact[idx] = resolved == keys[owner[idx]]
    # Preserve the original 1,438 axis across all rank, stratum and credit calculations.
    n = len(keys)
    rank_table = {}
    for name, cell in (("direct", x.mode == 0), ("incremental_hub", x.mode > 0), ("union", x.mode >= 0)):
        rank_table[name] = rank(n, owner[cell], exact[cell], prices[cell])
    masks = grade.judge.prev.judge.split(y, "mask_")
    true_formula = grade.composition(known, p.formula)
    selected = p.group[np.arange(n), p.external.argmax(1)]
    gate = (true_formula >= 0) & (true_formula == selected) & live.any(1)
    rows = {}
    for name in (
        "all",
        "unindexed",
        "unindexed_clear",
        "unindexed_known",
        "unindexed_unknown",
        "tims",
        "enveda-180",
    ):
        if name in masks:
            rows[name] = masks[name]
    rows["tims_unindexed"] = masks["tims"] & masks["unindexed"]
    rows["indexed_unavailable"] = ~masks["unindexed"] & ~baseline
    stats = {}
    for name, cell in rows.items():
        new = cell & ~baseline
        result = dict(
            n=int(cell.sum()),
            incumbent=int((cell & baseline).sum()),
            known_chosen_missed=int((new & gate).sum()),
        )
        for mode, loc in rank_table.items():
            rank_new = loc[new & (loc > 0)]
            result[mode] = dict(
                any=int((cell & (loc > 0)).sum()),
                new=len(rank_new),
                new_at_128=int((rank_new <= 128).sum()),
                new_at_25=int((rank_new <= 25).sum()),
                new_first=int((rank_new == 1).sum()),
                rr_sum=float((1 / rank_new[rank_new <= 25]).sum()),
            )
        stats[name] = result
        print(name, result, flush=True)
    return dict(
        prices=pin,
        prior=writer_frontier.GRADES[role],
        code=digest(__file__),
        screened=len(idx),
        matches=int(exact.sum()),
        summary=stats,
        role=role,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin")
    with usage.Scope() as scope:
        src.io.publish(src.ROOT / "grade.json", scope, **run(parser.parse_args().pin))
