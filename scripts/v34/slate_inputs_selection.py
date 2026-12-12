"""Judge-only attribution of owners lost by the older acquisition screen."""

from __future__ import annotations

import json
from math import comb
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.usage import Scope, process
from scripts.discovery import ion_transfer_ancestry as audit
from scripts.v33.masked_policy import population
from scripts.v34 import slate_inputs as grid
from scripts.v34 import slate_inputs_power as power

POWER = "728549bacbdf9538fb5bfc8e7d2a00cc07063bc9de93717d03ed7ce54ad631e4"


def accounting(scan_owner, conditions, count):
    """Allocate each owner's exclusion over all possible criterion orderings."""
    n = len(conditions)
    required = np.array(list(conditions.values()), bool)
    valid = np.zeros((1 << n, count), bool)
    for mask in range(1 << n):
        accepted = np.all(required[(mask & (1 << np.arange(n))) > 0], axis=0)
        valid[mask, scan_owner[accepted]] = True
    if not valid[0].all():
        raise ValueError("owner without scans")
    result = {}
    for i, name in enumerate(conditions):
        loss = np.zeros(count)
        for mask in range(1 << n):
            if not mask & (1 << i):
                newly_excluded = valid[mask] & ~valid[mask | (1 << i)]
                loss += newly_excluded / (n * comb(n - 1, mask.bit_count()))
        result[name] = loss
    np.testing.assert_allclose(sum(result.values()), ~valid[-1], atol=1e-12)
    return valid[-1], result


def metadata(d, grade, sp):
    panel = population(audit.DATA).sort("uid")
    train, scans, _ = audit.read_ancestors()
    _, raw, md, scan_owner, family = audit.query_data(panel)
    np.testing.assert_array_equal(scan_owner, d["scan_owner"])
    np.testing.assert_array_equal(family, grade["family"])
    np.testing.assert_array_equal(panel["masked_c3"].to_numpy(), grade["masked"])
    observed = set(scans.filter(train["fold"].to_numpy() != 0).select("domain", "adduct").iter_rows())
    criteria = dict(
        fit_instrument_adduct=np.array(
            [pair in observed for pair in md.select("domain", "adduct").iter_rows()]
        ),
        high_res=md["high_res"].to_numpy(),
        recorded_adduct=(md["adduct_id"].to_numpy() >= 0) & (md["adduct"] == raw["adduct"]).to_numpy(),
        positive_ce=(np.isfinite(sp.ce) & (sp.ce > 0)).any(1),
    )
    np.testing.assert_array_equal(np.logical_and.reduce(list(criteria.values())), d["supported"])
    kept, allocation = accounting(scan_owner, criteria, len(panel))
    # Owners may have multiple acquisitions. Preserve a joint source as one cell.
    md_lib = pl.read_parquet(
        grid.checked(audit.DATA / audit.domains.S, audit.domains.INPUTS[audit.domains.S]), columns=["lib"]
    )[md["row"]]
    labels = (
        md_lib.with_columns(owner=pl.Series(scan_owner))
        .group_by("owner")
        .agg(pl.col("lib").unique().sort().str.join("+"))
        .sort("owner")
    )
    np.testing.assert_array_equal(labels["owner"].to_numpy(), np.arange(len(panel)))
    return kept, allocation, labels["lib"].to_numpy()


def summarize(owners, kept, allocation, gain, masked):
    dropped = owners & ~kept
    return dict(
        owners=int(owners.sum()),
        masked=int((owners & masked).sum()),
        dropped=int(dropped.sum()),
        masked_dropped=int((dropped & masked).sum()),
        potential=float(gain[owners].sum()),
        omitted=float(gain[dropped].sum()),
        owner_contribution={k: float(v[owners].sum()) for k, v in allocation.items()},
        gain_contribution={k: float(v[owners] @ gain[owners]) for k, v in allocation.items()},
    )


def run():
    root = grid.ROOT
    report = json.loads(grid.checked(root / "power.json", POWER).read_bytes())
    grid.checked(Path(power.__file__), report["code"])
    meta = json.loads(grid.checked(root / "receipt.json", power.PROJECTION).read_bytes())
    audit_meta = json.loads(grid.checked(root / "ancestry.json", power.ANCESTRY).read_bytes())
    d, sp = grid.load(power.PROJECTION)
    with np.load(grid.checked(root / "judge.npz", meta["judge"]), allow_pickle=False) as f:
        grade = dict(f)
    with np.load(grid.checked(root / "masks.npz", audit_meta["masks"]), allow_pickle=False) as f:
        masks = dict(f)
    kept, allocation, labels = metadata(d, grade, sp)
    np.testing.assert_array_equal(kept, masks["condition_owner"])
    values = power.rr_slots(d["start"], grade["score"])
    summary = {}
    for name, owners, endpoints in power.scopes(d, masks):
        if name not in {"all", "strict", "strict_complete", "skeleton", "unseen_formula"}:
            continue
        gain = power.limits(
            d["start"], values, grade["truth"], grade["prior_rr"], endpoints & owners[d["owner"]]
        )[0]
        amount = gain * grade["weight"]
        require(
            abs(amount.sum() - report["results"][name]["effects"]["free"]["gain"]) < 1e-12,
            "changed opportunity",
        )
        slices = {"overall": owners, "members": owners & ~grade["masked"], "masked": owners & grade["masked"]}
        slices.update({label: owners & (labels == label) for label in np.unique(labels)})
        summary[name] = {
            k: summarize(use, kept, allocation, amount, grade["masked"]) for k, use in slices.items()
        }
    path = root / "selection.json"
    with path.open("x") as f:
        json.dump(
            dict(power=POWER, source=grid.sha(Path(__file__)), cells=summary), f, indent=2, allow_nan=False
        )
    print(grid.sha(path), process())
    for name in ("all", "strict", "strict_complete"):
        print(name, summary[name]["overall"])
        for k, cell in summary[name].items():
            print(k, cell["owners"], cell["dropped"], round(cell["potential"], 6), round(cell["omitted"], 6))


if __name__ == "__main__":
    with Scope() as usage:
        run()
    print(usage.report())
