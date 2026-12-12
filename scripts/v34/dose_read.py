"""Fixed per-setting versus per-scan Direct swap diagnostic on the issued development votes."""

import json

import numpy as np

from casmi.eval.replay import paired, require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.v33 import response_energies_domains as domains
from scripts.v33 import response_transfer as transfer
from scripts.v34 import slate_inputs
from scripts.v34.dose_collapse import collapse_doses

HISTORY = "5136a97046ba293923c41608f7f3fa72cad19d7a38e4eb3464c9c6d8f35eb5e7"
CORRECTED = "38cf4d55239d5543f18601734e0833817b2d0b1ee8c3e1ec95c0d4a8dc3c772f"


def pool(ce, channels, votes, off):
    """Split channels inside duels, then give every channel-setting one vote."""
    duel = np.repeat(np.arange(len(off) - 1), np.diff(off))
    keys = np.column_stack((duel, channels))
    order = np.lexsort(keys.T[::-1])
    start = np.r_[0, 1 + np.flatnonzero(np.any(np.diff(keys[order], axis=0), axis=1)), len(order)]
    doses = collapse_doses(ce[order], votes[order], start)
    boundaries = doses.off[np.searchsorted(start, off)]
    return transfer.means(doses.scores, boundaries), np.diff(boundaries)


def grade(fixed, take, margin, **cells):
    return transfer.legacy.readout(
        fixed["start"],
        fixed["score"],
        fixed["truth"],
        fixed["prior_rr"],
        fixed["pairs"][take],
        margin[take],
        fixed["weight"],
        cells,
    )


def run():
    root = transfer.ROOT
    meta = json.loads(checked(root / "receipt.json", transfer.RECEIPT).read_bytes())

    def array(name, folder=root, receipt=meta):
        key = name + ".npy"
        return np.load(checked(folder / key, receipt["files"][key]), allow_pickle=False)

    with np.load(checked(root / "judge.npz", meta["judge"]), allow_pickle=False) as archive:
        fixed = dict(archive)
    off, scan, ids = array("duel_off"), array("off"), array("scan_ids")
    strict = transfer.eligibility(fixed, physics=True)["strict"]
    take = strict & fixed["cross"]
    masked = fixed["masked"]
    require(
        len(ids) == off[-1] == 9212 and take.sum() == 190 and len(masked) == 845 and masked.sum() == 238,
        "unexpected panel",
    )
    signed = transfer.read_predictions(root.parent / "v34_finals_20261211/signed.npz", transfer.SIGNED)
    old = json.loads(checked(root / f"score_{transfer.SIGNED}_physics.json", HISTORY).read_bytes())
    require(old["forward"] == transfer.CLOSURE and old["tape"] == transfer.SIGNED, "wrong control")

    def ordinary(votes):
        return transfer.aggregate(votes, scan, off, fixed["sign"], global_scan=True)

    history = {}
    for name in ("full", "forward"):
        _, report = grade(fixed, take, ordinary(signed[name]))
        require(report["all"] == old["strict"]["summary"]["cross"][name]["all"], "control drift")
        history[name] = report["all"]["net"]

    sp, drift = domains.correct(slate_inputs.transfer_spectra(meta))
    channels = np.column_stack((sp.domain_id, sp.adduct_id, sp.charge))[ids]
    folder = root.parent / "v34_physics_domains_20261211"
    receipt = json.loads(checked(folder / "receipt.json", CORRECTED).read_bytes())
    require(
        receipt["transfer"] == transfer.RECEIPT
        and receipt["raw"] == domains.RAW_SHA
        and receipt["global_channels"][0] == "ll_fwd",
        "wrong corrected tape",
    )
    g = array("global", folder, receipt)
    votes = g[:, 0, 0] - g[:, 1, 0]
    require(
        drift[ids].sum() == 1857 and np.array_equal(votes[~drift[ids]], signed["forward"][~drift[ids]]),
        "unaffected predictions changed",
    )
    baseline = ordinary(votes)
    collapsed, counts = pool(sp.ce[ids], channels, votes, off)
    collapsed *= fixed["sign"]
    repeat = counts < np.diff(off)
    changed = (baseline < 0) != (collapsed < 0)
    require(not (changed & ~repeat).any(), "choice changed outside repeated doses")

    def census(mask):
        owner = fixed["pairs"][:, 0]
        return dict(
            duels=int(mask.sum()),
            owners=len(np.unique(owner[mask])),
            votes=int(np.diff(off)[mask].sum()),
            settings=int(counts[mask].sum()),
            repeats=int((repeat & mask).sum()),
            repeated_owners=len(np.unique(owner[mask & repeat])),
            changed=int((changed & mask).sum()),
            changed_owners=len(np.unique(owner[mask & changed])),
        )

    support = {
        k: census(v)
        for k, v in dict(
            issued=np.ones_like(take), strict=strict, cross=fixed["cross"], strict_cross=take
        ).items()
    }
    outcomes = {"direct": fixed["prior_rr"]}
    reports = {}
    for key, margins in (("scan", baseline), ("dose", collapsed)):
        outcomes[key], reports[key] = grade(fixed, take, margins, repeated=repeat[take])
    r = reports["scan"]["repeated"]
    oracle_gain = r["ceiling"] - r["net"]
    cells = dict(v13_C1C2=~masked, c3=masked, v13_C3=masked)
    paired_rr = paired(
        fixed["family"],
        cells,
        outcomes,
        [("scan", "direct"), ("dose", "direct"), ("dose", "scan")],
        draws=4096,
    )
    return dict(
        history=history,
        support=support,
        reports=reports,
        oracle_gain=oracle_gain,
        scores=paired_rr["scores"]["exact"],
        contrasts={k: v["exact"] for k, v in paired_rr["contrasts"].items()},
    )


if __name__ == "__main__":
    with Scope() as scope:
        result = run()
    print(json.dumps(dict(result=result, usage=process(), scope=scope.report()), allow_nan=False))
