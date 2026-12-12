"""All-owner conservative charging of blind measured formula rescue."""

import argparse
import json

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import rel_completion_raw_ceiling as prior
from scripts.discovery import series_rescue as issue
from scripts.discovery import v13_scalar_audit as v13
from scripts.discovery import valence_global_grade as old

io, ROOT = issue.io, issue.ROOT


def baseline(role, keys, family):
    if role == "history":
        owners, _, _, _, _ = issue.atom_menu_inputs.literal(("score",))
        panel = v13.align(owners)
        io.require(np.array_equal(panel["truth_key"].to_numpy().astype("S14"), keys), "wrong W1")
        c = v13.cells(panel)
        return panel["v13_raw_window"].to_numpy(), {
            k: c[k] for k in ("all", "v13_C1C2", "c3", "C3_np", "C3_e180")
        }
    folder = issue.stage.duplex.ROOT / role
    d = json.loads(checked(folder / "joint_grade.json", old.GRADES["duplex"][role]).read_bytes())
    io.require(
        d["truth"] == io.sha(keys)
        and d["family"] == io.sha(family)
        and d["pin"] == issue.stage.SETS["duplex"],
        "wrong Duplex",
    )
    archive = io.load(folder / "joint_grades.npz", d["payload"])
    u = prior.read()["prospective_subset_unindexed"]
    return archive.credits[old.judge.issue.ARMS.index("external"), :, 0], dict(
        all=np.ones(len(u), bool), unindexed=u, others=~u
    )


def update(rr, truth, keys, pos):
    base = round(1 / rr) if rr > 0 else 26
    if base < pos:
        return rr
    offers = list(dict.fromkeys(k for k in keys if k))
    if not offers:
        return rr
    rank = base + len(offers)
    if truth in offers:
        rank = min(rank, pos + offers.index(truth))
    # Every distinct wrong insertion consumes a slot, even if a prior alias
    # would mean it was already paid above the previous correct answer.
    return 1 / rank if rank <= 25 else 0.0


def run(pin, scope):
    doc = json.loads(checked(ROOT / "rescue.json", pin).read_bytes())
    io.require(
        doc["program"] == io.digest(issue.__file__) and doc["gates"] == list(issue.GATES), "wrong treatment"
    )
    x = io.load(ROOT / "rescue.npz", doc["payload"])
    results = {}
    off = 0
    for role in io.ROLES:
        family, truth, known, _, _ = old.judge.labels.receivers(role)
        z, masks = baseline(role, truth, family)
        n = len(z)
        if role == "prospective":
            masks["unknown"] = masks["unindexed"] & (known < 0)
        stats = {}
        for j, gate in enumerate(issue.GATES):
            words = x.keys[off : off + n, j]
            acted = (words != b"").any(1)
            paid = acted & (z > 0)
            io.require(
                np.allclose(1 / z[paid], np.rint(1 / z[paid]), atol=1.0e-7, rtol=0), "tied treated exposure"
            )
            for pos in (1, 2, 4):
                out = z.copy()
                for i in np.flatnonzero(acted):
                    out[i] = update(z[i], truth[i], words[i], pos)
                delta = out - z
                stats[f"{gate}_{pos}"] = {}
                for name, m in masks.items():
                    stats[f"{gate}_{pos}"][name] = dict(
                        n=int(m.sum()),
                        active=int(acted[m].sum()),
                        before=float(z[m].mean()),
                        delta=float(delta[m].mean()),
                        gained=float(np.maximum(delta[m], 0).sum()),
                        lost=float(np.maximum(-delta[m], 0).sum()),
                        new=int(((z == 0) & (out > 0) & m).sum()),
                        paid_lost=int(((z > 0) & (out == 0) & m).sum()),
                        first_lost=int(((z == 1) & (out < 1) & m).sum()),
                        first_added=int(((z < 1) & (out == 1) & m).sum()),
                    )
                if pos == 2:
                    print(role, gate, stats[f"{gate}_{pos}"]["all"], flush=True)
        results[role] = stats
        off += n
    io.require(off == len(x.keys), "lost rows")
    io.publish(ROOT / "rescue_grade.json", scope, stage=pin, program=io.digest(__file__), result=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pin")
    with usage.Scope() as scope:
        run(p.parse_args().pin, scope)
