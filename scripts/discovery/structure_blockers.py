"""Locate independent M2 wins outside Structure's attainable first positions."""

import json

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import challenge_live_adaptive_grade as live
from scripts.discovery.refit_model_data import require


def blockers(owner, hit, vector, fingerprint, n):
    require(np.all(np.bincount(owner[hit], minlength=n) <= 1), "repeated answer")
    ref = np.full(n, -1, int)
    ref[owner[hit]] = np.flatnonzero(hit)
    on = ref[owner]
    above = (on >= 0) & (vector > vector[on]) & (fingerprint > fingerprint[on])
    return ref, above, np.bincount(owner[above], minlength=n) > 0


def measure():
    prices, _ = live.release()
    ids, owner, tab = live.source.offers()
    pop = live.population(live.source.base.DATA).sort("uid")
    require(ids.equals(pop["uid"]), "different owners")
    truth = pop["truth_key"].to_numpy()
    mask = pop["masked_c3"].to_numpy()
    keys = tab["mk"].to_numpy()
    panel, masks = live.roster(live.source.base.DATA)
    frame, qids = live.domains._design(live.source.base.DATA, panel, masks)
    family = frame[qids]["family"].to_numpy()
    n = len(owner)
    start = np.r_[0, np.flatnonzero(np.diff(owner)) + 1]
    require(len(start) == len(truth) == 845 and np.array_equal(owner[start], np.arange(len(start))), "order")
    k = "structure"
    hit = keys == truth[owner]
    ref, above, fail = blockers(
        owner, hit, prices[k + "/vector"][:n], prices[k + "/fingerprint"][:n], len(truth)
    )
    require(fail.sum() == 638 and (ref >= 0).sum() == 792, "unexpected errors")
    with np.load(checked(live.choice_observations.TARGET, live.judge.OBSERVATIONS), allow_pickle=False) as z:
        require(z["slots"].item() == live.judge.SLOTS, "different slots")
        other = z["direct"][:, 2]
    models = dict(native=prices[k][:n], own_m2=prices[k + "/posterior_m2"][:n], archived=other)
    rr = {}
    counts = {}
    for name, s in models.items():
        r = live.judge.paid(live.judge.order(start, keys, s), truth)
        better = s[ref[owner[above]]] > s[above]
        losses = np.bincount(owner[above][~better], minlength=len(r))
        counts[name] = dict(
            first=int((r == 1).sum()),
            dominated_first=int((fail & (r == 1)).sum()),
            all_rivals_beaten=int((fail & (losses == 0)).sum()),
            edges_beaten=int(better.sum()),
            edges=len(better),
            lost_native_first=int(((rr.get("native", r) == 1) & (r < 1)).sum()),
        )
        rr[name] = r
        rr[name + "_dom"] = r * fail
    contrasts = [(x + suffix, "native" + suffix) for x in ("archived", "own_m2") for suffix in ("", "_dom")]
    interval = live.judge.intervals(family, {"v13_C1C2": ~mask, "c3": mask}, rr, contrasts)
    out = interval["scores"]["exact"]
    require(abs(out["archived"] - 0.303626) < 1e-6 and abs(out["native"] - 0.182112) < 1e-6, "drift")
    return dict(
        counts=counts,
        mixed=out,
        delta={k: v["exact"] for k, v in interval["contrasts"].items()},
        n=interval["n_families"],
        draws=interval["draws"],
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        measured = measure()
    print(json.dumps(measured), usage.process(), scope.report())
