"""Numerical exposure of frozen Direct and reassigned Direct slots on development only."""

import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.metric import expected_rr, place
from casmi.usage import Scope, process
from casmi.v34.receipt import authenticated
from scripts.v34 import slate_judge as judge
from scripts.v34 import slate_judge_tapes as tapes
from scripts.v34 import slate_response
from scripts.v34.numeric_rank import rank_bounds

REPORT = "d94f68c657d81078b0168eefdf3bb526d2515f45c7c9670749f1b2552bcaec4b"
CORRECTED = "9234b78e1d42e4797651f7579633342967b5d93439095293229d878d18696f44"
OUTPUT = Path("data/tmp/v34_numeric_read_20261211/report.json")
RADII = (1e-11, 3e-5)


def load():
    original = json.loads(authenticated(judge.ROOT / "combined.json", REPORT))
    meta, d = tapes.projection(tapes.PROJECTION)
    vectors, hashes = tapes.read_all(tapes.registered("combined"), meta["slots"], d)
    require(hashes == original["receipts"] and original["ancestry"] == tapes.ANCESTRY, "changed controls")
    valid = np.diff(d["slot_off"]) > 0
    model_path, pin = tapes.FROZEN["model_domains"]
    model, scores = tapes.read_scores(model_path / "receipt.json", pin, meta["slots"], valid)
    tapes._model(d, model, scores["raw"], corrected=True)
    pooled, combined = tapes.read_scores(
        tapes.ROOT / "combined_domains/receipt.json", CORRECTED, meta["slots"], valid
    )
    require(pooled["model"] == pin and pooled["prior"] == tapes.PRIOR, "changed corrected parents")
    masks = tapes.ancestry(tapes.ANCESTRY)
    c = judge.slate_judge_reference.reference()
    prior = tapes.check_projection(c, meta, d)
    gates, cells, _ = judge.supports(c, d, masks)
    old = {k: vectors["model/" + k] for k in scores}
    target = cells["instrument/timstof"][c.owner]
    for k in scores:
        np.testing.assert_array_equal(old[k][target], scores[k][target])
    for source, archive in [
        (old, {k: vectors["combined/" + k] for k in combined}),
        (scores, combined),
    ]:
        rebuilt = slate_response.combine(prior, source, valid)
        require(rebuilt.keys() == archive.keys(), "different combined menu")
        for k in rebuilt:
            np.testing.assert_array_equal(rebuilt[k], archive[k])
    hashes.update(model_domains=pin, combined_domains=CORRECTED)
    return (
        c,
        gates,
        cells,
        original["summary"],
        hashes,
        {
            "model/conditional": (old["conditional"], scores["conditional"]),
            "combined/pool": (vectors["combined/pool"], combined["pool"]),
        },
    )


def sensitivity(c, proposed, rr, radius, slots=None):
    """Return lower/upper grades and movable truth ranks in the action's own ordering."""
    low, high = rr.copy(), rr.copy()
    width = np.zeros(len(rr), dtype=int)
    order = np.lexsort((c.key, c.owner)) if slots is None else slots.index
    offsets = np.r_[0, np.bincount(c.owner[order], minlength=len(rr)).cumsum()]
    ends = np.r_[c.start[1:], len(c.score)]
    for i in np.flatnonzero(np.diff(offsets)):
        rows = order[offsets[i] : offsets[i + 1]]
        truth = np.flatnonzero(c.truth[rows])
        if not len(truth):
            continue
        require(len(truth) == 1, "multiple truth keys")
        bounds = rank_bounds(proposed[rows], radius, truth[0])
        rank = bounds.rank
        width[i] = rank.upper - rank.lower
        if slots is None:
            grade = bounds.expected_rr25
            require(grade.reference == rr[i], "Direct grade changed")
            low[i], high[i] = grade.lower, grade.upper
        elif width[i]:
            # Even an ineligible rival occupies a slot. Grade against the entire owner.
            possible = c.score[rows[rank.lower - 1 : rank.upper]]
            above, tied = place(c.score[c.start[i] : ends[i]], possible[:, None])
            values = expected_rr(above.sum(1), tied.sum(1) - 1)
            require(values[rank.reference - rank.lower] == rr[i], "wrong slot assignment")
            low[i], high[i] = values.min(), values.max()
    return low, high, width


def summarize(c, rr, limits, cells):
    def cell(mask):
        w = c.weight[mask]
        delta = (rr - c.outcomes["direct"])[mask]
        return dict(
            n=int(mask.sum()),
            net=float(w @ delta),
            gain=float(w @ np.maximum(delta, 0)),
            loss=float(w @ np.maximum(-delta, 0)),
            envelopes={
                str(r): dict(
                    ranks=int((width[mask] > 0).sum()),
                    grades=int((hi[mask] > lo[mask]).sum()),
                    downside=float(w @ (rr - lo)[mask]),
                    upside=float(w @ (hi - rr)[mask]),
                )
                for r, (lo, hi, width) in limits.items()
            },
        )

    return {name: cell(mask) for name, mask in cells.items()}


def run():
    c, gates, masks, original, hashes, arms = load()
    cells = {"all": np.ones(len(c.start), bool)}
    for name in ("strict/complete", "strict/partial", "instrument/timstof", "v13_C1C2", "c3"):
        cells[name] = masks[name]
    cells["strict/none"] = ~masks["strict/any"]
    cells["other_instrument"] = ~cells["instrument/timstof"]
    direct = c.outcomes["direct"]
    limits = {r: sensitivity(c, c.score, direct, r) for r in RADII}
    results = {"direct": summarize(c, direct, limits, cells)}
    for scope in ("technical", "strict"):
        slots = judge.Slots.build(c.score, c.owner, c.key, gates[scope])
        for name, pair in arms.items():
            label = scope + "/all/" + name
            for version, scores in zip(("original", "corrected"), pair, strict=True):
                rr = c.grade(slots.apply(scores))["rr"]
                if version == "original":
                    np.testing.assert_allclose(c.weight @ rr, original[label]["mixed"], atol=1e-14, rtol=0)
                    before = rr
                else:
                    target = cells["instrument/timstof"]
                    np.testing.assert_array_equal(rr[target], before[target])
                limits = {r: sensitivity(c, scores, rr, r, slots) for r in RADII}
                result = summarize(c, rr, limits, cells)
                result["mixed"] = float(c.weight @ rr)
                result["domain_changes"] = int((rr != before).sum())
                results[version + "/" + label] = result
    return dict(controls=REPORT, receipts=hashes, direct=float(c.weight @ direct), results=results)


if __name__ == "__main__":
    with Scope() as scope:
        report = run()
    report.update(usage=process(), resources=scope.report())
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
    print(OUTPUT, OUTPUT.stat().st_size, report["usage"], report["resources"])
    for key, row in report["results"].items():
        print(key, row["all"], row.get("domain_changes"))
        print({k: round(v["net"], 7) for k, v in row.items() if isinstance(v, dict)})
