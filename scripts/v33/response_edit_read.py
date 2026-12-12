"""Frozen physical score decomposition for previously issued Direct comparisons.

Only grade() and related readout functions consume truth or the Direct scores.
The one-sided ion detector never receives the source or the opposite observation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi.cache import release_random
from casmi.eval.replay import paired, require
from casmi.eval.transfer import checked
from casmi.molstore import MolStore, mol_cache
from casmi.usage import Scope, process
from scripts.discovery import ion_transfer_score as legacy
from scripts.v33 import response_edit as edit
from scripts.v33 import response_edit_inputs as parent
from scripts.v33 import response_edit_read_sites as sites
from scripts.v33 import response_physics_check as physics
from scripts.v33 import response_transfer as transfer
from scripts.v33.blind_split import _sha
from scripts.v33.ion_teacher_features import observations

OUTPUT = Path("data/tmp/v34_edit_read_20261211/report.json")
EDIT = "c30f35514366346d308eea200fe666b5e0d14b6bf0eb5fb428c3c7193b1e0988"
EPS = 1e-6


def _diff(x):
    return x[:, 0].astype(np.float64) - x[:, 1]


def ion_terms(obs, features, exact):
    """Distinguish structural availability, intensity validity, and likelihood direction."""
    require(obs.shape == (len(obs), 2, 16) and features.shape == (len(obs), 2, 32), "invalid evidence")
    require(np.allclose(obs[:, 0, 7], obs[:, 1, 7], rtol=1e-5, atol=1e-6), "unequal observed weights")
    weight = obs[:, :, 7].astype(float)
    d = _diff(weight * obs[:, :, 3])
    valid = (obs[:, :, 0] > 0) & (obs[:, :, 4] > 0) & (weight > 0)
    shared, exclusive = valid.all(axis=1), valid.sum(axis=1) == 1
    # Unmatched intensities are censored, never compare a zero-filled residual.
    error = obs[:, :, 9]
    worse = _diff(np.abs(error)) * d > 0
    under = (error * valid).sum(axis=1) >= np.log(8)
    depth = features[:, :, [0, 6, 12]]
    exact_move = exact[:, :, :4]
    changed = dict(
        exact=exact_move.any(axis=(1, 2)),
        required=exact[:, :, 4].any(axis=1),
        local=(np.abs(depth[:, 0] - depth[:, 1]) > EPS).any(axis=1),
        contact=(np.abs(features[:, 0, 18:20] - features[:, 1, 18:20]) > EPS).any(axis=1),
        transfer=(
            np.abs(features[:, 0, [4, 5, 10, 11, 16, 17]] - features[:, 1, [4, 5, 10, 11, 16, 17]]) > EPS
        ).any(axis=1),
        series=(np.abs(features[:, 0, 20:32] - features[:, 1, 20:32]) > EPS).any(axis=1),
    )
    for i, label in enumerate(("one", "two", "three")):
        changed["local_" + label] = np.abs(depth[:, 0, i] - depth[:, 1, i]) > EPS
    for i, label in enumerate(sites.EXACT[:4]):
        changed["moved_" + label] = exact[:, :, i].any(axis=1)
    for i, name in enumerate(edit.GROUPS):
        cols = features[:, :, [20 + i, 26 + i]]
        changed[name] = (np.abs(cols[:, 0] - cols[:, 1]) > EPS).any(axis=1)

    def exclusive_witness(presence):
        return (presence & ~presence[:, ::-1]).any(axis=2)

    def corroborated(mask):
        favored = np.stack((d > 0, d < 0), axis=1)
        return (favored & valid & mask).any(axis=1)

    cut_ok = corroborated(exclusive_witness(depth > EPS) | exclusive_witness(exact_move))
    # A single ion may be child or parent in a different series. Keep each direction separate.
    loss_ok = corroborated(exclusive_witness(features[:, :, 20:32] > EPS))
    series_only = exclusive_witness(features[:, :, 20:32] > EPS).any(axis=1)
    changed.update(series_only=series_only, cut_ok=cut_ok, loss_ok=loss_ok, edit_ok=cut_ok | loss_ok)
    bins = {
        "shared": shared,
        "exclusive": exclusive,
        "neither": ~(shared | exclusive),
        "shared_poorer_fit": shared & worse,
        "exclusive_under8": exclusive & under,
    }
    for key, selected in changed.items():
        bins[key] = selected
        bins["shared_" + key] = selected & shared
        bins["exclusive_" + key] = selected & exclusive
        if key in ("exact", "local", "series", "edit_ok"):
            bins["shared_poorer_fit_" + key] = selected & shared & worse
            bins["exclusive_under8_" + key] = selected & exclusive & under
    return d, bins


def score(obs, global_scores, features, exact, off, duel_off, sign):
    """Reassemble global physical margins, preserving zero-selected-peak scans."""
    require(len(obs) == off[-1] and len(global_scores) == len(off) - 1, "scan alignment")
    require(len(sign) == len(duel_off) - 1 and (np.abs(sign) == 1).all(), "unknown orientation")
    n_scans = np.diff(duel_off)
    require((n_scans > 0).all() and duel_off[-1] == len(global_scores), "empty comparison")
    peak_scan = np.repeat(np.arange(len(global_scores)), np.diff(off))
    peak_pair = np.repeat(np.arange(len(sign)), n_scans)[peak_scan]
    d, bins = ion_terms(obs, features, exact)

    def pooled(x):
        return transfer.means(x, duel_off) * sign

    def reduce_peak(x):
        return np.bincount(peak_pair, weights=x, minlength=len(sign))

    def contribution(x):
        return reduce_peak(x) * sign / n_scans

    raw = pooled(_diff(global_scores[:, :, 0]))
    obs_all = pooled(_diff(global_scores[:, :, 1]))
    columns = {"selected": contribution(d), "absence": raw - obs_all, "unselected": obs_all - contribution(d)}
    counts = {}
    for name, mask in bins.items():
        columns[name] = contribution(d * mask)
        counts[name] = reduce_peak(mask).astype(np.int64)
    reconstructed = sum(columns[k] for k in ("shared", "exclusive", "neither", "unselected", "absence"))
    np.testing.assert_allclose(raw, reconstructed, atol=1e-11, rtol=0)
    decisions = {"raw": raw}
    for k in ("edit_ok", "cut_ok", "loss_ok"):
        # Abstain outside joint agreement. A zero keeps Direct.
        decisions[k] = np.where((raw < 0) & (columns[k] < 0), raw, 0.0)
    return decisions, columns, counts


def _inputs():
    require(parent.TRANSFER == transfer.RECEIPT == physics.adapter.TRANSFER, "different Direct input")
    data, spectra = transfer.source.load(transfer.RECEIPT)
    root = transfer.ROOT
    receipt = json.loads(checked(root / "receipt.json", transfer.RECEIPT).read_bytes())
    with np.load(checked(root / "judge.npz", receipt["judge"]), allow_pickle=False) as archive:
        fixed = dict(archive)
    require(len(fixed["pairs"]) == 3499 and len(fixed["prior_rr"]) == 845, "wrong Direct census")
    strict = transfer.eligibility(fixed, True)["strict"]
    analysis = {k: strict & fixed[k] for k in ("cross", "within")}
    require((analysis["cross"].sum(), analysis["within"].sum()) == (190, 461), "eligibility drift")
    parent_data = json.loads(checked(parent.OUT_TRANSFER / "receipt.json", EDIT).read_bytes())
    require(
        parent_data["parent"] == transfer.RECEIPT and tuple(parent_data["names"]) == edit.NAMES, "edit source"
    )
    features = np.load(
        checked(parent.OUT_TRANSFER / "obs.npy", parent_data["files"]["obs.npy"]), mmap_mode="r"
    )
    checked(Path(edit.__file__), parent_data["sources"]["response_edit.py"])
    obs, global_scores = physics.check_output(physics.adapter.ROOT, physics.TRANSFER_PHYSICS, data["off"])
    peaks = observations(spectra, data["scan_ids"])
    parent._aligned(data["q"], data["off"], peaks)
    for k, value in (
        ("rows", data["rows"]),
        ("scan_ids", data["scan_ids"]),
        ("off", peaks.off),
        ("mz", peaks.mz),
    ):
        require(parent._digest(value) == parent_data["order"][k], "edit vote order drift")
    store = MolStore(mol_cache())
    require(store.root.name == receipt["store"], "MolStore version drift")
    exact, flags = sites.witnesses(store, data, spectra, peaks, analysis["cross"] | analysis["within"])
    release_random()
    result = score(obs, global_scores, features, exact, data["off"], data["duel_off"], fixed["sign"])
    tape = transfer.ROOT.parent / "v34_finals_20261211/signed.npz"
    with np.load(checked(tape, transfer.SIGNED), allow_pickle=False) as arrays:
        raw = transfer.aggregate(
            arrays["forward"], data["off"], data["duel_off"], fixed["sign"], global_scan=True
        )
    np.testing.assert_allclose(result[0]["raw"], raw, rtol=1e-6, atol=1e-6)
    require(np.array_equal(raw < 0, result[0]["raw"] < 0), "different frozen overrides")
    return fixed, analysis, flags, result


def attribution(raw, term, first, second, potential, count=None):
    """Swap sensitivity, including all Direct incumbents and challengers in the denominator."""
    contested = first | second
    flip = raw < 0
    without = raw - term < 0
    wrong = np.where(flip, first, second)
    switched = (flip != without) & contested
    correction = switched & wrong
    damage = switched & ~wrong
    present = np.abs(term) > 0 if count is None else count > 0
    # A negative term predicts an incumbent error. A term opposing the raw
    # choice predicts a raw error. Ties are split, including absent terms.
    aligned = np.where(flip, -term, term)
    correct = contested & ~wrong
    return dict(
        peaks=None if count is None else int(count.sum()),
        present=int(present.sum()),
        contested=int((present & contested).sum()),
        wrong=int((present & wrong).sum()),
        incumbent_auc=legacy.rank_auc(term[first], term[second]),
        physical_auc=legacy.rank_auc(aligned[correct], aligned[wrong]),
        wrong_if_aligned=int(((aligned > 0) & wrong).sum()),
        right_if_aligned=int(((aligned > 0) & correct).sum()),
        wrong_if_opposed=int(((aligned < 0) & wrong).sum()),
        right_if_opposed=int(((aligned < 0) & correct).sum()),
        correct_after_drop=int(correction.sum()),
        broken_after_drop=int(damage.sum()),
        rr_recovered=float(abs(potential[correction]).sum()),
        rr_lost=float(abs(potential[damage]).sum()),
        rr_delta=float((potential * (without.astype(float) - flip)).sum()),
    )


def grade(fixed, analysis, flags, evidence):
    decisions, columns, counts = evidence
    reports = {}
    results = {"direct": fixed["prior_rr"]}
    contrasts = []
    scores, truth, weights = fixed["score"], fixed["truth"], fixed["weight"]
    best = np.maximum.reduceat(scores, fixed["start"])
    for policy, eligible in analysis.items():
        pairs = fixed["pairs"][eligible]
        owner, a, b = pairs.T
        first, second = truth[a], truth[b]
        gen = fixed["generated"][a]
        require(((gen != fixed["generated"][b]) == (policy == "cross")).all(), "incorrect source assignment")
        require((scores[a] > scores[b]).all(), "non-strict Direct challenge")
        groups = dict(
            catalogue_first=~gen, generated_first=gen, catalogue_top=~gen & (scores[a] == best[owner])
        )
        groups.update({k: flag[eligible] for k, flag in flags.items()})

        def read(margin, pairs=pairs, groups=groups):
            return legacy.readout(
                fixed["start"],
                scores,
                truth,
                fixed["prior_rr"],
                pairs,
                margin,
                weights,
                groups,
            )

        swapped, _ = read(-np.ones(len(owner)))
        potential = (swapped - fixed["prior_rr"])[owner] * weights[owner] * (first | second)
        arms = {}
        for key, margin in decisions.items():
            name = policy + "_" + key
            rr, arms[key] = read(margin[eligible])
            np.testing.assert_allclose(
                (rr - fixed["prior_rr"]) @ weights, potential[margin[eligible] < 0].sum(), atol=1e-12
            )
            if key in ("raw", "edit_ok"):
                results[name] = rr
                contrasts.append((name, "direct"))
        contrasts.append((policy + "_edit_ok", policy + "_raw"))
        raw = decisions["raw"][eligible]
        cells = {}
        for group, keep in {"all": np.ones(len(raw), bool), **groups}.items():
            cells[group] = {
                k: attribution(
                    raw[keep],
                    value[eligible][keep],
                    first[keep],
                    second[keep],
                    potential[keep],
                    counts[k][eligible][keep] if k in counts else None,
                )
                for k, value in columns.items()
            }
        reports[policy] = {"arms": arms, "terms": cells}
    masks = dict(v13_C1C2=~fixed["masked"], c3=fixed["masked"], v13_C3=fixed["masked"])
    intervals = paired(fixed["family"], masks, results, contrasts, draws=4096)
    return dict(
        comparisons=reports,
        mix={name: stats["exact"] for name, stats in intervals["contrasts"].items()},
        owners=len(fixed["family"]),
        families=intervals["n_families"],
    )


def run():
    require(not OUTPUT.exists(), "existing readout")
    start = process()
    inputs = _inputs()
    print("aligned", process(), flush=True)
    result = grade(*inputs)
    result.update(
        inputs=dict(
            signed=transfer.SIGNED,
            edit=EDIT,
            physics=physics.TRANSFER_PHYSICS,
            transfer=transfer.RECEIPT,
            forward=transfer.AUDIT,
            closure=transfer.CLOSURE,
        ),
        code={path.name: _sha(path) for path in map(Path, (__file__, sites.__file__, transfer.__file__))},
        before=start,
        after=process(),
    )
    OUTPUT.parent.mkdir(exist_ok=True, parents=True)
    with OUTPUT.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(_sha(OUTPUT), result["mix"], flush=True)


if __name__ == "__main__":
    with Scope() as usage:
        run()
    print(process(), usage.report())
