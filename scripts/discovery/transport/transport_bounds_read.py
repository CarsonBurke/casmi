"""Aggregate-only development diagnostics. Execute under cpujob from the repository root."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from casmi.eval import acquisition, acquisition_replay, deltas
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.metric import grouped_rr
from casmi.receipt import file_digest
from casmi.usage import process
from scripts.discovery import arbitrate_sensitivity as purge
from scripts.discovery import transport_bounds as bounds

DATA = Path("data")
OUT = DATA / "tmp/transport_bounds_20261211/report.json"
TRANSFER = DATA / "tmp/v34_transfer_20261211"
PREDICTIONS = DATA / "tmp/v34_finals_20261211/signed.npz"
PINS = {
    "controls": "c564e246a23ce1e9e962bcd26ac325f42ae9565d9cfd014a3054ae0a367d5c91",
    "inputs": "0165946e1283a3770082a9624e8d8c6cd6e5d8d7f836ed72787242e05850a6ff",
    "closure": "bca481eda0acbd4529cde20f48d0c1b62f16841e661265649d8fe3a1bc254a39",
    "tape": "dbe1d2cbaf031357a78a0a3e23875f1c910c38cb6fcd4186625c06889386130c",
    "read": "5136a97046ba293923c41608f7f3fa72cad19d7a38e4eb3464c9c6d8f35eb5e7",
    "weights": acquisition_replay.WEIGHTS_SHA,
    "writer_exposure": purge.MASK,
}
HISTORY = [
    ("v13_shipped", "v8"),
    ("v15.9", "v13_shipped"),
    ("v30", "v28"),
    ("v31_f010", "v30"),
    ("v31_f035", "v31_f010"),
]


def read(path, key):
    return json.loads(checked(path, PINS[key]).read_bytes())


def fixed_responses(masked, family):
    """Reconstruct only aggregate grade inputs for the unchanged strict intervention."""
    controls = read(DATA / "tmp/v34_slate_controls_20261211/report.json", "controls")
    meta = read(TRANSFER / "receipt.json", "inputs")
    closure = read(TRANSFER / "closure.json", "closure")
    reference = read(TRANSFER / f"score_{PINS['tape']}_physics.json", "read")
    with np.load(checked(TRANSFER / "judge.npz", meta["judge"]), allow_pickle=False) as archive:
        f = dict(archive)
    generated = f["generated"]
    start = f["start"]
    require(
        controls["inputs"]["purged"] == purge.MASK
        and hashlib.sha256(generated.tobytes()).hexdigest() == controls["inputs"]["generated"]
        and len(start) == 845
        and len(generated) == 34615
        and np.array_equal(masked, f["masked"])
        and np.array_equal(family, f["family"])
        and closure["projection"] == reference["transfer"] == PINS["inputs"]
        and reference["forward"] == PINS["closure"]
        and reference["tape"] == PINS["tape"],
        "changed intervention support",
    )
    fraction = np.add.reduceat(generated, start) / np.diff(np.r_[start, len(generated)])
    duel = np.load(checked(TRANSFER / "duel_off.npy", meta["files"]["duel_off.npy"]), allow_pickle=False)
    keep = f["strict"] & f["cross"] & np.isin(np.arange(len(f["pairs"])), closure["valid"])
    _, x, y = f["pairs"][keep].T
    require(
        len(x) == 190
        and len(np.unique(np.r_[x, y])) == 380
        and (generated[x] != generated[y]).all()
        and (np.diff(duel) > 0).all(),
        "different cross-channel arms",
    )
    flip = {"catalogue": generated[x], "generated": ~generated[x]}
    with np.load(checked(PREDICTIONS, PINS["tape"]), allow_pickle=False) as archive:
        for name in ("forward", "full"):
            votes = archive[name].astype(float)
            require(np.isfinite(votes).all() and len(votes) == duel[-1], "missing scan score")
            flip[name] = (np.add.reduceat(votes, duel[:-1]) * f["sign"])[keep] < 0
    responses = {"generated_fraction": fraction}
    for name, take in flip.items():
        s = f["score"].copy()
        s[x[take]], s[y[take]] = s[y[take]], s[x[take]]
        d = np.nan_to_num(grouped_rr(start, f["truth"], s)) - f["prior_rr"]
        ref = reference["strict"]["paired"]["contrasts"][f"cross_{name} - direct"]
        for key, sel in (("c3", masked), ("v13_C1C2", ~masked)):
            np.testing.assert_allclose(d[sel].mean(), ref[key]["delta"], rtol=0, atol=1e-11)
        responses[f"{name}-direct"] = d
    return responses


def response_archive():
    # The historical reader validates its local RR columns. Never pass history.public
    # or release-wide metrics to any subsequent calculation.
    history, panel, masks, rr, _ = deltas.archive(DATA)
    weights = acquisition_replay.frozen(DATA, panel)
    source, visible, family, libraries, dropped, audit = acquisition.inputs(DATA)
    x = bounds.cells(weights)
    require(
        np.array_equal(source["molecule_id"], weights["molecule_id"])
        and np.array_equal(bounds.cells(source), x)
        and np.array_equal(family, weights["family"])
        and audit["visible_training_copy_scans"] == 1213,
        "pre-issuance alignment changed",
    )
    masked = masks["c3"]
    refit = ~purge.exclusion(panel["uid"], family)
    require(
        refit.sum() == 839 and np.sum(masked & refit) == 235 and np.array_equal(masked, ~masks["v13_C1C2"]),
        "wrong mask or exposure",
    )
    response = {"masked": masked.astype(float), **fixed_responses(masked, family)}
    for a, b in HISTORY:
        response[f"{a}-{b}"] = rr[:, history.names.index(a)] - rr[:, history.names.index(b)]
    y = np.column_stack(list(response.values()))
    require(np.isfinite(y).all() and np.max(np.abs(y)) <= 1, "bad response")
    conditions = dict(zip(history.names, history.conditions, strict=True))
    metadata = dict(
        visible=audit,
        archive_conditions={k: conditions[k] for pair in HISTORY for k in pair},
        source_hashes=deltas.SOURCES,
        acquisition_hashes=acquisition.PINS,
    )
    return weights, visible, family, libraries, dropped, masked, refit, tuple(response), y, metadata


def library_shift(x, select, libraries, masked, family, names, y):
    result = {}
    for label, lib in acquisition.LIBRARIES.items():
        target = select & (libraries == lib)
        train = select & ~np.isin(family, family[target])
        w, matched = bounds.overlap(x, train, target, family)
        require(matched.any(), "no library overlap")
        data = {}
        for j, key in enumerate(names):
            values = y[:, j]
            lo = 0 if key in ("masked", "generated_fraction") else -1
            marginal = w @ values
            missing = 1 - w.sum()
            estimate = marginal / w.sum()
            data[key] = dict(
                supported_source=float(estimate),
                supported_target=float(values[matched].mean()),
                supported_error=float(estimate - values[matched].mean()),
                all_target=float(values[target].mean()),
                all_source_bounds=[float(marginal + missing * lo), float(marginal + missing)],
            )
        result[label] = dict(
            target=int(target.sum()),
            supported=int(matched.sum()),
            support=bounds.ess(w, family),
            held=data,
            route_auc=bounds.conditional_auc(x[target], masked[target], family[target], y[target, 1]),
            route_auc_unmatched=bounds.conditional_auc(
                np.ones((target.sum(), 1)), masked[target], family[target], y[target, 1]
            ),
        )
    return result


def nominal(x, masked, family, names, y, frozen):
    result = {}
    fit = bounds.balanced(x, masked, share=None)
    require(fit is not None, "infeasible acquisition-only projection")
    after = 0.85 * bounds.normalize(fit * ~masked) + 0.15 * bounds.normalize(fit * masked)
    for name, w in dict(
        uniform=np.ones(len(masked)),
        frozen=frozen,
        host=fit,
        then_class=after,
        joint=bounds.balanced(x, masked),
        joint_no_mean=bounds.balanced(x, masked, mean=None),
    ).items():
        result[name] = (
            None
            if w is None
            else dict(
                **bounds.profile(w, x, masked, family),
                outcomes=dict(zip(names, (bounds.normalize(w) @ y).tolist(), strict=True)),
            )
        )
    return result


def envelope(x, masked, names, y, mean=3.75):
    pop = bounds.Population.observed(x, masked)
    result = {}
    for gamma in (1, 3, None):
        case = {"gamma": gamma, "mean": mean, "share": 0.15}
        constraints, price = pop.problem(**case, cap=None, min_cap=True)
        item = {"minimum_cap": bounds.solve(price, constraints)}
        for title, cap in (("cap10", 10), ("free", None)):
            constraints, price = pop.problem(**case, cap=cap, missing=1.0)
            min_missing = bounds.solve(price, constraints)
            # Vary the masked share freely for this incidence diagnostic.
            limits = pop.envelope(y[:, :1], [0.0], [1.0], **{**case, "share": None}, cap=cap)
            record = dict(
                minimum_missing=min_missing, mask_range=None if limits is None else limits[0].tolist()
            )
            for label, eps in (("joint", 0.0), ("unknown10", 0.10)):
                if eps and (gamma != 1 or cap is None):
                    continue
                ranges = pop.envelope(
                    y[:, 1:],
                    [0] + [-1] * (len(names) - 2),
                    [1] * (len(names) - 1),
                    **case,
                    cap=cap,
                    missing=eps,
                )
                record[label] = None if ranges is None else dict(zip(names[1:], ranges.tolist(), strict=True))
            item[title] = record
        result["unrestricted" if gamma is None else str(gamma)] = item
    return result


def analyze():
    weights, visible, family, libraries, dropped, masked, refit, names, y, metadata = response_archive()
    sensor = weights["sensor"].to_numpy() > 0
    allowed = weights["eligible"].to_numpy() > 0
    report = dict(
        metadata=metadata,
        pins=PINS,
        analysis="Reused development only. No scored-test distribution or public membership observed.",
        allow_promotion=False,
    )
    for cohort, keep in (("refit", refit), ("full", np.ones(len(masked), bool))):
        selected = keep & sensor
        use = keep & allowed
        x = bounds.cells(weights)
        nominal_weights = weights["host"].to_numpy()[use]
        host = nominal(x[use], masked[use], family[use], names, y[use], nominal_weights)
        if cohort == "full":
            np.testing.assert_allclose(host["host"]["scans"], host["frozen"]["scans"], atol=1e-7, rtol=0)
        item = dict(owners=int(keep.sum()), tims=int(selected.sum()), eligible=int(use.sum()), host=host)
        for mode, coarse in (("exact", False), ("coarse", True)):
            z = bounds.cells(weights, coarse)
            test = bounds.cells(visible, coarse)
            available = selected & ~dropped
            _, cell = np.unique(np.vstack([z[available], test]), axis=0, return_inverse=True)
            n = available.sum()
            item[mode] = dict(
                unsupported_visible=int((~np.isin(cell[n:], cell[:n])).sum()),
                libraries=library_shift(z, selected, libraries, masked, family, names, y),
            )
        if cohort == "refit":
            item.update(
                bounds=envelope(x[use], masked[use], names, y[use]),
                no_mean=envelope(x[use], masked[use], names, y[use], mean=None),
            )
        report[cohort] = item
    report["code"] = {p.name: file_digest(p) for p in (Path(__file__), Path(bounds.__file__))}
    return report


def main():
    require(not OUT.exists(), "refusing to overwrite diagnostic")
    report = analyze()
    report["usage"] = process()
    blob = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("xb") as f:
        f.write(blob)
    print(OUT, len(blob), file_digest(OUT), report["usage"])
    main = report["refit"]
    print("support", main["owners"], main["eligible"], main["exact"]["unsupported_visible"])
    for k, record in main["host"].items():
        print(
            k,
            {j: record[j] for j in ("scans", "above_three", "low", "masked", "family_ess")}
            if record
            else None,
        )
    for k, d in main["bounds"].items():
        print(k, d["minimum_cap"], d["cap10"])


if __name__ == "__main__":
    main()
