"""Independent paired read of a frozen V34 response tape.

Run with cpujob. Rows follow the training-only paired-ion file filtered to local
component fold zero. Each row is X minus Y on X's scan, then on Y's scan.
No model, fit, or threshold selection is allowed in this reader.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import process

PAIRS = "d19115161bcf6e4a6e9412f05d05921033d2988aa66939632a6b66995ef95adb"
MANIFEST = "6310865d6be7985119e646845733890dc006486130706c52ae696e1b6a95b979"
ROSTER = "465b9378224a6591aa60dd26c9783cc29f75040b177179e513a8be03bd168b5c"
PROJECTION = "cd481f515c62838fc2a66f3a9595e22c702eff4921e944a355501e788f38ddf2"
INPUT = Path("data/tmp/v34_response_20261211")
EXPOSURE = Path("data/tmp/v33_response_checks_20261211/held.parquet")
EXPOSURE_SHA = "5891f7cbd9b1f9b0963bc61aba4b763d5e882d7450ab7d92aefcb7ecac9c4035"
OUT = Path("data/tmp/v33_response_judge_20261211")
ARMS = ("local_query", "full", "paths", "physics", "no_intensity", "independent", "no_edit")
KEYS = ("s", "t", "row_x", "row_y")
CORE = ("all", "near", "one_end", "equal_one_cut", "other_near", "near_timstof", "timstof_one_end")
CONTRASTS = [("full", k) for k in ARMS if k != "full"] + [(k, "local_query") for k in ARMS[2:]]
DRAWS = 4096


def roster_sha256(frame):
    a = frame.select(KEYS)
    require(not any(a.null_count().row(0)) and all(t.is_integer() for t in a.dtypes), "invalid held keys")
    return hashlib.sha256(np.asarray(a.to_numpy(), dtype="<i8").tobytes(order="C")).hexdigest()


def read_tape(path, digest, n):
    blob = path.read_bytes()
    require(hashlib.sha256(blob).hexdigest() == digest, "wrong frozen predictions")
    with np.load(io.BytesIO(blob), allow_pickle=False) as data:
        require(sorted(data.files) == sorted(ARMS), "missing or repeated prediction arms")
        result = {}
        for name in ARMS:
            x = data[name]
            require(
                x.shape == (n, 2) and x.dtype == np.dtype("<f4") and np.isfinite(x).all(),
                f"invalid {name} margins",
            )
            result[name] = x.astype(np.float64)
    return result


def measures(values):
    """Strict both and exchange preserve the original judge. Single splits exact ties."""
    x, y = np.asarray(values, dtype=float).T
    strict = ((x > 0).astype(float) + (y < 0)) / 2
    tied = ((x == 0).astype(float) + (y == 0)) / 2
    response = (x - y) / 2
    offset = (x + y) / 2
    nll = (np.logaddexp(0, -x) + np.logaddexp(0, y)) / 2
    assignment_nll = np.logaddexp(0, -response)
    return {
        "single": strict + tied / 2,
        "both": ((x > 0) & (y < 0)).astype(float),
        "exchange": (x > y).astype(float),
        "exchange_half": (x > y) + 0.5 * (x == y),
        "strict": strict,
        "ties": tied,
        "response": response,
        "intercept": offset,
        "abs_intercept": np.abs(offset),
        "weaker_margin": np.minimum(x, -y),
        "nll": nll,
        "assignment_nll": assignment_nll,
        "intercept_penalty": nll - assignment_nll,
        "single_s": (x > 0) + 0.5 * (x == 0),
        "single_t": (y < 0) + 0.5 * (y == 0),
    }


def reference_means(off, prior, held):
    lengths = np.diff(off)
    selected = np.repeat(held, 2)
    require(
        off.ndim == 1
        and off[0] == 0
        and off[-1] == len(prior)
        and len(lengths) == len(selected)
        and (lengths >= 0).all()
        and (lengths[selected] > 0).all(),
        "changed observation offsets",
    )
    # Cumulative sums would mix precision across scans. Use separate double reductions.
    values = prior[np.repeat(selected, lengths)].astype(float)
    n = lengths[selected]
    start = np.r_[0, np.cumsum(n[:-1])]
    return (np.add.reduceat(values, start) / n).reshape(-1, 2)


def verify_control(observed, ref):
    require(
        observed.shape == ref.shape and np.allclose(observed, ref, atol=1e-6, rtol=1e-6),
        "baseline order or scale drift",
    )
    require(
        np.array_equal(np.sign(observed), np.sign(ref))
        and np.array_equal(np.sign(observed[:, 0] - observed[:, 1]), np.sign(ref[:, 0] - ref[:, 1])),
        "changed baseline decisions or ties",
    )
    return float(np.max(np.abs(observed - ref)))


def shared_fraction(off, labels, held):
    """Retrospective strata only, after the predictions and baseline have been authenticated."""
    selected = np.repeat(held, 2)
    lengths = np.diff(off)
    y = labels[np.repeat(selected, lengths)]
    n = lengths[selected]
    owner = np.repeat(np.arange(len(n)) % 2, n)
    require(((y == owner) | (y == 2)).all(), "unexpected co-detection orientation")
    first = np.r_[0, np.cumsum(n[:-1])]
    return (np.add.reduceat((y == 2).astype(float), first) / n).reshape(-1, 2).mean(1)


def overlap_cells(pairs, table):
    require(roster_sha256(table) == roster_sha256(pairs), "exposure row misalignment")
    keys = ["tx", "ty", "t_pair"]
    flags = [
        "shared_scaffold",
        "scaffold_missing",
        "graph_overlap",
        "identity_missing",
        "skeleton_missing",
        "acquisition_copy",
        "partner_copy",
        "exact_spectrum",
        "unmatched_raw_energy",
        "same_precursor",
    ]
    require(
        not any(table.select(keys + flags).null_count().row(0))
        and all(table[k].dtype == pl.Boolean for k in flags),
        "missing ancestry checks",
    )
    x, y, z = table.select(keys).to_numpy().T
    require(
        ((x >= 0) & (x <= 1) & (y >= 0) & (y <= 1) & (z >= 0) & (z <= np.minimum(x, y) + 1e-12)).all(),
        "invalid train similarity",
    )
    near = pairs["similarity"].to_numpy() >= 0.5
    clean = ~(
        table["graph_overlap"]
        | table["identity_missing"]
        | table["skeleton_missing"]
        | table["acquisition_copy"]
        | table["exact_spectrum"]
    ).to_numpy()
    no_scaffold = ~(table["shared_scaffold"] | table["scaffold_missing"]).to_numpy()
    distinct = clean & ~(table["partner_copy"] | table["unmatched_raw_energy"]).to_numpy()
    close = np.maximum(x, y) >= 0.5
    return {
        "near_neither_close": near & ~close,
        "near_any_close": near & close,
        "near_pair_close": near & (z >= 0.5),
        "near_pair_far": near & (z < 0.5),
        "near_no_shared_scaffold": near & no_scaffold,
        "near_no_graph_or_copy": near & clean,
        "all_no_graph_or_copy": clean,
        "near_distinct_acquisitions": near & distinct,
        "near_equal_precursor": near & table["same_precursor"].to_numpy(),
        "near_distinct_precursor": near & ~table["same_precursor"].to_numpy(),
    }


def inputs(tape):
    # Keep heavyweight study imports out of the arithmetic and tape checks.
    from casmi.cache import release_random
    from casmi.molstore import MolStore, mol_cache
    from scripts.v33 import ion_direction_read, ion_direction_score, ion_teacher
    from scripts.v33.ion_pairs import OUT as PAIR_ROOT

    checked(PAIR_ROOT / "pairs.json", MANIFEST)
    pairs, _, _, meta = ion_teacher.roster()
    require(meta["pairs"] == PAIRS and meta["manifest"] == MANIFEST, "wrong training study")
    held = pairs["fold"].to_numpy() == 0
    p = pairs.filter(held)
    require(
        roster_sha256(p) == ROSTER and p.height == 3204 and p["component"].n_unique() == 1190,
        "wrong held row order",
    )
    receipt = json.loads(checked(INPUT / "receipt.json", PROJECTION).read_bytes())
    require(
        receipt["pairs"] == PAIRS
        and receipt["control"] == "local_query"
        and receipt["sources"]["fit"] == ion_direction_score.FIT_SHA,
        "changed baseline binding",
    )

    def array(name):
        return np.load(checked(INPUT / name, receipt["files"][name]), mmap_mode="r", allow_pickle=False)

    off = array("off.npy")
    control = reference_means(off, array("prior.npy"), held)
    maximum = verify_control(tape["local_query"], control)
    scores = measures(tape["local_query"])
    masks = ion_direction_read.strata(p, MolStore(mol_cache()))
    release_random()
    for name, mask in masks.items():
        for k, expected in receipt["baseline"][name].items():
            actual = mask.sum() if k == "pairs" else scores[k][mask].mean()
            require(actual == expected, f"reference drift {name}/{k}")
    shared = shared_fraction(off, array("y.npy"), held)
    tims = p["domain"].to_numpy() == "timstof"
    near = masks["near"]
    require(
        tims.sum() == 2829
        and (tims & near).sum() == 239
        and np.array_equal(tims, p["lib"].to_numpy() == "enveda-180"),
        "changed instrument population",
    )
    masks.update(
        similar_50_to_65=near & (p["similarity"].to_numpy() < 0.65),
        similar_ge65=p["similarity"].to_numpy() >= 0.65,
        one_end_different=masks["one_end"] & ~masks["equal_one_cut"],
        timstof=tims,
        near_timstof=tims & near,
        near_other_domain=~tims & near,
        timstof_one_end=tims & masks["one_end"],
        timstof_equal_one_cut=tims & masks["equal_one_cut"],
        near_shared_majority=near & (shared >= 0.5),
        near_shared_minority=near & (shared < 0.5),
    )
    for lib in sorted(p["lib"].unique()):
        same = p["lib"].to_numpy() == lib
        masks["library/" + lib] = same
        masks["near_library/" + lib] = same & near
    masks.update(overlap_cells(p, pl.read_parquet(checked(EXPOSURE, EXPOSURE_SHA))))
    require(
        masks["near_neither_close"].sum() == 49 and masks["near_pair_close"].sum() == 31,
        "wrong exposure support",
    )
    return p["component"].to_numpy(), masks, maximum


def component_draws(groups, draws):
    clusters, ix = np.unique(groups, return_inverse=True)
    n = len(clusters)
    sample = np.random.default_rng(412).multinomial(n, np.full(n, 1 / n), size=draws)
    return ix, sample.astype(float)


def joint_sensitivity(cells, series):
    """Centered maximum of absolute standardized bootstrap effects across overlapping cells."""
    active = []
    for (cell, label), draw in series.items():
        sd = float(draw.std(ddof=1))
        d = cells[cell]["differences"][label]
        d["single_bootstrap_sd"] = sd
        d["simultaneous95"] = None
        if sd > 1e-14:
            active.append((d, (draw - d["delta"]["single"]) / sd))
    if not active:
        return {"contrasts": len(series), "nonconstant": 0, "critical": None}
    critical = float(np.quantile(np.max(np.abs(np.stack([x for _, x in active])), axis=0), 0.95))
    for d, _ in active:
        center = d["delta"]["single"]
        width = critical * d["single_bootstrap_sd"]
        d["simultaneous95"] = [center - width, center + width]
    return {"contrasts": len(series), "nonconstant": len(active), "critical": critical}


def evaluate(tape, groups, masks, draws=DRAWS):
    rows = [measures(tape[k]) for k in ARMS]
    keys = tuple(rows[0])
    values = np.stack([np.column_stack(list(r.values())) for r in rows], axis=1)
    require(len(groups) == len(values) and np.isfinite(values).all(), "different result population")
    ix, multiplicity = component_draws(groups, draws)
    cells = {}
    joint = {}
    for cell, mask in masks.items():
        require(mask.shape == (len(ix),) and mask.dtype == bool, "invalid cell")
        ids, pick = np.unique(ix[mask], return_inverse=True)
        n = int(mask.sum())
        rec = {"pairs": n, "components": len(ids)}
        cells[cell] = rec
        if not n:
            continue
        selected = values[mask]
        observed = selected.mean(0)
        rec["means"] = {
            arm: dict(zip(keys, v.tolist(), strict=True)) for arm, v in zip(ARMS, observed, strict=True)
        }
        # Reweight by component multiplicity, not by pair count twice.
        weights = multiplicity[:, ids]
        size = weights @ np.bincount(pick).astype(float)
        rec["empty_draws"] = int((size == 0).sum())
        sampled = None
        if len(ids) >= 2 and not rec["empty_draws"]:
            total = np.zeros((len(ids), len(ARMS), len(keys)))
            np.add.at(total, pick, selected)
            sampled = (weights @ total.reshape(len(ids), -1) / size[:, None]).reshape(
                draws, len(ARMS), len(keys)
            )
        elif cell in CORE:
            raise ValueError(f"missing core support for {cell}")
        comparisons = {}
        for a, b in CONTRASTS:
            i, j = ARMS.index(a), ARMS.index(b)
            delta = observed[i] - observed[j]
            diff = selected[:, i, 0] - selected[:, j, 0]
            label = a + "-" + b
            result = {
                "delta": dict(zip(keys, delta.tolist(), strict=True)),
                "net_correct_directions": float(2 * diff.sum()),
                "pairs_better": int((diff > 0).sum()),
                "pairs_worse": int((diff < 0).sum()),
                "ci95": None,
            }
            if sampled is not None:
                boots = sampled[:, i] - sampled[:, j]
                bounds = np.quantile(boots, [0.025, 0.975], axis=0).T
                result["ci95"] = dict(zip(keys, bounds.tolist(), strict=True))
                if cell in CORE:
                    joint[cell, label] = boots[:, 0].copy()
            comparisons[label] = result
        rec["differences"] = comparisons
    require(len(joint) == len(CORE) * len(CONTRASTS), "incomplete simultaneous family")
    return {"cells": cells, "simultaneous_single": joint_sensitivity(cells, joint), "draws": draws}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--roster-sha256", required=True)
    args = parser.parse_args()
    require(args.roster_sha256 == ROSTER, "wrong prediction axis")
    tape = read_tape(args.predictions, args.sha256, 3204)
    path = OUT / (args.sha256 + ".json")
    require(not path.exists(), "prediction tape already graded")
    groups, masks, error = inputs(tape)
    result = evaluate(tape, groups, masks)
    result.update(
        selection_eligible=False,
        scope="Reused local component split of the training-only matched acquisition study.",
        control_max_abs_error=error,
        roster_sha256=ROSTER,
        predictions_sha256=args.sha256,
        pairs_sha256=PAIRS,
        projection_sha256=PROJECTION,
        exposure_sha256=EXPOSURE_SHA,
        judge_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        usage=process(),
    )
    blob = json.dumps(result, allow_nan=False) + "\n"
    OUT.mkdir(exist_ok=True, parents=True)
    with path.open("x") as file:
        file.write(blob)
    print(
        path,
        len(blob),
        hashlib.sha256(blob.encode()).hexdigest(),
        result["usage"],
        result["simultaneous_single"],
    )
    for name, cell in result["cells"].items():
        if not cell["pairs"]:
            print(name, 0)
            continue
        d = cell["differences"]["full-local_query"]
        print(
            name,
            cell["pairs"],
            cell["components"],
            *[round(cell["means"][a]["single"], 5) for a in ARMS[:2]],
            d["ci95"]["single"] if d["ci95"] else None,
            d.get("simultaneous95"),
        )


if __name__ == "__main__":
    main()
