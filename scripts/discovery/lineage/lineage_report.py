"""Judge-only evidence summary and checksummed role maps for a future V5 refit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from casmi import receipt, usage
from casmi.eval.transfer import checked
from scripts.discovery.lineage import population_views, summarize
from scripts.discovery.lineage_core import MANIFEST, ROOT, THRESHOLD, WRITER, check

CONTEXT = "a9afee55e49f23d0f7c845fb95bfc138016b5fb573a0f507f2867af06a8b3646"
PRIOR = "1884407ff5bca1066009b58f40d771cf0b3bbc959e96e01cf075e8b8c650649c"
EXPOSURE = "71240f1b4e7e62aecc2c7c214023fe812f3df2a372347491b5c97f29ae6d9cba"


def load(name, digest):
    meta = json.loads(checked(ROOT / f"{name}.json", digest).read_bytes())
    values = np.load(checked(ROOT / f"{name}.npz", meta["arrays"]["sha256"]), allow_pickle=False)
    return meta, values


def validate_roles(arrays, sizes):
    check(set(arrays) == set(sizes), "incomplete roles")
    for name, size in sizes.items():
        check(
            arrays[name].shape == (size,) and arrays[name].dtype == bool and arrays[name].any(),
            f"invalid {name}",
        )
    check(not (arrays["donor_strict"] & ~(arrays["donor_near"] & arrays["train"])).any(), "donor eligibility")


def read_guards(context_sha=CONTEXT, prior_sha=PRIOR):
    """Eligibility only. Every True retains an originally allowed owner.

    train, donor_near and donor_strict map pack/molecules.parquet positions.
    teacher maps members.parquet, including False for non-spectral owners.
    prior maps the packed prior, synth maps simulated positions in rows.npy.
    Refit the teacher and regenerate dependent evidence and analog indexes
    before using these maps. No role here is suitable as a ranking feature.
    """
    context, interactions = load("context", context_sha)
    donor, _ = load("donors", context["donors"])
    measured, m = load("measured", donor["measured"])
    prior, p = load("prior", prior_sha)
    check(
        measured["writer"] == WRITER and measured["bundle"] == donor["bundle"] == MANIFEST, "writer mismatch"
    )
    check(
        prior["threshold"] == THRESHOLD and prior["scaffold"] == measured["scaffold"], "definition mismatch"
    )
    for name in measured["inputs"].keys() & prior["inputs"].keys():
        check(measured["inputs"][name] == prior["inputs"][name], f"role mismatch {name}")
    maps = {k: m[k] for k in ("train", "teacher", "donor_near", "donor_strict")} | {
        k: p[k] for k in ("prior", "synth")
    }
    validate_roles(
        maps,
        dict(
            train=266527, teacher=262318, donor_near=266527, donor_strict=266527, prior=8380876, synth=638714
        ),
    )
    return maps, (m, p, interactions)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--context", default=CONTEXT)
    parser.add_argument("--prior", default=PRIOR)
    args = parser.parse_args()
    q, views = population_views()
    masks, (m, p, c) = read_guards(args.context, args.prior)
    folder = Path("data/tmp/discovery_20261211/judge-only")
    signed = json.loads(checked(folder / "receipt.json", EXPOSURE).read_bytes())
    direct = np.load(checked(folder / "exposure.npy", signed["mask"]["sha256"]))
    known = c["teacher_extra_copy"]
    check(not (known & ~direct).any(), "new affected query")
    measured = m["t_teacher"]
    sim = p["t_sim"]
    prior = p["t_prior"]
    total = np.maximum(measured, prior)
    check(
        (sim <= prior).all() and (p["t_iso"] <= sim).all() and (m["t_fit"] <= measured).all(),
        "bad parent role",
    )
    far = total < THRESHOLD
    clear_measured = (measured < THRESHOLD) & ~m["s_teacher"]
    no_seen_match = clear_measured & far & ~p["s_prior"]
    context = c["strict_identical"]
    metrics = {
        "eligible_max_median": total,
        "all_far": far,
        "measured_and_sim_far": np.maximum(measured, sim) < THRESHOLD,
        "prior_close_only": (measured < THRESHOLD) & (prior >= THRESHOLD),
        "any_ge85": total >= 0.85,
        "within_50": total < 0.50,
        "clear_measured": clear_measured,
        "clear_observed": no_seen_match,
        "strict_inputs": context,
        "near_inputs": c["near_identical"],
        "strict_inputs_clear_measured": clear_measured & context,
        "strict_inputs_all_far": far & context,
        "strict_inputs_clear_observed": no_seen_match & context,
        "no_direct_exposure": ~(known | direct),
    }
    check(len(q) == len(total) and not (views["masked"] & direct).any(), "changed acquisition state")
    result = {
        "context": args.context,
        "prior": args.prior,
        "exposure": EXPOSURE,
        "release": WRITER,
        "views": summarize(views, metrics),
        "retained": {k: int(v.sum()) for k, v in masks.items()},
        "usage": usage.process(),
        "source": receipt.file_digest(Path(__file__)),
    }
    receipt.write(ROOT / "summary.json", result)
    for key in ("gains", "unrecovered", "gains_v13_exclusive"):
        print(key, result["views"][key])
    print(result["usage"])


if __name__ == "__main__":
    main()
