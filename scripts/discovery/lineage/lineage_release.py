"""Resolve the final owner-eligibility maps for preparing a new training run.

This module executes in training custody. A downstream pipeline has to rebuild
the simulator, synthetic labels, spelling selectors and all donor indexes. Only
fresh eligible donor stores may be exported to inference.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from scripts.discovery.lineage import CORPUS, MEMBERS, ORIGIN, PACK, base_inputs
from scripts.discovery.lineage_core import ROOT, check
from scripts.discovery.lineage_report import load, read_guards
from scripts.discovery.writer_offers import _signed

TOPOLOGY = "ee7e0af94987a8c5822655e0657bfa9ab553cbde8d094ecb34f678b6f35ea9e5"


@dataclass(frozen=True)
class TrainingScope:
    """Positive eligibility arrays aligned to the bound upstream tables."""

    measured: np.ndarray  # roles-fit/pack/molecules.parquet
    donor: np.ndarray  # roles-fit/pack/molecules.parquet
    teacher: np.ndarray  # omni_np_v4 corpus/members.parquet
    prior: np.ndarray  # roles-fit/pack/prior_held.npy (opposite polarity)
    simulated: np.ndarray  # synth/rows.npy, not prior ordinals


def resolve(topology=TOPOLOGY):
    audit, expansion = load("topology", topology)
    roles, _ = read_guards(audit["measured_context"], audit["prior"])
    scope = TrainingScope(
        roles["train"], roles["donor_strict"], roles["teacher"], expansion["prior"], expansion["synth"]
    )
    i, _, synth, _, live = base_inputs()
    check(audit["input_sha"] == synth["graph_rows"], "simulator inputs")

    def projection(key):
        return i.bind(PACK + key, i.guard["overlays"][key])

    def source(key):
        return np.load(i.bind(ORIGIN + "synth/" + key, synth["outputs"][key]), mmap_mode="r")

    def signed(key):
        return i.bind(key, _signed(i.roles["inputs"], key))

    measured = pl.read_parquet(projection("molecules.parquet"), columns=["mol_id", "train", "key"])
    teacher = pl.read_parquet(signed(MEMBERS), columns=["mol_id", "spectra"])
    keys = pl.read_parquet(signed(CORPUS), columns=["mol_id", "metric_key"])
    counts = teacher["spectra"].list.len().fill_null(0).to_numpy()
    check(
        len(measured) == len(scope.measured) == len(scope.donor) and len(counts) == len(scope.teacher),
        "measured owner dimensions",
    )
    check(
        (scope.measured <= measured["train"].to_numpy()).all() and (scope.donor <= scope.measured).all(),
        "new measured exposure",
    )
    check(
        counts[scope.teacher].min() > 0 and scope.donor.sum() <= live["custody"]["kept_donors"], "empty owner"
    )
    accepted = teacher["mol_id"].to_numpy()[scope.teacher]
    check(np.isin(measured["mol_id"].to_numpy()[scope.measured], accepted).all(), "broken teacher projection")
    # No target alias can reintroduce an embargoed relative through another
    # training source with an alternate owner ID.
    for table, role in ((teacher, scope.teacher), (measured, scope.measured)):
        metric = table.select("mol_id").join(
            keys, on="mol_id", how="left", maintain_order="left", validate="1:1"
        )["metric_key"]
        check(not metric.null_count(), "unknown training identity")
        blocked = metric.filter(~role).implode()
        check(not metric.filter(role).is_in(blocked).any(), "mixed admission across identity aliases")
    source_scans = pl.read_parquet(
        i.bind(PACK + "spectra.parquet", _signed(i.roles["inputs"], "wpack2_p128_guarded/spectra.parquet")),
        columns=["mol"],
    )
    fit = (np.load(projection("s_role.npy")) & 1) != 0
    used = fit & scope.measured[source_scans["mol"].to_numpy()]
    rows, ok, prior_held = source("rows.npy"), source("ok.npy"), np.load(projection("prior_held.npy"))
    check(
        scope.simulated.dtype == scope.prior.dtype == bool
        and scope.simulated.shape == rows.shape == ok.shape
        and scope.prior.shape == prior_held.shape,
        "prior dimensions",
    )
    check(
        not (prior_held & scope.prior).any() and (scope.simulated <= (ok & scope.prior[rows])).all(),
        "synthetic exposure",
    )
    check(
        scope.prior.sum() == audit["expanded_prior"] and scope.simulated.sum() == audit["expanded_sim"],
        "changed topology guard",
    )
    for array in vars(scope).values():
        array.setflags(write=False)
    details = {
        "topology": topology,
        "input_pins": i.hashes,
        "owners": {name: int(value.sum()) for name, value in vars(scope).items()},
        "teacher_scans": int(counts[scope.teacher].sum()),
        "measured_scans": int(used.sum()),
        "source": receipt.file_digest(Path(__file__)),
    }
    return scope, details


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--topology", default=TOPOLOGY)
    args = parser.parse_args()
    _, checks = resolve(args.topology)
    receipt.write(ROOT / "release.json", checks)
    print({k: v for k, v in checks.items() if k != "input_pins"}, usage.process())
