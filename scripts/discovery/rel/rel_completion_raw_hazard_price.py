"""Price the novelty axis exactly once with the original two physical networks."""

import argparse
import os
import sys
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import (
    cleavage_issue,
    event_fit,
    ion_hazard_fit,
    observed_cleavage_issue,
    observed_event,
    refit_model,
)
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_proposals as source
from scripts.discovery import rel_completion_raw_hazard_data as physical
from scripts.discovery.frontier_real import require

CONTROL = "a10406d09a42577b323925895104ae74c3cbbdad60973e2d9747ff18b9750c6e"
HAZARD = "ce88b2c304e79847750b618484cb70f4cdcfa06093660f595fc7d9f0bd808389"
TRAIN = ion_hazard_fit
Table = observed_event.EventTable
ARMS = ("paired", "environment")
ROOT = physical.ROOT
TRIAL = sys.modules[__name__]


def binding(inputs):
    return dict(
        inputs=inputs,
        controller=CONTROL,
        fit=HAZARD,
        paired=observed_cleavage_issue.FIT,
        arms=list(ARMS),
        code=grammar.digest(__file__),
        table=grammar.digest(observed_event.__file__),
        pack=grammar.digest(ion_hazard_fit.__file__),
        oracle_inventory=False,
        allow_promotion=False,
    )


def corrections(nets, table, ids, cap):
    batch, peaks, environment = TRAIN.context(table, ids, cap)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        k1 = nets["paired"](*batch)
        h = nets["environment"](batch, peaks, environment)
    return torch.stack((k1, h)), batch[0].overflow


def controls():
    trial = observed_event.trial("ion_hazard_issue")
    output, menus, doc = observed_event.prices(trial, HAZARD, CONTROL)
    return {
        role: (
            menus[role]["products"],
            np.stack([output[role]["products"][arm] for arm in ARMS]),
            doc["reports"][role]["owners"],
        )
        for role in physical.supply.ROLES
    }


def load(pin):
    report = source.read_receipt(ROOT / "effects.json", pin)
    require(report["binding"] == binding(report["binding"]["inputs"]), "foreign physical correction")
    with np.load(checked(ROOT / "effects.npz", report["sha"]), allow_pickle=False) as f:
        return dict(f), report


def issue(inputs):
    start = perf_counter()
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "nonmatching CUDA policy")
    refit_model.configure()
    torch.use_deterministic_algorithms(True)
    nets = dict(
        paired=cleavage_issue.models(observed_cleavage_issue.FIT)["paired"],
        environment=event_fit.models(TRAIN, HAZARD)["environment"],
    )
    ready = perf_counter()
    output = {}
    reports = {}
    for role in physical.supply.ROLES:
        before = perf_counter()
        v, slots, _ = physical.load(inputs, role)
        loaded = perf_counter()
        values, stats = observed_event.physical.apply(TRIAL, nets, v)
        require(
            values.shape[1:] == slots.shape and torch.are_deterministic_algorithms_enabled(),
            "wrong observed row axis",
        )
        output[role] = values
        stats.update(
            load_s=loaded - before,
            owners=grammar.sha(v.source.owners),
            slots=grammar.sha(slots),
            reserved=torch.cuda.max_memory_reserved() / 2**30,
        )
        reports[role] = stats
        print(role, stats, flush=True)
        del v
    path = ROOT / "effects.npz"
    with path.open("xb") as f:
        np.savez(f, **output)
    return dict(binding=binding(inputs), reports=reports, model_s=ready - start, sha=grammar.digest(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs")
    with usage.Scope() as scope:
        doc = issue(parser.parse_args().inputs)
    doc.update(scope=scope.report(), usage=usage.process())
    print(doc)
    grammar.stamp(ROOT / "effects.json", doc)
