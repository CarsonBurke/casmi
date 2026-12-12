"""Assign novel physical slots on the same K2 ruler as products."""

import argparse
import os
import sys
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import event_fit, event_issue, observed_event, refit_model
from scripts.discovery import inverse_writer as grammar
from scripts.discovery import join_proposals as source
from scripts.discovery import path_reader_fit as TRAIN
from scripts.discovery import rel_completion_raw_k2_data as data
from scripts.discovery.frontier_real import require

CONTROL = "76458cd3b7a090858c13b32008bd05947340dcd9f85ae7c8545f8400e661c515"
HAZARD = "cfe23ba5398d1f8a1020eda3b99a64f9204de6668c69148d3053fa3f98fff330"
ARMS = ("independent", "coupled")
TRIAL = sys.modules[__name__]
ROOT = data.ROOT
ROLES = data.physical.supply.ROLES


def binding(inputs):
    return dict(
        inputs=inputs,
        controller=CONTROL,
        fit=HAZARD,
        arms=list(ARMS),
        code=grammar.digest(__file__),
        table=grammar.digest(event_issue.__file__),
        pack=grammar.digest(TRAIN.__file__),
        oracle_inventory=False,
        allow_promotion=False,
    )


def corrections(nets, table, ids, cap):
    args = table.batch(ids, cap)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        effects = torch.stack([nets[k](*args) for k in ARMS])
    return effects, args[0][0].overflow | args[3].batch.overflow


def controls():
    trial = observed_event.trial("path_reader_issue")
    output, menus, doc = observed_event.prices(trial, HAZARD, CONTROL)
    return {
        role: (
            menus[role]["products"],
            np.stack([output[role]["products"][arm] for arm in ARMS]),
            doc["reports"][role]["owners"],
        )
        for role in ROLES
    }


def load(pin):
    report = source.read_receipt(ROOT / "effects.json", pin)
    require(report["binding"] == binding(report["binding"]["inputs"]), "foreign physical correction")
    with np.load(checked(ROOT / "effects.npz", report["sha"]), allow_pickle=False) as f:
        return dict(f), report


def setup():
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "nonmatching CUDA policy")
    refit_model.configure()
    torch.use_deterministic_algorithms(True)
    return event_fit.models(TRAIN, HAZARD)


def apply(nets, v, second):
    start = perf_counter()
    table = TRAIN.Physical(v, second, v.sites)
    staged = perf_counter()
    effect = event_issue.increments(TRIAL, nets, table)
    values = v.restore(effect).cpu().numpy()
    require(
        np.isfinite(values).all()
        and not values[:, v.source.index == 0].any()
        and torch.are_deterministic_algorithms_enabled(),
        "invalid novel correction",
    )
    return values, dict(
        upload_s=staged - start,
        effect_s=perf_counter() - staged,
        rows=len(v.index),
        cap=list(map(int, table.cap)),
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


def issue(inputs):
    start = perf_counter()
    nets = setup()
    ready = perf_counter()
    output = {}
    reports = {}
    for role in ROLES:
        before = perf_counter()
        v, slots, second = data.load(inputs, role)
        loaded = perf_counter()
        values, stats = apply(nets, v, second)
        require(values.shape[1:] == slots.shape, "wrong physical support")
        output[role] = values
        stats.update(
            load_s=loaded - before,
            owners=grammar.sha(v.source.owners),
            slots=grammar.sha(slots),
        )
        reports[role] = stats
        print(role, stats, flush=True)
        del v, second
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
