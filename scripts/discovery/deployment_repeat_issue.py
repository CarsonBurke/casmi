"""Lock all raw deployment-reader contrasts before joining any exposed outcomes."""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from casmi.inverse import path_marginal
from scripts.discovery import (
    deployment_offsets,
    event_issue,
    rel_issue,
    yield_reader_issue,
)
from scripts.discovery import (
    deployment_repeat as train,
)
from scripts.discovery import (
    deployment_repeat_inputs as inputs,
)
from scripts.discovery import (
    observed_event_direct as direct,
)
from scripts.discovery import (
    path_marginal_replay as control,
)
from scripts.discovery import (
    refit_model_data as data,
)
from scripts.discovery.refit_model_data import require

ROOT = train.ROOT / "issue"
ORIGINAL = "baa9f8ae66e477b8b7df55b825ebd3bef53c8519a59a7f7022a3d9e3bf8634e7"
READERS = ("independent", "repeat", *train.ARMS)
CHANNELS = ("native", "integrated")


def binding(fit):
    modules = (
        train,
        inputs,
        event_issue,
        path_marginal,
        yield_reader_issue,
        direct,
        direct.event,
        inputs.resolve,
        inputs.two,
        inputs.gate,
        inputs.observed_bundle,
        inputs.observed_transfer,
        inputs.path_contamination,
        inputs.path_gradient,
        inputs.search,
        inputs.transfer_prior_lookup,
        deployment_offsets,
    )
    return dict(
        **train.POLICY,
        schema="casmi.deployment.repeat.exposed.v1",
        fit=fit,
        parent=train.binding(train.PATH),
        control_fit=train.BASELINE,
        control=ORIGINAL,
        independent_fit=yield_reader_issue.PARENT,
        activity=control.PRICE,
        order=inputs.resolve.products.PRODUCTS,
        k1=inputs.resolve.PIN,
        k2=direct.observed_two_channel_release.PIN,
        chemistry=inputs.search.PIN,
        gate=inputs.gate.binding(),
        workspace=":4096:8",
        populations=inputs.ROLES,
        policies=list(inputs.POLICIES),
        offsets=list(inputs.OFFSETS),
        readers=list(READERS),
        channels=list(CHANNELS),
        producer=data.digest(__file__),
        modules={m.__name__: data.digest(m.__file__) for m in modules},
    )


def corrections(models, table, ids, capacity):
    args = table.batch(ids, capacity)
    neighbors = table.neighbors[ids]
    values = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for arm in READERS:
            net = models[arm]
            if arm == "independent":
                x = path_marginal.corrections(net, *args)
            else:
                mass, area = net.rates(*args)
                reliability = net.reliability(args[1], neighbors)
                x = path_marginal.activity(mass, area, reliability, args[0][3])
            values.append(x)
    return torch.cat(values), args[0][0].overflow | args[3].batch.overflow


def prices(menu, base, responses):
    """All prices share the issued positions. The physical-only view has zero offset."""
    require(
        tuple(base) == inputs.OFFSETS
        and responses.shape == (len(READERS), 2, *menu.sid.shape)
        and responses.dtype == np.float32
        and np.isfinite(responses).all()
        and not responses[:, :, ~menu.valid].any()
        and np.array_equal(base["joint"], menu.scores)
        and not base["physical"].any(),
        "wrong reader positions or offsets",
    )
    for offset, anchor in base.items():
        require(
            anchor.shape == menu.sid.shape
            and anchor.dtype == np.float64
            and np.isfinite(anchor).all()
            and not anchor[~menu.valid].any(),
            "bad anchor",
        )
        if offset != "physical":
            yield f"{offset}.base", anchor
        for name, delta in zip(READERS, responses, strict=True):
            yield f"{offset}.{name}.native", anchor + delta[0]
            yield f"{offset}.{name}.integrated", path_marginal.prices(menu.groups, anchor, delta)


def signature(menu, base, responses):
    return dict(
        sid=data.sha(menu.sid),
        groups=data.sha(menu.groups),
        input=data.sha(menu.scores),
        responses=data.sha(responses),
        prices={k: data.sha(x) for k, x in prices(menu, base, responses)},
    )


def project(role, nets, transfer, reference, authorized, activity):
    started = perf_counter()
    orders, owner = inputs.menu(role)
    require(authorized["owners"] == activity["owners"] == owner, "changed development population")
    views = inputs.virtual(role, orders, owner)
    base, parity = inputs.offsets(transfer, role, orders, views["full"].source)
    tensors = {}
    hashes = {}
    stats = {}
    for policy, m in orders.items():
        v = views.pop(policy)
        start = perf_counter()
        require(
            data.sha(m.sid) == authorized["rows"][policy]
            and np.array_equal(v.source.sid[v.source.index], m.sid),
            "changed raw candidate support",
        )
        table = yield_reader_issue.EventTable(v, role=role, policy=policy)
        driver = SimpleNamespace(
            TRAIN=train.yield_reader_fit, ARMS=tuple(range(2 * len(READERS))), corrections=corrections
        )
        ready = perf_counter()
        response = v.restore(event_issue.increments(driver, nets, table)).cpu().numpy()
        inferred = perf_counter()
        delta = response.reshape(len(READERS), 2, *m.sid.shape)
        for i, name in enumerate(("independent", "repeat")):
            expected = reference[policy][name]
            require(np.array_equal(expected, delta[i, 0]), f"changed {role} {policy} {name} baseline")
        del table, v
        hashes[policy] = signature(m, base[policy], delta)
        if policy == "products":
            require(
                hashes[policy]["prices"]["joint.independent.integrated"]
                == activity[policy]["hashes"]["marginal"],
                "different 39551/52 benchmark",
            )
        tensors[f"{policy}_change"] = delta
        for offset in ("transfer", "chemical"):
            tensors[f"{policy}_{offset}"] = base[policy][offset]
        stats[policy] = dict(
            table=ready - start,
            compute=inferred - ready,
            restore=perf_counter() - inferred,
            positions=int(m.valid.sum()),
            joint_error=parity[policy],
        )
    report = dict(owners=owner, locked=hashes, profile=stats, elapsed_s=perf_counter() - started)
    print(role, stats, report["elapsed_s"], flush=True)
    return tensors, report


@torch.no_grad()
def run(fit):
    start = perf_counter()
    cfg = binding(fit)
    require(
        os.environ.get("CUBLAS_WORKSPACE_CONFIG") == cfg["workspace"]
        and ROOT.resolve() == ROOT.absolute()
        and not ROOT.exists(),
        "wrong compute mode or occupied release",
    )
    train.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    frozen = direct.event.trial("yield_reader_issue")
    locked, prior = direct.load(frozen, train.BASELINE, ORIGINAL)
    old = direct.event.event_fit.models(frozen.TRAIN, train.BASELINE)["repeat"]
    independent = yield_reader_issue.reference()
    nets = dict(independent=independent, repeat=old, **train.models(fit))
    transfer = deployment_offsets.restore()
    activity = json.loads(rel_issue._read(inputs.path_contamination.LOCK, control.PRICE, 1 << 20))["binding"]
    require(
        tuple(locked) == tuple(inputs.ROLES)
        and tuple(nets) == READERS
        and activity["fit"] == yield_reader_issue.PARENT,
        "changed controls",
    )
    reports = {}
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        stage = Path(tmp)
        for role in inputs.ROLES:
            reference = {
                k: dict(zip(direct.event.arms(frozen), x, strict=True)) for k, x in locked[role].items()
            }
            tensors, r = project(
                role, nets, transfer, reference, prior["reports"][role], activity["roles"][role]
            )
            path = stage / (role + ".npz")
            np.savez(path, **tensors)
            reports[role] = dict(**r, bytes=path.stat().st_size, sha256=data.digest(path))
            del tensors
        require(binding(fit) == cfg and torch.are_deterministic_algorithms_enabled(), "changed score closure")
        doc = dict(
            binding=cfg,
            reports=reports,
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            elapsed_s=perf_counter() - start,
        )
        (stage / "receipt.json").write_text(json.dumps(doc, allow_nan=False, sort_keys=True) + "\n")
        stage.rename(ROOT)
    print("Locked", data.digest(ROOT / "receipt.json"), doc["elapsed_s"], doc["reserved_gib"], flush=True)


def load(fit, pin):
    """Validate all exposed populations, estimands and hashes before permitting a grade."""
    require(ROOT.resolve() == ROOT.absolute(), "indirect release")
    doc = train.read(ROOT, pin)
    require(
        doc["binding"] == binding(fit) and set(doc["reports"]) == set(inputs.ROLES),
        "unauthorized score release",
    )
    result = {}
    for role in inputs.ROLES:
        record = doc["reports"][role]
        orders, owner = inputs.menu(role)
        require(owner == record["owners"], "wrong roster")
        raw = rel_issue._read(ROOT / (role + ".npz"), record["sha256"], record["bytes"])
        output = {}
        with np.load(io.BytesIO(raw), allow_pickle=False) as file:
            for policy, m in orders.items():
                base = dict(
                    joint=m.scores,
                    transfer=file[f"{policy}_transfer"],
                    chemical=file[f"{policy}_chemical"],
                    physical=np.zeros_like(m.scores),
                )
                responses = file[f"{policy}_change"]
                require(
                    signature(m, base, responses) == record["locked"][policy], "incorrect signed estimands"
                )
                output[policy] = m, base, responses
        result[role] = output
    return result, doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit")
    with usage.Scope() as scope:
        run(parser.parse_args().fit)
    print(usage.process(), scope.report(), flush=True)
