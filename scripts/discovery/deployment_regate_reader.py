"""One physical pass over both new raw gates. Counterfactuals never combine readers.

Unsigned input cannot be graded. load(pin) replays all immutable controls before
returning any prices. orders[role][arm][0][policy] is the unchanged 40232 gate.
effects[role][arm][policy] contains 40205 like and geometry FP32 log increments
and three 39910 pairs [nominal, activity correction] awaiting marginalization.
"""

from __future__ import annotations

import argparse
import os
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from casmi.inverse import internal_loss, path_marginal, trajectory_site_pack, yield_reader
from scripts.discovery import cooperative_cleavage_fit as train
from scripts.discovery import deployment_regate_context as context
from scripts.discovery import deployment_regate_support as support
from scripts.discovery import deployment_repeat_issue as repeat
from scripts.discovery import event_fit, event_issue, path_ladder_virtual, path_reader_fit, path_scan_table
from scripts.discovery import observed_event_direct as direct
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = context.ROOT / "issue"
REPEAT = ("mixed", "balanced", "dual")
GRAPH = ("like", "geometry")
CHANNELS = (*GRAPH, *(reader + d for reader in REPEAT for d in ("", ".activity")))
READERS = (*GRAPH, *REPEAT)
FIT = "72d84a2e5782c11747a0f2895637305b914bcae1b59154d225e09b5e81308e56"
CONTROL = "062186b345e290bbb20e36e397d2e67afeef3d022ba18e82996228614082f913"
CONTEXT = "3a9923e3f1da44909aef7701c99c67821ed05530cf8209832481f3213acfbedc"
ATOL, RTOL = 3.1e-5, 1e-6
ROLES = context.ROLES
POLICIES = context.POLICIES
ARMS = context.ALL
gate = support.issuer.gate


def binding():
    proof = context.receipt(context.CONTEXT, CONTEXT)["binding"]
    require(
        proof == context.binding(proof["geometry"])
        and train.BATCH == path_reader_fit.BATCH == support.WIDTH == 128,
        "changed context",
    )
    return dict(
        schema="casmi.deployment.regate.reader.v1",
        deployment_only=True,
        allow_evaluation=False,
        allow_promotion=False,
        context=CONTEXT,
        order=support.ORDER,
        readers=list(READERS),
        channels=list(CHANNELS),
        roles=list(ROLES),
        arms=list(ARMS),
        policies=list(POLICIES),
        width=support.WIDTH,
        graph_fit=FIT,
        graph_control=CONTROL,
        repeat_fit=gate.FIT,
        repeat_control=gate.PHYSICAL,
        workspace=":4096:8",
        atol=ATOL,
        rtol=RTOL,
        issuer=digest(__file__),
        code={
            m.__name__: digest(m.__file__)
            for m in (
                train,
                train.model,
                train.geometry,
                train.conditional_cleavage_fit,
                context,
                support,
                path_ladder_virtual,
                path_ladder_virtual.ladder,
                path_reader_fit,
                path_scan_table,
                trajectory_site_pack,
                internal_loss,
                path_marginal,
                yield_reader,
                event_fit,
                event_issue,
                event_issue.cleavage_fit,
                direct,
                repeat,
                repeat.train,
            )
        },
    )


def assemble(v, k, owner, audit, features):
    """One shared K1/K2, ladder, scan and site graph per physical offer."""
    t = path_reader_fit.Physical(v, k, v.sites)
    order, _, cap = event_issue.cleavage_fit.schedule(t.cost, 1, train.BATCH)
    require(cap == t.sentinel, "different carrier schedule")
    t.neighbors = yield_reader.cache(t.peaks)
    t.exposure = internal_loss.cache(t.peaks)
    t.ladder = path_ladder_virtual.ladder.Ladder(
        t.store, torch.from_numpy(features["alias"]).cuda(), torch.from_numpy(features["moments"]).cuda()
    )
    t.primary = path_ladder_virtual.Primary(t.store, torch.from_numpy(features["count"]).cuda())
    graph = audit["topology"]
    t.context = trajectory_site_pack.Store(
        torch.from_numpy(graph.index).cuda(),
        torch.from_numpy(graph.words.view(np.int64).ravel()).cuda(),
        torch.from_numpy(graph.span.view(np.int16).ravel()).cuda(),
        graph.degree,
        t.store.raw_off,
        t.extra.raw,
        t.store.index,
        order,
    )
    columns = []
    for role in ROLES:
        doc, fields = path_scan_table.columns(role)
        require(
            doc["owners"] == support.SIZES[role]
            and dict(roster=doc["roster"], values=doc["values"]) == audit["scan"][role],
            "owner or measurement changed",
        )
        columns.append(path_scan_table._mount(fields["features"], t.peaks.device, None))
    loc = torch.as_tensor(owner[v.owner], device=t.peaks.device, dtype=torch.int32)
    t.scan_context = torch.cat(columns).index_select(0, loc)
    require(t.scan_context.shape == (len(v.index), 96, 48), "misaligned scan exposure")
    return t


def corrections(models, table, ids, cap):
    physical = table.batch(ids, cap)
    args = train.features(table, ids, physical)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        values = [torch.stack([models[arm](*args) for arm in GRAPH])]
        for arm in REPEAT:
            net = models[arm]
            mass, area = net.rates(*physical)
            reliability = net.reliability(physical[1], args[4])
            values.append(path_marginal.activity(mass, area, reliability, physical[0][3]))
    return torch.cat(values), train.invalid(args)


def pack(fields):
    arrays = []
    for name in READERS:
        x = fields[name]
        arrays.append(x[None] if name in GRAPH else x)
    return np.concatenate(arrays)


def unpack(z):
    require(
        z.shape[0] == len(CHANNELS) and z.dtype == np.float32 and np.isfinite(z).all(),
        "unexpected chemistry shape",
    )
    z.flags.writeable = False
    out = {k: z[i] for i, k in enumerate(GRAPH)}
    out.update({k: z[i : i + 2] for k, i in zip(REPEAT, range(len(GRAPH), len(z), 2), strict=True)})
    return out


def prices(m, effects, base=None):
    """Apply immutable absolute physical responses after any declared late composition shift."""
    if base is None:
        base = m.scores
    require(
        base.shape == m.scores.shape
        and base.dtype == np.float64
        and np.isfinite(base).all()
        and not base[~m.valid].any(),
        "invalid posterior base",
    )
    result = {"base": base}
    for k in GRAPH:
        result[k] = base + effects[k]
    for k in REPEAT:
        result[k] = base + effects[k][0]
        result[k + "_int"] = path_marginal.prices(m.groups, base, effects[k])
    return result


def baseline(orders, doc):
    trial = direct.event.trial("cooperative_cleavage_issue")
    delta, original = direct.load(trial, FIT, CONTROL)
    axis = direct.event.arms(trial)
    out = {}
    for role in ROLES:
        out[role] = {}
        reference = original["reports"][role]
        require(reference["owners"] == doc["reports"][role]["owners"], "different raw roster")
        for policy in POLICIES:
            m, base, old = orders[role][ARMS[0]][1][policy]
            require(
                sha(m.sid) == reference["rows"][policy] and np.array_equal(base["joint"], m.scores),
                "different baseline",
            )
            fields = {k: delta[role][policy][axis.index(k)] for k in GRAPH}
            fields.update({k: old[repeat.READERS.index(k)] for k in REPEAT})
            out[role][policy] = pack(fields)
    return out


def overlay(values, previous, address, valid):
    """Explicit signed branch. Original positions always retain policy-specific FP32 bytes."""
    require(
        address.shape == valid.shape
        and address.dtype.kind == "i"
        and valid.dtype == bool
        and np.array_equal(address != -1, valid)
        and previous.shape[1] == len(valid)
        and previous.shape[0] == len(values)
        and np.all((address >= -1 - previous.shape[-1]) & (address < values.shape[-1])),
        "missing or out-of-range response",
    )
    result = np.zeros((len(values), *valid.shape), dtype=np.float32)
    i, j = np.nonzero(address <= -2)
    result[:, i, j] = previous[:, i, -2 - address[i, j]]
    take = address >= 0
    result[:, take] = values[:, address[take]]
    return result


def parity(x, old):
    require(
        x.shape == old.shape
        and len(x) == len(CHANNELS)
        and x.dtype == old.dtype == np.float32
        and x.ndim == 2
        and x.shape[1] > 0,
        "wrong control geometry",
    )
    d = np.abs(x.astype(np.float64) - old)
    result = dict(
        n=x.shape[1],
        maximum=d.max(1).tolist(),
        rms=np.sqrt((d**2).mean(1)).tolist(),
        changed=(d > 0).sum(1).tolist(),
    )
    require(np.all(d <= ATOL + RTOL * np.abs(old)), f"control price drift {result}")
    return result


def signature(z, m):
    require(z.shape == (len(CHANNELS), *m.sid.shape) and not z[:, ~m.valid].any(), "unsupported exposure")
    effects = unpack(z)
    proof = dict(
        sid=sha(m.sid),
        pos=sha(m.positions),
        groups=sha(m.groups),
        delta=sha(z),
        prices={k: sha(x) for k, x in prices(m, effects).items()},
    )
    return effects, proof


def verify(arrays):
    """Reconstruct the sparse map from locked positions, independently of the stored responses."""
    require(set(arrays) == {"effect", "owner", "sid", "sentinel"}, "unknown overlay")
    values = arrays["effect"]
    require(
        values.dtype == np.float32
        and values.shape == (len(CHANNELS), len(arrays["sid"]))
        and np.isfinite(values).all(),
        "invalid physical tape",
    )
    orders, doc = support.issuer.load(support.ORDER)
    prior = baseline(orders, doc)
    results, checks = {}, {}
    begin = offset = 0
    for role in ROLES:
        n = support.SIZES[role]
        owner, sid, control, lookup = support.index_role(orders[role], n, offset)
        end = offset + len(sid)
        require(
            np.array_equal(owner + begin, arrays["owner"][offset:end])
            and np.array_equal(sid, arrays["sid"][offset:end])
            and np.array_equal(control, arrays["sentinel"][begin : begin + n]),
            "different measured request",
        )
        live = control >= 0
        info = dict(
            owners=doc["reports"][role]["owners"],
            sentinel=parity(values[:, control[live]], prior[role]["products"][:, live, 0]),
            prices={},
        )
        actual = {}
        old = np.concatenate([prior[role][k] for k in POLICIES], axis=2)
        for arm in ARMS:
            actual[arm] = {}
            info["prices"][arm] = {}
            packed = {}
            for policy in POLICIES:
                m = orders[role][arm][0][policy]
                z = (
                    prior[role][policy]
                    if arm == ARMS[0]
                    else overlay(values, old, lookup[arm][policy], m.valid)
                )
                packed[policy] = z
                actual[arm][policy], info["prices"][arm][policy] = signature(z, m)
            products, full = (orders[role][arm][0][s] for s in POLICIES)
            overlap = gate.overlap(full, products)
            i, j = np.nonzero(overlap >= 0)
            info["prices"][arm]["shared"] = parity(
                packed["full"][:, i, overlap[i, j]], packed["products"][:, i, j]
            )
        results[role], checks[role] = actual, info
        begin += n
        offset = end
    require(
        begin == len(arrays["sentinel"]) and len(arrays["owner"]) == offset == values.shape[-1],
        "unclaimed physical offer",
    )
    return orders, results, checks


@torch.no_grad()
def run(scope):
    start = perf_counter()
    proof = binding()
    require(
        not ROOT.exists() and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == proof["workspace"],
        "occupied release or different compute mode",
    )
    direct.event.refit_model.configure()
    torch.use_deterministic_algorithms(True)
    graph = event_fit.models(train, FIT)
    mixed = repeat.train.models(gate.FIT)
    models = {k: graph[k] for k in GRAPH} | {k: mixed[k] for k in REPEAT}
    v, k, owner, slot, _, audit, fields = context.load(CONTEXT)
    t = assemble(v, k, owner, audit, fields)
    rows, cols = np.nonzero(slot >= 0)
    require(np.array_equal(slot[rows, cols], np.arange(len(rows))), "misordered request")
    request = dict(owner=owner[rows], sid=v.sid[v.source.index[rows, cols]], sentinel=audit["sentinel"])
    driver = SimpleNamespace(TRAIN=train, ARMS=CHANNELS, corrections=corrections)
    del fields, k, graph, mixed, audit
    torch.cuda.synchronize()
    ready = perf_counter()
    out = v.restore(event_issue.increments(driver, models, t)).cpu().numpy()
    require(out.shape == (len(CHANNELS), *slot.shape) and not out[:, slot < 0].any(), "padding scored")
    request["effect"] = np.ascontiguousarray(out[:, rows, cols])
    cap = list(t.cap)
    del v, t, out
    done = perf_counter()
    print(
        "issued", len(rows), "prepare", ready - start, "inference", done - ready, usage.process(), flush=True
    )
    _, _, checks = verify(request)
    require(proof == binding() and torch.are_deterministic_algorithms_enabled(), "changed issuer")
    print("controls", {r: checks[r]["sentinel"] for r in ROLES}, flush=True)
    context.publish(
        ROOT,
        proof,
        request,
        checks=checks,
        capacity=cap,
        seconds=dict(ready=ready - start, inference=done - ready, verify=perf_counter() - done),
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        costs=scope.report(),
    )


def load(pin):
    doc = context.receipt(ROOT, pin)
    require(doc["binding"] == binding(), "different reader or upstream evidence")
    orders, results, checks = verify(context.packet(ROOT, doc))
    require(checks == doc["checks"], "different signed prices")
    return orders, results, doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    with usage.Scope() as scope:
        parser.parse_args()
        run(scope)
    print(scope.report(), flush=True)
