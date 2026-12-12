"""Fit a conditional error model using only other families from the same excluded search route."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import conditional_residual as model
from casmi.inverse import residual_kernel
from scripts.discovery import (
    catalogue_fit,
    fit_projection,
    fit_worker,
    isomer_fit,
    panel_ancestry,
    panel_nested,
    panel_spectra,
    rel_oof,
    rel_reader_data,
    rel_reader_fit,
    transfer_prior,
    transfer_prior_release,
)
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_transfer_residual_20261212")
FOLD = ROOT / "fold.u8"
MODULE = "scripts.discovery.transfer_fit"
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
TARGET = rel_reader_fit.TARGET
TARGET_SHA = "f300332826a52fdbba0bc84d0399920a45de8f0cae89eed98e08907b2cd39ac8"
CODES_BATCH = 256
DONOR_BATCH = 4096
PAIR = (0, 2, 1, 4, 3)


def declaration(root):
    return {**base.declaration(root), "producer": DRIVER}


def contract():
    require(not TARGET.is_symlink() and data.digest(TARGET) == TARGET_SHA, "changed FIT decisions")
    return dict(
        schema="casmi.discovery.transfer.v1",
        trainer=data.digest(DRIVER),
        plan=data.PLAN,
        teacher=[0],
        upstream=rel_reader_data.binding("fit"),
        public=transfer_prior_release.FIT,
        code={
            m.__name__: data.digest(m.__file__)
            for m in (
                base,
                rel_reader_data,
                catalogue_fit,
                fit_worker,
                rel_oof,
                transfer_prior,
                model,
                residual_kernel,
            )
        },
        target=TARGET_SHA,
        folds=data.digest(FOLD),
        donor=list(PAIR),
        models=list(model.MODELS),
        columns={arm: model.feature_names(arm, transfer_prior.NAMES) for arm in model.MODELS},
        allow_promotion=False,
    )


def folds(plan):
    axis = plan._a
    full = axis.assignment[axis.family]
    ok = full != 0
    fold = full[ok]
    require(
        plan.sha256 == data.PLAN and data.sha(axis.owners[ok]) == fit_projection.OWNERS_SHA,
        "changed calibration population",
    )
    routes = rel_oof._routes(axis.owners[ok], axis.family[ok], fold)
    for i in range(1, 5):
        m = fold == i
        donors = fold == PAIR[i]
        require(
            m.any()
            and donors.any()
            and np.all(routes[m] == routes[donors][0])
            and not np.intersect1d(axis.family[ok][m], axis.family[ok][donors]).size,
            "different producer or overlapping family",
        )
    return fold.astype(np.uint8)


def plan_inputs():
    controller = panel_nested.Plan()
    f = folds(controller)
    ROOT.mkdir(exist_ok=True, parents=True)
    if not FOLD.exists():
        with FOLD.open("xb") as out:
            out.write(f)
    require(not FOLD.is_symlink() and FOLD.read_bytes() == f.tobytes(), "wrong family route bytes")
    print("Folds", np.bincount(f), data.sha(f))
    print("Pins", *catalogue_fit.prepare(sys.modules[__name__], controller, ROOT / "fit"))


def prepare_table(table, role):
    public = transfer_prior.load(role)
    require(
        table.proof["menu"] == public.menu
        and public.sha256 == getattr(transfer_prior_release, role.upper())
        and public.values.shape[:2] == table.scores.shape,
        "catalogue evidence misaligned",
    )
    table.public = rel_reader_data.upload(public.values)
    for i in range(0, len(table.codes), 65536):
        block = table.codes[i : i + 65536]
        block.copy_(model.unique_codes(block))
    return table


def accumulate(table, ids, cells, target):
    """Compute one signed summary, streaming each donor exactly once."""
    total = None
    for ix in ids.split(DONOR_BATCH):
        chunks = []
        for inner in ix.split(CODES_BATCH):
            codes = table.codes[table.index[inner]]
            prob = table.scores[inner].masked_fill(~table.live[inner], -torch.inf).softmax(1)
            chunks.append(residual_kernel.moments(codes, prob, target[inner]))
        partial = model.estimate(torch.cat(chunks), target[ix], cells[ix], table.live.size(1))
        total = partial if total is None else total + partial
    return total


def apply(table, ids, cells, memory, out):
    for ix in ids.split(CODES_BATCH):
        out[ix] = memory.summarize(table.codes[table.index[ix]], cells[ix])


def build(table, targets, f, *, profile):
    cells = model.ion_cells(table.ions, table.valid)
    active = (cells.amax(0) > 0).nonzero().flatten()
    cells = cells[:, active]
    features = torch.empty((*table.live.shape, 32), device=cells.device, dtype=torch.float32)
    total = None
    reports = []
    for i in [1] if profile else range(1, 5):
        q = (f == i).nonzero().flatten()
        support = (f == PAIR[i]).nonzero().flatten()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        events[0].record()
        summary = accumulate(table, support, cells, targets)
        total = summary if total is None else total + summary
        events[1].record()
        apply(table, q, cells, model.memory(summary), features)
        events[2].record()
        events[2].synchronize()
        reports.append(
            dict(
                fold=i,
                donor=PAIR[i],
                rows=len(q),
                support=len(support),
                accumulate_ms=events[0].elapsed_time(events[1]),
                emit_ms=events[1].elapsed_time(events[2]),
            )
        )
    result = model.memory(total)
    return result, active, features, reports


def run(sources, *, profile):
    cfg = contract()
    require(isomer_fit.contract_digest(cfg) == sources, "changed fitting policy")
    base.configure()
    start = perf_counter()
    table = prepare_table(rel_reader_data.Table("fit"), "fit")
    require(table.proof["owners"] == fit_projection.OWNERS_SHA, "FIT owners")
    f = rel_reader_data.upload(np.frombuffer(FOLD.read_bytes(), np.uint8))
    targets = rel_reader_data.upload(np.frombuffer(TARGET.read_bytes(), np.uint8).astype(np.int64))
    require(len(f) == len(table) == len(targets) == 70902, "changed FIT targets")
    upload = perf_counter() - start
    memory, active, features, blocks = build(table, targets, f, profile=profile)
    print("Honest", blocks, flush=True)
    states = {}
    reports = {}
    rows = (f == 1) if profile else slice(None)
    target, live, ions = targets[rows], table.live[rows], table.ions[rows]
    for arm in model.MODELS:
        begin = perf_counter()
        x = model.design(arm, table.scores[rows], features[rows], table.public[rows])
        weights, report = model.fit(x, live, target, ions)
        require(
            len(weights["coeff"]) == len(cfg["columns"][arm])
            and all(torch.isfinite(v).all().item() for v in weights.values()),
            "failed posterior fit",
        )
        states[arm] = {k: v.cpu() for k, v in weights.items()}
        reports[arm] = dict(
            **report,
            seconds=perf_counter() - begin,
            columns=cfg["columns"][arm],
            coefficients=states[arm]["coeff"].tolist(),
            null_coefficients=states[arm]["outside"].tolist(),
        )
        print(arm, reports[arm]["seconds"], len(report["order"]), report["order"][-1], flush=True)
        del x
    if not profile:
        states["memory"] = dict(
            graph=memory.graph.cpu(), interaction=memory.interaction.cpu(), active=active.cpu()
        )
    stats = dict(
        contract=cfg,
        trainer=cfg["trainer"],
        inputs=table.proof,
        binding=dict(pairs=fit_projection.PAIRS_SHA),
        reports=reports,
        blocks=blocks,
        active=len(active),
        elapsed_s=perf_counter() - start,
        upload_s=upload,
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
    )
    require(contract() == cfg, "changed during fitting")
    return states, stats


def verify(pin):
    root = ROOT / "fit"
    header = root / "fit.json"
    raw = header.read_bytes()
    require(len(pin) == 64 and data.sha(np.frombuffer(raw, np.uint8)) == pin, "changed fit")
    doc = json.loads(raw)
    plan = panel_nested.Plan()
    parent = panel_ancestry.Parent(**doc["parent"])
    decl = declaration(root)
    require(
        doc["contract"] == contract()
        and doc["contract"]["folds"] == data.sha(folds(plan))
        and tuple(doc["teacher"]) == data.TEACHER
        and doc["pin"] == plan.plan_sha256(data.TEACHER, **decl)
        and Path(parent.artifact) == decl["output"]
        and Path(parent.receipt) == decl["receipt"]
        and doc["binding"]["pairs"] == data.sha(plan.fit_rows(data.TEACHER))
        and doc["inputs"]["owners"] == fit_projection.OWNERS_SHA
        and doc["inputs"]["n"] == 70902
        and all(doc["inputs"][k] == v for k, v in doc["contract"]["upstream"].items())
        and doc["allow_promotion"] is False
        and sum(block["rows"] for block in doc["blocks"]) == 70902
        and [block["fold"] for block in doc["blocks"]] == [1, 2, 3, 4],
        "invalid family lineage",
    )
    verified = panel_ancestry.verify({"transfer": parent}, **panel_spectra.observed_sources())
    require(verified["transfer"] == doc["weights"], "wrong learned evidence")
    return doc


def load(pin):
    doc = verify(pin)
    path = Path(doc["parent"]["artifact"])
    identity = panel_ancestry._identity(path)
    states = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    m = states.pop("memory")
    require(
        tuple(states) == model.MODELS
        and m["graph"].shape == (residual_kernel.VOCAB, 5)
        and m["interaction"].shape == (len(m["active"]), residual_kernel.VOCAB * 3),
        "invalid posterior checkpoint",
    )
    result = model.Memory(m["graph"].cuda(), m["interaction"].cuda())
    learned = {arm: {k: v.cuda() for k, v in state.items()} for arm, state in states.items()}
    require(identity == panel_ancestry._identity(path), "modified during load")
    return result, m["active"].cuda(), learned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["plan", "profile", "fit", "worker"])
    parser.add_argument("--pin")
    parser.add_argument("--sources")
    parser.add_argument("--out-fd", type=int)
    args = parser.parse_args()
    if args.mode == "worker":
        fit_worker.publish(args.out_fd, *run(args.sources, profile=False))
        return
    with usage.Scope() as scope:
        if args.mode == "plan":
            plan_inputs()
            print(scope.report())
            return
        if args.mode == "profile":
            _, report = run(args.sources, profile=True)
        else:
            report = catalogue_fit.fit(
                sys.modules[__name__], panel_nested.Plan(), ROOT / "fit", args.pin, args.sources
            )
    report.update(allow_promotion=False, scope=scope.report(), process=usage.process())
    if args.mode == "profile":
        print(json.dumps(report, allow_nan=False))
    else:
        path = ROOT / "fit" / "fit.json"
        with path.open("x") as out:
            json.dump(report, out, allow_nan=False, indent=2)
        print("Frozen", data.digest(path), report["scope"], report["elapsed_s"])


if __name__ == "__main__":
    main()
