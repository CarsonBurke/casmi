"""Extract unaggregated path intensities with a numerical scalar replay witness."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from scripts.discovery import conditional_innovation_fit as train
from scripts.discovery import conditional_innovation_issue as issue
from scripts.discovery import event_issue, observed_event_direct, reader_fit_gap, regate_innovation
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_peak_graph_competition_20261212")
FIT = reader_fit_gap.FIT
FIT_TAPE = "78c63e03785b1fafd723581b49f90db37a12e716bac3597a7a0c98e0ca2c9750"


class Reader(train.model.Reader):
    def marginal(self, rates, scans, peaks, neighbors, *, fixed=False):
        total, area = rates
        self.marks = total.view(*area.shape, -1).log1p()
        return super().marginal(rates, scans, peaks, neighbors, fixed=fixed)


def signals(net, args):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        delta = net(*args)
    return torch.cat((delta[None], net.marks.movedim(-1, 0)), dim=0)


def corrections(net, table, ids, cap):
    args = train.parent.features(table, ids, table.batch(ids, cap))
    return signals(net, args), train.parent.invalid(args)


def save(role, marks, observed, reference, **axes):
    diff = observed - reference
    err = float(np.max(np.abs(diff)))
    rms = float(np.sqrt(np.mean(np.square(diff), dtype=np.float64)))
    stable = err < 0.03 and rms < 0.00025 if role == "fit" else err == 0
    require(
        stable and torch.isfinite(marks.max()).item() and marks.min().item() >= 0,
        f"physical witness drift {err} {rms}",
    )
    path = ROOT / f"{role}.f16"
    with path.open("xb") as f:
        for block in marks.split(1024):
            block.half().cpu().numpy().tofile(f)
    return dict(
        shape=list(marks.shape), witness=sha(reference), error=err, rms=rms, digest=digest(path), **axes
    )


def fit(net):
    tape = reader_fit_gap.ROOT / "scores.npz"
    require(digest(tape) == FIT_TAPE, "changed FIT witness")
    with np.load(tape) as archive:
        reference = archive["physical"]
    t = train.training_table({})
    upstream = train.contract()["upstream"]
    require(all(t.proof[k] == v for k, v in upstream.items()), "changed FIT axes")
    ids, valid, cap = train.cleavage_fit.schedule(t.cost, train.EPOCHS, train.BATCH)
    require(
        cap == t.sentinel and np.array_equal(np.sort(ids[0][valid[0]]), np.arange(len(t))), "bad schedule"
    )
    order = train.path_device._upload(ids[0])
    # Masked copies of one cheap owner write an identical row. Redirect to a dummy row.
    dest = train.path_device._upload(np.where(valid[0], ids[0], len(t)).astype(np.int64))
    batch, where = torch.empty_like(order[0]), torch.empty_like(dest[0])
    bad = torch.zeros((), device="cuda", dtype=torch.bool)
    out = torch.empty((len(t) + 1, 128, 96), device="cuda", dtype=torch.float16)
    witness = torch.empty(out.shape[:2], device="cuda")

    def step():
        physical, rows = t.batch(batch, cap)
        args = train.parent.features(t, rows, physical)
        z = rows.restore(signals(net, args))
        bad.logical_or_(train.parent.invalid(args))
        witness.index_copy_(0, where, z[0])
        out.index_copy_(0, where, z[1:].movedim(0, -1).half())

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        for i in range(len(order)):
            batch.copy_(order[i])
            where.copy_(dest[i])
            if i < 3:
                step()
                continue
            if i == 3:
                with torch.cuda.graph(graph, stream=stream):
                    step()
            graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    require(not bad.item(), "ragged overflow")
    require(not witness[:-1][t.groups < 0].any().item(), "nonzero padding")
    return dict(fit=save("fit", out[:-1], witness[:-1].cpu().numpy(), reference, upstream=upstream))


def held(net):
    torch.use_deterministic_algorithms(True)
    trial = observed_event_direct.event.trial("conditional_innovation_issue")
    raw, doc = observed_event_direct.load(trial, FIT, regate_innovation.RAW)
    run = SimpleNamespace(ARMS=range(97), corrections=corrections, TRAIN=train)
    report = {}
    for role, data in raw.items():
        v = observed_event_direct.resolve.load(role)["products"]
        source = v.source
        info = doc["reports"][role]
        require(
            sha(source.sid[source.index]) == info["rows"]["products"]
            and sha(source.owners) == info["owners"],
            "held axes mismatch",
        )
        t = issue.EventTable(v, role=role, policy="products")
        z = v.restore(event_issue.increments(run, net, t))
        report[role] = save(
            role,
            z[1:].movedim(0, -1),
            z[0].cpu().numpy(),
            data["products"][2],
            owners=info["owners"],
            rows=info["rows"]["products"],
            peaks=sha(source.values),
            sites=sha(source.sites),
            index=sha(source.index),
        )
        del t, v, z, source
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "held"))
    mode = parser.parse_args().mode
    ROOT.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope, torch.no_grad():
        train.refit_model.configure()
        model = Reader("scalar").eval().cuda()
        model.load_state_dict(train.event_fit.models(train, FIT)["scalar"].state_dict())
        values = fit(model) if mode == "fit" else held(model)
    report = dict(
        values=values,
        fit=FIT,
        source=digest(__file__),
        scope=scope.report(),
        process=usage.process(),
        reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
    )
    path = ROOT / (mode + ".json")
    with path.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(digest(path), report)
