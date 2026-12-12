"""Issue, validate and re-open fixed posterior experiments on signed physical menus."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import (
    cleavage_base,
    cleavage_fit,
    cleavage_issue,
    event_fit,
    rel_reader_data,
)
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROLES = ("receiver", "historical")


def decisions(arms, transfer, joint, transfer_miss, joint_miss, effects):
    """Return conditional rank energies, preserving unconditional missing odds."""
    joint_mask = torch.tensor([k.endswith("_joint") for k in arms], device=transfer.device)
    offsets = torch.where(joint_mask[:, None, None], joint, transfer)
    null = torch.where(joint_mask[:, None], joint_miss, transfer_miss)
    logits = offsets + effects
    return logits, null + (logits.logsumexp(2) - offsets.logsumexp(2))


@torch.no_grad()
def increments(trial, nets, table):
    """All paths share one physical batch, including the counterfactuals."""
    rows, live, cap = cleavage_fit.schedule(table.cost, 1, trial.TRAIN.BATCH)
    order, active = rel_reader_data.upload(rows[0]), rel_reader_data.upload(live[0])
    ids = torch.empty_like(order[0])
    bad = torch.zeros((), dtype=torch.bool, device="cuda")
    out = torch.empty((len(trial.ARMS), *order.shape, table.store.width), device="cuda")

    def step():
        z, overflow = trial.corrections(nets, table, ids, cap)
        bad.logical_or_(overflow)
        return z

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        for i, block in enumerate(order):
            ids.copy_(block)
            if i < 3 or len(order) < 12:
                z = step()
            else:
                if i == 3:
                    with torch.cuda.graph(graph, stream=stream):
                        z = step()
                graph.replay()
            out[:, i].copy_(z)
    torch.cuda.current_stream().wait_stream(stream)
    require(not bad.item() and torch.isfinite(out).all().item(), "invalid physical score or ragged overflow")
    inverse = order[active].argsort()
    return out[:, active][:, inverse]


def validate(arms, logits, miss, live):
    require(
        logits.shape == (len(arms), *live.shape)
        and miss.shape == logits.shape[:2]
        and logits.dtype == miss.dtype == np.float32
        and live.any(1).all()
        and np.isfinite(miss).all()
        and np.isfinite(logits[:, live]).all()
        and np.isneginf(logits[:, ~live]).all(),
        "invalid physical rank support",
    )


def publish(trial, fit, nets, role, scope):
    proof = trial.binding(fit, role)
    root = trial.ROOT / role
    require(not root.exists() and not root.is_symlink(), "already issued")
    start = perf_counter()
    table = trial.Table(role)
    require(
        all(table.proof[k] == v for k, v in proof["upstream"].items())
        and list(table.prior.shape) == proof["shape"],
        "wrong issue inputs",
    )
    torch.cuda.synchronize()
    prep = perf_counter() - start
    aux = table.offsets
    put = rel_reader_data.upload
    effects = increments(trial, nets, table)
    z, o = decisions(
        trial.ARMS, table.prior, put(aux.joint), put(aux.transfer_miss), put(aux.joint_miss), effects
    )
    z, o = z.cpu().numpy(), o.cpu().numpy()
    elapsed = perf_counter() - start - prep
    validate(trial.ARMS, z, o, np.isfinite(table.offsets.transfer))
    require(proof == trial.binding(fit, role), "changed sources")
    root.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        d = Path(tmp) / "tape"
        d.mkdir()
        arrays = dict(logits=z, miss=o)
        for key, array in arrays.items():
            array.tofile(d / key)
        doc = dict(
            binding=proof,
            files={k: data.sha(v) for k, v in arrays.items()},
            prepare_s=prep,
            compute_s=elapsed,
            elapsed_s=perf_counter() - start,
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            process=usage.process(),
            scope=scope.report(),
        )
        (d / "scores.json").write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        d.rename(root)
    print(
        "Issued",
        role,
        data.digest(root / "scores.json"),
        elapsed,
        doc["reserved_gib"],
        doc["process"],
        flush=True,
    )


def load(trial, pin, fit, role):
    proof = trial.binding(fit, role)
    root = trial.ROOT / role
    require(
        root.resolve() == Path.cwd() / root
        and {p.name for p in root.iterdir()} == {"logits", "miss", "scores.json"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in root.iterdir()),
        "changed issue directory",
    )
    raw = (root / "scores.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "changed issue receipt")
    doc = json.loads(raw)
    require(doc["binding"] == proof, "wrong score provenance")
    event_fit.verify(trial.TRAIN, fit)

    def get(name, shape):
        path = root / name
        require(path.stat().st_size == int(np.prod(shape)) * 4, "wrong length")
        blob = path.read_bytes()
        require(hashlib.sha256(blob).hexdigest() == doc["files"][name], "altered score array")
        return np.frombuffer(blob, "<f4").reshape(shape)

    n, k = proof["shape"]
    logits = get("logits", (len(trial.ARMS), n, k))
    miss = get("miss", (len(trial.ARMS), n))
    offsets = cleavage_base.load(role)
    validate(trial.ARMS, logits, miss, np.isfinite(offsets.transfer))
    return cleavage_issue.Tape(offsets.menu, pin, trial.ARMS, logits, miss)


def main(trial):
    parser = argparse.ArgumentParser(description=trial.__doc__)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--role", choices=ROLES)
    args = parser.parse_args()
    with usage.Scope() as scope:
        base.configure()
        nets = event_fit.models(trial.TRAIN, args.fit)
        for role in [args.role] if args.role else ROLES:
            publish(trial, args.fit, nets, role, scope)
    print(scope.report())
