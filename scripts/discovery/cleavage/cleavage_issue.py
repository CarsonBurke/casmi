"""Issue physical order on conditioned menus before any answer is opened."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.inverse import cleavage
from scripts.discovery import cleavage_base, cleavage_fit, panel_ancestry, rel_reader_data, transfer_prior
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = cleavage_fit.ROOT / "issue"
ARMS = ("single", "paired", "paired_joint", "rewired", "rewired_joint")
ROLES = ("receiver", "historical")


@dataclass(frozen=True, slots=True)
class Tape:
    menu: str
    sha256: str
    arms: tuple
    logits: np.ndarray
    miss: np.ndarray


def binding(fit, role):
    require(role in ROLES, "invalid decision role")
    return dict(
        schema="casmi.discovery.cleavage.issue.v1",
        upstream=cleavage_fit.binding(role),
        fit=fit,
        issuer=data.digest(__file__),
        trainer=data.digest(cleavage_fit.__file__),
        arms=list(ARMS),
        shape=list(transfer_prior.SHAPES[role]),
        allow_promotion=False,
    )


def models(pin):
    doc = cleavage_fit.verify(pin)
    path = Path(doc["parent"]["artifact"])
    identity = panel_ancestry._identity(path)
    states = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    require(tuple(states) == cleavage_fit.ARMS, "invalid checkpoint arms")
    nets = {}
    for name, state in states.items():
        net = cleavage.Reader(paired=name == "paired")
        net.load_state_dict(state)
        nets[name] = net.eval().cuda()
    require(identity == panel_ancestry._identity(path), "modified during load")
    return nets


def decisions(transfer, joint, transfer_miss, joint_miss, effects):
    """Apply each evidence increment with its original outside probability."""
    single, paired, rewired = effects.unbind(0)
    offsets = torch.stack((transfer, transfer, joint, transfer, joint))
    miss = torch.stack((transfer_miss, transfer_miss, joint_miss, transfer_miss, joint_miss))
    logits = offsets + torch.stack((single, paired, paired, rewired, rewired))
    shift = logits.logsumexp(2) - offsets.logsumexp(2)
    return logits, miss + shift


@torch.no_grad()
def increments(nets, table):
    rows, live, cap = cleavage_fit.schedule(table.store.cost, 1, cleavage_fit.BATCH)
    order, active = rel_reader_data.upload(rows[0]), rel_reader_data.upload(live[0])
    ids = torch.empty_like(order[0])
    bad = torch.zeros((), dtype=torch.bool, device="cuda")
    out = torch.empty((3, *order.shape, table.store.width), device="cuda")

    def step():
        batch = table.batch(ids, cap)
        bad.logical_or_(batch[0].overflow)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            a = nets["single"](*batch)
            b = nets["paired"](*batch)
            c = nets["paired"](*batch, rewire=True)
        return torch.stack((a, b, c))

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
    # Never write masked duplicates over a real prediction.
    inverse = order[active].argsort()
    return out[:, active][:, inverse]


def decide(nets, table):
    aux = table.offsets
    put = rel_reader_data.upload
    effects = increments(nets, table)
    z, miss = decisions(table.prior, put(aux.joint), put(aux.transfer_miss), put(aux.joint_miss), effects)
    return z.cpu().numpy(), miss.cpu().numpy()


def validate(logits, miss, live):
    require(
        logits.shape == (len(ARMS), *live.shape)
        and miss.shape == logits.shape[:2]
        and logits.dtype == miss.dtype == np.float32
        and live.any(1).all()
        and np.isfinite(miss).all()
        and np.isfinite(logits[:, live]).all()
        and np.isneginf(logits[:, ~live]).all(),
        "invalid physical rank support",
    )


def publish(fit, nets, role, scope):
    proof = binding(fit, role)
    root = ROOT / role
    require(not root.exists() and not root.is_symlink(), "already issued")
    start = perf_counter()
    table = cleavage_fit.Table(role)
    torch.cuda.synchronize()
    prep = perf_counter() - start
    z, o = decide(nets, table)
    elapsed = perf_counter() - start - prep
    validate(z, o, np.isfinite(table.offsets.transfer))
    require(proof == binding(fit, role), "changed sources")
    ROOT.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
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


def load(pin, fit, role):
    proof = binding(fit, role)
    root = ROOT / role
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
    cleavage_fit.verify(fit)

    def get(name, shape):
        path = root / name
        require(path.stat().st_size == int(np.prod(shape)) * 4, "wrong length")
        blob = path.read_bytes()
        require(hashlib.sha256(blob).hexdigest() == doc["files"][name], "altered score array")
        return np.frombuffer(blob, "<f4").reshape(shape)

    n, k = proof["shape"]
    logits = get("logits", (len(ARMS), n, k))
    miss = get("miss", (len(ARMS), n))
    offsets = cleavage_base.load(role)
    validate(logits, miss, np.isfinite(offsets.transfer))
    return Tape(offsets.menu, pin, ARMS, logits, miss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--role", choices=ROLES)
    args = parser.parse_args()
    with usage.Scope() as scope:
        base.configure()
        nets = models(args.fit)
        for role in [args.role] if args.role else ROLES:
            publish(args.fit, nets, role, scope)
    print(scope.report())
