"""Issue the conditional error model on two fixed observation roles, without grade access."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from casmi.inverse import conditional_residual as model
from scripts.discovery import (
    refit_model,
    rel_issue,
    rel_live_inputs,
    rel_reader_data,
    transfer_exchange,
    transfer_fit,
    transfer_prior,
    transfer_prior_release,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = transfer_fit.ROOT / "issue"
ARMS = (*model.MODELS, "swap_prior", "swap_ions")
ROLES = ("receiver", "historical")


@dataclass(frozen=True, slots=True)
class Tape:
    menu: str
    sha256: str
    arms: tuple
    logits: np.ndarray
    miss: np.ndarray
    peer: np.ndarray
    reorder: np.ndarray


def binding(fit, role):
    require(role in ROLES, "unknown issue")
    upstream = (
        rel_reader_data.binding(role)
        if role == "receiver"
        else dict(role=role, menu=transfer_prior.HISTORICAL)
    )
    return dict(
        schema="casmi.discovery.transfer.issue.v1",
        upstream=upstream,
        fit=fit,
        public=getattr(transfer_prior_release, role.upper()),
        issuer=data.digest(__file__),
        exchange=data.digest(transfer_exchange.__file__),
        trainer=data.digest(transfer_fit.__file__),
        history=data.digest(rel_live_inputs.__file__),
        arms=list(ARMS),
        shape=list(transfer_prior.SHAPES[role]),
        allow_promotion=False,
    )


def inputs(role):
    if role == "receiver":
        return rel_reader_data.Table(role)
    require(role == "historical", "wrong role")
    h = rel_live_inputs.load(transfer_prior.HISTORICAL)
    positions = h.selected()
    put = rel_reader_data.upload
    return SimpleNamespace(
        ions=put(h.values),
        valid=put(h.valid),
        live=put(positions >= 0),
        scores=put(np.where(positions >= 0, h.prices[positions], np.float32(0))),
        codes=rel_reader_data.topology(np.concatenate((np.zeros_like(h.sites[:1]), h.sites))),
        index=put(positions + 1),
        proof=dict(menu=transfer_prior.HISTORICAL),
    )


def reassign(table, reorder):
    return torch.gather(table, 1, reorder.clamp_min(0).unsqueeze(-1).expand_as(table)).masked_fill(
        (reorder < 0).unsqueeze(-1), 0.0
    )


@torch.inference_mode()
def decide(models, table, peer, reorder):
    bank, cells, params = models
    count, k = table.live.shape
    device = table.scores.device
    features = torch.empty(count, k, 32, device=device)
    ids = torch.arange(count, device=device)
    original = model.ion_cells(table.ions, table.valid)[:, cells]
    transfer_fit.apply(table, ids, original, bank, features)
    logits = torch.empty(len(ARMS), count, k, device=device)
    miss = torch.empty(len(ARMS), count, device=device)
    for i, arm in enumerate(ARMS):
        actual = arm if arm in params else "joint"
        public = reassign(table.public, reorder) if arm == "swap_prior" else table.public
        ions = table.ions
        if arm == "swap_ions":
            # Always recompute conditional corrections at recipient graphs.
            # No other consumer needs the undisrupted features after this point.
            require(i + 1 == len(ARMS), "invalid intervention order")
            transfer_fit.apply(table, ids, original[peer], bank, features)
            ions = table.ions[peer]
        x = model.design(actual, table.scores, features, public)
        logits[i], miss[i] = model.posterior(x, table.live, ions, **params[actual])
    return logits.cpu().numpy(), miss.cpu().numpy()


def validate(logits, miss, live, peer, reorder):
    n, k = live.shape
    require(
        logits.shape == (len(ARMS), n, k)
        and miss.shape == logits.shape[:2]
        and np.isfinite(miss).all()
        and np.isfinite(logits[:, live]).all()
        and np.isneginf(logits[:, ~live]).all()
        and np.array_equal(np.sort(peer), np.arange(n))
        and np.array_equal(np.sort(reorder, axis=1), np.sort(np.where(live, np.arange(k), -1), axis=1)),
        "invalid coverage or exchange",
    )
    for name, mask in (
        ("swap_prior", ((reorder == np.arange(k)) | ~live).all(1)),
        ("swap_ions", peer == np.arange(n)),
    ):
        i, j = ARMS.index("joint"), ARMS.index(name)
        require(
            np.array_equal(logits[i, mask], logits[j, mask]) and np.array_equal(miss[i, mask], miss[j, mask]),
            "changed identity control",
        )


def publish(fit, models, role, scope):
    proof = binding(fit, role)
    root = ROOT / role
    require(not root.exists() and not root.is_symlink(), "already issued")
    start = perf_counter()
    table = transfer_fit.prepare_table(inputs(role), role)
    peer, reorder = transfer_exchange.exchange(role)
    require(peer.dtype == reorder.dtype == np.int64, "changed exchange IDs")
    torch.cuda.synchronize()
    prep = perf_counter() - start
    z, o = decide(models, table, rel_reader_data.upload(peer), rel_reader_data.upload(reorder))
    elapsed = perf_counter() - start - prep
    validate(z, o, table.live.cpu().numpy(), peer, reorder)
    require(proof == binding(fit, role), "changed sources")
    ROOT.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        d = Path(tmp) / "tape"
        d.mkdir()
        arrays = dict(logits=z, miss=o, peer=peer, reorder=reorder)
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
        and {p.name for p in root.iterdir()} == {"logits", "miss", "peer", "reorder", "scores.json"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in root.iterdir()),
        "changed issue directory",
    )
    raw = (root / "scores.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "changed issue receipt")
    doc = json.loads(raw)
    require(doc["binding"] == proof, "wrong score provenance")
    transfer_fit.verify(fit)

    def get(name, dtype, shape):
        path = root / name
        require(path.stat().st_size == int(np.prod(shape)) * np.dtype(dtype).itemsize, "wrong length")
        blob = path.read_bytes()
        require(hashlib.sha256(blob).hexdigest() == doc["files"][name], "altered score array")
        return np.frombuffer(blob, dtype).reshape(shape)

    n, k = proof["shape"]
    logits = get("logits", "<f4", (len(ARMS), n, k))
    miss = get("miss", "<f4", (len(ARMS), n))
    peer = get("peer", "<i8", (n,))
    reorder = get("reorder", "<i8", (n, k))
    live = (
        rel_issue.load_receiver().valid
        if role == "receiver"
        else rel_live_inputs.load(transfer_prior.HISTORICAL).selected() >= 0
    )
    validate(logits, miss, live, peer, reorder)
    return Tape(proof["upstream"]["menu"], pin, ARMS, logits, miss, peer, reorder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True)
    parser.add_argument("--role", choices=ROLES, nargs="+", default=ROLES)
    args = parser.parse_args()
    with usage.Scope() as scope:
        refit_model.configure()
        models = transfer_fit.load(args.fit)
        for role in args.role:
            publish(args.fit, models, role, scope)
    print(scope.report())
