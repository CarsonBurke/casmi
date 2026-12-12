"""Exact foreground and a fixed, full FIT reference law for arbitrary drawings."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from casmi.inverse import refit
from scripts.discovery import fit_projection, observed_issue, refit_model
from scripts.discovery import observed_writer_score as score
from scripts.discovery import retrieval_agree_audit as prior
from scripts.discovery import retrieval_agree_issue as previous
from scripts.discovery.refit_model_data import digest, require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = Path("data/tmp/discovery_retrieval_null_20261212")
ISSUE = ROOT / "issue"


def proof():
    return dict(
        code=digest(__file__),
        fit=previous.previous.FIT,
        background=fit_projection.RECEIPT_SHA,
        controls=prior.ISSUE,
        inputs=previous.proof(prior.GENERATION, prior.PREPARED),
        encoder=digest(observed_issue.__file__),
        allow_promotion=False,
    )


def read(name, pin):
    doc = read_receipt(ISSUE / "receipt.json", pin)
    path = ISSUE / f"{name}.npz"
    require(
        name in previous.PANELS
        and doc["proof"] == proof()
        and not path.is_symlink()
        and not path.stat().st_mode & 0o222
        and digest(path) == doc[name]["sha256"],
        "bad foreground release",
    )
    prices = previous.read(name, prior.GENERATION, prior.PREPARED, prior.ISSUE)
    with np.load(path, allow_pickle=False) as z:
        require(
            all(x.shape == prices["duplex"].shape and np.isfinite(x).all() for x in z.values()),
            "wrong prices",
        )
        return dict(prices, **z)


def encode(net, sparse):
    return observed_issue.encode(
        net, sparse, SimpleNamespace(offsets=np.r_[0, (np.diff(sparse[0]) > 0).cumsum()])
    )


def background(net):
    x = fit_projection.load().spectra
    n = len(x.owners)
    require(n == 70902 and np.min(np.diff(x.indptr)) > 0, "incomplete FIT")
    ref = torch.empty((n, score.WIDTH), device="cuda", dtype=torch.float16)
    mean = torch.zeros(score.WIDTH, device="cuda", dtype=torch.float64)
    witness = []
    for i in range(0, n, 4096):
        offsets = x.indptr[i : i + 4097]
        sl = slice(offsets[0], offsets[-1])
        q = encode(net, (offsets - offsets[0], x.indices[sl], x.values[sl]))
        mean.add_(q.sum(0, dtype=torch.float64))
        ref[i : i + len(q)].copy_(q)
        witness.append(q[::128].contiguous())
    return ref, (mean / n).float(), torch.cat(witness)


def marginal(ref, code):
    c = code.half().T
    total = torch.zeros(len(code), device=code.device)
    for q in ref.split(16384):
        total.add_(torch.mm(q, c, out_dtype=torch.float32).exp_().sum(0))
    return (total / len(ref)).log_()


def project(net, reference, name):
    ref, mean, witness = reference
    sparse, owner, drawing, packed = previous.projected(name, prior.PREPARED)
    active = encode(net, sparse)
    scorer = score.Structure(net, active, refit.unpack)
    control = previous.read(name, prior.GENERATION, prior.PREPARED, prior.ISSUE)["duplex"]
    dev = active.device
    width = refit.BITS
    raw = torch.empty((5, len(owner)), device=dev)
    error = torch.zeros((), device=dev)

    def addr(x):
        return torch.as_tensor(np.ascontiguousarray(x, dtype=np.int64), device=dev)

    for start, rows, q, c, dest in score.plan(owner, drawing, score.TILE):
        t = perf_counter()
        block = packed[start : start + score.TILE]
        if not block.flags.writeable or not block.flags.c_contiguous:
            block = block.copy(order="C")
        code = scorer.embed(torch.as_tensor(block, device=dev))
        queries = active.index_select(0, addr(rows))
        qr, cr, write = addr(q), addr(c), addr(dest)
        raw[0, write] = (queries @ code.T)[qr, cr]
        raw[1, write] = (queries[:, :width] @ code[:, :width].T)[qr, cr]
        raw[2, write] = (code[:, :width] @ mean[:width])[cr]
        raw[3, write] = (code[:, width:] @ mean[width:])[cr]
        raw[4, write] = marginal(ref, code)[cr]
        sample = code[::128]
        mixed = torch.mm(witness.half(), sample.half().T, out_dtype=torch.float32)
        error = torch.maximum(error, (mixed - witness @ sample.T).abs().max())
        if start == 0:
            torch.cuda.synchronize()
            print(
                "profile",
                name,
                len(code),
                perf_counter() - t,
                "s",
                torch.cuda.max_memory_reserved() / 2**30,
                flush=True,
            )
    out = raw.cpu().numpy()
    delta = float(np.max(np.abs(out[0] - control)))
    require(delta <= 1e-4 and float(error) <= 0.04 and np.isfinite(out).all(), f"deviation {delta} {error}")
    return dict(bits=out[1], mean_bits=out[2], mean_learned=out[3], partition=out[4]), dict(
        rows=len(owner), unique=len(packed), raw_error=delta, background_error=float(error)
    )


@torch.inference_mode()
def run():
    refit_model.configure()
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    ROOT.mkdir(exist_ok=True)
    t = perf_counter()
    network = previous.duplex.load(previous.previous.FIT)
    reference = background(network)
    torch.cuda.synchronize()
    report = dict(proof=proof(), setup_s=perf_counter() - t)
    print("Setup", report["setup_s"], flush=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp)
        for name in previous.PANELS:
            begin = perf_counter()
            payload, stats = project(network, reference, name)
            path = stage / f"{name}.npz"
            np.savez(path, **payload)
            path.chmod(0o400)
            report[name] = dict(**stats, sha256=digest(path), seconds=perf_counter() - begin)
            print(name, report[name], flush=True)
        (stage / "receipt.json").write_text(json.dumps(report, allow_nan=False, indent=2))
        require(not ISSUE.exists(), "already issued")
        stage.rename(ISSUE)
    print("Frozen", digest(ISSUE / "receipt.json"))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    with usage.Scope() as scope:
        run()
    print(usage.process(), scope.report(), torch.cuda.max_memory_reserved() / 2**30)
