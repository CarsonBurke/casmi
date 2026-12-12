"""Export and verify one self-contained Structure checkpoint and scoring implementation."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from casmi.inverse import refit
from scripts.discovery import (
    adaptive_fit,
    adaptive_issue,
    observed_search,
    rel_bank_keys,
    rel_issue,
    round_grade_issue,
)
from scripts.discovery import observed_issue as issue
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_issue_release as release
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = issue.ROOT / "runtime"
POLICIES = rank.POLICIES
PREAMBLE = '''"""Search measured spectra using the single Structure inverse model."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
'''


def restore(path, weights_sha256, device="cuda"):
    """Admit one inference dictionary by digest and exact dimensions."""
    torch.set_float32_matmul_precision("highest")
    path = Path(path)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    require(digest == weights_sha256, "different Structure weights")
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    # The catalogue arm delegates its spectrum and normalized structure
    # projection directly to Inverse. Both trained widths in this arm are 1024.
    with torch.device("meta"):
        model = refit.Inverse("joint", hidden=1024)
    expected = model.state_dict()
    require(
        isinstance(state, dict)
        and state.keys() == expected.keys()
        and all(
            type(v) is torch.Tensor
            and v.shape == expected[k].shape
            and v.dtype == expected[k].dtype
            and v.layout == torch.strided
            for k, v in state.items()
        ),
        "wrong Structure layout",
    )
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def serve(bank, model, stream_type, skeleton, resolve, *, depth=128):
    """Return all three label-free orders and the distinct-key audit."""
    layout = issue.Layout(bank)
    query = issue.encode(model, bank.search.sparse, layout)
    reader = stream_type(bank, layout) if layout.rows else None
    windows = [(0, layout.rows)] if layout.rows else []
    z, _ = issue.sweep(query, model, reader, layout, windows)
    return rank.order(bank, layout, z.cpu().numpy(), skeleton, depth=depth, resolve=resolve)


def witnesses(rows):
    """A portable caller supplies the projected catalogue's key resolver."""
    raise ValueError("missing catalogue key resolver")


def render():
    """Keep the measured projection, tile layout, score, prefix and tie code verbatim."""

    def source(*functions):
        return "\n".join(inspect.getsource(x) for x in functions)

    fields = {k: v.__name__ for k, v in rank.FIELDS.items()}
    return "\n".join(
        (
            PREAMBLE,
            f"WIDTH, BITS, HIDDEN = {refit.WIDTH}, {refit.BITS}, {refit.HIDDEN}",
            f"ARMS = {refit.ARMS!r}",
            f"TILE, CHANNELS = {issue.TILE}, {issue.CHANNELS!r}",
            f"DEPTH, POLICIES = {rank.DEPTH}, {POLICIES!r}",
            f"FIELDS = {{k:getattr(np,v) for k,v in {fields!r}.items()}}",
            source(require, refit.unpack, refit.Residual, refit.Inverse),
            "refit = SimpleNamespace(WIDTH=WIDTH, BITS=BITS, Inverse=Inverse, unpack=unpack)",
            source(data.Inputs, data.Device),
            f"data = SimpleNamespace(BATCH={data.BATCH}, Inputs=Inputs, Device=Device)",
            f"refit_model = SimpleNamespace(KERNEL={issue.refit_model.KERNEL!r})",
            source(issue.Span, issue.Layout, issue.encode, issue._projection, issue.sweep),
            "issue = SimpleNamespace(CHANNELS=CHANNELS, Layout=Layout, encode=encode, sweep=sweep)",
            source(rel_issue.top, rel_bank_keys.ambiguous),
            "rel_issue = SimpleNamespace(top=top)",
            "rel_bank_keys = SimpleNamespace(ambiguous=ambiguous)",
            source(witnesses, rank.policies, rank.prefix, rank.repeats, rank.order),
            "rank = SimpleNamespace(order=order)",
            source(restore, serve),
        )
    )


def module(path):
    spec = importlib.util.spec_from_file_location("_structure_runtime", path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    try:
        spec.loader.exec_module(m)
    finally:
        del sys.modules[spec.name]
    return m


def original():
    """Load the exact training arm bound by the issued role receipts."""
    root = adaptive_fit.ROOT / "fit"
    doc = read_receipt(root / "fit.json", rel_issue.STRUCTURE)
    path = root / "weights.pt"
    require(
        path == Path(doc["parent"]["artifact"])
        and doc["contract"] == adaptive_fit.contract()
        and not path.is_symlink()
        and doc["weights"] == data.digest(path)
        and doc["weight_bytes"] == path.stat().st_size,
        "wrong original model",
    )
    for role, (search, tape, _) in release.PINS.items():
        meta = read_receipt(issue.ROOT / role / "issue" / "scores.json", tape)
        binding = meta["binding"]
        require(
            binding["role"] == role
            and binding["search"] == search
            and binding["model"] == "structure"
            and binding["fit"] == rel_issue.STRUCTURE
            and binding["issuer"] == data.digest(issue.__file__),
            "incompatible issuer",
        )
    states = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
    require(tuple(states) == adaptive_issue.arms(), "different checkpoint registry")
    return round_grade_issue.restore(
        {"structure": states["structure"]}, ("structure",), adaptive_fit.make, "cpu"
    )["structure"]


@torch.inference_mode()
def parity(model, runtime, restored):
    """Bitwise comparison on actual measurements, positions and structures."""
    from scripts.discovery import observed_bank

    query = observed_search.load("test", release.PINS["test"][0])
    ptr, idx, val = query.sparse
    n = 16
    stop = ptr[n]
    sparse = (ptr[: n + 1], idx[:stop], val[:stop])
    layout = SimpleNamespace(offsets=np.arange(n + 1))
    q1 = issue.encode(model, sparse, layout)
    q2 = runtime.encode(restored, sparse, layout)
    require(torch.equal(q1, q2), "portable input projection changed")
    bank = observed_bank.open_bank("test", release.PINS["test"][0])
    packed = torch.as_tensor(bank.bits[:127])
    shifts = torch.arange(7, -1, -1, dtype=torch.uint8)
    a = issue._projection(q1, model, packed, shifts, True)
    b = runtime._projection(q2, restored, packed, shifts, True)
    require(torch.equal(a, b), "portable candidate projection changed")
    return dict(shape=list(a.shape), query=data.sha(q1.numpy()), scores=data.sha(a.numpy()))


def main():
    require(not ROOT.exists() and not ROOT.is_symlink(), "already exported")
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT.parent) as temp:
        root = Path(temp) / "runtime"
        root.mkdir()
        model = original()
        weights = root / "structure.pt"
        source = root / "runtime.py"
        torch.save(model.state_dict(), weights)
        digest = data.digest(weights)
        source.write_text(render())
        runtime = module(source)
        restored = runtime.restore(weights, digest, "cpu")
        comparison = parity(model, runtime, restored)
        require(
            all(torch.equal(t, restored.state_dict()[k]) for k, t in model.state_dict().items()),
            "different exported parameter",
        )
        for folder in root.glob("__pycache__"):
            for f in folder.glob("runtime.*.pyc"):
                f.unlink()
            folder.rmdir()
        doc = dict(
            schema="casmi.discovery.observed-runtime.v1",
            fit=rel_issue.STRUCTURE,
            weights=digest,
            runtime=data.digest(source),
            weight_bytes=weights.stat().st_size,
            issuer=data.digest(__file__),
            policy=list(POLICIES),
            parity=comparison,
            allow_promotion=False,
            usage=usage.process(),
            scope=scope.report(),
        )
        (root / "receipt.json").write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        root.rename(ROOT)
    print("Runtime", data.digest(ROOT / "receipt.json"), doc["weights"], doc["runtime"])
    print(comparison, usage.process(), scope.report())


if __name__ == "__main__":
    main()
