"""Price four measurements per owner using one 40125 Structure and shared physical codes."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from casmi import usage
from casmi.inverse import refit
from scripts.discovery import inverse_view_support as support
from scripts.discovery import observed_issue, observed_runtime, refit_model
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

SUPPORT = "c618e9fc8fde8f2ddf4bbe8e277ba03dd647ed6cdf9fc545667342c4653d73be"
ROOT = support.ROOT / "projection"
NPROFILE = 128
DRAWINGS = 2048
PAIRS = 1024
ATOL = 3.1e-5
RTOL = 1e-6


def binding():
    return dict(
        schema="casmi.inverse.view-projection.v1",
        code=data.digest(__file__),
        support=SUPPORT,
        sources={
            m.__name__: data.digest(m.__file__)
            for m in (support, observed_issue, observed_runtime, refit, refit_model, data)
        },
        order=list(support.ORDER),
        atol=ATOL,
        rtol=RTOL,
        **support.control.BOUNDS,
    )


def manifest():
    path = support.ROOT / "support.json"
    require(data.digest(path) == SUPPORT and not path.is_symlink(), "changed support")
    doc = json.loads(path.read_bytes())
    require(doc["binding"] == support.binding(), "different observation or activation contract")
    return doc


def verify(doc):
    stage = support.STAGE
    require(
        stage.resolve() == stage.absolute() and {p.name for p in stage.iterdir()} == set(doc["files"]),
        "unsafe or missing stage",
    )
    for name, expected in doc["files"].items():
        p = stage / name
        require(
            not p.is_symlink() and not p.stat().st_mode & 0o222 and data.digest(p) == expected,
            "changed temporary data",
        )


def read(doc):
    verify(doc)
    support.fixed()
    take = np.load(support.STAGE / "take.npy", allow_pickle=False)
    bits = np.load(support.STAGE / "rows.npy", mmap_mode="r", allow_pickle=False)
    require(
        bits.shape == (doc["blocks"]["drawings"], support.stream.WIDTH)
        and bits.dtype == np.uint8
        and take.shape == (sum(doc["reports"][k]["prices"] for k in support.ROLES),),
        "inconsistent candidate map",
    )
    roles = {}
    for role in support.ROLES:
        with np.load(support.STAGE / f"{role}.npz", allow_pickle=False) as inputs:
            z = dict(inputs)
        info = doc["reports"][role]
        require(
            z["native"].shape == z["valid"].shape == (info["queries"], 128)
            and z["valid"].sum() == info["prices"]
            and support.control.reader.sha(z["native"]) == info["slots"]["native"]
            and not z["native"][~z["valid"]].any()
            and z["values"].shape == (4, len(z["idx"]))
            and z["ptr"].shape == (info["queries"] + 1,)
            and np.all((z["tail_power"] >= 0) & (z["tail_power"] <= 1)),
            "changed original prices or observations",
        )
        roles[role] = z
    return roles, take, bits


def plan(take, count, owners, window):
    """Reuse a drawing first seen in profile for every later matching menu position."""
    require(
        take.shape == owners.shape
        and np.all((take >= 0) & (take < count))
        and np.all(owners[:-1] <= owners[1:]),
        "unknown physical slot",
    )
    first = np.full(count, len(take), np.int64)
    np.minimum.at(first, take, np.arange(len(take)))
    require(np.all(first < len(take)), "unused physical slot")
    rows = first.argsort()
    lookup = np.empty(count, np.int32)
    lookup[rows] = np.arange(count)
    logical = lookup[take]
    pairs = logical.argsort(kind="stable")
    where = logical[pairs]
    split = np.searchsorted(owners[first[rows]], window)
    require(0 < split < count, "empty profile or remainder")
    edges = np.r_[np.arange(0, split, DRAWINGS), np.arange(split, count, DRAWINGS), count]
    cuts = np.searchsorted(where, edges)
    return rows, pairs, where, edges, cuts, split


def parity(z, reference):
    require(
        z.shape == reference.shape
        and np.isfinite(z).all()
        and np.allclose(z, reference, atol=ATOL, rtol=RTOL),
        "mismatched original 40125 inverse projection",
    )
    return float(np.abs(z.astype(float) - reference).max())


def _encode(model, z):
    """Keep original BF16 sparse casts, owner order and full-input batch boundaries."""
    layout = SimpleNamespace(offsets=np.r_[0, z["valid"].sum(1).cumsum()])
    return torch.stack(
        [observed_issue.encode(model, (z["ptr"], z["idx"], value), layout) for value in z["values"]],
        dim=1,
    )


def _contract(query, code, row, column):
    """A batch of four by one score tiles. No all-owner by all-drawing cross product."""
    left = query.index_select(0, row)
    right = code.index_select(0, column)
    return torch.bmm(left, right.unsqueeze(-1)).squeeze(-1)


@torch.inference_mode()
def project(model, roles, take, bits, *, profile=NPROFILE):
    valid = np.vstack([z["valid"] for z in roles.values()])
    expected = np.vstack([z["native"] for z in roles.values()])[valid]
    owners = np.nonzero(valid)[0]
    order, pairs, where, edges, cuts, split = plan(take, len(bits), owners, profile)
    device = model.mass.device
    start = perf_counter()
    query = torch.cat([_encode(model, z) for z in roles.values()])
    packed = torch.as_tensor(bits[order], device=device)
    row = torch.as_tensor(owners[pairs], device=device)
    which = torch.as_tensor(where, device=device)
    shifts = torch.arange(7, -1, -1, device=device).byte()
    scores = torch.empty((len(pairs), len(support.ORDER)), device=device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ready = perf_counter()
    report = dict(encoded_s=ready - start, drawings=len(order), offers=len(owners), profile=profile)
    for i, lo in enumerate(edges[:-1]):
        hi = edges[i + 1]
        code = model.candidate(refit.unpack(packed[lo:hi], shifts).float())
        for a in range(cuts[i], cuts[i + 1], PAIRS):
            b = min(a + PAIRS, cuts[i + 1])
            scores[a:b] = _contract(query, code, row[a:b], which[a:b] - int(lo))
        if hi == split:
            count = cuts[i + 1]
            check = scores[:count, 0].cpu().numpy()
            report.update(
                profile_drawings=int(hi),
                profile_scores=int(count),
                profile_error=parity(check, expected[pairs[:count]]),
                profile_s=perf_counter() - ready,
            )
            print("profile", report, flush=True)
    result = np.empty((len(pairs), len(support.ORDER)), dtype=np.float32)
    result[pairs] = scores.cpu().numpy()
    report.update(max_error=parity(result[:, 0], expected), total_s=perf_counter() - start)
    require(np.isfinite(result).all(), "nonfinite view responses")
    return result, report


def deltas(roles, result):
    """Only the differences to the original repricing are needed in the next CPU stage."""
    out, cursor = {}, 0
    for role, z in roles.items():
        valid = z["valid"]
        n = int(valid.sum())
        part = result[cursor : cursor + n].astype(float)
        parity(part[:, 0], z["native"][valid])
        complete = z["peaks"] == z["anchors"]
        measured = complete[np.nonzero(valid)[0]]
        require(
            np.array_equal(part[measured, 0], part[measured, 1])
            and np.array_equal(part[measured, 2], part[measured, 3]),
            "identical partial inputs failed to recover existing prices",
        )
        out[role] = dict(
            delta=(part[:, 1:] - part[:, :1]).T.copy(),
            peaks=z["peaks"],
            anchors=z["anchors"],
            tail_power=z["tail_power"],
        )
        cursor += n
    require(cursor == len(result), "incomplete pricing scope")
    return out


def run():
    require(not ROOT.exists(), "existing inverse projection")
    start = perf_counter()
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT.parent) as folder:
        stage = Path(folder)
        doc = manifest()
        roles, take, bits = read(doc)
        refit_model.configure()
        model = observed_runtime.restore(
            support.deployment_inverse_restore.ROOT / "balanced.pt", doc["weights"]["weights"]
        )
        result, report = project(model, roles, take, bits)
        files = {}
        for role, arrays in deltas(roles, result).items():
            path = stage / f"{role}.npz"
            np.savez(path, **arrays)
            path.chmod(0o444)
            files[role] = data.digest(path)
        contract = dict(
            binding=binding(),
            files=files,
            report=report,
            seconds=perf_counter() - start,
            allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        )
        stage.rename(ROOT)
    contract.update(process=usage.process(), scope=scope.report())
    print(support.save(contract, ROOT / "receipt.json"), contract, flush=True)


if __name__ == "__main__":
    run()
