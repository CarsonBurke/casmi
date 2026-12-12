"""Frozen FIT-only cap scores. Candidate addresses follow the filtered graph-key order."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from casmi.inverse import refit
from scripts.discovery import fit_structure
from scripts.discovery import inverse_writer as io
from scripts.discovery import valence_assembly_caps as caps
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = caps.va.ROOT / "parts"
PLAN = "c8b7ad844cb1cbb1c4e1d73f46aaf5d3148a49d0617d4093d68b390d454792dc"
TILE = 4096


def binding():
    return dict(
        stage="fit",
        allow_evaluation=False,
        allow_promotion=False,
        axes=PLAN,
        plan=caps.binding(),
        fit=caps.structure.OOF,
        read=io.digest(fit_structure.__file__),
        issuer=io.digest(__file__),
        refit=io.digest(refit.__file__),
    )


def load(pin):
    doc = read_receipt(ROOT / "receipt.json", pin)
    require(doc["binding"] == binding(), "changed proposal role")
    raw = np.memmap(checked(ROOT / "pieces", doc["sha"]), mode="r", dtype="<f4")
    with np.load(checked(ROOT / "offsets.npz", doc["off"]), allow_pickle=False) as f:
        start, stop = f["start"], f["stop"]
    return raw, start, stop


def now():
    torch.cuda.synchronize()
    return perf_counter()


def cuda(x):
    return torch.from_numpy(x).to("cuda", non_blocking=True)


def restore(plan):
    owner, role, models = fit_structure.load(caps.structure.OOF)
    who, q = caps.observations()
    table = caps.va.load(caps.market.ARCHIVE)
    require(
        np.array_equal(plan["who"], who)
        and np.array_equal(table["owners"], owner)
        and np.array_equal(table["route"], role)
        and np.array_equal(plan["role"], role[who])
        and all(not m.training and m.policy == "catalogue" for m in models),
        "crossed FIT query or reader",
    )
    return cuda(q), models


def score(q, model, packed, columns):
    out = torch.empty((len(q), len(columns)), device="cuda")
    shifts = torch.arange(7, -1, -1, device="cuda").byte()
    for a in range(0, len(columns), TILE):
        region = slice(a, a + TILE)
        x = refit.unpack(packed.index_select(0, columns[region]), shifts).float()
        out[:, region] = q @ model.candidate(x).T
    return out


def save(stream, matrix, target, mass):
    lengths = np.empty(len(target), np.int64)
    for i in range(0, len(target), 64):
        sl = slice(i, i + 64)
        t = target[sl, None]
        live = caps.subset(t, mass) & (mass < t)
        sub = matrix[sl][live]
        lengths[sl] = live.sum(1).cpu().numpy()
        sub.cpu().numpy().tofile(stream)
    return lengths


@torch.inference_mode()
def run(root):
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    t = now()
    plan, meta = caps.load(PLAN)
    q, models = restore(plan)
    matrices = caps.matrices(meta)
    offset = np.r_[0, np.cumsum([len(x) for x in matrices])]
    ref = plan["reference"]
    idx = plan["source"]
    require(np.all((ref >= 0) & (ref < np.diff(offset)[idx])), "invalid descriptor reference")
    cols = cuda(ref + offset[idx])
    packed = torch.cat([cuda(x) for x in matrices])
    axes = now()
    first = np.full(len(q), -1, np.int64)
    stop = first.copy()
    timings = []
    with (root / "pieces").open("xb") as f:
        for r, model in enumerate(models):
            rows = np.flatnonzero(plan["role"] == r)
            active = np.flatnonzero(plan["eligible"][r])
            before = now()
            matrix = score(q[cuda(rows)], model, packed, cols[cuda(active)])
            require(bool(torch.isfinite(matrix).all()), "invalid active cap scores")
            priced = now()
            start = f.tell() // 4
            lengths = save(f, matrix, cuda(plan["target"][rows]), cuda(plan["mass"][active]))
            del matrix
            off = start + np.r_[0, lengths.cumsum()]
            require(f.tell() == 4 * off[-1] and off[-1] - start == plan["widths"][r], "foreign score order")
            first[rows] = off[:-1]
            stop[rows] = off[1:]
            timings.append([priced - before, now() - priced])
    require((first >= 0).all() and (stop > first).all(), "missing owner")
    np.savez(root / "offsets.npz", start=first, stop=stop)
    sha = io.digest(root / "pieces")
    return dict(
        binding=binding(),
        sha=sha,
        off=io.digest(root / "offsets.npz"),
        retained=int((stop - first).sum()),
        setup=axes - t,
        timings=timings,
        total=now() - t,
        allocated=torch.cuda.max_memory_allocated() / 2**30,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


if __name__ == "__main__":
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        root = Path(tmp) / "release"
        root.mkdir()
        with usage.Scope() as scope:
            doc = run(root)
        doc.update(scope=scope.report(), usage=usage.process())
        print({k: v for k, v in doc.items() if k != "binding"})
        io.stamp(root / "receipt.json", doc)
        root.rename(ROOT)
