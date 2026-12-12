"""Seal standalone whole-graph likelihoods for blind direct versus multiport generation."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import inverse_writer as io
from scripts.discovery import valence_assembly_price as price
from scripts.discovery import valence_assembly_products as products
from scripts.discovery.refit_model_data import require
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = price.caps.va.ROOT / "issue"
PINS = dict(
    sample="4abaf6d0750498388e69a4406f00bf63be274d845259d02edc3d5c19d7e136a1",
    rest="a7af6d8dc64d1fafe0d55589c6ba53d00f9c945e90f5b548099c3790c7b1f404",
)
ARMS = products.ARMS
K = products.K


def binding():
    return dict(
        issuer=io.digest(__file__),
        source=products.binding(),
        pins=PINS,
        source_role="fit",
        model=price.caps.structure.OOF,
        allow_promotion=False,
        allow_evaluation=False,
    )


def check(plan, shard):
    rows = shard["rows"]
    refs = shard["refs"]
    maker = shard["maker"]
    require(
        len(rows) == len(np.unique(rows))
        and (rows >= 0).all()
        and (rows < len(plan["who"])).all()
        and refs.shape == (len(rows), len(ARMS), K)
        and refs.min() >= -1
        and refs.max() < len(maker)
        and not (np.diff((refs >= 0).astype(np.int8), axis=2) > 0).any(),
        "bad offer addresses",
    )
    j, r, _ = np.nonzero(refs >= 0)
    valid = refs[refs >= 0]
    require(
        np.array_equal(plan["role"][rows[j]], maker[valid, 0])
        and np.array_equal(r, maker[valid, 1])
        and np.bincount(valid, minlength=len(maker)).all(),
        "crossed offer roster",
    )
    return rows, refs


def load(pin):
    doc = read_receipt(ROOT / "receipt.json", pin)
    require(doc["binding"] == binding(), "different issuance")
    plan, _ = price.caps.load(price.PLAN)
    who = plan["who"]
    with np.load(checked(ROOT / "prices.npz", doc["sha"]), allow_pickle=False) as f:
        result = f["price"]
    refs = np.full((len(who), len(ARMS), K), -1, np.int32)
    entries = []
    addresses = 0
    for stage, source in PINS.items():
        part = products.load(source, stage)
        rows, local = check(plan, part)
        refs[rows] = np.where(local >= 0, local + addresses, -1)
        entries.append(part)
        addresses += len(part["recipe"])

    def cat(k):
        return np.concatenate([part[k] for part in entries])

    require(
        np.array_equal(np.sort(cat("rows")), np.arange(len(who)))
        and doc["who"] == io.sha(who)
        and result.shape == refs.shape
        and result.dtype == np.float32
        and np.isfinite(result[refs >= 0]).all()
        and np.isneginf(result[refs < 0]).all(),
        "incomplete scores",
    )
    return dict(
        who=who,
        refs=refs,
        price=result,
        maker=cat("maker"),
        recipe=cat("recipe"),
        data=cat("data"),
        off=np.r_[0, np.concatenate([np.diff(e["off"]) for e in entries]).cumsum()],
    )


def schedule(qidx, positions, physical, tile):
    """One candidate projection per physical graph and route, one complete score per assignment."""
    order = np.argsort(physical, kind="stable")
    physical = physical[order]
    qidx = qidx[order]
    positions = positions[order]
    distinct = np.r_[True, physical[1:] != physical[:-1]]
    projections = physical[distinct]
    first = np.r_[np.flatnonzero(distinct), len(physical)]
    slot = np.cumsum(distinct) - 1
    for i in range(0, len(projections), tile):
        sl = slice(first[i], first[min(len(projections), i + tile)])
        owners, rows = np.unique(qidx[sl], return_inverse=True)
        yield projections[i : i + tile], owners, rows.ravel(), slot[sl] - i, positions[sl]


def transfer(bits):
    packed = torch.empty(bits.shape, dtype=torch.uint8, device="cuda")
    for start in range(0, len(bits), 1 << 16):
        sl = slice(start, start + (1 << 16))
        packed[sl].copy_(torch.from_numpy(bits[sl]))
    return packed


def score(plan, q, models, part):
    rows, refs = check(plan, part)
    pos = np.flatnonzero(refs.ravel() >= 0)
    qidx = rows[pos // (len(ARMS) * K)]
    physical = part["feature"][refs.ravel()[pos]]
    route = plan["role"][qidx]
    before = price.now()
    packed = transfer(part["bits"])
    result = torch.full((refs.size,), -torch.inf, device="cuda")
    shifts = torch.arange(7, -1, -1, device=q.device).byte()
    ready = price.now()
    count = 0
    for r, model in enumerate(models):
        live = route == r
        for column, owners, user, slot, where in schedule(qidx[live], pos[live], physical[live], price.TILE):
            selected = packed.index_select(0, price.cuda(column))
            code = model.candidate(price.refit.unpack(selected, shifts).float())
            qry = q.index_select(0, price.cuda(owners))
            result[price.cuda(where)] = (qry @ code.T)[price.cuda(user), price.cuda(slot)]
            count += len(column)
    scored = price.now()
    prices = result.cpu().numpy().reshape(refs.shape)
    require(np.isfinite(prices[refs >= 0]).all() and np.isneginf(prices[refs < 0]).all(), "missing price")
    return prices, dict(
        offers=len(pos), projected=count, unique=len(packed), upload_s=ready - before, score_s=scored - ready
    )


@torch.inference_mode()
def run(root):
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    start = price.now()
    plan, _ = price.caps.load(price.PLAN)
    q, models = price.restore(plan)
    result = np.full((len(q), len(ARMS), K), -np.inf, np.float32)
    seen = np.zeros(len(q), bool)
    reports = {}
    loaded = price.now()
    for stage, pin in PINS.items():
        part = products.load(pin, stage, bits=True)
        rows = part["rows"]
        require(not seen[rows].any(), "duplicate query")
        result[rows], reports[stage] = score(plan, q, models, part)
        seen[rows] = True
        del part
    require(seen.all(), "missing offers")
    np.savez(root / "prices.npz", price=result)
    return dict(
        binding=binding(),
        sha=io.digest(root / "prices.npz"),
        who=io.sha(plan["who"]),
        reports=reports,
        elapsed=price.now() - start,
        setup=loaded - start,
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
