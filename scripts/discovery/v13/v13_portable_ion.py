"""One batch of distinct live v13 competitors. Staged as a private package module."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import polars as pl
import torch

from casmi.queries import read_queries
from casmi.v8_unify.replay import issue_top25_from_scores

WIDTH = 15
BUCKETS = (24, 32, 48, 64, 96, 112, 128)


@dataclass
class Prefix:
    qids: np.ndarray
    smiles: list[str]
    positions: np.ndarray
    anchor: np.ndarray
    # Every earlier literal of a selected metric key follows the same movement.
    rows: np.ndarray
    source: np.ndarray

    def delta(self, scores, update, slope=0.25):
        if self.anchor.shape != update.shape or not np.isfinite(update).all():
            raise ValueError("invalid residual")
        order = np.argsort(-(self.anchor + slope * update), axis=1, kind="stable")
        moved = np.empty_like(self.anchor)
        np.put_along_axis(moved, order, self.anchor, axis=1)
        shift = (moved - self.anchor).ravel()
        out = np.zeros(len(scores), np.float64)
        out[self.rows] = shift[self.source]
        return out


def prefix(slots, scores, workers=1):
    """Preserve the v13 first-seen distinct order, including its ik14 tie break."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (len(slots),) or not np.isfinite(scores).all():
        raise ValueError("invalid native scores")
    issued, keys = issue_top25_from_scores(slots, scores, k=WIDTH + 1, workers=workers)
    ranked = (
        slots.select("qid", "smiles", "ik14")
        .with_row_index("row")
        .with_columns(score=scores)
        .sort(["qid", "score", "ik14"], descending=[False, True, False])
    )
    owners, names, positions, anchor, rows, source = [], {}, [], [], [], []
    for (qid, chosen), ((owner,), block) in zip(
        issued.iter_rows(), ranked.group_by("qid", maintain_order=True), strict=True
    ):
        if owner != qid:
            raise ValueError("owner order")
        if len(chosen) < WIDTH:
            continue
        leaders = chosen[:WIDTH]
        loc = {keys[s]: i for i, s in enumerate(leaders)}
        values = np.full(WIDTH, -np.inf)
        aliases = []
        tie = False
        for sm, price, row in block.select("smiles", "score", "row").iter_rows():
            if price < values[-1]:
                break
            mk = keys.get(sm)
            if mk in loc:
                k = loc[mk]
                if not np.isfinite(values[k]):
                    if leaders[k] != sm:
                        raise ValueError("wrong representative")
                    values[k] = price
                aliases.append((row, k))
            elif price == values[-1]:
                tie = True
        if not np.isfinite(values).all():
            raise ValueError("missing representative")
        # Preserve every ordering at a tied prefix boundary.
        if tie or np.any(np.diff(values) >= 0):
            continue
        n = len(owners)
        for row, k in aliases:
            rows.append(row)
            source.append(n * WIDTH + k)
        owners.append(qid)
        positions.append([names.setdefault(sm, len(names)) for sm in leaders])
        anchor.append(values)
    return Prefix(
        np.asarray(owners, np.int64),
        list(names),
        np.asarray(positions, np.int64).reshape(-1, WIDTH),
        np.asarray(anchor, np.float64).reshape(-1, WIDTH),
        np.asarray(rows, np.int64),
        np.asarray(source, np.int64),
    )


def measurements(raw_test, queries_path, qids):
    """Use pre-hardening scans by molecule ID. Abstain on malformed or unsupported owners."""
    from .scans import _RAW, CHARGES, VOCAB, Measurements, acquisitions

    axis = read_queries(queries_path).select(pl.col("qid").cast(pl.Int64), "molecule_id")
    lookup = dict(axis.iter_rows())
    ids = [lookup[q] for q in qids]
    if len(set(ids)) != len(ids):
        raise ValueError("repeated raw ID")
    scans = pl.read_parquet(raw_test, columns=sorted(_RAW)).filter(
        pl.col("molecule_id").is_in(ids)
        & pl.col("adduct").is_in(VOCAB)
        & pl.col("precursor_mz").is_finite()
        & (pl.col("precursor_mz") > 0)
    )
    by_id = scans.partition_by("molecule_id", as_dict=True)
    parts, keep = [], []
    for i, key in enumerate(ids):
        if (key,) not in by_id:
            continue
        try:
            batch = acquisitions([by_id[(key,)].to_dicts()], VOCAB)
        except (ValueError, TypeError, OverflowError):
            continue
        keep.append(i)
        parts.append(batch)
    idx = np.array(keep, np.int64)
    if not keep:
        return idx, None
    offsets = np.r_[0, np.cumsum([len(b) for b in parts])].astype(np.int32)

    def col(field):
        return np.concatenate([getattr(b, field) for b in parts])

    peak = np.r_[0, np.cumsum(np.concatenate([np.diff(b.peak_off) for b in parts]))].astype(np.int32)
    adduct = col("adduct_id").astype(np.int32)
    return idx, Measurements(
        qids[idx],
        np.arange(offsets[-1], dtype=np.int32),
        offsets,
        peak,
        col("mz"),
        col("intensity"),
        col("precursor_mz"),
        adduct,
        CHARGES[adduct],
        col("ce"),
    )


def restore(path, device):
    from .atom_ion import AtomIon
    from .triad import Reader

    model = Reader(AtomIon())
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
    return model.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def predict(model, table, physical, positions, anchor, *, dtype, level=0.01):
    """Return intact and weak-conditional updates, with the incoming prior removed once."""
    from .atom_quadrature import VIEWS, Quadrature
    from .endpoint import Spectrum

    device = model.carrier.device
    pos = torch.as_tensor(positions, device=device)
    price = torch.as_tensor(anchor, dtype=torch.float32, device=device)
    q = Quadrature(physical, device)
    n = len(pos)
    owners = torch.arange(n, device=device)
    lengths = table.lengths(pos.flatten()).view_as(pos)
    eligible = owners[((lengths > 0) & (lengths <= 128)).all(1)]
    bucket = torch.bucketize(lengths[eligible].amax(1), torch.tensor(BUCKETS, device=device))
    counts = bucket.bincount(minlength=len(BUCKETS)).tolist()
    output = torch.zeros(2, n, WIDTH, device=device)
    with torch.autocast(device.type, dtype=dtype):
        views = []
        for v in range(VIEWS):
            p = q.get(owners, v)
            abundance = p.context[..., 0].square()
            views.append((model.measurements(p), abundance < level * abundance.amax(1, keepdim=True)))
        for length, group in zip(BUCKETS, eligible[bucket.argsort()].split(counts), strict=True):
            for ix in group.split(min(128, 65536 // (WIDTH * length))):
                if not len(ix):
                    continue
                graph = table.gather(pos[ix].flatten(), length)
                initial = price[ix]
                raw = model.molecules((graph, torch.zeros_like(initial).flatten()))
                z = raw._replace(prior=raw.prior + initial.flatten())
                ext = (z.prior - raw.prior).view_as(initial)
                total = 0
                for view, weak in views:
                    s = Spectrum(*(x.index_select(0, ix) for x in view))
                    intact = model.scores(z, s)[2]
                    query = s.query.clone()
                    query[..., 3].masked_fill_(weak[ix], 0.0)
                    strong = model.scores(z, s._replace(query=query))[2]
                    total = total + (torch.stack((intact, intact - strong + ext)).float() - initial[None])
                output[:, ix] = total / len(views)
    out = output.cpu().numpy()
    if not np.isfinite(out).all():
        raise ValueError("nonfinite ion evidence")
    return out


def evaluate(slots, scores, *, raw_test, queries_path, workers, weights, dtype=None, level=0.01):
    from .geometry import build

    dtype = dtype or (torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16)
    t = [perf_counter()]
    head = prefix(slots, scores, workers)
    t.append(perf_counter())
    update = np.zeros((2, *head.positions.shape), np.float32)
    if not len(head.qids):
        return head, update
    keep, physical = measurements(raw_test, queries_path, head.qids)
    t.append(perf_counter())
    if len(keep):
        table = build(head.smiles, head.positions[keep], device="cuda")
        t.append(perf_counter())
        net = restore(weights, "cuda")
        t.append(perf_counter())
        update[:, keep] = predict(
            net, table, physical, head.positions[keep], head.anchor[keep], dtype=dtype, level=level
        )
        t.append(perf_counter())
    print(
        "Ion batch",
        len(head.qids),
        len(keep),
        len(head.smiles),
        str(dtype),
        np.diff(t).round(4).tolist(),
        flush=True,
    )
    return head, update
