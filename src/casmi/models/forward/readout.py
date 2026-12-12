"""Portable W1 five-head forward readout inference.

The eight inputs and head arithmetic match ``scripts/fcp/transfer_readout.py``.
Query contrasts use the entire supplied candidate list, excluding unsupported
forward scores. Peak caches remain memory mapped on the host; fixed GPU tiles
bound neural activation memory independently of list size. This is an ensemble
production readout, rather than the single held-out head used by OOF studies.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn

from casmi.cuda_graph import compiled

KEYS = ["qid", "ik14"]
N_DESCRIPTORS = 4


def inference_precision(device: torch.device | str) -> torch.dtype:
    """Require native CUDA mixed precision, without CPU or eager fallbacks."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("forward readout requires CUDA; no CPU fallback")
    with torch.cuda.device(device):
        if torch.cuda.is_bf16_supported(including_emulation=False):
            return torch.bfloat16
        if torch.cuda.get_device_capability(device) < (5, 3):
            raise ValueError("forward readout requires native BF16 or FP16")
    return torch.float16


def tile_shape(max_peak_cells: int) -> tuple[int, int]:
    """Fixed dimensions, with exact splitting rather than truncation."""
    if max_peak_cells < 1:
        raise ValueError("max_peak_cells must be positive")
    candidates = min(128, max_peak_cells)
    return candidates, min(256, max_peak_cells // candidates)


def peak_features(density, best, reach, descriptors):
    """Pure feature arithmetic shared with qualification; no neural operation."""
    d = density.float()
    relative = torch.where(torch.isfinite(d), d - torch.where(torch.isfinite(best), best, 0), -torch.inf)
    return torch.cat([
        torch.stack([torch.tanh(d / 8), torch.sigmoid(d), torch.tanh(relative / 8),
                     reach.expand_as(d)], -1),
        descriptors.expand(*d.shape, N_DESCRIPTORS),
    ], -1)


class Readout(nn.Module):
    """Checkpoint-compatible head; inference has no dependency on training data."""

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.h = nn.Sequential(nn.Linear(8, hidden), nn.GELU(), nn.Linear(hidden, hidden),
                               nn.GELU(), nn.Linear(hidden, 1))
        self.a = nn.Parameter(torch.ones(()))


class ReadoutTiles(nn.Module):
    def __init__(self, heads: list[Readout], dtype: torch.dtype):
        super().__init__()
        self.heads = nn.ModuleList(heads)
        self.dtype = dtype

    def forward(self, density, best, reach, descriptors, weight):
        with torch.autocast("cuda", dtype=self.dtype):
            features = peak_features(density, best, reach, descriptors)
            return torch.stack([(head.h(features).squeeze(-1).float() * weight).sum(-1)
                                for head in self.heads])


def load_readouts(model_path: Path | str, device: torch.device | str = "cuda") -> ReadoutTiles:
    dtype = inference_precision(device)
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    states = checkpoint["folds"]
    if len(states) != 5:
        raise ValueError("production forward readout requires exactly five fold heads")
    hidden = int(checkpoint["config"]["hidden"])
    heads = []
    for state in states:
        head = Readout(hidden).to(device)
        head.load_state_dict(state, strict=True)
        heads.append(head.eval().requires_grad_(False))
    return ReadoutTiles(heads, dtype).eval().requires_grad_(False)


def _unique(table: pl.DataFrame, keys: list[str], name: str):
    if any(table[k].null_count() for k in keys) or table.select(keys).n_unique() != table.height:
        raise ValueError(f"{name} has null or duplicate keys")


class PeakCache:
    """Validated current-list layout with lazy density access."""

    def __init__(self, peaks: Path | str, fwd: pl.DataFrame):
        peaks = Path(peaks)
        _unique(fwd, KEYS, "forward table")
        if "fwd_ll" not in fwd:
            raise ValueError("forward table lacks fwd_ll")
        self.input = fwd.select(KEYS)
        layout = pl.read_parquet(peaks / "cands.parquet").select(*KEYS, "peak_off", "n_peaks")
        queries = pl.read_parquet(peaks / "queries.parquet").select("qid", "peak_off", "n_peaks")
        _unique(layout, KEYS, "peak candidates")
        _unique(queries, ["qid"], "peak queries")
        for table in (layout, queries):
            if any(not table.schema[column].is_integer() for column in ("peak_off", "n_peaks")):
                raise ValueError("peak offsets/counts must have integer dtypes")
        self.density = np.load(peaks / "dens.npy", mmap_mode="r")
        self.descriptors = np.load(peaks / "desc.npy", mmap_mode="r")
        self.weight = np.load(peaks / "w.npy", mmap_mode="r")
        if (self.density.ndim != 1 or self.density.dtype != np.float16
                or self.weight.ndim != 1 or self.weight.dtype not in (np.float32, np.float64)
                or self.descriptors.dtype != np.float32
                or self.descriptors.shape != (len(self.weight), N_DESCRIPTORS)):
            raise ValueError("invalid peak cache array shapes/dtypes")
        self.rows = fwd.select(*KEYS, "fwd_ll").with_row_index("_row").join(
            layout, on=KEYS, how="left", maintain_order="left")
        self.queries = {row["qid"]: row for row in queries.iter_rows(named=True)}
        # Null is the sole unsupported-score representation. Inf/NaN must fail.
        if self.rows.filter(pl.col("fwd_ll").is_not_null() & ~pl.col("fwd_ll").is_finite()).height:
            raise ValueError("nonfinite forward likelihood")
        score_path = peaks / "scores.parquet"
        if score_path.exists():
            cached = pl.read_parquet(score_path, columns=[*KEYS, "fwd_ll"])
            _unique(cached, KEYS, "cached forward scores")
            compared = fwd.select(*KEYS, pl.col("fwd_ll").cast(pl.Float32)).join(
                cached.select(*KEYS, pl.col("fwd_ll").cast(pl.Float32).alias("_cached_ll"),
                              pl.lit(True).alias("_present")), on=KEYS, how="left")
            if compared.filter(pl.col("_present").is_null()
                               | ~pl.col("fwd_ll").eq_missing(pl.col("_cached_ll"))).height:
                raise ValueError("forward table does not match cached likelihoods/null masks")

    def query_rows(self):
        for (qid,), group in self.rows.group_by("qid", maintain_order=True):
            valid = group.filter(pl.col("fwd_ll").is_not_null())
            if not valid.height:
                continue
            query = self.queries.get(qid)
            if query is None:
                raise ValueError(f"supported query {qid} lacks peak layout")
            off, count = query["peak_off"], query["n_peaks"]
            if off is None or count is None or off < 0 or count < 0 or off + count > len(self.weight):
                raise ValueError(f"query {qid} has invalid peak bounds")
            if not count:
                continue  # historical W1 policy: no measured peaks => null readout
            bad = valid.filter(pl.col("peak_off").is_null() | pl.col("n_peaks").is_null()
                               | (pl.col("peak_off") < 0) | (pl.col("n_peaks") != count)
                               | (pl.col("peak_off") + count > len(self.density)))
            if bad.height:
                raise ValueError(f"supported query {qid} lacks matching candidate density layout")
            descriptors = np.asarray(self.descriptors[off:off + count])
            weight = np.asarray(self.weight[off:off + count])
            total = weight.sum(dtype=np.float64)
            if (not np.isfinite(descriptors).all() or not np.isfinite(weight).all()
                    or (weight < 0).any() or total <= 0 or abs(total - round(total)) > 1e-4):
                raise ValueError(f"query {qid} has invalid descriptors/normalized spectrum weights")
            yield valid, descriptors, weight

    def density_tile(self, offsets, start: int, count: int) -> np.ndarray:
        values = np.asarray(self.density[offsets[:, None] + np.arange(start, start + count)])
        if np.isnan(values).any() or np.isposinf(values).any():
            raise ValueError("density cache contains NaN/+inf")
        return values

    def context(self, offsets, n_peaks: int, shape: tuple[int, int]):
        """Compute full-list context in bounded tiles before any neural scoring."""
        nc, npk = shape
        best = np.full(n_peaks, -np.inf, np.float32)
        reached = np.zeros(n_peaks, np.int64)
        for p in range(0, n_peaks, npk):
            end = min(p + npk, n_peaks)
            for c in range(0, len(offsets), nc):
                d = self.density_tile(offsets[c:c + nc], p, end - p)
                best[p:end] = np.maximum(best[p:end], d.max(0))
                reached[p:end] += np.isfinite(d).sum(0)
        return best, (reached / len(offsets)).astype(np.float32)


@torch.inference_mode()
def readout_scores(model_path: Path | str, peaks_path: Path | str, fwd_table: pl.DataFrame, *,
                   device: torch.device | str = "cuda", max_peak_cells: int = 1_048_576,
                   held_out: np.ndarray | None = None) -> pl.DataFrame:
    """Return input-ordered keys and nullable Float32 ``fwd_readout``.

    Five raw head scores are averaged, then the ensemble is centered once over
    supported candidates per query. Unsupported forward scores and queries with
    no measured peaks remain null. Missing supported cache rows are errors.
    `held_out` (per input row: the fold that held out its query, or -1) scores an
    eval query by its held-out head alone, as its out-of-fold readout.
    """
    if held_out is not None and (len(held_out) != fwd_table.height or held_out.min(initial=-1) < -1
                                 or held_out.max(initial=-1) > 4):
        raise ValueError("held-out folds must be one per forward row, in -1..4")
    shape = tile_shape(max_peak_cells)
    network = load_readouts(model_path, device)
    tiled = compiled(network, variants=2, fullgraph=True)  # one tile shape (`tile_shape`)
    table = PeakCache(peaks_path, fwd_table)
    output = np.full(fwd_table.height, np.nan, np.float32)
    nc, npk = shape
    density = torch.empty(shape, device=device, dtype=torch.float16)
    best = torch.empty(npk, device=device, dtype=torch.float32)
    reach = torch.empty(npk, device=device, dtype=torch.float32)
    desc = torch.empty((npk, N_DESCRIPTORS), device=device, dtype=torch.float32)
    weight = torch.empty(npk, device=device, dtype=torch.float32)
    coefficient = torch.stack([head.a.float() for head in network.heads])
    for rows, descriptors, weights in table.query_rows():
        offsets = rows["peak_off"].to_numpy().astype(np.int64)
        n_peaks = len(weights)
        qbest, qreach = table.context(offsets, n_peaks, shape)
        raw = np.empty((5, len(offsets)), np.float32)
        for c in range(0, len(offsets), nc):
            size = min(nc, len(offsets) - c)
            correction = torch.zeros((5, nc), device=device, dtype=torch.float32)
            for p in range(0, n_peaks, npk):
                length = min(npk, n_peaks - p)
                density.fill_(-torch.inf)
                best.fill_(-torch.inf)
                reach.zero_()
                desc.zero_()
                weight.zero_()
                density[:size, :length].copy_(torch.from_numpy(table.density_tile(offsets[c:c + size], p, length)))
                best[:length].copy_(torch.from_numpy(qbest[p:p + length]))
                reach[:length].copy_(torch.from_numpy(qreach[p:p + length]))
                desc[:length].copy_(torch.from_numpy(descriptors[p:p + length].copy()))
                weight[:length].copy_(torch.from_numpy(weights[p:p + length].astype(np.float32)))
                correction.add_(tiled(density, best, reach, desc, weight))
            ll = torch.as_tensor(rows["fwd_ll"][c:c + size].to_numpy(), dtype=torch.float32, device=device)
            raw[:, c:c + size] = (correction[:, :size] + coefficient[:, None] * ll).cpu().numpy()
        folds = [-1] if held_out is None else np.unique(held_out[rows["_row"].to_numpy()])
        if len(folds) != 1:
            raise ValueError("a query's rows must share one held-out fold")
        ensemble = raw.mean(0) if folds[0] < 0 else raw[folds[0]]
        if not np.isfinite(ensemble).all():
            raise FloatingPointError("nonfinite neural forward readout")
        centered = ensemble - ensemble.max()
        if not np.isfinite(centered).all():
            raise FloatingPointError("nonfinite centered forward readout")
        output[rows["_row"].to_numpy()] = centered
    return table.input.with_columns(pl.Series("fwd_readout", output, nan_to_null=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--peaks", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-peak-cells", type=int, default=1_048_576)
    args = parser.parse_args()
    result = readout_scores(args.model, args.peaks, pl.read_parquet(args.scores), device=args.device,
                            max_peak_cells=args.max_peak_cells)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.write_parquet(args.out)


if __name__ == "__main__":
    main()
