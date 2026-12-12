"""Preserve the direction of ion trajectories along observed fragmentation depth."""

import sys
from pathlib import Path

import numpy as np
import torch
from numba import njit

from casmi.inverse import capacity
from scripts.discovery import adaptive_fit, catalogue_fit, scan_rows
from scripts.discovery import refit_model as base
from scripts.discovery import refit_model_data as data
from scripts.discovery import retrieval_amplitude as amplitude
from scripts.discovery.refit_model_data import require

ARMS = ("pooled", "depth")
ROOT = Path("data/tmp/discovery_ion_depth_20261212")
DRIVER = Path(__file__).resolve().relative_to(Path.cwd())
MODULE = "scripts.discovery.ion_depth"
WIDTH = scan_rows.WIDTH
BINS = WIDTH // 2


def contract():
    parent = amplitude.contract()
    code = dict(parent["code"])
    for module in (amplitude, scan_rows):
        code[module.__name__] = data.digest(module.__file__)
    return dict(
        parent,
        code=code,
        arms=list(ARMS),
        trainer=data.digest(DRIVER),
        scans=[scan_rows.FIT, scan_rows.RECEIVER],
    )


def declaration(root):
    return {**base.declaration(root), "producer": DRIVER}


@njit(cache=True)
def moments(offsets, ptr, columns, values):
    """Scan-unit L2 pooling and regularized standardized depth covariance."""
    result = np.zeros((len(offsets) - 1, 2, WIDTH), np.float32)
    for i in range(len(offsets) - 1):
        lo, hi = offsets[i], offsets[i + 1]
        n = hi - lo
        d = np.empty(n, np.float64)
        scale = np.empty(n, np.float64)
        for s in range(lo, hi):
            front = back = norm = 0.0
            for p in range(ptr[s], ptr[s + 1]):
                k = columns[p]
                a = np.float64(values[p])
                norm += a
                if k < BINS:
                    front += k * a * a
                else:
                    back += (k - BINS) * a * a
            d[s - lo] = back / max(1.0e-12, front + back)
            scale[s - lo] = 1.0 / (n * np.sqrt(norm))
        mean = d.mean()
        denom = np.sqrt(d.var() + 0.05**2)
        for s in range(lo, hi):
            contrast = (d[s - lo] - mean) / denom
            for p in range(ptr[s], ptr[s + 1]):
                k = columns[p]
                v = np.sqrt(np.float64(values[p])) * scale[s - lo]
                result[i, 0, k] += v
                result[i, 1, k] += contrast * v
    return result.reshape(len(result), 2 * WIDTH)


def upload(original, device):
    pairs = np.column_stack((original.scan, np.repeat(original.owners, np.diff(original.owner_offsets))))
    pairs = pairs[np.argsort(pairs[:, 0])]
    x = scan_rows.load().for_fit(pairs)
    require(
        np.array_equal(x.owners, original.owners)
        and np.array_equal(x.owner_offsets, original.owner_offsets)
        and np.array_equal(scan_rows.physical(pairs)[:, 0], original.scan),
        "different physical scan grouping",
    )
    out = torch.empty(
        (len(x), 2 * WIDTH), device=device, dtype=torch.bfloat16 if len(x) == 70902 else torch.float32
    )
    for i in range(0, len(x), 4096):
        arr = moments(x.owner_offsets[i : i + 4097], x.indptr, x.indices, x.values)
        out[i : i + len(arr)].copy_(torch.from_numpy(arr))
    return out


class Trajectory(amplitude.Duplex):
    def project(self, indices, weights, *, kernel="dense"):
        w, scans = weights.split([indices.size(1), 2 * WIDTH], dim=1)
        signal = super().project(indices, w, kernel=kernel)
        return signal + 0.5 * self.path(scans[:, : self.path.in_features])


def make(arm):
    require(arm in ARMS, "unknown scan treatment")
    net = capacity._expand(Trajectory(spectral=capacity.SPECTRAL), capacity.STRUCTURE)
    # Draw both blocks in column-major order, pairing initial mean weights.
    width = WIDTH if arm == "pooled" else 2 * WIDTH
    layer = torch.nn.Linear(width, capacity.SPECTRAL, bias=False, device="meta")
    layer.weight = torch.nn.Parameter(
        torch.empty(2 * WIDTH, capacity.SPECTRAL).normal_(std=0.04)[:width].T.contiguous()
    )
    net.path = layer
    return net


class Update(adaptive_fit.Update):
    def __init__(self, arm, table, extra):
        torch.manual_seed(37883)
        self.net = make(arm).cuda()
        self.net.prior.copy_(table.prior)
        self.replay = None
        self.obs = table.owners.indices, torch.cat((table.owners.weights, extra), dim=1)
        self.table = table
        self.rate = torch.zeros((), device="cuda")
        self.optimizer = torch.optim.AdamW(
            self.net.parameters(), lr=self.rate, weight_decay=0.025, fused=True, capturable=True
        )
        self.ids = torch.empty_like(table.rows[0, 0])
        self.live = torch.empty_like(table.live[0])
        self.addr = torch.empty_like(table.neg[0, 0])
        self.denom = len(table.owners.packed) / len(table.live)
        self.totals = torch.zeros(5, device="cuda")


if __name__ == "__main__":
    catalogue_fit.main(sys.modules[__name__])
