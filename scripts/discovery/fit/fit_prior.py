"""Fold-routed graph, ion and public priors for TRAIN-only search competition."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
import torch

from casmi.inverse import conditional_residual as model
from scripts.discovery import fit_prior_fit as fit
from scripts.discovery import observed_early as early
from scripts.discovery import panel_ancestry, rel_ions
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


@dataclass(frozen=True, slots=True, eq=False)
class Bank:
    sha256: str
    folds: np.ndarray
    owners: np.ndarray
    models: MappingProxyType
    _params: MappingProxyType
    _ions: np.ndarray

    @property
    def ions(self):
        """Authenticated TRAIN observations in owner order, read-only."""
        return self._ions

    def _select(self, rows, arm):
        require(
            arm in fit.train.ARMS
            and isinstance(rows, np.ndarray)
            and rows.dtype.kind in "iu"
            and rows.ndim == 1
            and ((rows >= 0) & (rows < len(self.folds))).all(),
            "wrong prior arm or FIT owner indices",
        )
        route = self.folds[rows]
        require(((route >= 1) & (route <= len(fit.FOLDS))).all(), "unassigned FIT owner")
        return route

    def coefficients(self, rows, arm="joint"):
        """One native slope, 32 graph terms and, on joint only, 12 public terms."""
        route = self._select(rows, arm)
        return self._params[arm, "coeff"][route - 1]

    def outside(self, rows, arm="joint"):
        """Null coefficients for complete retained menus only, never partial tiles."""
        route = self._select(rows, arm)
        return self._params[arm, "outside"][route - 1]


def unpack(state, stats, device):
    require(tuple(state) == (*fit.train.ARMS, "memory"), "missing or unexpected fitted arms")
    m = state["memory"]
    a = m["active"]
    require(
        a.dtype == torch.int64
        and a.shape == (stats["active"],)
        and ((a >= 0) & (a < 4096)).all().item()
        and (a[1:] > a[:-1]).all().item()
        and m["graph"].dtype == torch.float32
        and m["graph"].shape == (early.VOCAB, 5)
        and m["interaction"].dtype == torch.bfloat16
        and m["interaction"].shape == (len(a), 3 * early.VOCAB),
        "invalid donor-only memory layout",
    )
    params = {}
    for arm, width in (("transfer", 33), ("joint", 45)):
        params[arm] = {}
        for key, n in (("coeff", width), ("outside", 11)):
            x = state[arm][key]
            require(
                x.dtype == torch.float32
                and x.shape == (n,)
                and x.isfinite().all().item()
                and x.tolist() == stats["models"][arm][key],
                "incorrect prior parameter",
            )
            params[arm][key] = x.to(device)
    bank = model.Memory(m["graph"].to(device), m["interaction"].to(device))
    return bank, a.to(device), params


def load(pin, device="cuda"):
    """Authenticate all four roots and the full historical Structure ancestry."""
    doc, folds, identities = fit.verify(pin)
    models = {}
    for k, stats in zip(fit.FOLDS, doc["fits"], strict=True):
        path = Path(stats["parent"]["artifact"])
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        models[k] = unpack(state, stats, device)
        require(panel_ancestry._identity(path) == identities[k], "changed weights during load")
    parameters = {
        (a, key): np.asarray([f["models"][a][key] for f in doc["fits"]], np.float32)
        for a in fit.train.ARMS
        for key in ("coeff", "outside")
    }
    for arr in parameters.values():
        arr.flags.writeable = False
    folds.flags.writeable = False
    # Reuse the authenticated bytes through a read-only view. Downstream can
    # pass its own chunk or leave ions unspecified to avoid a second full copy.
    inputs = rel_ions.load_fit()
    owners = inputs.owners
    require(data.sha(owners) == fit.fit_projection.OWNERS_SHA, "changed FIT observations")
    values = inputs.values
    return Bank(pin, folds, owners, MappingProxyType(models), MappingProxyType(parameters), values)


def _slopes(w):
    require(
        tuple(early.RADII) == ((1, 1023), (1024, 3072), (4096, 6144), (10240, 6144)),
        "unexpected graph projection",
    )
    coeff = w.new_zeros((early.VOCAB, 8))
    for radius, (start, width) in enumerate(early.RADII):
        coeff[start : start + width] = w[1:33].view(4, 8)[radius]
    return coeff


@torch.inference_mode()
def scalar_tables(bank, rows, ions=None, arm="joint", *, tensor=False):
    """Return per-owner scalar responses in FIT order or a reindexed subset.

    Each nonzero rooted code receives one scalar per owner. Sum distinct
    graph codes once before adding the native and optional public terms.
    """
    route = bank._select(rows, arm)
    if ions is not None:
        require(ions.shape == (len(rows), 96, 16) and ions.dtype == np.float32, "wrong physical ion shape")
        for start in range(0, len(rows), 1024):
            sl = slice(start, start + 1024)
            require(np.array_equal(ions[sl], bank._ions[rows[sl]]), "different observation order")
    device = bank.models[1][1].device
    out = torch.empty((len(rows), early.VOCAB), dtype=torch.float32, device=device)
    for k in fit.FOLDS:
        selected = np.flatnonzero(route == k)
        if not len(selected):
            continue
        memory, active, params = bank.models[k]
        slopes = _slopes(params[arm]["coeff"])
        owner = torch.as_tensor(selected, dtype=torch.long, device=device)
        for first in range(0, len(selected), 1024):
            take = selected[first : first + 1024]
            chunk = bank._ions[rows[take]] if ions is None else ions[take]
            x = torch.as_tensor(chunk, device=device)
            cell = model.ion_cells(x, x[..., 0] > 0).index_select(1, active)
            for j in range(0, len(cell), 256):
                table = early.core._table(memory, cell[j : j + 256])
                positions = owner[first + j : first + j + len(table)]
                out[positions] = (table * slopes).sum(-1)
    return out if tensor else out.cpu().numpy()
