"""Transport the frozen conditional logit to one or more physically ranked menus.

The scorer has no path or data dependencies. Pass signed models and a function
mapping sorted distinct catalogue IDs to their packed sites and public evidence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from casmi.inverse import conditional_residual as model
from casmi.inverse import relational, residual_kernel

ARMS = ("transfer", "provenance", "joint")
PUBLIC = 12


def _check(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True, slots=True, eq=False)
class Prediction:
    arms: tuple[str, ...]
    delta: np.ndarray
    preserve: np.ndarray
    cross: np.ndarray


def from_state(state, *, device="cuda"):
    """Load an already authenticated transfer_fit state on a serving device."""
    memory = state["memory"]
    active = memory["active"]
    _check(
        memory["graph"].shape == (residual_kernel.VOCAB, 5)
        and memory["interaction"].shape == (len(active), residual_kernel.VOCAB * 3)
        and active.dtype == torch.int64
        and active.ndim == 1
        and len(active)
        and ((active >= 0) & (active < 4096)).all()
        and (active[1:] > active[:-1]).all(),
        "wrong transfer memory",
    )
    params = {}
    for name in ARMS:
        coef = state[name]["coeff"]
        _check(
            coef.shape == (len(model.feature_names(name, range(PUBLIC))),)
            and coef.dtype == torch.float32
            and torch.isfinite(coef).all(),
            "wrong transfer coefficients",
        )
        params[name] = {k: v.to(device) for k, v in state[name].items()}
    bank = model.Memory(memory["graph"].to(device), memory["interaction"].to(device))
    return bank, active.to(device), params


def _menu(m, n, width):
    sid, price, native, group = m.sid, m.scores, m.native, m.groups
    live = sid >= 0
    _check(
        sid.shape == group.shape == price.shape == native.shape == (n, width)
        and sid.dtype.kind == group.dtype.kind == "i"
        and native.dtype == np.float32
        and price.dtype == np.float64
        and (sid >= -1).all()
        and (group >= -1).all()
        and np.array_equal(live, group >= 0)
        and not (live[:, 1:] & ~live[:, :-1]).any()
        and np.isfinite(price).all()
        and np.isfinite(native).all()
        and not price[~live].any()
        and not native[~live].any(),
        "invalid menu or padding",
    )
    ordered = np.sort(sid, axis=1)
    _check(
        not ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any(),
        "duplicate physical representative",
    )


def _groups(group):
    """Segments of kept slots, preserving the identity of the owner at every step."""
    row, col = np.nonzero(group >= 0)
    order = np.lexsort((group[row, col], row))
    row, col = row[order], col[order]
    starts = np.flatnonzero(
        np.r_[True, (row[1:] != row[:-1]) | (group[row, col][1:] != group[row, col][:-1])]
    )
    return row, col, starts


def transport(menu, delta, *, arms=ARMS):
    """Conserve the pre-correction mass per (owner, formula) over retained positions."""
    live = menu.sid >= 0
    _check(
        delta.shape == (len(arms), *live.shape)
        and delta.dtype == np.float32
        and np.isfinite(delta).all()
        and not delta[:, ~live].any(),
        "invalid corrections",
    )
    cross = menu.scores[None] + delta
    if not live.any():
        return Prediction(tuple(arms), delta, cross.copy(), cross)
    row, col, start = _groups(menu.groups)
    lengths = np.diff(np.r_[start, len(row)])
    base = menu.scores[row, col]
    offset = base - menu.native[row, col]
    _check(
        np.allclose(offset, np.repeat(offset[start], lengths), atol=1e-10, rtol=0),
        "inconsistent formula price",
    )
    old = np.logaddexp.reduceat(base, start)
    proposed = cross[:, row, col]
    change = np.logaddexp.reduceat(proposed, start, axis=1) - old
    fixed = proposed - np.repeat(change, lengths, axis=1)
    single = start[lengths == 1]
    fixed[:, single] = base[single]
    _check(
        np.allclose(np.logaddexp.reduceat(fixed, start, axis=1), old, atol=1e-10, rtol=0),
        "formula mass changed",
    )
    preserve = np.zeros_like(cross)
    preserve[:, row, col] = fixed
    return Prediction(tuple(arms), delta, preserve, cross)


@dataclass(frozen=True, slots=True, eq=False)
class Union:
    sid: np.ndarray  # one row per physical graph
    graph: np.ndarray  # compressed physical row for each owner and candidate
    owner: np.ndarray
    column: np.ndarray
    native: np.ndarray
    index: np.ndarray  # original [policy, owner, slot] -> compressed owner-candidate


def union(menus):
    """Keep the owner dimension in evidence lookup even when physical graphs coincide."""
    sources = tuple(menus.values())
    n, width = sources[0].sid.shape
    _check(n > 0 and 0 < width <= 128, "unsupported menu width")
    for m in sources:
        _menu(m, n, width)
        _check(np.array_equal(m.sid >= 0, sources[0].sid >= 0), "changed physical availability")
    sid, groups, native = (np.stack([getattr(m, f) for m in sources]) for f in ("sid", "groups", "native"))
    live = sid >= 0
    physical, first, ids = np.unique(sid[live], return_index=True, return_inverse=True)
    ids = ids.ravel()
    g = groups[live]
    _check(np.array_equal(g, g[first][ids]), "physical formula changed")
    owners = np.nonzero(live)[1]
    codes = owners * len(physical) + ids
    _, select, inverse = np.unique(codes, return_index=True, return_inverse=True)
    scores = native[live][select]
    _check(np.array_equal(native[live], scores[inverse]), "physical energy changed across policies")
    owner = owners[select]
    start = np.bincount(owner, minlength=n).cumsum()
    column = np.arange(len(owner)) - np.r_[0, start[:-1]][owner]
    index = np.full(sid.shape, -1, np.int64)
    index[live] = inverse
    return Union(physical.astype(np.int64), ids[select], owner, column, scores, index)


def _table(bank, cells):
    if cells.device.type == "cuda" and torch.cuda.get_device_capability(cells.device)[0] < 8:
        # Preserve both BF16-rounded operands on architectures without native BF16 GEMM.
        norm = F.normalize(cells, dim=1).bfloat16().float()
        signal = (norm @ bank.interaction.float()).reshape(len(cells), -1, 3)
        return torch.cat((bank.graph.expand(len(cells), -1, -1), signal), dim=-1).contiguous()
    return bank.table(cells)


def _summaries(bank, active, inputs, ions, sites):
    """One refinement per distinct graph, one interaction table per owner."""
    device = active.device
    codes = torch.empty((len(sites), 48, 4), device=device, dtype=torch.int16)
    for i in range(0, len(sites), 32768):
        block = torch.as_tensor(sites[i : i + 32768], device=device)
        codes[i : i + 32768] = model.unique_codes(relational.rooted(block))
    observed = torch.as_tensor(ions, device=device)
    cells = model.ion_cells(observed, observed[..., 0] > 0)[:, active]
    out = torch.empty((len(inputs.graph), 32), device=device)
    for i in range(0, len(ions), 256):
        a, b = np.searchsorted(inputs.owner, [i, i + 256])
        if a == b:
            continue
        table = _table(bank, cells[i : i + 256])
        owner = inputs.owner[a:b] - i
        columns = inputs.column[a:b]
        graph = inputs.graph[a:b]
        for j in range(0, columns.max() + 1, 128):
            here = np.flatnonzero((columns >= j) & (columns < j + 128))
            if not len(here):
                continue
            width = min(128, int(columns.max() - j + 1))
            row = torch.as_tensor(owner[here], device=device)
            col = torch.as_tensor(columns[here] - j, device=device)
            block = codes.new_zeros(len(table), width, 48, 4)
            block[row, col] = codes[torch.as_tensor(graph[here], device=device)]
            values = residual_kernel.sum_sites(block, table).flatten(2)
            out[torch.as_tensor(a + here, device=device)] = values[row, col]
    return out


@torch.inference_mode()
def score(models, ions, menus, project, *, arms=ARMS):
    """Correct ranked menus with no label, formula oracle or candidate-source data.

    project(sorted distinct physical IDs) returns uint8 [U,48,8] graphs and
    float32 [U,12] public attributes. The caller enforces the catalogue mask.
    Scores are aligned to the original slots and zero on padding. Rank only live
    positions. The optional outside head has no effect on molecular logit order.
    """
    _check(menus and arms and len(set(arms)) == len(arms) and set(arms) <= set(ARMS), "unknown transfer arm")
    inputs = union(menus)
    n = inputs.index.shape[1]
    _check(
        ions.dtype == np.float32
        and ions.shape == (n, 96, 16)
        and np.isfinite(ions).all()
        and np.all((ions[:, :, 0] > 0).any(1)[inputs.owner]),
        "missing ion observations",
    )
    delta = np.zeros((len(arms), *inputs.index.shape), np.float32)
    if len(inputs.sid):
        sites, public = project(inputs.sid)
        _check(
            sites.shape == (len(inputs.sid), 48, 8)
            and public.shape == (len(inputs.sid), PUBLIC)
            and sites.dtype == np.uint8
            and public.dtype == np.float32
            and sites[..., 0].any(axis=1).all()
            and np.isfinite(public).all()
            and (public >= 0).all(),
            "invalid graph or public evidence",
        )
        bank, active, params = models
        device = active.device
        context = _summaries(bank, active, inputs, ions, sites)
        observed = torch.as_tensor(inputs.native, device=device)
        attr = torch.as_tensor(public, device=device)[torch.as_tensor(inputs.graph, device=device)]
        logits = torch.stack(
            [model._linear(model.design(arm, observed, context, attr), params[arm]["coeff"]) for arm in arms]
        )
        change = (logits - observed).cpu().numpy()
        ok = inputs.index >= 0
        delta[:, ok] = change[:, inputs.index[ok]]
    return {name: transport(m, delta[:, i], arms=arms) for i, (name, m) in enumerate(menus.items())}
