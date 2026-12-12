"""Merge measured identity events with a physical reader after the catalogue cutoff."""

from types import SimpleNamespace

import numpy as np


def union(chosen, energy, edges, *, partition=None):
    """Retain an existing drawing, or insert the first physical address for an omitted key.

    All variant drawings of the same measured identity are a single event.
    Positions belong to the original physical inventory, before any shortlist.
    A caller that also proposes new molecules supplies its joint log partition.
    """
    ok = chosen.sid >= 0
    n, width = ok.shape
    if (
        energy.shape != ok.shape
        or not np.isfinite(energy[ok]).all()
        or not np.array_equal(ok, chosen.positions >= 0)
    ):
        raise ValueError("invalid physical support")
    z = np.where(ok, energy, -np.inf).astype(np.float64)
    total = np.logaddexp.reduce(z, axis=1)
    if partition is not None:
        if partition.shape != total.shape or not np.all(partition >= total - 1e-10):
            raise ValueError("inconsistent joint normalizer")
        total = partition
    if (
        len(np.unique(edges.positions)) != len(edges.positions)
        or (edges.positions < 0).any()
        or (edges.link < 0).any()
        or (edges.sid < 0).any()
        or (edges.groups < 0).any()
        or (edges.owner < 0).any()
        or (edges.owner >= n).any()
    ):
        raise ValueError("invalid measured support")
    order = np.lexsort((edges.positions, edges.link))
    owners = edges.owner[order]
    links = edges.link[order]
    if ((links[1:] == links[:-1]) & (owners[1:] != owners[:-1])).any():
        raise ValueError("measured identity crossed bags")

    _, slot, edge = np.intersect1d(chosen.positions.ravel(), edges.positions, return_indices=True)
    row, col = np.divmod(slot, width)
    if (
        not np.array_equal(row, edges.owner[edge])
        or not np.array_equal(chosen.sid[row, col], edges.sid[edge])
        or not np.array_equal(chosen.groups[row, col], edges.groups[edge])
        or len(np.unique(edges.link[edge])) != len(edge)
    ):
        raise ValueError("incorrect or repeated measured drawing")
    unique, first = np.unique(links, return_index=True)
    add = order[first[~np.isin(unique, edges.link[edge])]]
    add = add[np.lexsort((edges.positions[add], edges.owner[add]))]
    extra = edges.owner[add]
    counts = np.bincount(extra, minlength=n)
    extent = int(counts.max(initial=0))
    at = width + np.arange(len(add)) - np.repeat(counts.cumsum() - counts, counts)
    fields = {}
    for k in ("sid", "groups", "positions"):
        field = np.pad(getattr(chosen, k), ((0, 0), (0, extent)), constant_values=-1)
        field[extra, at] = getattr(edges, k)[add]
        fields[k] = field
    return SimpleNamespace(
        **fields,
        energy=np.pad(z, ((0, 0), (0, extent)), constant_values=-np.inf),
        row=np.r_[row, extra],
        col=np.r_[col, at],
        link=np.r_[edges.link[edge], edges.link[add]],
        partition=total,
        width=width,
    )


def price(menu, evidence, prior):
    """Return unnormalized log masses on the reader scale. Missing outcomes stay missing."""
    if not 0 < prior < 1 or not np.isfinite(evidence).all():
        raise ValueError("invalid measured likelihood")
    z = menu.energy.copy()
    log_odds = np.log(prior) - np.log1p(-prior)
    support = menu.partition[menu.row] + log_odds + evidence[menu.link]
    z[menu.row, menu.col] = np.logaddexp(z[menu.row, menu.col], support)
    return z
