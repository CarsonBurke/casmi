"""Exhaustive CPU reference for the charged component of a small undirected multigraph."""

from collections import defaultdict
from itertools import product

import torch


def _components(n, edges, retained):
    """Traverse the graph after thinning. Parallel edges have independent states."""
    neighbors = [[] for _ in range(n)]
    for (u, v), live in zip(edges, retained, strict=True):
        if live:
            neighbors[u].append(v)
            neighbors[v].append(u)
    unseen = set(range(n))
    while unseen:
        vertices = [unseen.pop()]
        for u in vertices:
            for v in neighbors[u]:
                if v in unseen:
                    unseen.remove(v)
                    vertices.append(v)
        yield frozenset(vertices)


def polynomial(phase, charge, keep, src, dst, exchange, hydrogen):
    """Return the complex characteristic [F] of one charge-selected fragment.

    phase[L,F] and charge[L] describe the unpadded atoms. keep[E] is the
    probability of retaining each src[E] -> dst[E] bond. Conditional on a
    boundary cut, exchange[E,2] gives the probabilities of +H and -H to dst
    with the opposite shift at src. hydrogen[F] is the phase of one H.

    Enumerate all 2**E retention masks. A component's boundary is determined
    by its vertices alone, so sum its probability before applying transfers.
    A severed edge inside a connected ring contributes no transfer.
    """
    if any(x.device.type != "cpu" for x in (phase, charge, keep, src, dst, exchange, hydrogen)):
        raise ValueError("CPU oracle only")
    if phase.ndim != 2 or not len(phase) or keep.ndim != 1:
        raise ValueError("expected nonempty phase[L,F] and keep[E]")
    n, frequencies = phase.shape
    if charge.shape != (n,) or hydrogen.shape != (frequencies,):
        raise ValueError("expected charge[L] and hydrogen[F]")
    if src.shape != keep.shape or dst.shape != keep.shape or exchange.shape != (len(keep), 2):
        raise ValueError("expected src[E], dst[E] and exchange[E,2]")
    if not (
        phase.is_complex()
        and hydrogen.is_complex()
        and all(x.is_floating_point() for x in (charge, keep, exchange))
    ):
        raise TypeError("expected complex phases and real probabilities")
    if any(
        x.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64) for x in (src, dst)
    ):
        raise TypeError("expected integer endpoints")
    edges = list(zip(src.tolist(), dst.tolist(), strict=True))
    if any(not (0 <= u < n and 0 <= v < n) for u, v in edges):
        raise ValueError("edge endpoint outside graph")

    states = list(product((False, True), repeat=len(edges)))
    probabilities = torch.where(torch.tensor(states, dtype=torch.bool), keep, 1 - keep).prod(1)
    occurrences = defaultdict(list)
    for index, retained in enumerate(states):
        for component in _components(n, edges, retained):
            occurrences[component].append(index)

    plus, minus = exchange.unbind(1)
    transfer = (
        1 - plus[:, None] - minus[:, None] + plus[:, None] * hydrogen + minus[:, None] * hydrogen.conj()
    )
    # Preserve zero adjoints even on graphs without boundary edges.
    total = (exchange.sum() + hydrogen.sum()) * 0
    for component, indices in occurrences.items():
        atoms = sorted(component)
        factor = phase[atoms].prod(0)
        for i, (u, v) in enumerate(edges):
            if (u in component) != (v in component):
                factor = factor * (transfer[i] if v in component else transfer[i].conj())
        total = total + probabilities[indices].sum() * charge[atoms].sum() * factor
    return total
