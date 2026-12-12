"""CPU references for the mass characteristic of a charge-selected tree component.

Each row has a postorder forest. Node i has an undirected edge to parent[i]
with independent retention probability keep[i], or is a root (-1). Padding
is an isolated root with both phase and charge zero. The caller supplies the
atom phases and charge probabilities. Neither is normalized here.
"""

from itertools import product

import torch


def _rows(phase, charge, keep, parent):
    if phase.ndim != 3 or not (phase.shape[:2] == parent.shape == charge.shape == keep.shape):
        raise ValueError("expected phase[B,L,F] and charge, keep, parent[B,L]")
    if any(x.device.type != "cpu" for x in (phase, charge, keep, parent)):
        raise ValueError("CPU oracle only")
    if not (phase.is_complex() and charge.is_floating_point() and keep.is_floating_point()):
        raise TypeError("expected complex phase and real charge and keep")
    if parent.dtype not in (torch.int16, torch.int32, torch.int64, torch.int8):
        raise TypeError("expected signed integer parents")
    for z, c, p, parents in zip(phase, charge, keep, parent.tolist(), strict=True):
        if any(j != -1 and not i < j < len(parents) for i, j in enumerate(parents)):
            raise ValueError("parent must be -1 or a later node in the same row")
        yield z, c, p, parents


def _stack(outputs, phase, charge, keep):
    if outputs and phase.size(1):
        return torch.stack(outputs)
    # Preserve shape, dtype and the zero adjoint for empty batches or forests.
    return (phase * charge[..., None]).sum(1) + keep.sum(1, keepdim=True) * 0


def enumerate_components(phase, charge, keep, parent):
    """Exact [B,F] characteristic by exhaustive edge states, for tiny trees only."""
    outputs = []
    for z, c, p, parents in _rows(phase, charge, keep, parent):
        edges = [i for i, j in enumerate(parents) if j != -1]
        total = p.sum() * 0  # Keep the zero derivative even for an edgeless batch.
        for state in product((False, True), repeat=len(edges)):
            probability = 1.0
            neighbors = [[] for _ in parents]
            for i, retained in zip(edges, state, strict=True):
                probability = probability * (p[i] if retained else 1 - p[i])
                if retained:
                    j = parents[i]
                    neighbors[i].append(j)
                    neighbors[j].append(i)
            unseen = set(range(len(parents)))
            while unseen:
                component = [unseen.pop()]
                for i in component:
                    for j in neighbors[i]:
                        if j in unseen:
                            unseen.remove(j)
                            component.append(j)
                total = total + probability * c[component].sum() * z[component].prod(0)
        outputs.append(total)
    return _stack(outputs, phase, charge, keep)


def polynomial(phase, charge, keep, parent):
    """Exact [B,F] characteristic in O(B L F) work, without division by messages.

    F is the expected phase product for the still-open component. G marks it
    with its charge mass. At a cut the child closes and pays G exactly once.
    Otherwise the parent's marked product has one mark on either side.
    """
    outputs = []
    for z, c, p, parents in _rows(phase, charge, keep, parent):
        f = list(z.unbind())
        g = list((z * c[:, None]).unbind())
        total = p.sum() * 0
        for i, (j, k) in enumerate(zip(parents, p.unbind(), strict=True)):
            if j == -1:
                total = total + g[i]
                continue
            total = total + (1 - k) * g[i]
            branch = (1 - k) + k * f[i]
            g[j] = g[j] * branch + f[j] * k * g[i]
            f[j] = f[j] * branch
        outputs.append(total)
    return _stack(outputs, phase, charge, keep)
