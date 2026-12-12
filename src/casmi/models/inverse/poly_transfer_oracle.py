"""CPU references for charged components with directed hydrogen exchange at each cut.

Inputs follow poly_oracle. For each severed edge, exchange[B,L,2] gives
P(+H to parent), P(-H to parent) conditional on cutting. The remaining
probability leaves both sides unchanged. hydrogen[F] is the phase of +H.
"""

from itertools import product

import torch

from casmi.inverse import poly_oracle


def _rows(phase, charge, keep, parent, exchange, hydrogen):
    if exchange.shape != (*parent.shape, 2) or hydrogen.shape != phase.shape[-1:]:
        raise ValueError("expected exchange[B,L,2] and hydrogen[F]")
    if exchange.device.type != "cpu" or hydrogen.device.type != "cpu":
        raise ValueError("CPU oracle only")
    if not exchange.is_floating_point() or not hydrogen.is_complex():
        raise TypeError("expected real exchange probabilities and complex hydrogen phases")
    return zip(poly_oracle._rows(phase, charge, keep, parent), exchange, strict=True)


def _stack(outputs, phase, charge, keep, exchange, hydrogen):
    # Return zero parameter adjoints for edgeless forests as well.
    return poly_oracle._stack(outputs, phase, charge, keep) + 0 * (exchange.sum() + hydrogen.sum())


def polynomial(phase, charge, keep, parent, exchange, hydrogen):
    """Expected charge-weighted characteristic [B,F] in linear work per frequency."""
    outputs = []
    for (z, c, p, parents), rates in _rows(phase, charge, keep, parent, exchange, hydrogen):
        f = list(z.unbind())
        g = list((z * c[:, None]).unbind())
        total = p.sum() * 0
        for i, (j, k, ab) in enumerate(zip(parents, p.unbind(), rates.unbind(), strict=True)):
            if j == -1:
                total = total + g[i]
                continue
            a, b = ab.unbind()
            cut = (1 - k) * (1 - a - b + a * hydrogen + b * hydrogen.conj())
            # The child closes with the opposite transfer. The parent's open
            # component keeps the forward transfer only when the edge is cut.
            total = total + cut.conj() * g[i]
            branch = cut + k * f[i]
            g[j] = g[j] * branch + f[j] * k * g[i]
            f[j] = f[j] * branch
        outputs.append(total)
    return _stack(outputs, phase, charge, keep, exchange, hydrogen)


def enumerate_components(phase, charge, keep, parent, exchange, hydrogen):
    """Exhaust all four edge outcomes and assign transfers directly to their endpoints."""
    outputs = []
    for (z, c, p, parents), rates in _rows(phase, charge, keep, parent, exchange, hydrogen):
        edges = [i for i, j in enumerate(parents) if j >= 0]
        a, b = rates.unbind(1)
        probabilities = torch.stack((p, (1 - p) * (1 - a - b), (1 - p) * a, (1 - p) * b), 1)
        total = p.sum() * 0
        for state in product(range(4), repeat=len(edges)):
            weight = probabilities[edges, list(state)].prod()
            atoms = list(z.unbind())
            components = [{i} for i in range(len(parents))]
            for i, outcome in zip(edges, state, strict=True):
                j = parents[i]
                if outcome == 0:
                    merged = components[i] | components[j]
                    for v in merged:
                        components[v] = merged
                elif outcome >= 2:
                    gain, lose = (j, i) if outcome == 2 else (i, j)
                    atoms[gain] = atoms[gain] * hydrogen
                    atoms[lose] = atoms[lose] * hydrogen.conj()
            for i, vertices in enumerate(components):
                if min(vertices) == i:
                    mass = torch.stack([atoms[v] for v in vertices]).prod(0)
                    total = total + weight * c[list(vertices)].sum() * mass
        outputs.append(total)
    return _stack(outputs, phase, charge, keep, exchange, hydrogen)
