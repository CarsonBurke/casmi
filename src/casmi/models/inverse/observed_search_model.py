"""Conditional composition likelihood over ragged indexed root inventories.

The offset is fixed by observed precursor likelihood and visible inventory.
All evidence increments are computed from a formula and measured scans, never
from which physical key the query eventually matches. The same design scores
the expanded raw union at inference and the declared FIT risk sets.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from casmi.inverse.observed_search_lattice import FEATURES

ARMS = ("composition", "products", "joint")
PRIOR = (
    "inventory",
    "large_inventory",
    "singleton",
    "C",
    "H",
    "N",
    "O",
    "P",
    "S",
    "F",
    "Cl",
    "Br",
    "I",
    "other_atoms",
    "nitrogen_free",
    "oxygen_free",
    "halide",
    "hydrogen_fraction",
    "oxygen_fraction",
    "nitrogen_fraction",
    "odd_valence",
    "hetero_states",
    "nitrogen_positive",
    "oxygen_negative",
    "nitrogen_free_positive",
    "nitrogen_nonproton",
    "oxygen_sodium",
    "sulfur_negative",
    "phosphorus_negative",
)
PHYSICS = (
    *FEATURES,
    "any_root",
    "direct_root",
    "paired_root",
    "paired_density",
    "broad_density",
    "paired_peaks",
    "paired_scans",
    "broad_scans",
    "direct_scans",
    "paired_tic_peaks",
    "paired_multi",
    "paired_positive",
    "direct_positive",
)
COLUMNS = PRIOR + PHYSICS


def columns(arm):
    if arm not in ARMS:
        raise ValueError("unregistered likelihood variant")
    return PRIOR if arm == "composition" else PHYSICS if arm == "products" else COLUMNS


def build(formula: Tensor, visible: Tensor, observations: Tensor, product: Tensor):
    """The column scales are coefficient prior widths for unit precision."""
    if formula.shape != (len(product), 16) or product.shape[1] != len(FEATURES):
        raise ValueError("other physical representation")
    if observations.shape != (len(product), 10) or visible.shape != (len(product),):
        raise ValueError("unaligned measurement or inventory")
    # Encode formula context in nonsaturating count coordinates. The conditioning
    # population has many near-isobaric rare combinations. Explicit zeros capture
    # qualitatively different ionization behavior at absence of a basic site.
    scans, precursors, peaks, positive, protonated, _, sodium, _, _, _ = observations.unbind(1)
    c, h, n, o, p, s, f, cl, br, iodine = formula[:, :10].unbind(1)
    other = formula[:, 10:].sum(1)
    halide = f + cl + br + iodine
    density = torch.log1p(formula).sum(1) - torch.log1p(formula.sum(1))
    nitrogen_free = (n == 0).to(n.dtype)
    negative = 1 - positive
    priors = (
        0.6 * torch.log(visible.clamp_min(1)),
        0.5 * torch.log1p(visible / 128),
        0.5 * (visible == 1).to(c.dtype),
        *torch.log1p(formula[:, :10]).unbind(1),
        torch.log1p(other),
        nitrogen_free,
        (o == 0).to(c.dtype),
        (halide > 0).to(c.dtype),
        h / (1 + c + h),
        o / (1 + c + o),
        n / (1 + c + n),
        (h + n + p + halide).remainder(2),
        0.5 * density,
        torch.log1p(n) * positive,
        torch.log1p(o) * negative,
        nitrogen_free * positive,
        torch.log1p(n) * (positive - protonated),
        torch.log1p(o) * sodium,
        torch.log1p(s) * negative,
        torch.log1p(p) * negative,
    )
    # Product credibility should depend on observed exposure and how easy random
    # coverage is under this candidate's composition. Product-scale terms have
    # broader priors than interactions. Their natural units are fractions of a scan.
    direct = product[:, 1]
    broad = product[:, 2]
    paired = product[:, 4]
    scan_count = torch.log1p(scans) - 1.5
    peak_count = torch.log1p(peaks / scans) - 4
    chemistry = (
        *(4 * product).unbind(1),
        3 * product[:, 0].sqrt(),
        3 * direct.sqrt(),
        3 * paired.sqrt(),
        paired * (density - 5),
        broad * (density - 5),
        2 * paired * peak_count,
        2 * paired * scan_count,
        2 * broad * scan_count,
        2 * direct * scan_count,
        product[:, 10] * peak_count,
        2 * paired * torch.log(precursors),
        2 * paired * positive,
        2 * direct * positive,
    )
    if len(priors) != len(PRIOR) or len(chemistry) != len(PHYSICS):
        raise AssertionError("different composition design width")
    return torch.stack((*priors, *chemistry), 1)


def arm_view(x: Tensor, arm: str):
    if arm not in ARMS or x.ndim != 2 or x.shape[1] != len(COLUMNS):
        raise ValueError("other chemistry design")
    return x[:, : len(PRIOR)] if arm == "composition" else x[:, len(PRIOR) :] if arm == "products" else x


@dataclass(slots=True)
class Fit:
    offset: Tensor
    owner: Tensor
    starts: Tensor
    target: Tensor
    active: Tensor

    @classmethod
    def from_arrays(cls, offset, owner, counts, target):
        starts = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        active = target >= 0
        return cls(offset, owner, starts, starts[:-1] + target.clamp_min(0), active)


def moments(z: Tensor, fit: Fit):
    """Grouped log normalizers and probabilities. Only covered owners enter the loss."""
    top = torch.segment_reduce(z, "max", offsets=fit.starts, unsafe=True)
    exp = torch.exp(z - top[fit.owner])
    sums = torch.segment_reduce(exp, "sum", offsets=fit.starts, unsafe=True)
    cost = ((top - z[fit.target] + sums.log()) * fit.active).sum(dtype=torch.float64)
    prob = exp * (fit.active / sums)[fit.owner]
    return cost, prob


def gram(centered: Tensor):
    if centered.is_cuda and centered.dtype == torch.float32:
        # Centering before conversion preserves close-rival contrast. The tall
        # local covariance uses Tensor Cores with FP32 accumulation.
        compact = centered.to(torch.float16)
        return torch.mm(compact.T, compact, out_dtype=torch.float32)
    return centered.T @ centered


def evaluate(x, fit, coeff):
    return moments(fit.offset + x.mv(coeff.to(x.dtype)), fit)[0] + 0.5 * coeff.square().sum()


def derivatives(x, fit, coeff):
    z = fit.offset + x.mv(coeff.to(x.dtype))
    nll, p = moments(z, fit)
    mean = torch.segment_reduce(x * p[:, None], "sum", offsets=fit.starts, unsafe=True)
    grad = ((mean - x[fit.target]) * fit.active[:, None]).sum(0, dtype=torch.float64)
    centered = mean.index_select(0, fit.owner)
    centered.sub_(x).mul_(p.sqrt()[:, None])
    hessian = gram(centered).double()
    hessian.diagonal().add_(1)
    return nll + 0.5 * coeff.square().sum(), grad + coeff, hessian


def solve(x: Tensor, fit: Fit):
    """Unit Gaussian prior, full within-inventory covariance, damped Newton steps."""
    n = int(fit.active.sum().item())
    if n < 1:
        raise ValueError("no represented training targets")
    coeff = torch.zeros(x.size(1), device=x.device, dtype=torch.float64)
    trace = []
    for _ in range(32):
        cost, grad, hessian = derivatives(x, fit, coeff)
        solution = torch.linalg.solve_ex(hessian, grad)
        step = solution.result
        decrement = float(grad @ step)
        if not 0 <= decrement < float("inf"):
            raise ValueError("invalid curvature")
        trace.append(dict(loss=float(cost) / n, decrement=decrement / n))
        if decrement / n < 1e-8:
            break
        fraction = 1.0
        while fraction >= 1 / 256:
            candidate = coeff - fraction * step
            if evaluate(x, fit, candidate) <= cost - 0.01 * fraction * decrement:
                coeff = candidate
                trace[-1]["step"] = fraction
                break
            fraction *= 0.5
        else:
            raise RuntimeError("no decreasing step in conditional composition likelihood")
    else:
        raise RuntimeError("conditional composition likelihood did not converge")
    return coeff, trace


def apply(x, coefficients):
    """Return additive evidence only. Fixed mass and count priors are applied once."""
    return torch.stack(
        [arm_view(x, arm).mv(coefficients[arm].to(device=x.device, dtype=x.dtype)) for arm in ARMS],
        1,
    )
