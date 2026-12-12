"""Attribute catalogue assignment gaps to the encoded spectrum coordinates."""

import argparse

import numpy as np
import torch

from casmi import usage
from scripts.discovery import isomer_weights as lab
from scripts.discovery import panel_targets, stem_scale, weight_pairs
from scripts.discovery.refit_model_data import require


def common_change(x, y):
    """x−y on their intersection only. Features are nonnegative and sparse."""
    return x.multiply(y.sign()) - y.multiply(x.sign())


def score(model, basis, signal, dual, latent):
    q = lab.query(model, signal, basis)
    return (q.dual * dual).sum(1) + (q.latent * latent).sum(1)


def attribution(scorer, x, y, common):
    """Allocate half of the interaction to each of the two groups."""
    sx, sy = scorer(x), scorer(y)
    first = scorer(y + common) - sy
    second = sx - scorer(x - common)
    return sx, sy, (first + second) / 2


@torch.enable_grad()
def integrated(scorer, x, y, mass):
    """Integrate in the low-dimensional signal, pull back at changed bins only."""
    nodes, weight = np.polynomial.legendre.leggauss(16)
    delta = x - y
    delta.eliminate_zeros()
    require(delta.shape[0] == 1, "single example only")
    signal = torch.as_tensor(y @ mass)
    shift = torch.as_tensor(delta @ mass)
    path = signal + torch.as_tensor((nodes + 1)[:, None] / 2, dtype=signal.dtype) * shift
    path.requires_grad_(True)
    area = scorer(path) @ torch.as_tensor(weight / 2, dtype=path.dtype)
    grad = torch.autograd.grad(area, path)[0].sum(0).detach().numpy()
    return delta.indices, delta.data * (mass[delta.indices] @ grad)


def summarize(group, sx, sy, shared):
    total = sx - sy
    require(total @ total > 0, "empty assignment gap")
    return {
        "n": len(group),
        "projection": float(shared @ total / (total @ total)),
        "rms_total": lab.rms(total),
        "rms_shared": lab.rms(shared),
        "rms_other": lab.rms(total - shared),
        "positive": [int((v > 0).sum()) for v in (total, shared, total - shared)],
        "mean": [float(v.mean()) for v in (total, shared, total - shared)],
        "mean95": lab.exchange.judge.bootstrap(
            lab.exchange.component_labels(group), np.column_stack((total, shared, total - shared))
        ).tolist(),
    }


def pooled_shift(a, b):
    """Amount moved from upper to lower at a common pair-specific fraction."""
    total = a.sum(1) + b.sum(1)
    return (a[:, 1] * b[:, 0] - a[:, 0] * b[:, 1]) / torch.where(total > 0, total, 1)


def raw_neighborhood(owner_ids):
    """Use just the two labelled TRAIN owners inside their authenticated blocks."""
    targets = panel_targets.load()
    indices = targets.indices(owner_ids)
    require((targets.fold[indices] == 0).all(), "outside receiving TRAIN role")
    source = lab.panel_spectra.TrainingSpectra()
    for i, (owner, pos) in enumerate(zip(owner_ids, indices, strict=True)):
        batch = source[int(pos) // lab.panel_spectra.OWNERS_PER_BLOCK]
        require(batch.owners[pos % lab.panel_spectra.OWNERS_PER_BLOCK] == owner, "changed input")
        scans = np.flatnonzero(batch.mol_id == owner)
        print("owner", i, "scans", len(scans))
        for j in scans:
            start, stop = batch.peak_off[j : j + 2]
            region = batch.mz[start:stop]
            select = np.flatnonzero((region >= 99.07) & (region < 99.11)) + start
            print(
                "CE",
                batch.ce[j].tolist(),
                "m/z",
                batch.mz[select].tolist(),
                "intensities",
                batch.intensity[select].tolist(),
            )


def boundary_read(scorer, signal, x, mass, a, b, full, i, owner_ids):
    lower, upper = 4954, 4955
    coeff = torch.from_numpy(x[:, [lower, upper]].toarray())
    u, v = coeff[a], coeff[b]
    direction = torch.from_numpy(mass[lower] - mass[upper])
    step = pooled_shift(u, v)
    print("Active", (u.sum(1) + v.sum(1) > 0).sum().item(), "Pooled shift", (step != 0).sum().item())
    for name, sa, sb in (
        ("pooled", step, -step),
        ("lower", u[:, 1], v[:, 1]),
        ("upper", -u[:, 0], -v[:, 0]),
    ):
        out = np.column_stack(
            [scorer(signal[ix] + change[:, None] * direction).numpy() for ix, change in ((a, sa), (b, sb))]
        )
        diff = out[:, 0] - out[:, 1]
        print(
            name,
            out[i].tolist(),
            "gap",
            float(diff[i]),
            "assignment flips",
            int(((diff > 0) != (full[:, 0] > full[:, 1])).sum()),
            "direction flips",
            int(((full > 0) != (out > 0)).sum()),
            "both",
            int(((out[:, 0] > 0) & (out[:, 1] < 0)).sum()),
        )
    raw_neighborhood(owner_ids)


@torch.no_grad()
def run(*, boundary=False):
    plan = lab.panel_nested.Plan()
    model, _ = lab.checkpoint(plan)
    basis = lab.basis(model)
    data, _, family = lab.data.receiver(plan)
    left, right, tan = weight_pairs.load(data)
    left, right = left[tan >= 0.65], right[tan >= 0.65]
    owners, ix = np.unique(np.stack((left, right)), return_inverse=True)
    a, b = ix.reshape(2, -1)
    scans, _ = lab.exchange.measurements(data.spectra.owners)
    matched = (scans.exact[left] >= 0) & (scans.exact[left] == scans.exact[right])
    require((len(owners), len(left), int(matched.sum())) == (823, 441, 175), "changed population")
    x = lab.sparse(data.spectra)[owners]
    mass = model.mass.numpy()
    signal = torch.from_numpy(x @ mass)
    d = lab.drawings(model, data.bits[owners])
    dual = d.dual[a] - d.dual[b]
    latent = d.latent[a] - d.latent[b]

    def evaluate(t):
        return score(model, basis, t, dual, latent)

    if boundary:
        sx, sy = evaluate(signal[a]).double().numpy(), evaluate(signal[b]).double().numpy()
    else:
        common = torch.from_numpy(common_change(x[a], x[b]) @ mass)
        sx, sy, shared = (v.double().numpy() for v in attribution(evaluate, signal[a], signal[b], common))
    full = np.column_stack((sx, sy))
    e, h = lab.split(full)
    require((e > 0).sum() == 319 and (e > abs(h)).sum() == 115, "unexpected catalogue score")
    i = stem_scale.example_index(full, matched)
    require(i == 213 and np.allclose(full[i], [-1.61512526, -1.99719043], atol=1e-5), "changed example")

    if boundary:
        boundary_read(evaluate, signal, x, mass, a, b, full, i, data.spectra.owners[[left[i], right[i]]])
        return
    group = np.column_stack((family[left], family[right]))
    for name, use in (("close", np.ones(len(a), bool)), ("matched", matched)):
        print(name, summarize(group[use], sx[use], sy[use], shared[use]))

    def example(t):
        return score(model, basis, t, dual[i], latent[i])

    first, second = x[a[i]], x[b[i]]
    ids, values = integrated(example, first, second, mass)
    err = float(values.sum(dtype=np.float64) - (sx[i] - sy[i]))
    require(abs(err) < 1.0e-4, "gradient completeness check failed")
    actual = first[:, ids].toarray()[0]
    other = second[:, ids].toarray()[0]
    channel = np.searchsorted(lab.features.BASE[1:], ids, side="right")
    print(
        "Example",
        dict(
            sum=float(values.sum()),
            error=err,
            shared_order_average=shared[i],
            shared_integral=float(values[(actual * other) > 0].sum()),
            by_channel=np.bincount(channel, weights=values, minlength=8).tolist(),
        ),
    )
    for j in np.argsort(-abs(values), kind="stable")[:10]:
        print(
            int(ids[j]),
            int(channel[j]),
            int(ids[j] - lab.features.BASE[channel[j]]),
            float(actual[j]),
            float(other[j]),
            float(values[j]),
        )


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boundary", action="store_true", help="Inspect adjacent bins on the worked example")
    args = parser.parse_args()
    with usage.Scope() as scope:
        run(boundary=args.boundary)
    print(usage.process(), scope.report())
