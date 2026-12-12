"""Post-grade TRAIN read of learned and explicit candidate normalizations."""

from __future__ import annotations

import json

import numpy as np
import torch

from casmi import usage
from scripts.discovery import isomer_weights as lab
from scripts.discovery import panel_targets, weight_pairs
from scripts.discovery.refit_model_data import require

CHANNELS = ("radius2", "radius3", "atom_pair", "torsion")


def centered(x):
    return x - x.mean(-1, keepdim=True)


def inverse_sd(x, layer):
    return (x.var(dim=1, correction=0, keepdim=True) + layer.eps).rsqrt()


def margins(query, vectors, scale, a, b):
    """Equal coefficient on each drawing, using their symmetric mean scale."""
    return lab.pair_scores(query.numpy(), vectors.numpy(), a, b) * ((scale[a] + scale[b]) * 0.5).numpy()


def decompose(model, q, bits, a, b):
    """Factor both affine branches. Keep the realized residual and last bias fixed."""
    require(not model.training and model.policy == "catalogue", "expected frozen catalogue")
    require(len(model.channels) == len(CHANNELS), "unexpected fingerprint layout")
    d = lab.drawing(model, bits)
    explicit, learned = lab.branch(q, d, a, b)
    stem = lab.pair_scores(q.latent.numpy(), d.stem.numpy(), a, b)
    residual = lab.pair_scores(q.latent.numpy(), d.residual.numpy(), a, b)
    terminal = lab.pair_scores(q.latent.numpy(), d.bias.numpy(), a, b)
    first, ln, net, last = model.structure
    before = net(ln(d.linear))
    length = last(before).norm(dim=1, keepdim=True).clamp_min(1e-12)
    final_scale = inverse_sd(before, last) / length
    stem_scale = inverse_sd(d.linear, ln) * final_scale
    bit_scale = d.count[:, None].rsqrt()

    # Centering and learned gains are linear. Both additive offsets are constant
    # before candidate-dependent scaling, so they cancel under equal scales.
    def project(x):
        return centered(centered(x) * ln.weight) * last.weight

    offsets = project(first.bias) * stem_scale + centered(ln.bias) * last.weight * final_scale
    torch.testing.assert_close(
        project(d.linear - first.bias) * stem_scale + offsets, d.stem, rtol=2e-5, atol=2e-6
    )
    parts = {}
    explicit_shape = np.zeros_like(explicit)
    learned_shape = np.zeros_like(learned)
    start = 0
    for name, width in zip(CHANNELS, model.channels, strict=True):
        sl = slice(start, start + width)
        raw = bits[:, sl]
        e = margins(q.dual, raw @ model.log_odds.weight[sl], bit_scale, a, b)
        h = margins(q.latent, project(raw @ first.weight[:, sl].T), stem_scale, a, b)
        parts[name] = e + h
        explicit_shape += e
        learned_shape += h
        start += width
    # Signed difference between the exact original and the common-scale term.
    parts.update(
        learned_scale=stem - learned_shape,
        explicit_scale=explicit - explicit_shape,
        nonlinear=residual,
        terminal=terminal,
    )
    full = explicit + learned
    require(np.max(np.abs(full - sum(parts.values()))) < 1e-4, "incomplete decomposition")
    variants = dict(
        full=full,
        equal_stem=full - parts["learned_scale"],
        equal_both=full - parts["learned_scale"] - parts["explicit_scale"],
    )
    return variants, parts


def example_index(full, matched):
    exchange, intercept = lab.split(full)
    eligible = np.flatnonzero(matched & (exchange > 0) & (np.abs(intercept) > exchange))
    require(len(eligible) > 0, "no repeated winner with correct assignment")
    return eligible[np.argsort(np.abs(intercept[eligible]), kind="stable")[len(eligible) // 2]]


@torch.inference_mode()
def run():
    plan = lab.panel_nested.Plan()
    model, _ = lab.checkpoint(plan)
    inputs, _, family = lab.data.receiver(plan)
    left, right, tan = weight_pairs.load(inputs)
    close = tan >= 0.65
    left, right = left[close], right[close]
    unique, ix = np.unique(np.stack((left, right)), return_inverse=True)
    a, b = ix.reshape(2, -1)
    obs, _ = lab.exchange.measurements(inputs.spectra.owners)
    matched = (obs.exact[left] >= 0) & (obs.exact[left] == obs.exact[right])
    require((len(unique), len(a), int(matched.sum())) == (823, 441, 175), "changed support")
    x = lab.sparse(inputs.spectra)[unique]
    q = lab.query(model, torch.from_numpy(x @ model.mass.numpy()), lab.basis(model))
    bits = torch.from_numpy(np.unpackbits(inputs.bits[unique], axis=1)).float()
    variants, parts = decompose(model, q, bits, a, b)
    full = variants["full"]
    check = lab.parity(model, x, inputs.bits[unique], a, b, full)
    require(not check["directional_flips"] and not check["assignment_flips"], "native drift")
    print("Parity", check)
    groups = inputs.groups[left]
    families = np.column_stack((family[left], family[right]))
    for name, use, expected in (("close", np.ones(len(a), bool), 115), ("matched", matched, 47)):
        result = lab.report(groups, families, use, variants, parts, {}, {})
        require(result["scores"]["full"]["both_count"] == expected, "changed outcomes")
        print(name, json.dumps({k: result[k] for k in ("scores", "bootstrap95", "contributions")}))
    i = example_index(full, matched)
    labels = panel_targets.load()
    idx = labels.indices(inputs.spectra.owners[[left[i], right[i]]])
    require((labels.fold[idx] == 0).all(), "not receiving TRAIN labels")
    print(
        "Matched median",
        int(i),
        float(tan[close][i]),
        labels.smiles[idx].tolist(),
        {k: v[i].tolist() for k, v in {**variants, **parts}.items()},
    )


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    with usage.Scope() as scope:
        run()
    print(usage.process(), scope.report())
