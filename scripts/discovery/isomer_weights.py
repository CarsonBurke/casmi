"""Read the 38057 catalogue matrices and decompose same-formula score differences.

Every row is a measured TRAIN drawing. The candidate and spectrum axes are
separate until after the checkpoint and the independent reference are locked.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.sparse import csr_matrix
from torch.nn import functional as F

from casmi import usage
from scripts.discovery import fit_projection, panel_ancestry, panel_nested, panel_spectra, weight_pairs
from scripts.discovery import isomer_exchange as exchange
from scripts.discovery import isomer_fit as fit
from scripts.discovery import isomer_grade_issue as original
from scripts.discovery import refit_model_data as data
from scripts.discovery import refit_spectra_features as features
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_isomer_weights_20261211")
FIT = "562a17e0bb62d6205f2d82cabbc74d66d275b031cde732ae318f74182cf40b9b"
ROSTER = "75c64b8cff258f817280d000e157cab4006b021da86266bc83bb4261308f8323"
BATCH = 2048


def checkpoint(plan):
    root = fit.ROOT / "fit"
    record = exchange.prior.entry(root / "fit.json", FIT)
    declaration = fit.declaration(root)
    parent = panel_ancestry.Parent(**record["parent"])
    require(
        plan.sha256 == data.PLAN
        and record["contract"] == fit.contract()
        and record["trainer"] == data.digest(fit.__file__)
        and record["pin"] == plan.plan_sha256(data.TEACHER, **declaration)
        and tuple(record["teacher"]) == data.TEACHER
        and record["binding"]["pairs"] == data.sha(plan.fit_rows(data.TEACHER))
        and record["allow_promotion"] is False
        and Path(parent.artifact) == declaration["output"]
        and Path(parent.receipt) == declaration["receipt"],
        "changed 38057 inputs",
    )
    digest = panel_ancestry.verify({"inverse": parent}, **panel_spectra.observed_sources())["inverse"]
    require(record["weights"] == digest, "checkpoint changed")
    scorer = original.models_from_bytes(Path(parent.artifact).read_bytes(), digest, "cpu")["catalogue"]
    require(scorer.policy == "catalogue" and scorer.log_odds.bias is None, "different scoring function")
    return scorer, record


def energy(matrix):
    """Participation ratio of squared singular values and leading energy shares."""
    require(matrix.ndim == 2, "expected matrix")
    x = matrix if matrix.shape[0] >= matrix.shape[1] else matrix.T
    g = (x.T @ x).double()
    eigen = torch.linalg.eigvalsh(g).clamp_min(0).flip(0)
    scale = eigen.sum()
    require(scale > 0, "empty channel")
    w = eigen / scale
    return dict(
        shape=list(matrix.shape),
        frobenius=float(scale.sqrt()),
        rank=float(w.square().sum().reciprocal()),
        top1=float(w[0]),
        top4=float(w[:4].sum()),
        top32=float(w[:32].sum()),
    )


def weight_report(model):
    matrices, vectors = {}, {}
    for name, tensor in model.named_parameters():
        if tensor.ndim == 2:
            matrices[name] = energy(tensor)
        else:
            vectors[name] = dict(norm=float(tensor.norm()), rms=float(tensor.square().mean().sqrt()))
    explicit = model.log_odds.weight
    linear = model.structure[0].weight.T @ model.query.weight
    alignment = F.cosine_similarity(explicit.ravel(), linear.ravel(), dim=0)
    channels = {}
    for label, a, b in zip(
        ("fine", "loss", "nominal", "nominal_loss", "precursor", "isotopes", "polarity", "context"),
        features.BASE[:-1],
        features.BASE[1:],
        strict=True,
    ):
        row = model.mass[a:b].norm(dim=1)
        channels[label] = dict(
            rows=len(row),
            median=float(row.median()),
            p95=float(torch.quantile(row, 0.95)),
            max=float(row.max()),
        )
    return dict(
        matrices=matrices,
        vectors=vectors,
        linear_alignment=float(alignment),
        channels=channels,
        prior_p10_p50_p90=torch.quantile(model.prior.sigmoid(), torch.tensor([0.1, 0.5, 0.9])).tolist(),
    )


def sparse(spectra):
    """Match the BF16 input staging of the archived issuer, prior to its FP32 product."""
    val = torch.tensor(spectra.values).bfloat16().float().numpy()
    return csr_matrix((val, spectra.indices, spectra.indptr), shape=(len(spectra.owners), spectra.width))


def project(x, matrix):
    """Do not scatter 640 occupied coordinates to 65,536 columns."""
    out = np.empty((x.shape[0], matrix.shape[1]), np.float32)
    n = min(x.shape[0], BATCH * 2)
    t = perf_counter()
    out[:n] = x[:n] @ matrix
    head = perf_counter() - t
    for i in range(n, len(out), BATCH * 2):
        out[i : i + BATCH * 2] = x[i : i + BATCH * 2] @ matrix
    timing = dict(first_rows=n, first_seconds=head, seconds=perf_counter() - t, nnz=int(x.nnz))
    return torch.from_numpy(out), timing


@dataclass(frozen=True)
class Query:
    hidden: torch.Tensor
    dual: torch.Tensor
    explicit: torch.Tensor
    latent: torch.Tensor
    unbiased: torch.Tensor


def basis(model):
    # If L = U S V', h V S has the same norm and pair cosine as h L'.
    readout = model.log_odds.weight.double()
    w, v = torch.linalg.eigh(readout.T @ readout)
    return (v * w.clamp_min(0).sqrt()).float()


def query(model, signal, transform):
    h = model.encoder(signal)
    code = h @ transform
    dual = h * (40 / code.norm(dim=1, keepdim=True).clamp_min(1e-12))
    latent = model.query(h)
    return Query(
        h, dual, F.normalize(code), 24 * F.normalize(latent), 24 * F.normalize(latent - model.query.bias)
    )


def reference(model, transform, inputs):
    x = sparse(inputs.spectra)
    signal, timing = project(x, model.mass.numpy())
    # The fitting mean is taken after per-query normalization.
    values = []
    for chunk in signal.split(BATCH):
        q = query(model, chunk, transform)
        values.append(torch.stack((q.dual, q.latent)).double().sum(dim=1))
    bit, latent = torch.stack(values).sum(dim=0) / len(signal)
    detail = dict(
        n=len(signal),
        timings=timing,
        hashes=[data.sha(t.numpy()) for t in (bit, latent)],
        explicit_shared_energy=float((bit @ transform.double()).square().sum() / 40**2),
        latent_shared_energy=float(latent.square().sum() / 24**2),
    )
    return bit.numpy(), latent.numpy(), detail


@dataclass(frozen=True)
class Drawing:
    dual: torch.Tensor
    latent: torch.Tensor
    linear: torch.Tensor
    stem: torch.Tensor
    residual: torch.Tensor
    bias: torch.Tensor
    bypass: torch.Tensor
    count: torch.Tensor
    average_odds: torch.Tensor


def drawing(model, bits):
    count = bits.sum(dim=1)
    require((count > 0).all(), "empty drawing")
    dual = F.normalize(bits) @ model.log_odds.weight
    first, ln, residual, last = model.structure
    linear = first(bits)
    stem = ln(linear)
    before = residual(stem)
    after = last(before)
    scale = (before.var(dim=1, correction=0, keepdim=True) + last.eps).rsqrt()
    length = after.norm(dim=1, keepdim=True).clamp_min(1e-12)

    def contribution(x):
        return (x - x.mean(1, keepdim=True)) * last.weight * scale / length

    return Drawing(
        dual,
        F.normalize(after),
        linear,
        contribution(stem),
        contribution(before - stem),
        last.bias / length,
        F.normalize(last(stem)),
        count,
        (bits @ model.prior) / count,
    )


def drawings(model, packed):
    blocks = []
    for lo in range(0, len(packed), BATCH):
        x = torch.from_numpy(np.unpackbits(packed[lo : lo + BATCH], axis=1)).float()
        blocks.append(drawing(model, x))
    result = Drawing(
        **{name: torch.cat([getattr(block, name) for block in blocks]) for name in Drawing.__annotations__}
    )
    require(
        torch.allclose(result.latent, result.stem + result.residual + result.bias, atol=2e-6, rtol=0),
        "failed layer decomposition",
    )
    return result


def dot(a, b):
    return np.einsum("ij,ij->i", a, b, dtype=np.float64)


def pair_scores(q, d, a, b):
    """Each column compares drawing A to B, on observations A then B."""
    result = np.empty((len(a), 2))
    for lo in range(0, len(a), BATCH):
        i = slice(lo, lo + BATCH)
        delta = d[a[i]] - d[b[i]]
        result[i, 0] = dot(q[a[i]], delta)
        result[i, 1] = dot(q[b[i]], delta)
    return result


def branch(q, d, a, b):
    bit = pair_scores(q.dual.numpy(), d.dual.numpy(), a, b)
    learned = pair_scores(q.latent.numpy(), d.latent.numpy(), a, b)
    return bit, learned


def constant(qb, ql, d, a, b):
    result = (d.dual.numpy() @ qb) + (d.latent.numpy() @ ql)
    return (result[a] - result[b])[:, None]


def parity(model, x, bits, left, right, expected):
    """Native dense query and 9,472-coordinate candidate forward on the closest set."""
    keys, pair = np.unique(np.stack((left, right)), return_inverse=True)
    i, j = pair.reshape(2, -1)
    qs, cs = [], []
    for ids in np.array_split(keys, max(1, (len(keys) + 127) // 128)):
        select = x[ids]
        width = int(np.diff(select.indptr).max())
        offsets = torch.tensor(select.indptr[:-1, None], dtype=torch.int64)
        lengths = torch.tensor(np.diff(select.indptr)[:, None], dtype=torch.int64)
        pos = torch.arange(width)[None]
        pick = (offsets + pos).masked_fill(pos >= lengths, 0)
        ix = torch.tensor(select.indices, dtype=torch.int64)[pick].masked_fill(
            pos >= lengths, select.shape[1]
        )
        val = torch.tensor(select.data)[pick].masked_fill(pos >= lengths, 0)
        qs.append(model.spectrum(ix, val, kernel="dense")[0])
        cs.append(model.candidate(torch.from_numpy(np.unpackbits(bits[ids], axis=1)).float()))
    q, c = torch.cat(qs).numpy(), torch.cat(cs).numpy()
    native = pair_scores(q, c, i, j)
    error = np.abs(native - expected)
    require(error.max() < 1e-3, "compressed scoring drift")
    return dict(
        owners=len(keys),
        pairs=len(i),
        max_margin_error=float(error.max()),
        rms_margin_error=float(np.sqrt(np.mean(error**2))),
        directional_flips=int(((expected > 0) != (native > 0)).sum()),
        assignment_flips=int(((np.diff(expected, axis=1) > 0) != (np.diff(native, axis=1) > 0)).sum()),
    )


def directions(x, signal, q, d, bits, a, b):
    arrays = dict(
        projected=signal,
        hidden=q.hidden,
        query_explicit=q.explicit,
        query_latent=q.latent,
        structure_linear=d.linear,
        structure_final=d.latent,
    )
    dims = {k: np.empty(len(a)) for k in (*arrays, "raw", "raw_bits")}
    rows = {k: F.normalize(v).numpy() for k, v in arrays.items()}
    row_norm = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
    count = d.count.numpy()
    for lo in range(0, len(a), BATCH):
        sl = slice(lo, lo + BATCH)
        i, j = a[sl], b[sl]
        for k, r in rows.items():
            dims[k][sl] = dot(r[i], r[j])
        raw = np.asarray(x[i].multiply(x[j]).sum(axis=1)).ravel()
        dims["raw"][sl] = raw / (row_norm[i] * row_norm[j])
        n = np.bitwise_count(bits[i] & bits[j]).sum(axis=1, dtype=np.int32)
        dims["raw_bits"][sl] = n / np.sqrt(count[i] * count[j])
    return dims


def decomposition(q, d, a, b, masked, metadata, zero, means):
    bit, learned = branch(q, d, a, b)
    baseline = bit + learned
    offset = constant(means[0], means[1], d, a, b)
    empty = constant(zero.dual[0].numpy(), zero.latent[0].numpy(), d, a, b)
    meta = sum(branch(metadata, d, a, b))
    bypass = pair_scores(q.latent.numpy(), d.bypass.numpy(), a, b)
    stem = pair_scores(q.latent.numpy(), d.stem.numpy(), a, b)
    residual = pair_scores(q.latent.numpy(), d.residual.numpy(), a, b)
    final_bias = pair_scores(q.latent.numpy(), d.bias.numpy(), a, b)
    require(np.allclose(learned, stem + residual + final_bias, atol=2e-5, rtol=0), "nonadditive margins")
    density = d.count.numpy()
    unnormalized = d.dual.numpy() * np.sqrt(density[:, None])
    equal = (
        pair_scores(q.dual.numpy(), unnormalized, a, b) / np.sqrt(0.5 * (density[a] + density[b]))[:, None]
    )
    changes = dict(
        full=baseline,
        fit_center=baseline - offset,
        empty_center=baseline - empty,
        protocol_center=baseline - meta.mean(axis=1, keepdims=True),
        explicit=bit,
        learned=learned,
        bypass=bit + bypass,
        unbiased=bit + pair_scores(q.unbiased.numpy(), d.latent.numpy(), a, b),
        peaks=sum(branch(masked, d, a, b)),
        protocol=meta,
        equal_density=equal + learned,
    )
    for label in ("fit_center", "empty_center", "protocol_center"):
        require(
            np.allclose(np.diff(baseline, axis=1), np.diff(changes[label], axis=1), atol=1e-10, rtol=0),
            "candidate shift changed exchange",
        )
    parts = dict(
        explicit=bit,
        learned=learned,
        stem=stem,
        residual=residual,
        final_bias=final_bias,
        fit_shift=offset.repeat(2, axis=1),
        bypass_learned=bypass,
    )
    counts = d.count.numpy()
    odds = d.average_odds.numpy()
    labels = dict(active_bits=counts[a] - counts[b], mean_bit_logit=odds[a] - odds[b])
    return changes, parts, labels


def rms(value):
    return float(np.sqrt(np.mean(value**2)))


def split(m):
    return (m[:, 0] - m[:, 1]) / 2, m.mean(axis=1)


def report(group, family, use, changes, parts, labels, angles):
    if not use.any():
        return dict(pairs=0)
    comp = exchange.component_labels(family[use])
    counts = np.bincount(comp)
    effective = len(comp) ** 2 / float(counts @ counts)
    result = dict(
        pairs=len(comp),
        families=int(len(np.unique(family[use]))),
        formulas=int(len(np.unique(group[use]))),
        components=len(counts),
        effective=effective,
    )
    e, h = split(changes["full"][use])
    baseline = e > np.abs(h)
    same = np.abs(h) > np.abs(e)
    variants = {}
    deltas = {}
    for name, values in changes.items():
        ex, intercept = split(values[use])
        both = ex > np.abs(intercept)
        accuracy = (ex > 0) + 0.5 * (ex == 0)
        changed = both.astype(float) - baseline
        variants[name] = dict(
            assigned=float(accuracy.mean()),
            both=float(both.mean()),
            both_count=int(both.sum()),
            same=int((np.abs(intercept) > np.abs(ex)).sum()),
            positive_same=int(((np.abs(intercept) > np.abs(ex)) & (ex > 0)).sum()),
            directional=float(np.mean((ex + intercept > 0).astype(float) + (ex - intercept > 0)) / 2),
            gained=int((changed > 0).sum()),
            lost=int((changed < 0).sum()),
            exchange_rms=rms(ex),
            intercept_rms=rms(intercept),
            removed_intercept_power=float(1 - (intercept @ intercept) / (h @ h)) if h @ h > 0 else None,
        )
        if name == "full":
            deltas["assigned"] = accuracy
            deltas["both"] = both.astype(float)
        else:
            deltas[name + "_both_delta"] = changed
            if not name.endswith("_center"):
                deltas[name + "_assignment_delta"] = accuracy - deltas["assigned"]
    result["scores"] = variants
    if effective >= 20:
        bands = exchange.judge.bootstrap(comp, np.column_stack(list(deltas.values())))
        result["bootstrap95"] = dict(zip(deltas, bands.tolist(), strict=True))
    result["contributions"] = {}
    for name, values in parts.items():
        ex, intercept = split(values[use])
        result["contributions"][name] = dict(
            exchange_rms=rms(ex),
            intercept_rms=rms(intercept),
            intercept_projection=float(intercept @ h / (h @ h)) if h @ h > 0 else None,
            exchange_projection=float(ex @ e / (e @ e)) if e @ e > 0 else None,
            same_sign=int(((intercept * h > 0) & same).sum()),
        )
    result["preference"] = {}
    for name, values in labels.items():
        active = (values[use] != 0) & same
        result["preference"][name] = dict(
            nonzero=int(active.sum()), agrees=int((active & (h * values[use] > 0)).sum())
        )
    result["cosine_p10_p50_p90"] = {
        k: np.quantile(v[use], [0.1, 0.5, 0.9]).tolist() for k, v in angles.items()
    }
    return result


def receiver(model, transform, inputs, family, means):
    require(weight_pairs.PIN == ROSTER, "wrong pair release")
    a, b, tan = weight_pairs.load(inputs)
    acquisition, meta = exchange.measurements(inputs.spectra.owners)
    matched = (acquisition.exact[a] >= 0) & (acquisition.exact[a] == acquisition.exact[b])
    x = sparse(inputs.spectra)
    mass = model.mass.numpy()
    signal, profile = project(x, mass)
    q = query(model, signal, transform)
    # Only neutral precursor mass plus adduct and energy channels. No source ID.
    rows = np.arange(x.shape[1])
    base = features.BASE
    keep = ((rows >= base[4]) & (rows < base[5])) | (rows >= base[7])
    context = torch.from_numpy(x[:, keep] @ mass[keep])
    zero = query(model, torch.zeros_like(signal[:1]), transform)
    metadata = query(model, context, transform)
    masked = query(model, signal - context, transform)
    d = drawings(model, inputs.bits)
    changes, parts, labels = decomposition(q, d, a, b, masked, metadata, zero, means)
    close = tan >= 0.65
    check = parity(model, x, inputs.bits, a[close], b[close], changes["full"][close])
    angles = directions(x, signal, q, d, inputs.bits, a, b)
    families = np.column_stack((family[a], family[b]))
    cells = {
        name: report(inputs.groups[a], families, use, changes, parts, labels, angles)
        for name, use in dict(
            all=tan >= 0, close=close, matched=close & matched, very_close=tan >= 0.80
        ).items()
    }
    activations = {}
    for label, v in dict(
        projected=signal,
        hidden=q.hidden,
        explicit=q.explicit,
        latent=q.latent,
        structure_linear=d.linear,
        structure_final=d.latent,
    ).items():
        mean = v.mean(0)
        activations[label] = dict(
            shared_energy=float(mean.square().sum() / v.square().sum(1).mean()), centered=energy(v - mean)
        )
    return dict(
        physical=meta,
        binding=inputs.binding,
        cells=cells,
        activations=activations,
        projection=profile,
        parity=check,
    )


@torch.inference_mode()
def run():
    start = perf_counter()
    plan = panel_nested.Plan()
    model, record = checkpoint(plan)
    weights = weight_report(model)
    transform = basis(model)
    train = fit_projection.load()
    require(train.binding == record["binding"] and train.binding["n"] == 70902, "changed reference owners")
    bit, latent, ref = reference(model, transform, train)
    del train
    locked = perf_counter() - start
    print("FIT projection", ref["timings"], flush=True)
    inputs, _, family = data.receiver(plan)
    require(inputs.binding["n"] == 18038, "changed receiver population")
    observed = receiver(model, transform, inputs, family, (bit, latent))
    return dict(
        assay=observed,
        fit_mean=ref,
        weights=weights,
        fit=FIT,
        checkpoint=record["weights"],
        fit_projection=fit_projection.RECEIPT_SHA,
        pairs=ROSTER,
        code=data.digest(__file__),
        producer=data.digest(original.__file__),
        observations=data.digest(features.__file__),
        fit_seconds=locked,
        seconds=perf_counter() - start,
        allow_promotion=False,
    )


def main():
    require(not ROOT.exists() and not ROOT.is_symlink(), "already measured")
    torch.set_float32_matmul_precision("highest")
    with usage.Scope() as scope:
        result = run()
    result.update(process=usage.process(), scope=scope.report())
    raw = (json.dumps(result, allow_nan=False, indent=2) + "\n").encode()
    ROOT.mkdir()
    path = ROOT / "report.json"
    with path.open("xb") as f:
        f.write(raw)
    print("Measured", data.digest(path), result["process"], result["assay"]["parity"])


if __name__ == "__main__":
    main()
