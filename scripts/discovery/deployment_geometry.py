"""Candidate contrast geometry under unrelated spectral directions. No score or answer outcomes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import hadamard
from scipy.sparse import csr_matrix
from torch.nn import functional as F

from casmi import chem, usage
from casmi.compile_cache import grant
from scripts.discovery import (
    branch_mass_contrast,
    deployment_inverse_labels,
    deployment_menu_score,
    deployment_targets,
    fit_projection,
    measurement_assignment,
    measurement_capacity,
    observed_runtime,
    rel_issue,
)
from scripts.discovery import deployment_inverse_restore as release
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_deployment_geometry_20261212")
TREATMENTS = ("structure", *release.ARMS)
AP = slice(6144, 8192)


def contrasts():
    truth = deployment_targets.load()
    bits = deployment_inverse_labels.load(branch_mass_contrast.FP, truth.owners)
    a, b = measurement_assignment.pairs(truth.formula, truth.component)
    close = measurement_capacity.chemistry(a, b, bits[:, :256].view(np.uint64))
    a, b = a[close], b[close]
    used = np.unique(np.r_[a, b])
    left, right = np.searchsorted(used, a), np.searchsorted(used, b)
    design = branch_mass_contrast.masks(branch_mass_contrast.inventory(truth), truth.formula)
    formula = truth.formula[a]
    require(np.array_equal(formula, truth.formula[b]), "cross-composition pair")
    free = formula[:, chem.ELEMENTS.index("N")] == 0
    ester = design["acyclic_long_ester"][a] & design["acyclic_long_ester"][b]
    aromatic = design["aromatic"][a] & design["aromatic"][b]
    masks = dict(
        n_free=free,
        n_free_ester=free & ester,
        n_free_other=free & ~ester,
        n_free_aromatic=free & aromatic,
        n_bearing=~free,
        n_bearing_ester=~free & ester,
        n_bearing_aromatic=~free & aromatic,
    )
    require(
        [int(x.sum()) for x in masks.values()] == [1485, 1303, 182, 45, 3620, 668, 1907],
        "40098 chemistry changed",
    )
    group = data.formula_ids(formula)
    return bits[used], left, right, masks, group, data.sha(np.stack((a, b)))


def unrelated():
    """Only observation fields are used. No labels, groups or structures are scored as matches."""
    x = fit_projection.load().spectra
    require(len(x.owners) == 70902, "wrong control source")
    idx = np.linspace(0, len(x.owners) - 1, 2046, dtype=int)
    all_rows = csr_matrix((x.values, x.indices, x.indptr), shape=(len(x.owners), x.width))
    probe = all_rows[idx]
    require(probe.has_canonical_format and np.isfinite(probe.data).all(), "bad sparse probe")
    return probe


def walsh(width):
    signs = hadamard(width, dtype=np.float32)[1:]
    return torch.from_numpy(np.vstack((signs, -signs)))


def project(x, layer):
    """Sparse first map. Subsequent nonlinear layers run through the original trained modules."""
    w = layer.weight.detach().numpy().T.copy()
    result = torch.from_numpy(x @ w)
    if layer.bias is not None:
        result += layer.bias
    return result


def readout(model, hidden):
    return (
        40 * F.normalize(model.log_odds(hidden), dim=1),
        24 * F.normalize(model.query(hidden), dim=1),
    )


def reference(model, observed):
    """Probe the trained terminal scale and bias, then fitted occupancy from unrelated FIT spectra."""
    basis = walsh(model.mass.shape[1])
    signal = torch.from_numpy(observed @ model.mass.detach().numpy())
    background = model.encoder(signal)
    return {
        "orthogonal": readout(model, model.encoder[-1](basis)),
        "unrelated": readout(model, background),
    }


def candidates(model, bits):
    explicit = csr_matrix(np.unpackbits(bits, axis=1).astype(np.float32))
    norm = np.sqrt(explicit.sum(axis=1).A1)
    require(np.all(norm > 0), "empty contrast")
    fixed = explicit.multiply((1 / norm)[:, None]).tocsr()
    hidden = project(explicit, model.structure[0])
    learned = F.normalize(model.structure[1:](hidden), dim=1)
    return fixed, learned


def spread(fixed, learned, qfixed, qlearned):
    """Centered response scales, including covariance between branches."""
    direct = torch.from_numpy(fixed @ qfixed.T.contiguous().numpy())
    predicted = learned @ qlearned.T
    direct -= direct.mean(dim=1, keepdim=True)
    predicted -= predicted.mean(dim=1, keepdim=True)
    n = direct.shape[1]
    scale = direct.square().mean(1).sqrt()
    inferred = predicted.square().mean(1).sqrt()
    cross = (direct * predicted).mean(1)
    corr = cross / (scale * inferred).clamp_min(1e-15)
    joint = (direct + predicted).norm(dim=1) / np.sqrt(n)
    require(torch.isfinite(joint).all().item(), "nonfinite score amplitude")
    return {
        key: value.numpy()
        for key, value in dict(explicit=scale, learned=inferred, correlation=corr, total=joint).items()
    }


def evaluate(model, packed, a, b, observed):
    probes = reference(model, observed)
    geometry = {}
    for stage in ("full", "no_ap"):
        x = packed
        if stage == "no_ap":
            x = packed.copy()
            x[:, AP.start // 8 : AP.stop // 8] = 0
        direct, coded = candidates(model, x)
        dense = torch.from_numpy(np.unpackbits(x[:16], axis=1).astype(np.float32))
        expected = model.candidate(dense)
        torch.testing.assert_close(torch.from_numpy(direct[:16].toarray()), expected[:, : direct.shape[1]])
        torch.testing.assert_close(coded[:16], expected[:, direct.shape[1] :], rtol=1e-4, atol=2e-6)
        fixed = direct[a] - direct[b]
        learned = coded[a] - coded[b]
        geometry[f"{stage}_explicit_distance"] = np.sqrt(fixed.multiply(fixed).sum(axis=1).A1)
        geometry[f"{stage}_latent_distance"] = learned.norm(dim=1).numpy()
        for name, (q1, q2) in probes.items():
            for k, v in spread(fixed, learned, q1, q2).items():
                geometry[f"{stage}_{name}_{k}"] = v
    return geometry


def aggregate(values, mask, group):
    _, roles = np.unique(group[mask], return_inverse=True)
    roles = roles.ravel()
    counts = np.bincount(roles)
    require(len(counts) > 0 and np.all(counts > 0), "empty stratum")
    summary = dict(
        pairs=int(mask.sum()), formulas=len(counts), maximum_share=float(counts.max() / counts.sum())
    )
    for metric, x in values.items():
        sample = x[mask]
        mean = np.bincount(roles, weights=sample) / counts
        summary[metric] = dict(
            quartiles=np.quantile(sample, [0.25, 0.5, 0.75]).tolist(),
            mean=float(sample.mean()),
            equal_formula_mean=float(mean.mean()),
        )
    return summary


@torch.inference_mode()
def study():
    signed = release.verify(release.PIN)
    receipt = deployment_menu_score.issue.read_receipt(
        observed_runtime.ROOT / "receipt.json", deployment_menu_score.RUNTIME
    )
    require(
        receipt["fit"] == rel_issue.STRUCTURE
        and receipt["issuer"] == data.digest(observed_runtime.__file__)
        and receipt["allow_promotion"] is False,
        "invalid baseline",
    )
    bits, a, b, masks, group, fingerprint = contrasts()
    observed = unrelated()
    results = {}
    for arm in TREATMENTS:
        if arm == "structure":
            path = observed_runtime.ROOT / "structure.pt"
            pin = receipt["weights"]
        else:
            path = release.ROOT / f"{arm}.pt"
            pin = signed["models"][arm]["weights"]
        model = observed_runtime.restore(path, pin, device="cpu")
        values = evaluate(model, bits, a, b, observed)
        results[arm] = {k: aggregate(values, take, group) for k, take in masks.items()}
        del model
        print(arm, flush=True)
    return dict(
        binding=dict(
            **deployment_menu_score.source.POLICY,
            training=release.PIN,
            baseline=deployment_menu_score.RUNTIME,
            targets=deployment_targets.SHA,
            bits=branch_mass_contrast.FP,
            pairs=fingerprint,
            background=fit_projection.RECEIPT_SHA,
            basis="signed nonconstant Walsh 1024",
            used=len(bits),
            code=data.digest(__file__),
            dependencies={
                m.__name__: data.digest(m.__file__)
                for m in (
                    branch_mass_contrast,
                    measurement_capacity,
                    measurement_assignment,
                    release,
                    observed_runtime,
                )
            },
        ),
        widths=results,
    )


if __name__ == "__main__":
    torch.set_num_threads(grant())
    with usage.Scope() as scope:
        report = study()
    report.update(process=usage.process(), scope=scope.report())
    ROOT.mkdir(exist_ok=True)
    with (ROOT / "summary.json").open("x") as out:
        out.write(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(data.digest(ROOT / "summary.json"), report["process"], report["scope"])
