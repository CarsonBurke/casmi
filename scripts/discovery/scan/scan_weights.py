"""Frozen-weight and activation tests of the scan projection after 38138."""

from __future__ import annotations

import json

import torch

from casmi import usage
from casmi.inverse import scan_pair
from scripts.discovery import panel_nested, scan_fit, scan_grade_issue, weight_pairs
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

FIT = "ad2f78fdd5c951f128f6aff9a187bcbded918095f9bdf93842ff4d4e9ba937e8"
ROOT = weight_pairs.ROOT


def profile(matrix):
    """Participation ratio of the eigenvalues of W Wᵀ."""
    w = matrix.detach().double()
    power = torch.linalg.eigvalsh(w @ w.T).clamp_min(0)
    return {
        "participation": float(power.sum().square() / power.square().sum()),
        "first_share": float(power[-1] / power.sum()),
        "frobenius": float(w.norm()),
        "sha": data.sha(matrix.detach().numpy()),
    }


def geometry(model):
    w = model.pair.weight.detach()
    scale = model.mix[0].weight.detach()
    m = model.mix[1].weight.detach()
    norms = w.norm(dim=0)
    return dict(
        pair=profile(w),
        mix=profile(m),
        gain=float(model.gain.detach()),
        median_fragment=float(norms[:1024].median()),
        median_loss=float(norms[1024:].median()),
        layer_scale=[float(scale.min()), float(scale.median()), float(scale.max())],
        layer_bias_rms=float(model.mix[0].bias.detach().square().mean().sqrt()),
    )


def static(models):
    torch.manual_seed(37883)
    init = scan_pair.ScanPair("paired").eval().requires_grad_(False)
    result = {"initial": geometry(init)}
    for name, model in models.items():
        w = model.pair.weight
        delta = w - init.pair.weight
        power = delta.square().sum(dim=0)
        low = power[:1024].sum()
        rel = power.reshape(2, -1)[:, 601:].sum() / power.sum()
        result[name] = {
            **geometry(model),
            "movement": profile(delta),
            "movement_above_600": float(rel),
            "movement_fragment": float(low / power.sum()),
            "ranked_fragment": power[:1024].topk(10).indices.tolist(),
            "ranked_loss": power[1024:].topk(10).indices.tolist(),
            "movement_mix": profile(model.mix[1].weight - init.mix[1].weight),
        }

    def corr(x, y):
        return float(torch.nn.functional.cosine_similarity(x.flatten(), y.flatten(), dim=0))

    a, b = models.values()
    result["aligned_update_cosine"] = {
        key: corr(a.state_dict()[key] - v, b.state_dict()[key] - v)
        for key, v in init.state_dict().items()
        if key in ("pair.weight", "mix.1.weight", "log_odds.weight", "structure.0.weight", "query.weight")
    }
    return result


def publish(name, result):
    with (ROOT / f"{name}.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)


def read_weights():
    with usage.Scope() as scope:
        path = scan_fit.ROOT / "fit"
        require(data.digest(path / "fit.json") == FIT, "unexpected producer")
        doc = json.loads((path / "fit.json").read_text())
        models = scan_grade_issue.load_models(
            (path / "weights.pt").read_bytes(), doc["weights"], "cpu", factory=scan_pair.ScanPair
        )
        result = dict(weights=doc["weights"], fit=FIT, geometry=static(models))
        del models
        inputs, _, _ = data.receiver(panel_nested.Plan())
        weight_pairs.publish(inputs)
    result.update(scope=scope.report(), usage=usage.process(), signature=data.digest(weight_pairs.PATH))
    publish("static", result)
    print("Weight read", result["usage"])


if __name__ == "__main__":
    read_weights()
