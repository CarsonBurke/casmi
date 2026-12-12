"""CPU diagnostic run inside a staged response reader package, after inventory verification."""

from __future__ import annotations

import json
import math
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch


def require(condition, why):
    if not condition:
        raise ValueError(why)


def forward_check(checkpoint, config):
    """Check the precise FoldA used in the physical projection before loading its weights."""
    exclusion = config["oof_exclusion"]
    require(json.loads(json.dumps(checkpoint["config"])) == config, "Forward config differs from checkpoint")
    require(checkpoint["step"] == config["fixed_steps"] > 0 and not config.get("init_ckpt"), "Forward step")
    require(
        exclusion["split_mode"] == "skeleton_disjoint_v1"
        and exclusion["excluded_folds"] == [0, 1]
        and exclusion["n_skeleton_folds"] == 4
        and exclusion["kept_vs_excluded_ik14_overlap"] == exclusion["kept_vs_excluded_skel_overlap"] == 0,
        "Forward FoldA exclusion or overlap",
    )


def load_forward(root):
    from casmi.forward.physics_v5 import ForwardPhysicsV5, PhysicsV5Config

    config = json.loads((root / "config.json").read_bytes())
    ckpt = torch.load(root / "forward.pt", weights_only=True, map_location="cpu")
    forward_check(ckpt, config)
    options = dict(config["model"])
    options["adducts"] = tuple(
        options.get("adducts") or (config["adducts"] if options.get("use_isotope_envelope") else ())
    )
    model = ForwardPhysicsV5(
        PhysicsV5Config(**{f.name: options[f.name] for f in fields(PhysicsV5Config) if f.name in options})
    )
    weights = ckpt["weights"]
    state = {k.removeprefix("_orig_mod."): v for k, v in weights.items()}
    require(len(state) == len(weights), "Forward parameter name collision")
    model.load_state_dict(state, strict=True)
    require(all(torch.isfinite(p).all() for p in model.parameters()), "nonfinite Forward parameters")
    return {"step": ckpt["step"], "tensors": len(state), "excluded_folds": [0, 1], "n_skeleton_folds": 4}


WIDTHS = {"paths": 78, "physics": 16, "edit": 32}
ARMS = {
    "full": list(WIDTHS),
    "no_intensity": list(WIDTHS),
    "independent": list(WIDTHS),
    "paths": ["paths"],
    "no_edit": ["paths", "physics"],
    "physics": ["physics"],
}


def projected():
    """A fixed acquisition with shared, exclusive and absent evidence plus a shorter scan."""
    off = np.array([0, 3, 4], dtype=np.int64)
    g = np.array([[[-1, -2, 0, 0], [-3, -4, 0, 0]], [[-6, -5, 0, 0], [-5, -4, 0, 0]]], dtype=np.float32)
    obs = np.zeros((4, 2, 16), dtype=np.float32)
    p = obs[:, :, 4]
    p[:] = [[0.08, 0.23], [0.12, 0], [0, 0], [0.25, 0.44]]
    obs[:, :, 0], obs[:, :, 6], obs[:, :, 7] = p > 0, p == 0, 0.5
    np.log(p, out=obs[:, :, 5], where=p > 0)
    obs[:, :, 14:] = np.repeat(g[:, :, 1::-1], np.diff(off), axis=0)
    query = torch.arange(32, dtype=torch.float32).reshape(4, 8) / 32
    blocks = {k: torch.linspace(-0.1, 0.1, 8 * width).reshape(4, 2, width) for k, width in WIDTHS.items()}
    blocks["physics"] = torch.from_numpy(obs)
    return off, g, query, blocks


def normalized(blocks, moments):
    require(list(moments) == list(WIDTHS), "missing or reordered feature blocks")
    out = {}
    for name, width in WIDTHS.items():
        mean, scale = moments[name]
        require(
            mean.shape == scale.shape == (width,)
            and torch.isfinite(mean).all()
            and torch.isfinite(scale).all()
            and (scale > 0).all(),
            f"{name} normalization",
        )
        out[name] = torch.asinh((torch.asinh(blocks[name]) - mean) / scale)
    return out


def reader_inputs(off, query, blocks):
    indices = torch.from_numpy(off[:-1, None]) + torch.arange(48)
    valid = indices < torch.from_numpy(off[1:, None])
    indices.masked_fill_(~valid, 0)
    return torch.cat(blocks, dim=-1)[indices], query[indices], valid


def check_margins(scores, swapped):
    require(scores.keys() == swapped.keys(), "missing reversed scorer")
    for name, margin in scores.items():
        require(
            margin.shape == (2,)
            and np.isfinite(margin).all()
            and np.any(margin != 0)
            and np.allclose(margin, -swapped[name], rtol=1e-6, atol=1e-6),
            f"{name} invalid or non-antisymmetric margins",
        )


@torch.inference_mode()
def probe(root):
    from casmi.v34.physical_grid import PhysicalGrid, PhysicalResponse
    from issue_physical import GLOBAL, OBS, PhysicalIssuer
    from scripts.v33.physical_grid import score_unique

    from casmi.v34.response import ResponseReader

    def read(name):
        return json.loads((root / name).read_bytes())

    fit, physics = read("fit.json"), read("physics.json")
    require(
        physics["obs_channels"] == list(OBS) and physics["global_channels"] == list(GLOBAL), "physical axes"
    )
    require(physics["candidate_order"] == ["x", "y"], "graph order")
    require(fit["epochs"] == 10 and fit["arms"].keys() == ARMS.keys(), "incomplete reader training")
    physical = PhysicalIssuer.load(root / "conditional.json")
    off, g, query, blocks = projected()
    obs = blocks["physics"].numpy()
    scores = physical.score(obs, g, off)
    swapped = physical.score(obs[:, ::-1], g[:, ::-1], off)
    require(set(scores) == {"raw", "conditional", "shared"}, "physical controls")
    require(np.array_equal(scores["raw"], g[:, 0, 0] - g[:, 1, 0]), "X-minus-Y sign")
    ids = np.array([7, 3])
    rows = np.array([[90, 12], [55, 82]])
    grid = PhysicalGrid.from_pairs(ids, rows, off, obs, g)
    require(callable(score_unique), "unique Forward backend")
    for name, values in physical.score_grid(grid, ids, rows).items():
        require(np.array_equal(values, scores[name]), f"{name} changed with grid packing")
    norm = None
    for arm, channels in ARMS.items():
        state = torch.load(root / f"{arm}.pt", map_location="cpu", weights_only=True)
        require(state["channels"] == channels, f"{arm} channel ordering")
        require(state["layers"] == (0 if arm == "independent" else 2), f"{arm} layer contract")
        if norm is None:
            norm = state["normalization"]
            x = normalized(blocks, norm)
        else:
            current = state["normalization"]
            require(
                list(current) == list(norm)
                and all(torch.equal(a, b) for k in norm for a, b in zip(current[k], norm[k], strict=True)),
                f"{arm} normalization differs",
            )
        reader = ResponseReader(sum(WIDTHS[k] for k in channels), layers=state["layers"]).eval()
        reader.load_state_dict(state["model"], strict=True)
        schedule = fit["arms"][arm]
        require(
            schedule["parameters"] == sum(p.numel() for p in reader.parameters())
            and len(schedule["fit_loss"]) == fit["epochs"]
            and all(math.isfinite(v) for v in schedule["fit_loss"])
            and all(torch.isfinite(p).all() for p in reader.parameters()),
            f"{arm} invalid fit",
        )
        inputs, q, valid = reader_inputs(off, query, [x[k] for k in channels])
        scores[arm] = reader(inputs, q, valid).margin.numpy()
        swapped[arm] = reader(inputs.flip(2), q, valid).margin.numpy()
        if arm == "physics":
            live = PhysicalResponse(grid, reader, norm[arm], ids, off, query, amp_dtype=None, batch_size=2)
            restored = live.score(ids, rows).margin.numpy()
            require(np.allclose(restored, scores[arm], atol=1e-6, rtol=1e-6), "grid reader alignment")
    check_margins(scores, swapped)
    return {
        "scores": {k: v.tolist() for k, v in scores.items()},
        "forward": load_forward(root),
        "cpu_environment": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "python": sys.version.split()[0],
        },
    }


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    sys.path.insert(0, str(base))
    torch.set_num_threads(1)
    result = probe(base / "assets")
    for name, module in tuple(sys.modules.items()):
        if name.split(".")[0] in {"casmi", "scripts", "issue_physical"} and getattr(module, "__file__", ""):
            require(Path(module.__file__).resolve().is_relative_to(base), f"{name} imported outside package")
    print(json.dumps(result, allow_nan=False))
