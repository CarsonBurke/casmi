"""Apply the frozen V34 readers to unlabelled competitions between two candidate structures."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from casmi.usage import Scope, process
from casmi.v34.response import ResponseReader
from scripts.v34.fit_response import (
    ARMS,
    EDIT,
    MAX_PEAKS,
    OUTPUT,
    PHYSICS,
    ROOT,
    Evidence,
    digest,
    predict,
    read_projection,
    standardize,
)

MODEL = "f4040f1ba813abeaa82ed96d7c60a2093d41ae226789d8a7d9d9fefb3626af2f"
TRANSFER = "0165946e1283a3770082a9624e8d8c6cd6e5d8d7f836ed72787242e05850a6ff"
EDIT_TRANSFER = "c30f35514366346d308eea200fe666b5e0d14b6bf0eb5fb428c3c7193b1e0988"
PHYSICS_TRANSFER = "8e8652b29982bac24e0511f31ff5a4c8c1a9753d97771979dc1d526901708672"
DEST = ROOT / "v34_finals_20261211"


def validate_axes(meta, phys, edit):
    if (
        phys["response"] != TRANSFER
        or edit["parent"] != TRANSFER
        or phys["training"] != meta["physics_sha256"]
    ):
        raise ValueError("Model and transfer upstreams differ")
    for folder, expect, keys, descriptor in (
        (PHYSICS, "physics_sha256", ("obs_channels", "global_channels"), phys),
        (EDIT, "edit_sha256", ("names",), edit),
    ):
        path = folder / "receipt.json"
        if digest(path) != meta[expect]:
            raise ValueError("Training observation signature changed")
        saved = json.loads(path.read_bytes())
        if any(saved[k] != descriptor[k] for k in keys):
            raise ValueError("Candidate channel order changed")


def project(off, q, blocks, norm):
    if (
        len(q) != off[-1]
        or off[0]
        or q.shape[1] != 8
        or np.diff(off).min() < 0
        or np.diff(off).max() > MAX_PEAKS
    ):
        raise ValueError("Unexpected measurement offsets")
    widths = {"paths": 78, "physics": 16, "edit": 32}
    sections, features = {}, []
    start = 0
    for name, width in widths.items():
        b = blocks[name]
        if b.shape != (len(q), 2, width) or b.dtype != np.float32:
            raise ValueError("Invalid graph evidence")
        mean, scale = norm[name]
        features.append(standardize(torch.from_numpy(b).to(mean.device), mean, scale).bfloat16())
        sections[name] = (start, start + width)
        start += width
    z = torch.cat(features, dim=-1)
    if not torch.isfinite(z).all() or not np.isfinite(q).all():
        raise ValueError("Invalid observation values")
    return Evidence(
        torch.from_numpy(off).to(z.device), torch.from_numpy(q).to(z.device).bfloat16(), z, sections
    )


def issue():
    # Explicit filename allowlist. Never open any target, previous logit or grade.
    raw, _ = read_projection(ROOT / "v34_transfer_20261211", TRANSFER, ("q", "off", "x"))
    phys, pm = read_projection(ROOT / "v34_physics_transfer_20261211", PHYSICS_TRANSFER, ("obs", "global"))
    edit, em = read_projection(ROOT / "v34_edit_transfer_20261211", EDIT_TRANSFER, ("obs",))
    if digest(OUTPUT / "receipt.json") != MODEL:
        raise ValueError("Require sealed model packet")
    meta = json.loads((OUTPUT / "receipt.json").read_bytes())
    validate_axes(meta, pm, em)
    n = len(raw["off"]) - 1
    if n != 9212 or len(raw["q"]) != 355434 or pm["global_channels"][:2] != ["ll_fwd", "ll_obs"]:
        raise ValueError("Unexpected transfer panel")
    difference = phys["global"][:, 0, :2] - phys["global"][:, 1, :2]
    out = {"forward": difference[:, 0], "observed": difference[:, 1]}
    evidence = None
    ids = torch.arange(n, device="cuda")
    for arm in ARMS:
        file = OUTPUT / f"{arm}.pt"
        if digest(file) != meta["files"][file.name]:
            raise ValueError("Model parameters changed")
        checkpoint = torch.load(file, map_location="cuda", weights_only=True)
        if evidence is None:
            norm = checkpoint["normalization"]
            evidence = project(
                raw["off"], raw["q"], dict(paths=raw["x"], physics=phys["obs"], edit=edit["obs"]), norm
            )
        else:
            for key, vals in norm.items():
                if not all(
                    torch.equal(a, b) for a, b in zip(vals, checkpoint["normalization"][key], strict=True)
                ):
                    raise ValueError("Scale changed between arms")
        view = evidence.select(arm)
        if list(view.sections) != checkpoint["channels"]:
            raise ValueError("Inconsistent reader channel selection")
        reader = ResponseReader(view.features.shape[-1], layers=checkpoint["layers"]).cuda().eval()
        reader.load_state_dict(checkpoint["model"], strict=True)
        pred = predict(reader, view, ids)
        if not np.array_equal(pred, -predict(reader, view, ids.flip(0), flip=True)[::-1]):
            raise ValueError("Prediction changed with graph order")
        out[arm] = pred
    if not all(v.shape == (n,) and np.isfinite(v).all() for v in out.values()):
        raise ValueError("Missing comparisons")
    return out


def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    with Scope() as scope:
        out = issue()
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "sealed"
        stage.mkdir()
        np.savez(stage / "signed.npz", **out)
        receipt = dict(
            model=MODEL,
            transfer=TRANSFER,
            edit=EDIT_TRANSFER,
            physics=PHYSICS_TRANSFER,
            code=digest(Path(__file__)),
            predictions=digest(stage / "signed.npz"),
            usage=process(),
            scope=scope.report(),
            cuda_gib=torch.cuda.max_memory_allocated() / 2**30,
        )
        (stage / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        os.rename(stage, DEST)
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
