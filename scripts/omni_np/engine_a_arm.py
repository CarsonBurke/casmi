"""Bind a fixed conserving intensity read to the unchanged terminal V4 tensors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from casmi import receipt
from casmi.checkpoint import save_atomic
from casmi.omni.model import OmniConfig
from scripts.omni_np.v5_diagnose import V4

SCALE = .5
PROOF = Path("data/tmp/omni_np_v4_20261125/frozen-backbone.json")


def bind(output: Path) -> dict:
    proof = json.loads(PROOF.read_text())
    source = receipt.file_digest(V4)
    if proof.get("checkpoint") != source or proof.get("steps") != 15528 or proof.get("neutral_domain") is not True:
        raise ValueError("the fixed bilateral read requires the signed terminal V4 model")
    saved = torch.load(V4, map_location="cpu", mmap=True, weights_only=True)
    cfg = saved["omni"]
    if saved.get("weights") != "ema" or saved.get("step") != 15528 or cfg.get("intensity_scale", 0):
        raise ValueError("the reader does not carry the original V4 likelihood and native R")
    if cfg.get("bilateral_scale", 0) or cfg.get("emission") != "kinetics" or cfg.get("neutral_domain") is not True:
        raise ValueError("the reader is not the neutral kinetic V4 reference")
    marked = cfg | {"bilateral_scale": SCALE}
    OmniConfig(saved["model_config"], **marked)
    if output.exists():
        raise FileExistsError(output)
    out = {"source": source, "frozen_backbone": receipt.file_digest(PROOF), "weight": SCALE,
           "tensor_count": len(saved["model"])}
    output.parent.mkdir(parents=True, exist_ok=True)
    save_atomic(saved | {"omni": marked, "engine_a": out}, output)
    return out | {"checkpoint": receipt.file_digest(output)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    opts = ap.parse_args()
    result = bind(opts.out)
    receipt.write(opts.out.with_suffix(".json"), result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
