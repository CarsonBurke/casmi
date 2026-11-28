"""Materialize one frozen atom latent per signed V4 structure slot."""

from __future__ import annotations

import argparse
import json
import os
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import torch

from casmi import receipt, usage
from casmi.specworld.data import check_unsealed
from casmi.specworld.graph_autoencoder import GraphAutoencoder
from scripts.neuralms.train import batches_with_prefetch
from scripts.specworld.train_generator import ATOM_WIDTH_MULTIPLE
from scripts.specworld.train_graph_autoencoder import (
    OracleGraphData,
    _gpu_graph,
    _mark_dynamic_graph,
    _source_header,
    _verified_checkpoint,
)

FORMAT = "casmi-specworld-frozen-graph-latents-v1"
ARRAYS = ("offsets", "elements", "latents")


class LatentStore:
    """Mmap one row-order binding shared by flow fitting, distillation and development."""

    def __init__(self, path: Path, binding: dict):
        path = check_unsealed(path)
        self.receipt_path = path / "latents.json"
        self.manifest = json.loads(self.receipt_path.read_text())
        if self.manifest["format"] != FORMAT or self.manifest["fit_binding"] != binding:
            raise ValueError("latent cache covers different signed V4 roles")
        for name in ARRAYS:
            array_path = check_unsealed(path / f"{name}.npy")
            if receipt.file_digest(array_path) != self.manifest["outputs"][name]:
                raise ValueError(f"latent cache {name} changed")
            setattr(self, name, np.load(array_path, mmap_mode="r", allow_pickle=False))
        if (self.offsets.shape != (binding["owners"] + 1,) or self.offsets.dtype != np.int64
                or self.offsets[0] != 0 or (np.diff(self.offsets) < 1).any()
                or self.elements.shape != (self.offsets[-1],) or self.elements.dtype != np.uint8
                or self.latents.shape != (self.offsets[-1], self.manifest["latent_dim"])
                or self.latents.dtype != np.float16):
            raise ValueError("latent cache array layout differs from its owner roster")

    def collate(self, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = self.offsets[indices], self.offsets[indices + 1]
        width = ATOM_WIDTH_MULTIPLE * ((int((hi - lo).max()) + ATOM_WIDTH_MULTIPLE - 1) // ATOM_WIDTH_MULTIPLE)
        positions = lo[:, None] + np.arange(width, dtype=np.int64)
        valid = positions < hi[:, None]
        positions = np.minimum(positions, hi[:, None] - 1)
        elements = self.elements[positions]
        latent = self.latents[positions]
        elements[~valid] = 0
        latent[~valid] = 0
        return elements, latent


def open_passed_gate(gate_path, checkpoint_path, data):
    gate_path = check_unsealed(gate_path)
    gate = json.loads(gate_path.read_text())
    if gate.get("gate", {}).get("passed") is not True or gate.get("fit_binding") != data.binding:
        raise ValueError("frozen flow requires Gate 1 to pass on the same signed V4 roles")
    payload, checkpoint, fit_report = _verified_checkpoint(checkpoint_path, _source_header(data))
    if (gate["inputs"]["autoencoder_checkpoint"] != checkpoint
            or gate["inputs"]["autoencoder_train_receipt"] != fit_report
            or gate["selected_step"] != payload["step"]):
        raise ValueError("the requested decoder is different from the Gate 1 checkpoint")
    return payload, {
        "gate": receipt.file_digest(gate_path), "autoencoder_checkpoint": checkpoint, "autoencoder_fit": fit_report,
    }


@torch.inference_mode()
def build(args, scope):
    data = OracleGraphData()
    model = GraphAutoencoder().cuda().eval().requires_grad_(False)
    payload, binding = open_passed_gate(args.gate, args.checkpoint, data)
    model.load_state_dict(payload["model"])
    encoder = torch.compile(model.encode, dynamic=True, fullgraph=True)
    args.out.mkdir(parents=True)
    paths = {name: args.out / f"{name}.npy" for name in ARRAYS}
    offsets = np.r_[0, np.cumsum(data.atom_counts, dtype=np.int64)]
    np.save(paths["offsets"], offsets, allow_pickle=False)
    n = int(offsets[-1])
    latent = np.lib.format.open_memmap(paths["latents"], mode="w+", dtype=np.float16, shape=(n, model.latent_dim))
    elements = np.lib.format.open_memmap(paths["elements"], mode="w+", dtype=np.uint8, shape=(n,))
    seen = np.zeros(len(data.rows), dtype=bool)
    began = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    fit = data.graph_batches(args.batch_size)
    held = data.graph_batches(args.batch_size, split="held")
    for batches, size in ((fit, len(data.fit)), (held, len(data.held))):
        stream = batches_with_prefetch(batches)
        remaining = size
        with closing(stream), torch.autocast("cuda", dtype=torch.bfloat16):
            for indices, arrays in stream:
                if seen[indices].any() or len(indices) > remaining:
                    raise ValueError("cache build repeated a signed owner")
                tensors = _gpu_graph(arrays)
                _mark_dynamic_graph(tensors)
                encoded = encoder(*tensors).to(torch.float16).cpu().numpy()
                valid = arrays[0] != 0
                positions = (offsets[indices, None] + np.arange(arrays[0].shape[1]))[valid]
                latent[positions] = encoded[valid]
                elements[positions] = arrays[0][valid]
                seen[indices] = True
                remaining -= len(indices)
                if not remaining:
                    break
        if remaining:
            raise ValueError("cache build omitted signed owners")
    if not seen.all():
        raise ValueError("cache build did not cover all signed V4 owners")
    latent.flush()
    elements.flush()
    stamp = {
        "format": FORMAT, "fit_binding": data.binding, "latent_dim": model.latent_dim,
        "owners": int(seen.sum()), "atoms": n, "inputs": binding, "source": receipt.source_digests(),
        "outputs": {role: receipt.file_digest(path) for role, path in paths.items()},
        "wall_s": time.perf_counter() - began, "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
        "scope": scope.report(),
    }
    receipt.write(args.out / "latents.json", stamp)
    print(json.dumps({key: stamp[key] for key in ("owners", "atoms", "wall_s", "scope")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if not os.getenv("MLQ_JOB_ID") or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("packed graph latent build requires a native BF16 GPU admitted through mlq")
    if args.batch_size < 1:
        parser.error("positive latent batch size required")
    args.out = check_unsealed(args.out)
    with usage.Scope(whole=True) as scope:
        build(args, scope)


if __name__ == "__main__":
    main()
