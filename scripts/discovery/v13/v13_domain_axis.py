"""Portable molecule-only projection. No owner, candidate source, or spectrum input."""

import hashlib
from dataclasses import replace

import numpy as np
import torch

from casmi.inverse import score

VECTOR = "c746cbced1101e65451433864341249df6705783076db44ec745e44a21d8aa16"
MODEL = "844936b437742a5db9aa3fc191ade000964e5b0de919f25af34a3d274da803f7"
SHAPE = replace(score.TOWER_SHAPE, mols=1025, graph_rows=256, entries=1024 * 320)


def chunks(drawings, workers):
    fp, g = score.fp_cache(), score.graph_cache()
    ids = score.featurise.ensure(drawings, {"fp": fp, "molgraph": g}, workers=workers)
    fps, graphs = score.FingerprintStore.cached(fp), score.GraphStore.cached(g)
    f, r = ids["fp"], ids["molgraph"]
    n = graphs.atoms(r) + 1
    assert (n > 1).all() and n.max() <= SHAPE.graph_row_len and fps.lengths(f).max() <= SHAPE.entries
    return score.molecule_chunks(SHAPE, fps, graphs, f, r)


def restore(path, projection, device):
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == MODEL
    assert projection.shape == (512,) and projection.dtype == np.float32
    assert hashlib.sha256(projection.tobytes()).hexdigest() == VECTOR
    model, _ = score.load_inverse(path, torch.device("cpu"), domain="")
    return model.mol.to(device), model.scale().item(), torch.as_tensor(projection, device=device)


@torch.inference_mode()
def project(tower, axis, batch, n, dtype):
    """The normalized global graph state, evaluated without cross or spectrum towers."""
    values = SHAPE.views(batch.to(axis.device))
    with torch.autocast(axis.device.type, dtype=dtype):
        _, g = tower.tokens(values, SHAPE.mols)
        unit = torch.nn.functional.normalize(tower.out(g[:n]), dim=-1)
    return (unit.float() * axis).sum(-1)
