"""Verify the transfer grid against signed physical evidence, with no labels or rankings."""

from __future__ import annotations

import argparse
import json
from unittest.mock import patch

import numpy as np
import torch

from casmi.e2s.kpack import PackedSpectra
from casmi.molstore import MolStore, mol_cache
from casmi.usage import Scope, process
from casmi.v34 import physical_grid as pg
from casmi.v34.response import Response, ResponseReader
from scripts.v33 import physical_grid as live
from scripts.v33 import response_physics as legacy
from scripts.v33.blind_split import FORWARD
from scripts.v34 import finalists
from scripts.v34 import fit_response as fit

TRANSFER_ROOT = fit.ROOT / "v34_transfer_20261211"
PHYSICS_ROOT = fit.ROOT / "v34_physics_transfer_20261211"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def projections():
    data, desc = fit.read_projection(TRANSFER_ROOT, finalists.TRANSFER, ("scan_ids", "rows", "q", "off"))
    physics, meta = fit.read_projection(PHYSICS_ROOT, finalists.PHYSICS_TRANSFER, ("obs", "global"))
    check(meta["response"] == finalists.TRANSFER, "Wrong upstream observations")
    check(tuple(meta["obs_channels"]) == pg.OBS_CHANNELS == legacy.OBS_CHANNELS, "Invalid ion channels")
    check(
        tuple(meta["global_channels"]) == pg.GLOBAL_CHANNELS == legacy.GLOBAL_CHANNELS,
        "Invalid score channels",
    )
    check(fit.digest(fit.OUTPUT / "receipt.json") == finalists.MODEL, "Changed V34 fit")
    model = json.loads((fit.OUTPUT / "receipt.json").read_bytes())
    check(
        meta["training"] == model["physics_sha256"] == fit.digest(fit.PHYSICS / "receipt.json"),
        "Training input drift",
    )
    params = fit.OUTPUT / "physics.pt"
    check(fit.digest(params) == model["files"][params.name], "Changed reader")
    return data, desc, physics, meta, params


@torch.no_grad()
def reader_check(grid, data, obs, params, device):
    ck = torch.load(params, map_location=device, weights_only=True)
    check(ck["channels"] == ["physics"], "Not a physics reader")
    reader = ResponseReader(16, layers=ck["layers"]).to(device).eval()
    reader.load_state_dict(ck["model"], strict=True)
    norm = ck["normalization"]["physics"]
    ids, rows, off, q = (data[k] for k in ("scan_ids", "rows", "off", "q"))
    n = 2 * fit.BATCH if device.type == "cpu" else len(ids)
    backend = pg.PhysicalResponse(grid, reader, norm, ids, off, q)
    # The published expanded projection and padded input path are independent of our indexer.
    length = off[n]
    tape = fit.Evidence(
        torch.as_tensor(off[: n + 1], device=device),
        torch.as_tensor(q[:length], device=device).bfloat16(),
        fit.standardize(obs[:length], *norm).bfloat16(),
        {"physics": (0, 16)},
    )
    reference = []
    with torch.autocast(device.type, dtype=torch.bfloat16):
        for take in torch.arange(n, device=device).split(2 * fit.BATCH):
            width = len(take)
            if width < 2 * fit.BATCH:
                take = torch.cat([take, take[:1].expand(2 * fit.BATCH - width)])
            inputs, _ = tape.inputs(take)
            reference.append(tuple(x[:width] for x in reader(*inputs)))
    expected = Response(*(torch.cat(x) for x in zip(*reference, strict=True)))
    # Issue every requested vote simultaneously with a reversed twin and an exact duplicate.
    requested = np.concatenate((rows[:n], rows[:n, ::-1], rows[:n]))
    seen = []
    with reader.register_forward_pre_hook(lambda module, inputs: seen.append(len(inputs[0]))):
        actual = backend.score(np.tile(ids[:n], 3), requested)
    delta = {}
    for field, x, y in zip(Response._fields, actual, expected, strict=True):
        target = torch.cat((y, -y, y))
        delta[field] = dict(changed=int((x != target).sum()), max=float((x - target).abs().amax()))
    report = dict(votes=n, issued=len(requested), calls=seen, differences=delta)
    print(json.dumps(report), flush=True)
    check(not any(x["changed"] for x in delta.values()), "Reader outputs differ")
    check(
        sum(seen) <= (n + 2 * fit.BATCH - 1) // (2 * fit.BATCH) * (2 * fit.BATCH),
        "Duplicate or reverse reader launch",
    )
    return report


@torch.no_grad()
def direct_check(data, desc):
    """Use one small scan group. Distinguish same output parity from a changed packing layout."""
    ids, rows = data["scan_ids"], data["rows"]
    _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    group = next(
        np.flatnonzero(ids == sid)
        for sid in ids[(counts[inverse] > 1) & (counts[inverse] <= 5)]
        if len(np.unique(rows[ids == sid])) % 2 and len(np.unique(rows[ids == sid])) >= 3
    )
    ids, rows = ids[group], rows[group]
    for name, sha in desc["files"].items():
        if name.startswith("spectra/"):
            check(fit.digest(TRANSFER_ROOT / name) == sha, "Changed acquisition")
    spectra = PackedSpectra.load(TRANSFER_ROOT / "spectra")
    store = MolStore(mol_cache())
    manifest = json.loads((fit.PHYSICS / "receipt.json").read_bytes())["inputs"]
    check(manifest["store"] == store.root.name and not store.computed, "Molecule store drift")
    check(
        fit.digest(FORWARD) == manifest["checkpoint"]
        and fit.digest(FORWARD.with_name("config.json")) == manifest["config"],
        "Checkpoint changed",
    )
    model = legacy.load_forward_checkpoint(FORWARD, torch.device("cpu")).eval().requires_grad_(False)
    peaks = legacy.source.observations(spectra, ids)
    off, slots = live.peak_ordinals(spectra, ids)
    check(
        np.array_equal(off, peaks.off)
        and np.array_equal(slots, legacy.source.peak_slots(spectra, ids, peaks)),
        "Different measured slots",
    )
    # Capture the actual direct output once. The old extractor expects the two
    # columns of each vote as separate instances. Recreate only its tiny global
    # table, indexing the same unpadded measured rows for all ion quantities.
    captured = []
    score = live.score_bag_candidates_differentiable

    def trace(*args, **kwargs):
        out = score(*args, **kwargs)
        captured.append({k: v for k, v in out.items() if k in pg.GLOBAL_CHANNELS or k.startswith("obs_")})
        return out

    with patch.object(live, "score_bag_candidates_differentiable", trace):
        grid = live.score_unique(model, store, spectra, ids, rows, "cpu")
    check(len(captured) == 1, "Expected one real block")
    result = captured[0]
    observed, globals_ = grid.pairs(ids, rows)
    pick = np.searchsorted(grid.rows, rows)
    for key in pg.GLOBAL_CHANNELS:
        result[key] = result[key][pick.ravel()]
    which = np.repeat(np.arange(len(ids)), np.diff(off))
    width = int(spectra.off[ids[0] + 1] - spectra.off[ids[0]])
    ion = pick[which] * width + slots[:, None]
    ref_obs, ref_g = legacy.extract(result, len(ids), ion, which)
    check(
        np.array_equal(observed.numpy(), ref_obs) and np.array_equal(globals_.numpy(), ref_g),
        "Direct gather differs",
    )
    old_obs, old_g = legacy.score_queries(model, store, spectra, ids, rows, peaks, torch.device("cpu"))
    return dict(
        votes=len(ids),
        distinct=len(grid.rows),
        peaks=len(slots),
        same_output_exact=True,
        repacked_obs_max=float(np.max(np.abs(old_obs - ref_obs), initial=0)),
        repacked_global_max=float(np.max(np.abs(old_g - ref_g), initial=0)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    device = torch.device(parser.parse_args().device)
    torch.set_num_threads(1)
    with Scope() as scope:
        data, desc, physics, meta, params = projections()
        ids, rows, off = (data[k] for k in ("scan_ids", "rows", "off"))
        obs, g = (torch.as_tensor(physics[k], device=device) for k in ("obs", "global"))
        grid = pg.PhysicalGrid.from_pairs(ids, rows, off, obs, g)
        rebuilt, scores, actual = grid.pairs(ids, rows, return_off=True)
        check(
            torch.equal(obs, rebuilt) and torch.equal(g, scores) and np.array_equal(actual, off),
            "Transfer evidence mismatch",
        )
        check(
            len(grid.rows) == meta["distinct"] == 10749 and len(ids) == 9212 and len(obs) == 355434,
            "Unexpected tape",
        )
        facts = dict(
            votes=len(ids),
            scans=len(np.unique(ids)),
            distinct=len(grid.rows),
            unique_peaks=len(grid.obs),
            expanded_peaks=2 * len(obs),
            previous_instances=meta["n_forward_instances"],
            transfer_exact=True,
        )
        print(json.dumps(facts), flush=True)
        del rebuilt, scores
        reader = reader_check(grid, data, obs, params, device)
        direct = direct_check(data, desc) if device.type == "cpu" else None
    print(
        json.dumps(
            dict(
                **facts,
                reader=reader,
                direct=direct,
                usage=process(),
                scope=scope.report(),
                peak_cuda_gib=torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None,
            )
        )
    )


if __name__ == "__main__":
    main()
