"""Expand only merged historical drawings on the original candidate support."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import common_e, rel_live, rel_sites
from scripts.discovery import rel_live_inputs as inputs
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_rel_sites_wide_20261212")
ORIGINAL = "094fc5bb85e2c5982a03e7362e9c5334aaf78f43c5f3cf55dce86e406c746eac"
SITES = 63
REDUCED = 4739


def published(stage, path, **kwargs):
    file = stage / "tape.npz"
    np.savez(file, **kwargs.pop("arrays"))
    with (stage / "receipt.json").open("x") as stream:
        json.dump(dict(kwargs, tape=common_e.sha(file)), stream, allow_nan=False, indent=2)
    stage.rename(path)
    print(common_e.sha(path / "receipt.json"), kwargs, flush=True)


def binding(release, fit):
    """Demand an already-frozen 48-site policy before opening any enlarged drawing."""
    spec = json.loads(checked(rel_live.ISSUE / "receipt.json", release).read_bytes())["binding"]
    require(spec == rel_live.binding(fit, ORIGINAL), "different original predictions")
    return dict(
        fit=fit,
        observations=ORIGINAL,
        release=release,
        slots=common_e.SLOTS,
        sites=SITES,
        producer=common_e.sha(__file__),
        graph=common_e.sha(rel_sites.__file__),
        allow_promotion=False,
    )


def _merged(sites):
    return ((sites[..., 2] & 128) != 0).any(-1)


def expand(reference, rows, enlarged):
    """Retain the exact old bytes on unmerged drawings, including the few overflowing neighbors."""
    require(
        rows.ndim == 1
        and rows.dtype.kind in "iu"
        and np.array_equal(rows, np.flatnonzero(_merged(reference)))
        and enlarged.shape == (len(rows), SITES, rel_sites.WIDTH)
        and enlarged.dtype == reference.dtype == np.uint8
        and np.all(enlarged[:, rel_sites.SITES, 0] > 0),
        "misaligned historical sites",
    )
    out = np.zeros((len(reference), SITES, rel_sites.WIDTH), np.uint8)
    out[:, : rel_sites.SITES] = reference
    out[rows] = enlarged
    return out


def _positions(physical):
    distinct, take = np.unique(physical.drawing, return_index=True)
    require(
        np.array_equal(distinct, np.arange(len(physical.bits))) and len(take) == 34387,
        "wrong historical drawing support",
    )
    return take


def _addresses(store, names):
    frame = names.to_frame().join(
        store.found(names), on="smiles", how="left", maintain_order="left", validate="1:1"
    )
    return frame["row"].fill_null(-1).to_numpy()


def attachments(names):
    store = inputs.graph.graph_cache()
    overlay = inputs.graph.DrawnCache(inputs.ROOT / "overlay" / store.root.name)
    # Resolve the signed overlay first to avoid sensitivity to later global appends.
    ext = _addresses(overlay, names)
    extra = ext >= 0
    require(extra.sum() == 44, "different overlay support")
    main = _addresses(store, names.filter(pl.Series(~extra)))
    require((main >= 0).all(), "missing drawing from original release")
    out = np.empty((len(names), SITES, rel_sites.WIDTH), np.uint8)
    shared, overlay_stats = {}, {}
    out[~extra] = rel_sites.read(main, SITES, stats=shared)
    out[extra] = rel_sites.encode(overlay.columns(), ext[extra], SITES, stats=overlay_stats)
    require(
        shared["atoms"] == rel_sites.SITES * 4695 + 62214
        and overlay_stats["atoms"] == rel_sites.SITES * 44 + 587
        and shared["unrepresented_atoms"] == overlay_stats["unrepresented_atoms"] == 0,
        "changed source atom count",
    )
    return out, dict(shared=shared, overlay=overlay_stats)


def project(release, fit):
    path = ROOT / "inputs"
    require(not path.exists(), "existing site intervention")
    proof = binding(release, fit)
    with usage.Scope() as scope:
        history = inputs.load(ORIGINAL)
        physical = inputs.inverse_live_issue.load()["pooled"]
        names = inputs.drawing_names(inputs.source.offers()[2]["smiles"].to_numpy(), physical.drawing)
        sites = history.sites[_positions(physical)]
        require(np.array_equal(sites[physical.drawing], history.sites), "duplicate source disagreement")
        rows = np.flatnonzero(_merged(sites))
        require(len(rows) == REDUCED, "wrong contraction count")
        changed, coverage = attachments(names.gather(rows))
        widened = expand(sites, rows, changed)
        active = _merged(history.sites)
        coverage.update(
            positions=int(active.sum()),
            menus=int(len(np.unique(history.owner[active]))),
            restored_sites=int(np.count_nonzero(changed[:, rel_sites.SITES :, 0])),
            restored_bonds=int(
                (np.count_nonzero(changed[..., 4:]) - np.count_nonzero(sites[rows, :, 4:])) // 2
            ),
            still_merged=int(_merged(widened).sum()),
            gather=common_e.digest(physical.drawing),
            packed=common_e.digest(widened),
        )
        require(proof == binding(release, fit), "changed source during intervention")
    ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "inputs"
        stage.mkdir()
        published(
            stage,
            path,
            arrays=dict(rows=rows, changed=changed),
            binding=proof,
            coverage=coverage,
            usage=usage.process(),
            scope=scope.report(),
        )


def load(pin, release, fit):
    root = ROOT / "inputs"
    doc = json.loads(checked(root / "receipt.json", pin).read_bytes())
    require(doc["binding"] == binding(release, fit), "different site intervention")
    original = inputs.load(ORIGINAL)
    physical = inputs.inverse_live_issue.load()["pooled"]
    with np.load(checked(root / "tape.npz", doc["tape"]), allow_pickle=False) as z:
        widened = expand(original.sites[_positions(physical)], z["rows"], z["changed"])
    require(
        common_e.digest(widened) == doc["coverage"]["packed"]
        and common_e.digest(physical.drawing) == doc["coverage"]["gather"],
        "changed drawing or gather order",
    )
    return original, replace(original, sites=widened[physical.drawing])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True)
    parser.add_argument("--fit", required=True)
    args = parser.parse_args()
    project(args.release, args.fit)
