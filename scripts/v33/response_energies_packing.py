"""Compare a raw single-scan serving call against the corrected development input axis."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.eval.replay import require
from casmi.forward.serve_scorer import ServeScanRecord
from casmi.usage import Scope, process
from casmi.v33.serve_pipeline import ServeSpectraPacker
from scripts.v33 import response_energies_domain_votes as axes
from scripts.v33 import response_energies_domains as domains
from scripts.v33 import response_energies_inputs as data

CONFIG = Path("runs/forward_v10_oof2fold/full/foldA/stage1/config.json")


def compare(sp, served, index, vote_ids):
    """Independently track dropped scans and every channel available to both paths."""
    ids = np.array([a[0] if len(a) == 1 else -1 for a in index], dtype=np.int64)
    present = ids >= 0
    a, b = np.flatnonzero(present), ids[present]
    require(np.array_equal(b, np.arange(len(served.kept))), "wrong serving alignment")
    flags = {"dropped": ~present}
    for field in (
        "adduct_id",
        "charge",
        "domain_id",
        "lib_id",
        "carrier_h",
        "carrier_mass",
        "precursor_mz",
        "ce",
    ):
        x, y = getattr(sp, field)[a], getattr(served, field)[b]
        match = (x == y) | (np.isnan(x) & np.isnan(y))
        flags[field] = np.zeros(len(ids), bool)
        flags[field][a] = ~match.reshape(len(a), -1).all(1)
    flags["count"] = np.zeros(len(ids), bool)
    flags["count"][a] = np.diff(sp.off)[a] != np.diff(served.off)[b]
    for field in ("mz", "w"):
        x, y = getattr(sp, field), getattr(served, field)
        flags[field] = np.zeros(len(ids), bool)
        flags[field][a] = [
            not np.array_equal(x[sp.off[i] : sp.off[i + 1]], y[served.off[j] : served.off[j + 1]])
            for i, j in zip(a, b, strict=True)
        ]
    flags["any"] = np.logical_or.reduce(list(flags.values()))
    return {
        key: {
            "scans": int(mask.sum()),
            "votes": int(mask[vote_ids].sum()),
            "votes_by_domain": np.bincount(sp.domain_id[vote_ids[mask[vote_ids]]], minlength=3).tolist(),
        }
        for key, mask in flags.items()
    }


@torch.no_grad()
def calibrated(model, sp, served):
    def read(x, domain):
        return model.obs.calibrate_ce(*(torch.tensor(v) for v in (x.ce, x.precursor_mz, domain)))

    live = read(served, served.domain_id)
    corrected = read(sp, sp.domain_id)
    legacy = read(sp, np.zeros_like(sp.domain_id))
    require(all(torch.equal(x, y) for x, y in zip(live, corrected, strict=True)), "effective CE drift")
    peak = torch.abs(corrected[0] - legacy[0]).masked_fill(~corrected[1], 0).amax(1).numpy()
    out = {}
    known = corrected[3].numpy() > 0
    for domain in np.unique(sp.domain_id):
        mask = known & (sp.domain_id == domain)
        out[int(domain)] = dict(
            known=int(mask.sum()),
            different=int((peak[mask] > 0).sum()),
            abs_delta=np.quantile(peak[mask], [0, 0.5, 0.9, 1]).tolist(),
        )
    return out


def run():
    _, sp, _, old, _ = axes.inputs()
    meta = json.loads(data.checked(data.ORIGINAL / "receipt.json", data.TRAINING).read_bytes())
    config = json.loads(data.checked(CONFIG, meta["inputs"]["config"]).read_bytes())
    raw = pl.read_parquet(
        data.checked(domains.RAW, domains.RAW_SHA),
        columns=[
            "ms2_mzs",
            "ms2_normalized_intensities",
            "precursor_mz",
            "adduct",
            "collision_energy_ev",
            "instrument_type",
        ],
    )
    records = [
        [ServeScanRecord(np.asarray(mz), np.asarray(w, np.float32), pmz, adduct, tuple(ce or ()), domain)]
        for mz, w, pmz, adduct, ce, domain in raw.iter_rows()
    ]
    packed, index, _, _ = ServeSpectraPacker(config["adducts"]).pack_chunk(records, max_scans_per_bag=1)
    from scripts.v33 import response_physics as physics

    data.checked(physics.FORWARD, meta["inputs"]["checkpoint"])
    model = physics.load_forward_checkpoint(physics.FORWARD, torch.device("cpu")).eval()
    return dict(packed=compare(sp, packed, index, old["scan_ids"]), ce=calibrated(model, sp, packed))


if __name__ == "__main__":
    with Scope() as scope:
        report = run()
    print(json.dumps(dict(report=report, usage=process(), scope=scope.report())))
