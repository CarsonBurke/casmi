"""Remove inherited validation donors from a signed Stage 3 Flash fit view."""

from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.disk import clone
from scripts.iso_rag.v4_preflight import read, signed_table, verified


def slot_mask(bags: np.ndarray, width: int, held: pl.DataFrame) -> np.ndarray:
    ids, ranks = (held[name].to_numpy() for name in ("bag_id", "rank"))
    where = np.searchsorted(bags, ids)
    if (where >= len(bags)).any() or not np.array_equal(bags[where], ids) or ((ranks < 0) | (ranks >= width)).any():
        raise ValueError("the validation donor veto addresses a missing physical slot")
    veto = np.zeros((len(bags), width), dtype=bool)
    veto[where, ranks] = True
    return veto


def fit_projection(source: Path, out: Path, spec: Path, keys: pl.Series, scans: np.ndarray) -> dict:
    """Zero withheld slots without changing physical row order or the aligned prefix."""
    manifest_path = source / "manifest.json"
    manifest = read(manifest_path)
    donor_ledger = signed_table(spec, "donors")
    vetoes = (pl.read_parquet(donor_ledger, columns=["bag_id", "rank", "key", "lib_row"])
              .filter(pl.col("key").is_in(keys.implode()) | pl.col("lib_row").is_in(pl.Series(scans).implode())))
    bags_path = verified(source / "bag_ids.npy", manifest["outputs"]["bag_ids.npy"])
    bags = np.load(bags_path, mmap_mode="r", allow_pickle=False)
    width, peak_width = manifest["width"], manifest["peak_width"]
    veto = slot_mask(bags, width, vetoes)
    clone(source, out)
    veto_path = out / "inherited-donor-veto.parquet"
    vetoes.sort("bag_id", "rank").write_parquet(veto_path)
    candidate_bags = np.load(out / "candidate_keys.npy", mmap_mode="r", allow_pickle=False)[:, 0]
    peak_bags = np.load(out / "peak_keys.npy", mmap_mode="r", allow_pickle=False)[:, 0]
    for names, owners, active in (
        (("donor", "donor_present", "flash_entropy"), bags, veto),
        (("pair", "same_key", "same_metric_key"), candidate_bags, veto),
        (("peak", "peak_valid", "direct"), peak_bags, veto[:, :peak_width]),
    ):
        for col in np.flatnonzero(active.any(axis=0)):
            removed = bags[active[:, col]]
            # Signed row keys are sorted by bag. Index slices avoid a candidate-by-donor expansion.
            starts = np.searchsorted(owners, removed)
            ends = np.searchsorted(owners, removed, side="right")
            for name in names:
                filename = f"{name}.npy"
                if filename not in manifest["outputs"]:
                    continue
                view = np.load(out / filename, mmap_mode="r+", allow_pickle=False)
                for start, end in zip(starts, ends, strict=True):
                    view[start:end, col] = 0
                view.flush()
        for name in names:
            filename = f"{name}.npy"
            if filename in manifest["outputs"] and active.any():
                manifest["outputs"][filename] = receipt.file_digest(out / filename)
    proof = {"source": receipt.file_digest(manifest_path), "veto": receipt.file_digest(veto_path),
             "aligned": int(veto[:, :peak_width].sum()), "tail": int(veto[:, peak_width:].sum())}
    receipt.write(out / "manifest.json", manifest | {"inherited_validation_veto": proof})
    return proof


def verify_projected_presence(sidecar, vetoes: Path) -> None:
    veto = slot_mask(sidecar.bag_ids, sidecar.donor.shape[1], pl.read_parquet(vetoes))
    aligned = veto[:, :sidecar.peak.shape[1]][np.searchsorted(sidecar.bag_ids, sidecar.peak_keys[:, 0])]
    if (sidecar.peak_valid & aligned).any() or sidecar.flash_entropy[veto].any():
        raise ValueError("the model still reads a withheld aligned or Flash donor")
    if sidecar.donor_present is not None and (sidecar.donor_present & veto).any():
        raise ValueError("the model still reads a withheld donor-only slot")
