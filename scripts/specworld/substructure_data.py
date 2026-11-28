"""Signed positive and analog fingerprint roles for SpecWorld substructure retrieval."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.chem import MORGAN_BITS, formula_vector, morgan_cache, pack_morgan, parse_formula
from scripts.neuralms.fitdata import SEED, open_signed_fit
from scripts.specworld.analog_stage1 import FitAnalogs
from scripts.specworld.train_stage1 import Stage1Data, spectrum_arrays

STRUCTURES = Path("data/corpus/structures.parquet")
PACKED_BYTES = MORGAN_BITS // 8


def cached_fingerprints(smiles: pl.Series) -> np.ndarray:
    """Read existing exact drawings. A cache miss is a coverage error."""
    cache = morgan_cache()
    lookup = (smiles.to_frame("smiles").join(cache.found(smiles), on="smiles", how="left",
                                             validate="m:1", maintain_order="left")["row"])
    if lookup.null_count():
        raise ValueError(f"Morgan cache is missing {lookup.null_count()} of {len(smiles)} signed drawings")
    rows = lookup.to_numpy()
    idx, _, off = cache.arrays()
    if (off[rows] == off[rows + 1]).any():
        raise ValueError("signed fingerprint lookup contains an empty row")
    out = np.empty((len(rows), PACKED_BYTES), np.uint8)
    for start in range(0, len(rows), 8192):
        part = rows[start:start + 8192]
        out[start:start + len(part)] = pack_morgan(idx, off, part).view(np.uint8)
    return out


def formula_features(formulas):
    vectors = np.stack([formula_vector(parse_formula(f)) for f in formulas]).astype(np.float32)
    return np.log1p(vectors)


class PositiveData:
    _owner_scans = Stage1Data._owner_scans

    def __init__(self, max_scans, max_peaks, analog_peaks):
        source = open_signed_fit()
        members = source.members
        self.raw, self.binding = source.raw, source.binding
        self.vocab = {name: i for i, name in enumerate(self.raw.adducts.names)}
        self.max_scans, self.max_peaks = max_scans, max_peaks
        self.owners, self.rows, self.keys = (members[k].to_numpy() for k in ("mol_id", "row", "key"))
        self.scan_counts = members["spectra"].list.len().to_numpy().astype(np.int64)
        self.scan_starts = np.r_[0, self.scan_counts.cumsum()[:-1]]
        self.scans = members["spectra"].explode(empty_as_null=False).to_numpy()
        self.scan_member = np.full(len(self.raw), -1, np.int32)
        self.scan_member[self.scans] = np.repeat(np.arange(len(members), dtype=np.int32), self.scan_counts)
        if len(self.owners) != 240400:
            raise ValueError("unexpected signed V4 owner denominator")
        formulas, order = np.unique(members["formula"].to_numpy(), return_inverse=True)
        self.formula = formula_features(formulas)[order]
        raw_smiles = pl.read_parquet(STRUCTURES, columns=["mol_id", "smiles"])
        matched = (members.select("mol_id").cast({"mol_id": raw_smiles.schema["mol_id"]})
                   .join(raw_smiles, on="mol_id", how="left", validate="1:1", maintain_order="left"))
        if matched["smiles"].null_count():
            raise ValueError("signed owner is missing its physical corpus drawing")
        self.target = cached_fingerprints(matched["smiles"])
        self.analogs = FitAnalogs(self, max_peaks=analog_peaks)
        self.binding.update({"structures": receipt.file_digest(STRUCTURES), "target_morgan_sha256":
                             hashlib.sha256(self.target).hexdigest(), "analogs": self.analogs.binding})

    def batches(self, batch_size, passes, *, calibration=False):
        rng = np.random.default_rng(SEED + int(calibration))
        offsets = rng.integers(self.scan_counts)
        for _ in range(passes):
            primaries = self.scans[self.scan_starts + offsets]
            offsets = (offsets + 1) % self.scan_counts
            order = rng.permutation(len(self.owners))
            for left in range(0, len(order), batch_size * 8):
                window = order[left:left + batch_size * 8]
                # Maximum possible packed length over this owner's signed capped scans.
                widths = np.minimum(self.scan_counts[window], self.max_scans)
                window = window[np.argsort(widths, kind="stable")]
                for block in rng.permutation((len(window) + batch_size - 1) // batch_size):
                    owners = window[block * batch_size:(block + 1) * batch_size]
                    selected = primaries[owners]
                    _, donors = self.analogs.choose(owners, selected, dropout=not calibration)
                    donor_owner = self.scan_member[donors.clip(min=0)].clip(min=0)
                    donor_fp = self.target[donor_owner]
                    donor_fp[donors < 0] = 0
                    spec = spectrum_arrays(self.raw, [self._owner_scans(s) for s in selected], self.vocab,
                                           max_scans=self.max_scans, max_peaks=self.max_peaks)
                    yield (self.formula[owners], self.target[owners], donor_fp, *spec,
                           *self.analogs.spectra.batch(donors, self.vocab))
