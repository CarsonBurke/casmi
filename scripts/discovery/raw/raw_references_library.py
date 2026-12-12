"""Authenticate staged provenance before indexing any open-library acquisition."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl

from scripts.discovery import fit_projection, observed_search, panel_spectra
from scripts.discovery import prospective_custody as custody
from scripts.discovery.prepare_blind import REF, REF_PINS, REF_SHA
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.v33 import masked_policy

PROSPECTIVE = "8e63cdd28de8edad1666bf800fb717a62c3a34cceef095080dbf177b5e6176c2"
STAGE = {
    **REF_PINS,
    "mol_h2_embargo": "47b93d64fc04f19a23605a852c51b93e520e238d8c7bcd5f55dc3f56041cf6e5",
    "peak_off": "6c94dd273d853fc1b773f577ce09c5d5e004b942b00601ba270bebcd3df65246",
    "precursor_mz": "b45fe6381624e57532e80efa1bd20a6132803319a88367b595eb4582d6b19534",
    "is_neg": "be29dc5dca9cf850299b2c3c767997d74afb082be2da6a7146a4cba55b0a268d",
    "spec_lib": "545251159c0d3ccc6b8a22bf97073ff344e9eff9836965c170efbbf597017009",
    "lib_names": "cb704fbac3f510b292705a54862f94d8b014c3ad52d8e77ed25c5ea46e2631ab",
    "spec_ce": "2a62d962b44b09aebbada816dd0b89213f2875a0da1e2a87d1f9fdc071544eb7",
    "spec_adduct": "b7b04c6367b6179380ecbb7eb25a3fe6c9d81049eec307a405bde8ceaae341f3",
    "adduct_names": "a97adc8546e172bfd4516931033ab902bc127b32adff7aed0fd097952b2ec192",
    "mol_smiles_heap": "99de77fe7d8f8b28be46c70ee75422532eea479e59e0b474e24f9ea19b2f5d6a",
    "mol_smiles_off": "f74a67319512d5afb7a2f1eeaf02978c83346d9e056f5b85b3599f064081d991",
}
PHYSICAL = {
    "mz": "289bc5c26ec12472099fe3d63c8ab16aa5264eacda83849509705181011da9ee",
    "peak_off": "eacda6520db334559b8abb94f54619ef511baa994e1fefdfaa31c2f741324073",
    "intensity": "d260f8886d7f9838af565334f9009cb5ef3b927308133f436fd6043af581863c",
}


def _bound(path, expected):
    require(path.is_file() and not path.is_symlink() and digest(path) == expected, "changed library source")
    return path


def _arrays(root, pins):
    return SimpleNamespace(
        **{
            k: np.load(_bound(root / f"{k}.npy", pin), allow_pickle=False, mmap_mode="r")
            for k, pin in pins.items()
        }
    )


def historical_rows(ids):
    path = observed_search.HISTORY.with_name("references.json")
    proof = json.loads(_bound(path, REF_SHA).read_bytes())
    rows = np.asarray(proof["global_rows"], np.int64)
    require(
        proof["version"] == 1
        and np.array_equal(proof["roster"], ids)
        and len(ids) == 845
        and len(rows) == 6274
        and rows[0] >= 0
        and rows[-1] < 1328084
        and (np.diff(rows) > 0).all(),
        "wrong global mask or owner alignment",
    )
    return rows


def allow_for_role(role, ids, allowed, fit):
    if role == "history":
        allowed = allowed.copy()
        allowed[historical_rows(ids)] = False
    elif role == "prospective":
        allowed = allowed & fit
    else:
        require(role == "test", "unknown role")
    return allowed


def quarantine(owner, pairs, withheld, pretrain, cover):
    """A held owner can never re-enter through a scan-level allowlist."""
    fixed = np.unique(pairs[:, 1])
    blocked = np.isin(owner, np.setdiff1d(withheld, fixed)) | np.isin(owner, pretrain)
    inside = owner < len(cover)
    blocked[inside] |= cover[owner[inside]]
    return blocked


def _transport():
    path = Path("data/tmp/discovery_prospective_inference_cover_20261212.npy")
    pin = "9acac67a126bd932b38c13783831b4ae4a16eec5a790d9d76bf94ceb8b5e8a95"
    cover = np.load(_bound(path, pin), allow_pickle=False)
    require(
        cover.dtype == np.bool_ and cover.shape == (413901,) and cover.sum() == 170680,
        "invalid transport cover",
    )
    return cover


@dataclass(frozen=True, slots=True, eq=False)
class Donors:
    stage: SimpleNamespace
    peaks: SimpleNamespace
    allowed: np.ndarray
    fit: np.ndarray
    source: np.ndarray
    names: np.ndarray
    proof: dict

    def smiles(self, mol):
        x = self.stage
        a, b = x.mol_smiles_off[mol : mol + 2]
        return x.mol_smiles_heap[a:b].tobytes().decode()


def library():
    s = _arrays(REF, STAGE)
    meta = pl.read_parquet(
        _bound(panel_spectra.LIBRARY / "meta.parquet", panel_spectra.LIBRARY_META),
        columns=["mol_id", "n_peaks", "precursor_mz", "lib"],
    )
    h2 = np.load(_bound(custody.H2, custody.PINS[custody.H2]), allow_pickle=False)
    known = s.lib_names[s.spec_lib] != "clean_ext_v1"
    physical = s.spec_orig_row[known]
    require(
        len(known) == 1328084
        and len(physical) == len(np.unique(physical)) == 1324934
        and physical.min() >= 0
        and physical.max() < len(meta),
        "incomplete or ambiguous physical recordings",
    )
    rows = meta[physical]
    owner = rows["mol_id"].to_numpy()
    require(
        np.array_equal(s.precursor_mz[known], rows["precursor_mz"].to_numpy())
        and np.array_equal(np.diff(s.peak_off)[known], rows["n_peaks"].to_numpy())
        and np.array_equal(s.mol_h2_embargo[s.spec_mol[known]], h2[owner]),
        "library release disagrees with original recordings",
    )
    categories = rows["lib"].cast(pl.Categorical)
    labels = categories.to_physical().to_numpy()
    names = categories.cat.get_categories().to_numpy().astype(str)
    sources = np.full(len(known), -1, np.int16)
    sources[known] = labels
    require(np.array_equal(names[sources[known]], rows["lib"].to_numpy()), "ambiguous source")
    pairs = fit_projection.fit_rows()
    fit = np.zeros(len(known), bool)
    fit[known] = np.isin(physical, pairs[:, 0])
    require(
        fit.sum() == 340741
        and np.array_equal(owner[fit[known]], pairs[np.searchsorted(pairs[:, 0], s.spec_orig_row[fit]), 1]),
        "FIT row drift",
    )
    with np.load(_bound(custody.cohort.ROLES, custody.PINS[custody.cohort.ROLES]), allow_pickle=False) as f:
        withheld = f["mol_id"]
    pretrain = pl.read_parquet(_bound(custody.PRETRAIN, custody.PINS[custody.PRETRAIN]), columns=["mol_id"])[
        "mol_id"
    ].to_numpy()
    cover = _transport()
    excluded = quarantine(owner, pairs, withheld, pretrain, cover) | h2[owner]
    # Block every staged spelling of a barred key before reading any peaks.
    aliases = (s.mol_ik14, s.mol_metric_key)
    deny = s.mol_h2_embargo.copy()
    deny[s.spec_mol[known][excluded]] = True
    initial = set(aliases[1][deny].tolist())
    closed = masked_policy.closure(initial, [aliases])
    deny[masked_policy.matched_rows(aliases, closed)] = True
    allowed = known & ~deny[s.spec_mol]
    require(not (allowed[known] & excluded).any(), "withheld donor")
    proof = dict(
        known=int(known.sum()),
        open=int(allowed.sum()),
        fit=int((allowed & fit).sum()),
        role=sha(allowed),
        fit_role=sha(allowed & fit),
        cover=sha(cover),
        sources=names.tolist(),
    )
    peaks = _arrays(panel_spectra.LIBRARY, PHYSICAL)
    return Donors(s, peaks, allowed, fit, sources, names, proof)
