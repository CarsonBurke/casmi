"""Candidate-only public evidence, keyed by the physical catalogue representative.

The six A1 bytes encode log1p counts in steps of 15/255. Membership is
independent evidence from curated databases, never inferred from counts.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl

from casmi import oof_folds
from casmi.retrieval import a1_context
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ISO = Path("data/e2s/isomers")
CACHE = Path("data/cache")
A1 = CACHE / "a1_priors_u8.npy"
CURATED = CACHE / "curated_prior_v2.parquet"
CURATED_HASH = "48acbeee9f685fb5c62201b1e49d7f65b713f614dabcc8ef077af64fa3a1090d"
A1_CODE = "3674e52255f0940eef6313c414ecb8b170f21d703ff6fa1eac9d299e1e33c042"
MASK = Path("data/tmp/v33_masked_20261211/inputs/catalogue.json")
MASK_HASH = "701d07a6beaff50040b18312e723a5a8146fac656841cfd259c435bf3bdd9f63"
EXCEPTIONS = ((32661968, 32662086), (32662088, 32662240), (37652557, 37652610), (37652676, 37653091))
COUNTS = ("pc_literature", "pc_synonyms", "pc_patents", "pc_n_cids", "coconut_organisms", "lotus_organisms")
MEMBERS = ("in_coconut", "in_lotus", "in_chebi", "in_hmdb", "in_lipidmaps", "in_npatlas")
NAMES = COUNTS + MEMBERS
SCALE = np.float32(15.0 / 255)
BLOCK = 1 << 19


def provenance(masked):
    require(data.digest(a1_context.__file__) == A1_CODE, "changed public schema")
    return dict(
        counts=a1_context._SHA256[A1.name],
        flags=a1_context._SHA256["flags.npy"],
        ik14=a1_context._SHA256["ik14.npy"],
        curated=CURATED_HASH,
        mask=MASK_HASH if masked else None,
        a1=A1_CODE,
        resolver=data.digest(oof_folds.__file__),
        lookup=data.digest(__file__),
        fields=list(NAMES),
    )


def mask_rows():
    require(data.digest(MASK) == MASK_HASH, "changed historical visibility")
    doc = json.loads(MASK.read_bytes())
    require(
        doc["version"] == 1
        and doc["sha256"]["curated_prior"] == CURATED_HASH
        and doc["sha256"]["isomers/ik14.npy"] == a1_context._SHA256["ik14.npy"],
        "historical mask belongs to another public catalogue",
    )
    blocked = set(doc["isomer_rows"])
    for left, right in EXCEPTIONS:
        if right in blocked:
            blocked.add(left)
        if left in blocked:
            blocked.add(right)
    return np.asarray(sorted(blocked), dtype=np.int64), np.asarray(doc["curated_prior_rows"], dtype=np.int64)


def pack_members(frame, blocked):
    """Union the six permitted bits across duplicate public annotations, after masking."""
    require(
        tuple(frame.columns) == ("ik14", *MEMBERS)
        and not any(frame.null_count().row(0))
        and frame["ik14"].str.contains("^[A-Z]{14}$").all()
        and all(frame.schema[k] == pl.Boolean for k in MEMBERS)
        and np.all((blocked >= 0) & (blocked < len(frame))),
        "malformed curated table",
    )
    keep = np.ones(len(frame), bool)
    keep[blocked] = False
    frame = frame.filter(pl.Series(keep))
    grouped = frame.group_by("ik14").agg(pl.col(*MEMBERS).any())
    keys = grouped["ik14"].to_numpy().astype("S14")
    bits = np.zeros(len(keys), np.uint64)
    for i, name in enumerate(MEMBERS):
        bits |= grouped[name].to_numpy().astype(np.uint64) << i
    return oof_folds._build_ik14_ht(keys.view(np.uint8).reshape(-1, 14)), bits


def decode(packed):
    require(packed.dtype == np.uint8 and packed.shape[-1] == 7, "invalid public input")
    out = np.empty((*packed.shape[:-1], len(NAMES)), np.float32)
    np.multiply(packed[..., :6], SCALE, out=out[..., :6])
    out[..., 6:] = (packed[..., 6, None] >> np.arange(6, dtype=np.uint8)) & 1
    return out


class PublicIndex:
    def __init__(self, masked=False):
        proof = provenance(masked)
        require(
            all(
                data.digest(k) == proof[v]
                for k, v in (
                    (A1, "counts"),
                    (ISO / "ik14.npy", "ik14"),
                    (ISO / "flags.npy", "flags"),
                    (CURATED, "curated"),
                )
            ),
            "public evidence or physical order changed",
        )
        schema = json.loads((CACHE / "a1_priors_meta.json").read_bytes())
        self.counts = np.load(A1, mmap_mode="r")
        self.flags = np.load(ISO / "flags.npy", mmap_mode="r")
        self.keys = np.load(ISO / "ik14.npy", mmap_mode="r")
        n = len(self.keys)
        require(
            n == schema["n_rows"] == 90_821_723
            and self.counts.shape == (n, len(COUNTS))
            and self.flags.shape == self.keys.shape == (n,)
            and self.flags.dtype == self.counts.dtype == np.uint8
            and self.keys.dtype == np.dtype("S14")
            and tuple(schema["columns"]) == COUNTS
            and schema["format"] == "casmi_a1_priors_u8_v1"
            and schema["log_max"] == 15.0
            and schema["zero_pc_sids_verified"] is True,
            "unexpected public source",
        )
        empty = np.empty(0, dtype=np.int64)
        self.blocked, deleted = mask_rows() if masked else (empty, empty)
        frame = pl.read_parquet(CURATED, columns=["ik14", *MEMBERS])
        self.ht, self.bits = pack_members(frame, deleted)

    def packed(self, sid):
        """Map copies, permutations and padding without using any owner-dependent metadata."""
        sid = np.asarray(sid)
        require(
            sid.dtype.kind == "i" and np.all((sid >= -1) & (sid < len(self.keys))),
            "invalid physical representative",
        )
        out = np.zeros((sid.size, 7), np.uint8)
        addresses = sid.ravel()
        for start in range(0, len(addresses), BLOCK):
            here = slice(start, start + BLOCK)
            rows = addresses[here]
            keep = rows >= 0
            if len(self.blocked):
                keep &= ~np.isin(rows, self.blocked, kind="sort")
            ids = rows[keep]
            if not len(ids):
                continue
            encoded = self.keys[ids].view(np.uint8).reshape(-1, 14)
            flags = oof_folds._lookup_ik14_ht(encoded, *self.ht, self.bits).astype(np.uint8)
            out[here][keep, :6] = self.counts[ids]
            out[here][keep, 6] = flags | ((self.flags[ids] >> 1) & 3)
        return out.reshape(*sid.shape, 7)


@lru_cache(maxsize=2)
def index(masked=False):
    return PublicIndex(masked)


def project(sid, *, masked=False):
    """Use masked=True on all historical 845 acquisitions, including proposed structures."""
    return decode(index(masked).packed(sid))
