"""Authenticated opaque query adapter for upstream development. Never opens owner labels."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

from scripts.discovery import prospective_frame as frame
from scripts.discovery.prospective_frame import require, sha

ROOT = frame.ROOT / "panel"
FRAME = "2ba3592b99f9df39b5bda91c559b2cfe6ff8511ec7b4d3371d1a2284745eff05"
ISSUER = Path(__file__).with_name("prospective_export.py")


def verify(root, pin):
    require(
        not root.is_symlink()
        and {p.name for p in root.iterdir()} == {"test.parquet", "receipt.json"}
        and all(p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 for p in root.iterdir()),
        "unexpected public files",
    )
    raw = (root / "receipt.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == pin, "wrong raw receipt")
    doc = json.loads(raw)
    require(
        doc["schema"] == "casmi.raw.panel.v1"
        and doc["frame"] == FRAME
        and doc["producer"] == sha(ISSUER)
        and doc["allow_promotion"] is False,
        "wrong panel source",
    )
    output = root / "test.parquet"
    require(sha(output) == doc["sha256"], "changed raw inputs")
    source = pq.ParquetFile(output)
    require(
        source.schema_arrow.remove_metadata() == pq.ParquetFile(frame.TEST).schema_arrow.remove_metadata()
        and source.metadata.num_rows == doc["scans"],
        "changed deployment schema",
    )
    return output


def load(pin):
    """Path to a label-free test.parquet. Only this subdirectory belongs in inference."""
    return verify(ROOT, pin)
