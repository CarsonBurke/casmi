"""Issue the deterministic measured input release from authenticated TRAIN owner bags."""

from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from scripts.discovery import refit_spectra as released
from scripts.discovery import refit_spectra_features as encoder


def build(stage: Path) -> str:
    header = released._header()
    streams = {}
    hashes = {name: hashlib.sha256() for name in released.TYPES}

    def push(name: str, array):
        data = np.ascontiguousarray(array, dtype=released.TYPES[name]).view(np.uint8)
        hashes[name].update(data)
        streams[name].write(data)

    with ExitStack() as stack:
        for name in hashes:
            streams[name] = stack.enter_context((stage / name).open("xb"))
        push("owner_offsets", [0])
        push("indptr", [0])
        scans = tokens = 0
        for batch in released.physical.TrainingSpectra():
            ptr, indices, values = encoder.encode(batch)
            push("owners", batch.owners)
            push("owner_offsets", batch.owner_offsets[1:] + scans)
            push("scan", batch.scan)
            push("indptr", ptr[1:] + tokens)
            push("indices", indices)
            push("values", values)
            scans += len(batch)
            tokens += len(indices)
        files = {k: dict(sha256=h.hexdigest(), bytes=streams[k].tell()) for k, h in hashes.items()}
    released._require(header == released._header(), "changed encoder")
    raw = (json.dumps(dict(**header, files=files), indent=2, sort_keys=True) + "\n").encode()
    (stage / released.RELEASE.name).write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def issue() -> dict:
    target = released.RELEASE.parent
    with TemporaryDirectory(dir=target.parent, prefix=".refit-spectra-") as temp:
        stage = Path(temp)
        digest = build(stage)
        released._require(digest == released.RECEIPT_SHA, "unexpected sparse projection")
        data = released._load(stage / released.RELEASE.name, digest)
        counts = np.diff(data.indptr)
        result = dict(
            sha256=digest,
            owners=len(data),
            scans=len(data.scan),
            nnz=len(data.indices),
            mean=float(counts.mean()),
            percentiles=np.percentile(counts, [0, 25, 50, 75, 100]).tolist(),
            bytes=sum(p.stat().st_size for p in stage.iterdir()),
        )
        if target.exists():
            del data
            released._load(released.RELEASE, digest)
        else:
            stage.rename(target)
    return result


if __name__ == "__main__":
    with usage.Scope() as scope:
        result = issue()
    print(json.dumps(dict(**result, process=usage.process(), scope=scope.report())))
