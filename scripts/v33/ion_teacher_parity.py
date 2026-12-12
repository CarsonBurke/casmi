"""Authenticate a replacement peak selector on the frozen fold-1 paired-ion roster.

Run with python -m scripts.v33.ion_teacher_parity from the repository root.
This reads measured observations and co-detection labels only. A historical
reader and its replacement must produce the same bytes for every field.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from casmi.cache import random_access, release_random
from casmi.e2s.kpack import PackedSpectra
from casmi.eval.replay import require
from casmi.usage import process
from scripts.v33 import ion_teacher as primary
from scripts.v33.blind_split import _sha
from scripts.v33.ion_pairs import SPECTRA
from scripts.v33.ion_teacher_features import MAX_IONS, observations, presence_labels

PRIMARY = "913c3e63097398dd9064e4de4847ba8ac834cfe0c6f1c76613ac8fdfb19dfb28"
ORIGINAL = "0f71437d5e8b246f4788a9a0070d351cbbda800fbd89214e36a75f0782664aef"
REPLACEMENT = "a331ffe855de60f10958031db9f56f5331fb02950a0ea42e3aa7acdb0bd534dd"
OBSERVED = "1a637d692f78bb09f5f3ea2e61200be65973b8c776f45ec2f80a7bd817270101"


def _digest(peaks, y):
    digest = hashlib.sha256()
    for a in (peaks.off, peaks.mz, peaks.weight, peaks.context, y):
        digest.update(repr((a.shape, a.dtype.str)).encode("ascii"))
        digest.update(memoryview(np.ascontiguousarray(a)).cast("B"))
    return digest.hexdigest()


def verify_features(expected, metadata, peaks, y):
    """Only the named replacement may replay this exact teacher input."""
    require(
        _sha(primary.REPORT) == PRIMARY
        and json.loads(primary.REPORT.read_bytes())["inputs"] == expected
        and expected["features"] == ORIGINAL
        and metadata["features"] in (ORIGINAL, REPLACEMENT)
        and metadata.keys() == {"features", "learner", "pairs", "manifest"}
        and all(expected[k] == v for k, v in metadata.items() if k != "features"),
        "unapproved teacher inputs",
    )
    require(_digest(peaks, y) == OBSERVED, "paired-ion observations or targets changed")


def readback():
    _, ids, _, metadata = primary.roster()
    sp = PackedSpectra.load(SPECTRA)
    for values in (sp.mz, sp.w, sp.off, sp.charge, sp.precursor_mz, sp.ce):
        random_access(values)
    peaks = observations(sp, ids)
    labels = presence_labels(ids, peaks.off, peaks.mz, sp.off, sp.mz, sp.w)
    over = ties = 0
    for i, sid in enumerate(ids):
        lo, hi = sp.off[sid : sid + 2]
        mz = np.asarray(sp.mz[lo:hi])
        w = np.asarray(sp.w[lo:hi])
        keep = np.flatnonzero((mz > 1) & (mz < sp.precursor_mz[sid] - 1.5) & (w > 0))
        if len(keep) > MAX_IONS:
            over += 1
            ranked = keep[np.argsort(-w[keep], kind="stable")]
            ties += int(w[ranked[MAX_IONS - 1]] == w[ranked[MAX_IONS]])
            keep = np.sort(ranked[:MAX_IONS])
        actual = peaks.mz[peaks.off[i] : peaks.off[i + 1]]
        require(np.array_equal(mz[keep], actual), "stable NumPy selection mismatch")
    release_random()
    result = dict(
        features=metadata["features"],
        scans=len(ids),
        ions=len(labels),
        truncated=over,
        ties=ties,
        digest=_digest(peaks, labels),
        usage=process(),
    )
    print(json.dumps(result), flush=True)
    verify_features(json.loads(primary.REPORT.read_bytes())["inputs"], metadata, peaks, labels)


if __name__ == "__main__":
    readback()
