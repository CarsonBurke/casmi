"""Frozen f0 checkpoint identity and stable formula ordering for the shared fragment store."""

import hashlib

from casmi.one.fread_runtime import SortedRecords as SortedRecords

CHECKPOINT = "ade3f2e6a8b3c2e3d7491496bea0b04353027cc58c554c66e313a7c55a7dfb35"


def file_sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()
