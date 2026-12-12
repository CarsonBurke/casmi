"""Compare only allowed measured rows of both CASMI stores and seal their common projection."""

from __future__ import annotations

import hashlib
import json

from casmi import usage
from scripts.discovery import panel_spectra as spectra
from scripts.discovery.panel_spectra import _require

SPANS_SHA = "35c2be9c744494e13e6d96ec91065b8e6acdde0645654888ab919903fd34db4a"


def proof() -> bytes:
    sources = spectra.observed_sources()
    access = spectra.allowed.Allowlist()
    corpus = spectra._Projection(spectra.CORPUS, access, sources)
    library = spectra._Projection(spectra.LIBRARY, access, sources)
    head = spectra._header(sources, corpus)
    _require(
        head == spectra._header(sources, library) and corpus.coordinates == SPANS_SHA,
        "approved peak coordinates differ",
    )
    digests = [corpus.block(i).digest() for i in range(len(corpus))]
    del corpus  # release the first store's resident pages before the other pass
    _require(
        len(digests) == len(library)
        and all(library.block(i).digest() == digest for i, digest in enumerate(digests)),
        "approved raw measurement mismatch",
    )
    return (json.dumps(dict(**head, blocks=digests), sort_keys=True, indent=2) + "\n").encode()


def publish(raw: bytes) -> None:
    _require(hashlib.sha256(raw).hexdigest() == spectra.RECEIPT_SHA, "unapproved measurement release")
    path = spectra.RELEASE
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with path.open("xb") as f:
            f.write(raw)
    _require(path.read_bytes() == raw, "conflicting measurement receipt")


if __name__ == "__main__":
    with usage.Scope() as scope:
        raw = proof()
        publish(raw)
    print(
        json.dumps(
            dict(
                sha256=hashlib.sha256(raw).hexdigest(),
                bytes=len(raw),
                process=usage.process(),
                scope=scope.report(),
            )
        )
    )
