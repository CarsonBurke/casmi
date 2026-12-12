"""Materialize candidate-only public evidence on each frozen native search menu."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from scripts.discovery import refit_model_data as data
from scripts.discovery import rel_issue, transfer_prior
from scripts.discovery import transfer_prior_lookup as lookup
from scripts.discovery.refit_model_data import require


def publish(proof, packed, valid, **checks):
    root = transfer_prior.ROOT / proof["role"]
    require(not root.exists() and not root.is_symlink(), "existing public projection")
    require(
        list(packed.shape) == proof["shape"]
        and packed.dtype == np.uint8
        and packed.shape[:2] == valid.shape
        and not packed[~valid].any()
        and not (packed[..., 6] & 192).any()
        and proof == transfer_prior.binding(proof["role"]),
        "invalid public columns or masks",
    )
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        packed.tofile(stage / "values")
        doc = dict(binding=proof, packed=data.sha(packed), available=data.sha(valid), checks=checks)
        require(data.digest(stage / "values") == doc["packed"], "public issue drift")
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False))
        stage.rename(root)
    print(proof["role"], data.digest(root / "receipt.json"), checks, flush=True)


def run(profile):
    start = perf_counter()
    source = lookup.index()
    print("index", perf_counter() - start, flush=True)
    for name, load in (("fit", rel_issue.load_fit), ("receiver", rel_issue.load_receiver)):
        proof = transfer_prior.binding(name)
        menu = load()
        require(menu.sha256 == proof["menu"], "different release")
        before = perf_counter()
        sid = menu.sid[::24] if profile else menu.sid
        packed = source.packed(sid)
        # Reorder and copy complete positions. Every feature must follow the candidate.
        witness = np.stack([sid[::31, ::-1], sid[::31, ::-1]])
        require(np.all(source.packed(witness) == packed[::31, ::-1]), "order or duplication changes evidence")
        print(name, packed.shape, perf_counter() - before, flush=True)
        if not profile:
            publish(
                proof,
                packed,
                menu.valid,
                ordered_rows=data.sha(sid),
                nonzero=int(np.count_nonzero(packed.any(-1))),
            )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", action="store_true")
    with usage.Scope() as scope:
        run(parser.parse_args().profile)
    print(usage.process(), scope.report())
