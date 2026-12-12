"""Authenticate the pre-fix transfer lineage and reproduce every archived packed spectrum array."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.e2s.kpack import PackedSpectra
from casmi.eval.replay import require
from casmi.eval.transfer import checked
from casmi.usage import Scope, process
from scripts.discovery import ion_residual, ion_transfer, ion_transfer_depth, ion_transfer_score
from scripts.discovery.ion_transfer_ancestry import Physical
from scripts.v33 import response_energies_domain_votes as axes
from scripts.v33 import response_energies_domains as domains
from scripts.v33 import response_transfer_inputs
from scripts.v34 import slate_inputs, slate_inputs_ancestry


def verify_sources():
    support = json.loads(checked(ion_transfer.AUDIT, ion_transfer_score.AUDIT_SHA).read_bytes())
    require(ion_transfer_depth.AUDIT_SHA == ion_transfer_score.AUDIT_SHA, "wrong support receipt")
    prior = json.loads(checked(ion_transfer.RESULT, ion_residual.SCORES_SHA).read_bytes())
    slate = json.loads(checked(slate_inputs.ROOT / "receipt.json", axes.PROJECTION).read_bytes())
    discovery = Path(ion_transfer.__file__).parent
    checks = {}
    for consumer, receipt in (
        (ion_transfer_score, support),
        (ion_transfer_depth, support),
        (response_transfer_inputs, support),
        (ion_residual, prior),
        (slate_inputs_ancestry, slate),
    ):
        for name, sha in receipt["sources"].items():
            path = (Path(slate_inputs.__file__).parent if name == "slate_inputs.py" else discovery) / name
            consumer.checked_source(path, sha)
        checks[consumer.__name__] = len(receipt["sources"])
    ion_residual.checked_source(Path(ion_transfer_score.__file__), prior["report"]["study"])
    checks[ion_residual.__name__] += 1
    return checks


def digest(array):
    f = io.BytesIO()
    np.save(f, array, allow_pickle=False)
    return hashlib.sha256(f.getbuffer()).hexdigest()


def verify_arrays():
    raw = pl.read_parquet(checked(domains.RAW, domains.RAW_SHA))
    meta = json.loads(checked(slate_inputs.TRANSFER / "receipt.json", domains.TRANSFER).read_bytes())
    archived = slate_inputs.transfer_spectra(meta)
    reference, changed = domains.correct(archived)
    legacy = PackedSpectra.build(Physical(raw, legacy_zero_domain=True))
    native = PackedSpectra.build(Physical(raw))
    n = 0
    for name, expected in meta["files"].items():
        if not name.startswith("spectra/"):
            continue
        key = Path(name).stem
        require(digest(getattr(legacy, key)) == expected, f"legacy {key} not reproduced")
        target = digest(reference.domain_id) if key == "domain_id" else expected
        require(digest(getattr(native, key)) == target, f"native {key} differs")
        n += 1
    require(n > 0 and np.array_equal(native.domain_id, reference.domain_id), "incomplete reference")
    return dict(spectra=len(raw), arrays=n, changed=int(changed.sum()), native=digest(native.domain_id))


if __name__ == "__main__":
    with Scope() as scope:
        sources = verify_sources()
        result = verify_arrays()
    print(json.dumps(dict(sources=sources, result=result, usage=process(), scope=scope.report())))
