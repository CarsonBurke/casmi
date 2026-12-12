"""One-time custodian of the authenticated fitting projection for family fold 0."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from scripts.discovery import fit_projection as fit
from scripts.discovery import panel_nested
from scripts.discovery import refit_model_data as data
from scripts.discovery import refit_spectra as sparse

ORIGINAL = Path("data/tmp/discovery_isomer_fit_20261211/fit/fit.json")


def _arrays(rows, inputs):
    return dict(
        pairs=rows,
        bits=inputs.bits,
        groups=inputs.groups,
        **{key: getattr(inputs.spectra, key) for key in sparse.TYPES},
    )


def _publish(root, rows, inputs):
    doc = fit._header()
    data.require(
        not root.exists()
        and doc["binding"] == inputs.binding
        and inputs.spectra.sha256 == sparse.RECEIPT_SHA
        and rows.dtype == np.dtype("<u4")
        and inputs.groups.dtype == np.dtype("<i8")
        and inputs.bits.dtype == np.uint8,
        "unexpected projection input or occupied destination",
    )
    source = _arrays(rows, inputs)
    files = {k: data.sha(v) for k, v in source.items()}
    raw = json.dumps(dict(doc, files=files), sort_keys=True, allow_nan=False).encode()
    pin = hashlib.sha256(raw).hexdigest()
    with TemporaryDirectory(dir=root.parent, prefix=".fit_projection_") as name:
        stage = Path(name).relative_to(Path.cwd())
        for key, value in source.items():
            with (stage / key).open("xb") as f:
                f.write(value)
        (stage / "receipt.json").write_bytes(raw)
        # Reopen before publication and compare every token, observation,
        # ownership axis and bit against the legacy in-process join.
        copy = fit._open(stage, pin)
        read = _arrays(fit._pairs(stage, copy.binding), copy)
        data.require(
            copy.binding == inputs.binding
            and all(read[k].dtype == v.dtype and np.array_equal(read[k], v) for k, v in source.items()),
            "changed materialization",
        )
        stage.rename(root)
    return pin


def main():
    plan = panel_nested.Plan()
    rows = plan.fit_rows(data.TEACHER)
    original = json.loads(fit._read(ORIGINAL, fit.ORIGINAL_SHA))
    data.require(
        original["teacher"] == [0]
        and original["binding"] == fit._binding()
        and data.sha(rows) == fit.PAIRS_SHA,
        "mismatched 38057 receiver complement",
    )
    inputs = data.fitting(plan, data.TEACHER)
    pin = _publish(fit.ROOT, rows, inputs)
    print("Fit projection", pin, sum(p.stat().st_size for p in fit.ROOT.iterdir()), usage.process())


if __name__ == "__main__":
    main()
