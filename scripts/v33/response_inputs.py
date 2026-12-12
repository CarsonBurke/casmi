"""Shared V34 data projection on the frozen training-only paired-ion roster.

x, q, off are model inputs. y reads co-detection in the alternate spectrum and
belongs to training targets only. prior is an in-sample control on training rows.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from casmi.cache import release_random
from casmi.compile_cache import grant
from casmi.eval.replay import require
from casmi.usage import Scope, process
from scripts.v33 import ion_direction as base
from scripts.v33 import ion_direction_fit as fit
from scripts.v33 import ion_direction_paths as paths
from scripts.v33 import ion_direction_read as judge
from scripts.v33 import ion_direction_score as scorer
from scripts.v33 import ion_teacher_parity as parity
from scripts.v33.blind_split import _sha

ROOT = Path("data/tmp/v34_response_20261211")
ROWS = 1_475_125
SCANS = 33_700
ISSUER = "eecc557063f1d33a6cba435f23120381a31d434b310984de8f52269190c43977"


def validate(data, n=ROWS, scans=SCANS):
    spec = {
        "x": ((n, 2, 78), np.float32),
        "q": ((n, 8), np.float32),
        "off": ((scans + 1,), np.int64),
        "y": ((n,), np.int64),
        "prior": ((n,), np.float32),
    }
    require(data.keys() == spec.keys() and scans % 2 == 0, "expected complete paired data")
    for key, (shape, dtype) in spec.items():
        a = data[key]
        require(a.shape == shape and a.dtype == dtype and a.flags.c_contiguous, f"invalid {key} layout")
        if dtype == np.float32:
            require(all(np.isfinite(a[i : i + 8192]).all() for i in range(0, n, 8192)), f"nonfinite {key}")
    off, y = data["off"], data["y"]
    length = np.diff(off)
    require(off[0] == 0 and off[-1] == n and (length >= 0).all(), "wrong offsets")
    first = np.repeat(np.arange(scans) % 2 == 0, length)
    require(((y == 2) | (y == ~first)).all(), "wrong label orientation")


def baseline(x, q, held_peak):
    """No labels in the model. Exact original batch boundaries for the receiving split."""
    with np.load(fit.PARAMETERS, allow_pickle=False) as w:
        model = fit.load_model("local_query", w)
    data = torch.from_numpy(x[:, :, : paths.LOCAL])
    context = torch.from_numpy(q)
    result = np.empty(len(x), np.float32)
    for selected in (held_peak, ~held_peak):
        index = np.flatnonzero(selected)
        result[index] = base.infer(model, data, context, index)
    return result


def reproduce(prior, lengths, held, groups, report):
    include = np.repeat(held, 2)
    n = lengths[include]
    score = judge.scores(prior[np.repeat(include, lengths)].astype(float), n, np.repeat(1.0 / n, n))
    values = base.primary.assignment(score)
    values["strict"] = values["single"]
    values["single"] = values["strict"] + values["ties"] * 0.5
    result = {}
    for name, mask in groups.items():
        reference = report["results"][name]["local"]["query"]
        metrics = {k: float(v[mask].mean()) for k, v in values.items()}
        require(all(reference[k] == v for k, v in metrics.items()), f"changed local_query order in {name}")
        result[name] = dict(pairs=int(mask.sum()), **metrics)
    return result


def publish(root, data, metadata):
    """Install immutable files on the same filesystem. Only a complete set gets a receipt."""
    root.mkdir(parents=True, exist_ok=True)
    names = [k + ".npy" for k in data]
    require(not any((root / f).exists() for f in [*names, "receipt.json"]), "projection already present")
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)
        for k, a in data.items():
            np.save(stage / (k + ".npy"), a, allow_pickle=False)
        report = {
            **metadata,
            "files": {name: _sha(stage / name) for name in names},
            "shapes": {k + ".npy": list(a.shape) for k, a in data.items()},
            "dtypes": {k + ".npy": str(a.dtype) for k, a in data.items()},
        }
        (stage / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        for f in [*names, "receipt.json"]:
            os.link(stage / f, root / f)
    return _sha(root / "receipt.json")


def run():
    torch.set_num_threads(grant())
    require(not (ROOT / "receipt.json").exists(), "response inputs already issued")
    parent, report = scorer.contracts()
    require(
        _sha(Path(base.__file__)) == ISSUER
        and _sha(Path(fit.__file__)) == report["script"]
        and _sha(Path(judge.__file__)) == parent["read"],
        "changed projection or baseline source",
    )
    pairs, ids, rows, sp, peaks, y, store = base.checked_inputs()
    require(parity._digest(peaks, y) == parity.OBSERVED, "changed observations")
    held = pairs["fold"].to_numpy() == 0
    lengths = np.diff(peaks.off)
    require(
        (lengths == 0).sum() == report["empty_train"] and (lengths[np.repeat(held, 2)] > 0).all(),
        "empty scan drift",
    )
    groups = judge.strata(pairs.filter(held), store)
    x = paths.pathways(store, rows, sp, ids, peaks)
    release_random()
    q = peaks.context
    print("paths", x.shape, process(), flush=True)
    prior = baseline(x, q, np.repeat(np.repeat(held, 2), lengths))
    data = dict(x=x, q=q, off=peaks.off, y=y, prior=prior)
    validate(data)
    result = reproduce(prior, lengths, held, groups, report)
    meta = dict(
        schema="casmi.v34.response.v1",
        pairs=base.primary.PAIR_SHA,
        scans=len(ids),
        peaks=len(y),
        empty_train=int((lengths == 0).sum()),
        presence=np.bincount(y, minlength=3).tolist(),
        control="local_query",
        prior_scope="Signed X over Y. In-sample on training components. Baseline only.",
        targets="y only. 0 X-exclusive, 1 Y-exclusive, 2 co-detected.",
        baseline=result,
        sources=dict(
            direction=fit.BASE,
            fit=scorer.FIT_SHA,
            weights=report["parameters"],
            observations=parity.OBSERVED,
            paths=parent["paths"],
            checked_inputs=ISSUER,
            projection=_sha(Path(__file__)),
        ),
    )
    print("validated", result["near"], flush=True)
    print("receipt", publish(ROOT, data, meta), flush=True)


if __name__ == "__main__":
    with Scope() as usage:
        run()
    print(process(), usage.report())
