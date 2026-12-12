"""Quantify empirical observation support across signed, outcome-free acquisition groups."""

from __future__ import annotations

import json

import numpy as np

from casmi import usage
from casmi.inverse import relational
from scripts.discovery import common_e, rel_ions
from scripts.discovery import rel_live_inputs as inputs
from scripts.discovery.refit_model_data import require

HISTORY = "094fc5bb85e2c5982a03e7362e9c5334aaf78f43c5f3cf55dce86e406c746eac"
CELLS = 2048


def regime(scans):
    """One exact adduct and ordered collision energy sequence per represented scan."""
    cols = np.ascontiguousarray(scans[:, [6, 8, 10, 11, 12, 13, 14, 15]], dtype="<f4")
    cols[cols == 0] = 0.0  # Treat a signed zero as the same energy.
    return cols.view("V32").ravel()


def signature(values, fit=None):
    n = len(values)
    records = []
    counts = [np.zeros(width, float) for width in (CELLS, CELLS, rel_ions.ADDUCTS)]
    unseen = 0.0
    affected = 0
    for first in range(0, n, 2048):
        x = values[first : first + 2048]
        valid = x[:, :, 0] > 0
        represented = np.minimum(x[:, 0, 9].astype(np.int64), x.shape[1])
        chosen = np.arange(x.shape[1]) < represented[:, None]
        ids = np.sort(np.where(chosen, x[:, :, 5], -1), axis=1)
        require(
            (represented > 0).all()
            and valid[chosen].all()
            and ((np.diff(ids, axis=1) > 0) | (ids[:, :-1] < 0)).all(),
            "missing or repeated scan representative",
        )
        records.append(x[chosen])
        # The model's individual lookup tables apply round-to-even and signed modulo.
        mz = np.rint(x[:, :, 0]).astype(np.int32) % CELLS
        loss = np.rint(x[:, :, 1]).astype(np.int32) % CELLS
        adduct = x[:, :, 6].astype(np.int32)
        weight = x[:, :, 3].astype(float) * valid
        require((weight.sum(1) > 0).all(), "empty retained intensity")
        weight /= weight.sum(1, keepdims=True)
        dead = np.zeros_like(valid)
        for j, idx in enumerate((mz, loss, adduct)):
            counts[j] += np.bincount(idx.ravel(), weights=weight.ravel(), minlength=len(counts[j]))
            if fit is not None:
                dead |= fit[0][j][idx] == 0
        affected += int((dead & valid).any(1).sum())
        unseen += float(weight[dead].sum())
    scans = np.concatenate(records)
    ce = regime(scans)
    unique, frequency = np.unique(ce, return_counts=True)
    result = dict(
        owners=n,
        scans=len(scans),
        multi=float((values[:, 0, 9] > 1).mean()),
        precursor_q10_50_90=np.quantile(scans[:, 2], [0.1, 0.5, 0.9]).tolist(),
        missing_ce=float((scans[:, 8] == 0).mean()),
        distinct_regimes=len(unique),
        novel_regime_scans=int(frequency[~np.isin(unique, fit[1])].sum()) if fit is not None else 0,
        unseen_weight=unseen / n,
        affected_owners=affected,
        distinct=[int((x > 0).sum()) for x in counts],
    )
    if fit is not None:
        result["intensity_tv"] = [
            float(np.abs(a / a.sum() - b / b.sum()).sum() / 2) for a, b in zip(counts, fit[0], strict=True)
        ]
    return result, (counts, unique)


def main():
    dest = inputs.ROOT / "shift.json"
    require(not dest.exists(), "existing observation summary")
    with usage.Scope() as scope:
        train, support = signature(rel_ions.load_fit().values)
        held, _ = signature(rel_ions.load_receiver().values, support)
        exposed, _ = signature(inputs.load(HISTORY).values, support)
    out = dict(
        inputs=[rel_ions.FIT, rel_ions.RECEIVER, HISTORY],
        issuer=common_e.sha(__file__),
        inverse=common_e.sha(relational.__file__),
        fit=train,
        receiver=held,
        historical=exposed,
        usage=usage.process(),
        scope=scope.report(),
        allow_promotion=False,
    )
    with dest.open("x") as f:
        json.dump(out, f, allow_nan=False, indent=2)
    print(common_e.sha(dest), out)


if __name__ == "__main__":
    main()
