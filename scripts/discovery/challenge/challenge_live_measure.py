"""Project recurrence channels once on historical development acquisitions.

The authenticated supplement stores only added coordinates. Loading it
reconstructs the original sparse vectors in order with no re-encoding.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from scripts.discovery import (
    challenge_live,
    common_e,
    inverse_live,
    inverse_live_inputs,
    inverse_live_issue,
    recurrence_spectra,
    recurrence_spectra_issue,
    refit_spectra,
)
from scripts.discovery.refit_model_data import require

ROOT = challenge_live.ROOT / "adaptive"
SUPPLEMENT = ROOT / "observations"


def binding():
    producer = common_e.sha(recurrence_spectra_issue.__file__)
    path = recurrence_spectra.ROOT / "fit" / "receipt.json"
    trained = json.loads(checked(path, recurrence_spectra.FIT).read_bytes())
    require(
        trained["issuer"] == producer
        and trained["encoder"] == common_e.sha(refit_spectra.FEATURES)
        and trained["inherited"] == recurrence_spectra.header("fit", producer)["inherited"],
        "different training encoder",
    )
    return dict(
        issuer=common_e.sha(__file__),
        encoder=producer,
        fit_projection=recurrence_spectra.FIT,
        features=inverse_live_issue.FEATURES,
        slots=common_e.SLOTS,
        raw=inverse_live_inputs.RAW_SHA,
        allow_promotion=False,
    )


def spectral(cls, offsets, rows, pin):
    arrays = (
        np.arange(len(offsets) - 1),
        offsets,
        np.arange(offsets[-1]),
        *rows,
    )
    return cls(
        *(
            np.asarray(x, dtype=t).tobytes()
            for x, t in zip(arrays, refit_spectra.TYPES.values(), strict=True)
        ),
        pin,
    )


def supplemental(old, new):
    ptr = new.indptr
    require(
        np.array_equal(old.owner_offsets, new.owner_offsets)
        and np.array_equal(old.scan, new.scan)
        and np.array_equal(old.owners, new.owners)
        and (np.diff(old.indptr) <= np.diff(ptr)).all(),
        "different physical axes",
    )
    added = np.ones(len(new.indices), bool)
    for a, b, c, d in zip(old.indptr[:-1], old.indptr[1:], ptr[:-1], ptr[1:], strict=True):
        target = c + np.searchsorted(new.indices[c:d], old.indices[a:b])
        require(
            target[-1] < d
            and np.array_equal(new.indices[target], old.indices[a:b])
            and np.array_equal(new.values[target], old.values[a:b]),
            "lost or changed original coordinate",
        )
        added[target] = False
    return dict(
        offsets=new.owner_offsets,
        indptr=ptr,
        positions=np.flatnonzero(added).astype(np.int32),
        indices=new.indices[added],
        values=new.values[added],
    )


def recover(source, delta, pin):
    ptr, pos, offsets = delta["indptr"], delta["positions"], delta["offsets"]
    n = len(source.owners)
    require(
        offsets.shape == ptr.shape == (n + 1,)
        and ptr.dtype == offsets.dtype == np.int64
        and ptr[0] == offsets[0] == 0
        and (np.diff(ptr) >= np.diff(source.indptr)).all()
        and np.diff(ptr).max() <= recurrence_spectra.MAX_TOKENS
        and pos.dtype == delta["indices"].dtype == np.int32
        and delta["values"].dtype == np.float32
        and pos.shape == delta["indices"].shape == delta["values"].shape == (ptr[-1] - len(source.indices),)
        and np.all((pos >= 0) & (pos < ptr[-1]))
        and (np.diff(pos) > 0).all(),
        "invalid supplement",
    )
    base = np.ones(ptr[-1], bool)
    base[pos] = False
    require(
        np.array_equal(np.add.reduceat(base.astype(np.int64), ptr[:-1]), np.diff(source.indptr)),
        "moved original coordinate between owners",
    )
    rows = [ptr]
    for key in ("indices", "values"):
        values = np.empty(ptr[-1], dtype=delta[key].dtype)
        values[base] = getattr(source, key)
        values[pos] = delta[key]
        rows.append(values)
    out = spectral(recurrence_spectra.Spectra, offsets, rows, pin)
    pairs = np.column_stack((out.scan, np.repeat(out.owners, np.diff(offsets))))
    recurrence_spectra.validate(out, recurrence_spectra._sha(pairs))
    return out


def load(source, pin):
    doc = json.loads(checked(SUPPLEMENT / "receipt.json", pin).read_bytes())
    require(doc["binding"] == binding(), "changed original observation or issuer")
    with np.load(checked(SUPPLEMENT / "delta.npz", doc["sha256"]), allow_pickle=False) as z:
        result = recover(source, dict(z), pin)
    require(
        len(result) == 845 and len(result.scan) == 2053 and len(result.indices) == doc["nnz"],
        "different recurrent observation roster",
    )
    return result


def project():
    pooled = inverse_live_issue.load()["pooled"]
    ids, owner, _ = inverse_live_inputs.offers()
    originals = inverse_live_inputs.raw_inputs().partition_by("molecule_id", as_dict=True)
    groups = [originals[(inverse_live_inputs.base.opaque(k),)].to_dicts() for k in ids]
    batch = inverse_live.acquisitions(groups, inverse_live.adducts())
    require(
        np.array_equal(owner, pooled.owner)
        and len(batch) == 2053
        and len(batch.owners) == 845
        and np.array_equal(batch.owners, pooled.owners)
        and np.array_equal(batch.scan, np.arange(2053)),
        "different raw query or scan order",
    )
    old = spectral(
        refit_spectra.Spectra,
        batch.owner_offsets,
        (pooled.indptr, pooled.indices, pooled.values),
        inverse_live_issue.FEATURES,
    )
    p, i, v, stats = recurrence_spectra_issue.encode(batch, old, 0)
    new = spectral(recurrence_spectra.Spectra, batch.owner_offsets, (p, i, v), "live")
    delta = supplemental(old, new)
    rebuilt = recover(pooled, delta, "live")
    require(
        all(np.array_equal(getattr(rebuilt, k), getattr(new, k)) for k in refit_spectra.TYPES),
        "supplement differs from encoder",
    )
    return delta, dict(
        nnz=len(i),
        original=len(old.indices),
        maximum=int(np.diff(p).max()),
        multi=int((np.diff(batch.owner_offsets) > 1).sum()),
        added=len(delta["positions"]),
        counts=stats[:, :6].sum(0).astype(int).tolist(),
        owners=(stats[:, :6] > 0).sum(0).tolist(),
    )


def main():
    require(not SUPPLEMENT.exists(), "already issued")
    with usage.Scope() as scope:
        proof = binding()
        delta, doc = project()
    ROOT.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=ROOT, prefix=".measurement-") as tmp:
        stage = Path(tmp)
        np.savez(stage / "delta.npz", **delta)
        doc.update(
            binding=proof,
            sha256=common_e.sha(stage / "delta.npz"),
            usage=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(SUPPLEMENT)
    print(common_e.sha(SUPPLEMENT / "receipt.json"), doc)


if __name__ == "__main__":
    main()
