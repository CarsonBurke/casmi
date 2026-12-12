"""Stage only authenticated measured public spectra and their physical candidate addresses."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import raw_references as issued
from scripts.discovery import reference_portable_mask as mask
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = mask.ROOT / "index"
MEASUREMENTS = "7dc96e8944942e2cf658e65b63c5cb62fa7a44a8f42bcf336b0f72724497e851"
FORMAT = "casmi.reference.public.1"


def binding():
    return dict(
        schema=FORMAT,
        eligibility=mask.binding(),
        measurements=MEASUREMENTS,
        builder=digest(__file__),
        join=digest(issued.__file__),
        catalogue=issued.RAW_KEYS,
        certificates=issued.rank.KEY_TABLES,
    )


def physical(representatives, owners, profile):
    rows = np.arange(len(representatives))
    if profile:
        rows = rows[::32]
    lookup = SimpleNamespace(
        stage=SimpleNamespace(spec_mol=np.arange(len(representatives)), mol_metric_key=representatives),
        smiles=lambda i: owners["smiles"][int(i)],
    )
    joined = issued.candidates(lookup, {"public": {"reference": rows}})
    n = np.array([len(joined[k]) for k in representatives.tolist()], dtype=np.int64)
    pairs = [p for k in representatives.tolist() for p in joined[k]]
    column = np.asarray(pairs, np.int32)
    require(
        column.shape == (n.sum(), 2) and len(np.unique(column[:, 0])) == len(column),
        "ambiguous physical representation",
    )
    print("addresses", len(rows), int((n > 0).sum()), len(column), usage.process(), flush=True)
    return dict(slot_off=np.r_[np.int64(0), n.cumsum()], sid=column[:, 0], group=column[:, 1])


def metadata(scans, keys, profile):
    distinct, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    mol = scans["mol_id"].to_numpy()
    require(np.array_equal(mol[first][inverse], mol), "overlapping donor identities")
    owners = mask.clean.owners()[mol[first]]
    addresses = physical(distinct, owners, profile)
    names, src = np.unique(scans["lib"].to_numpy().astype(str), return_inverse=True)
    adducts, carrier = np.unique(scans["adduct"].to_numpy().astype(str), return_inverse=True)
    require(len(names) < 128 and len(adducts) < 32768, "source code overflow")
    lengths = scans["n_peaks"].to_numpy().astype(np.int64)
    require((lengths > 0).all(), "empty donor spectra")
    return dict(
        **addresses,
        pmz=scans["precursor_mz"].to_numpy().astype(np.float64),
        mode=issued.match.modes(scans["mode"]),
        off=np.r_[np.int64(0), lengths.cumsum()],
        key=distinct,
        identity=inverse.astype(np.int32),
        source=src.astype(np.int8),
        names=names,
        carrier=carrier.astype(np.int16),
        adducts=adducts,
        provenance=scans["scan_id"].to_numpy(),
    )


def write_peaks(stage, x):
    native = mask.source._arrays(mask.clean.LIB, mask.source.PHYSICAL)
    origin = x["provenance"].astype(np.int64)
    length = np.diff(x["off"])
    require(
        np.array_equal(native.peak_off[origin + 1] - native.peak_off[origin], length),
        "changed native offsets",
    )
    require(native.mz.dtype == np.float64 and native.intensity.dtype == np.float32, "unknown storage")
    with (stage / "mz.bin").open("wb") as f, (stage / "power.bin").open("wb") as g:
        for a in range(0, len(length), 4096):
            b = min(a + 4096, len(length))
            start = native.peak_off[origin[a:b]]
            index = np.repeat(start - x["off"][a:b] + x["off"][a], length[a:b])
            index += np.arange(len(index))
            mz = native.mz[index]
            value = native.intensity[index]
            require(
                np.isfinite(mz).all() and np.isfinite(value).all() and (value >= 0).all(),
                "invalid native peaks",
            )
            if len(mz) > 1:
                decreases = np.flatnonzero(mz[:-1] > mz[1:]) + 1
                require(np.isin(decreases, x["off"][a:b] - x["off"][a]).all(), "nonmonotone native peaks")
            mz.tofile(f)
            value.tofile(g)
    require(
        (stage / "mz.bin").stat().st_size == int(x["off"][-1]) * 8
        and (stage / "power.bin").stat().st_size == int(x["off"][-1]) * 4,
        "incomplete physical staging",
    )


def stage_index(profile):
    require(profile or not ROOT.exists(), "already staged")
    proof = binding()
    scans, keys, audit = mask.roster()
    require(audit["measurements"] == MEASUREMENTS, "changed projection")
    x = metadata(scans, keys, profile)
    if profile:
        return
    mask.ROOT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=mask.ROOT) as temp:
        stage = Path(temp)
        np.savez(stage / "records.npz", **x)
        write_peaks(stage, x)
        entries = {p.name: dict(sha256=digest(p), size=p.stat().st_size) for p in stage.iterdir()}
        require(binding() == proof and sha(x["provenance"]) == MEASUREMENTS, "input drift")
        doc = dict(schema=FORMAT, proof=proof, files=entries, measurements=audit)
        (stage / "manifest.json").write_text(json.dumps(doc, indent=2, sort_keys=True))
        stage.rename(ROOT)
    print("index", digest(ROOT / "manifest.json"), entries, usage.process())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("profile", "stage"))
    with usage.Scope() as scope:
        stage_index(p.parse_args().mode == "profile")
    print(scope.report())
