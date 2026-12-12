"""Reader for an anonymous, detached acquisition projection for deployment only."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from casmi.chem import ELEMENTS
from scripts.discovery import panel_ancestry as lineage
from scripts.discovery import panel_spectra

ROOT = Path("data/tmp/discovery_deployment_measurements_20261212/bundle/measurements")
ROLE = dict(role="deployment-supplement", deployment_only=True, allow_evaluation=False, allow_promotion=False)
OFFSET = 1 << 28
SCHEMA = "casmi.deployment.measurements.v1"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(path, pin, size=None):
    before = lineage._identity(path)
    require(before[2] <= 32768 if size is None else before[2] == size, "wrong observation size")
    with path.open("rb") as source:
        data = source.read(before[2] + 1)
    require(
        len(data) == before[2]
        and hashlib.sha256(data).hexdigest() == pin
        and before == lineage._identity(path),
        "changed deployment input",
    )
    return data


def geometry(owners, scans, peaks):
    require(
        all(type(x) is int for x in (owners, scans, peaks))
        and 0 < owners <= scans <= peaks < 2**31
        and owners < 2**28,
        "invalid release axes",
    )
    return dict(
        formula=("<i2", (owners, len(ELEMENTS))),
        owner_offsets=("<i8", (owners + 1,)),
        precursor_mz=("<f8", (scans,)),
        adduct_id=("<i2", (scans,)),
        ce=("<f4", (scans, 6)),
        peak_off=("<i8", (scans + 1,)),
        mz=("<f8", (peaks,)),
        intensity=("<f4", (peaks,)),
    )


def columns(root, files, layout):
    require(
        not root.is_symlink()
        and root.resolve() == root.absolute()
        and {p.name for p in root.iterdir()} == {"receipt.json", *layout}
        and files.keys() == layout.keys(),
        "foreign file or missing observation",
    )
    fields = {}
    for name, (dtype, shape) in layout.items():
        n = int(np.prod(shape)) * np.dtype(dtype).itemsize
        fields[name] = np.frombuffer(read(root / name, files[name], n), dtype=dtype).reshape(shape)
    return fields


def frozen(values):
    return np.frombuffer(values.tobytes(), values.dtype).reshape(values.shape)


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class Acquired:
    batch: panel_spectra.TrainingBatch
    formula: np.ndarray
    sha256: str

    @property
    def owners(self):
        return self.batch.owners

    @property
    def polarity(self):
        signs = np.array([1 if item.endswith("+") else -1 for item in self.batch._vocab], np.int8)
        return signs[self.batch.adduct_id]

    def validate(self):
        b = self.batch
        n = len(b)
        require(
            np.array_equal(b.scan, np.arange(n, dtype=np.uint32))
            and np.array_equal(self.owners, OFFSET + np.arange(len(self.formula), dtype=np.uint32))
            and (self.formula >= 0).all()
            and self.formula.any(axis=1).all()
            and len(b._vocab) == len(set(b._vocab)) == 22
            and all(a.endswith(("+", "-")) for a in b._vocab)
            and np.isfinite(b.precursor_mz).all()
            and b.precursor_mz.min() > 0
            and b.adduct_id.min() >= 0
            and b.adduct_id.max() < len(b._vocab)
            and not np.isinf(b.ce).any()
            and np.all(b.lib_id == -1)
            and np.all(b.domain_id == -1)
            and b.high_res.all(),
            "invalid anonymous acquisition",
        )
        for i in range(0, n, 4096):
            edges = b.peak_off[i : i + 4097]
            mz = b.mz[edges[0] : edges[-1]]
            power = b.intensity[edges[0] : edges[-1]]
            ordered = mz[1:] >= mz[:-1]
            ordered[edges[1:-1] - edges[0] - 1] = True
            require(
                np.isfinite(mz).all()
                and (mz > 0).all()
                and ordered.all()
                and np.isfinite(power).all()
                and (power > 0).all(),
                "invalid measured peaks",
            )


def _open(root, pin):
    receipt = json.loads(read(root / "receipt.json", pin))
    require(
        receipt["policy"] == ROLE
        and receipt["schema"] == SCHEMA
        and receipt["elements"] == list(ELEMENTS)
        and hashlib.sha256("\n".join(receipt["adducts"]).encode()).hexdigest() == panel_spectra.ADDUCTS_SHA,
        "wrong deployment policy or vocabulary",
    )
    owners, scans, peaks = receipt["geometry"]
    data = columns(root, receipt["files"], geometry(owners, scans, peaks))
    for k, n in (("owner_offsets", scans), ("peak_off", peaks)):
        edges = data[k]
        require(
            edges[0] == 0 and edges[-1] == n and (edges[1:] > edges[:-1]).all(), "invalid acquisition offsets"
        )
    formula = data.pop("formula")
    ordinal = np.arange(owners, dtype=np.uint32) + OFFSET
    hidden = frozen(np.full(scans, -1, np.int8))
    batch = panel_spectra.TrainingBatch(
        scan=frozen(np.arange(scans, dtype=np.uint32)),
        mol_id=frozen(np.repeat(ordinal, np.diff(data["owner_offsets"]))),
        lib_id=hidden,
        domain_id=hidden,
        high_res=frozen(np.ones(scans, bool)),
        **data,
        _vocab=tuple(receipt["adducts"]),
    )
    result = Acquired(batch, formula, pin)
    result.validate()
    return result
