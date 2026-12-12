"""The post-menu target axis, unusable as a physical acquisition projection."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from casmi.chem import ELEMENTS
from scripts.discovery import deployment_inputs as reader
from scripts.discovery.deployment_inputs import OFFSET, require

ROOT = reader.ROOT.parent.parent / "targets"
SCHEMA = "casmi.deployment.identity.v1"
ROLE = dict(**reader.ROLE, post_menu=True, allow_inference=False)


def layout(n, scans, aliases, width):
    require(
        all(type(v) is int for v in (n, scans, aliases, width))
        and 0 < n <= scans < 2**28
        and 0 < aliases < 2**31
        and 0 < width <= 4096,
        "invalid answer geometry",
    )
    return dict(
        owners=("<u4", (n,)),
        keys=("S14", (n,)),
        smiles=(f"S{width}", (n,)),
        sid=("<i4", (n,)),
        graph=("<i8", (n,)),
        skeleton=("<u8", (n,)),
        component=("<i4", (n,)),
        np_score=("<f8", (n,)),
        formula=("<i2", (n, len(ELEMENTS))),
        alias_offsets=("<i8", (n + 1,)),
        alias_sid=("<i4", (aliases,)),
        owner_offsets=("<i8", (n + 1,)),
        scan=("<u4", (scans,)),
        source_owner=("<u4", (scans,)),
        spec_id=("<u4", (scans,)),
        lib_id=("i1", (scans,)),
        domain_id=("i1", (scans,)),
    )


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class Targets:
    owners: np.ndarray
    keys: np.ndarray
    smiles: np.ndarray
    sid: np.ndarray
    graph: np.ndarray
    skeleton: np.ndarray
    component: np.ndarray
    np_score: np.ndarray
    formula: np.ndarray
    alias_offsets: np.ndarray
    alias_sid: np.ndarray
    owner_offsets: np.ndarray
    scan: np.ndarray
    source_owner: np.ndarray
    spec_id: np.ndarray
    lib_id: np.ndarray
    domain_id: np.ndarray
    measurements: str
    sha256: str
    menu: str

    def validate(self):
        n = len(self.owners)
        codes = self.keys.view(np.uint8)
        require(
            np.array_equal(self.owners, OFFSET + np.arange(n, dtype=np.uint32))
            and ((codes >= 65) & (codes <= 90)).all()
            and len(np.unique(self.keys)) == n
            and (self.smiles != b"").all()
            and (self.graph >= 0).all()
            and (self.skeleton != 0).all()
            and (self.component >= 0).all()
            and np.array_equal(np.unique(self.component), np.arange(int(self.component.max()) + 1))
            and np.all(self.sid >= -1)
            and np.all(self.alias_sid >= 0)
            and np.all(self.alias_sid < 90_821_723)
            and len(np.unique(self.alias_sid)) == len(self.alias_sid)
            and (self.formula >= 0).all()
            and self.formula.any(axis=1).all()
            and not np.isinf(self.np_score).any(),
            "unresolved target identity",
        )
        require(
            self.alias_offsets[0] == self.owner_offsets[0] == 0
            and self.alias_offsets[-1] == len(self.alias_sid)
            and self.owner_offsets[-1] == len(self.scan)
            and np.all(np.diff(self.alias_offsets) >= 0)
            and np.all(np.diff(self.owner_offsets) > 0)
            and len(np.unique(self.scan)) == len(self.scan)
            and self.source_owner.max() < 413_901
            and self.scan.max() < 2_579_713,
            "invalid provenance axis",
        )
        order = np.repeat(np.arange(n), np.diff(self.alias_offsets))
        matched = self.sid[order] == self.alias_sid
        require(
            np.array_equal(order[matched], np.flatnonzero(self.sid >= 0)),
            "target outside aliases",
        )
        monotone = self.scan[1:] > self.scan[:-1]
        monotone[self.owner_offsets[1:-1] - 1] = True
        require(monotone.all(), "unordered physical rows")


def _open(root, pin, measurements, menu):
    doc = json.loads(reader.read(root / "receipt.json", pin))
    require(
        doc["policy"] == ROLE
        and doc["schema"] == SCHEMA
        and doc["measurements"] == measurements
        and doc["menu"] == menu
        and len(menu) == len(measurements) == 64,
        "wrong deployment-target role",
    )
    arrays = reader.columns(root, doc["files"], layout(*doc["geometry"]))
    output = Targets(**arrays, measurements=measurements, sha256=pin, menu=menu)
    output.validate()
    return output
