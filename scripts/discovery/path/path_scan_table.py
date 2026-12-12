"""Bind full-scan statistics once. No extra ion slots, rates or graph work.

Table and EventTable add table.scan_context[ids] with shape [B,96,48] in
bfloat16. All existing tables and the original batch tuple are unchanged.
Use attach() on another authenticated physical table to skip the ladder.
"""

from __future__ import annotations

from time import perf_counter

import numpy as np
import torch

from casmi.inverse import scan_context
from scripts.discovery import (
    path_archive,
    path_device,
)
from scripts.discovery import (
    path_ladder_table as physical,
)
from scripts.discovery import (
    path_scan_issue as issue,
)
from scripts.discovery import (
    path_scan_release as release,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

DEPENDENCIES = (physical, *physical.DEPENDENCIES, scan_context, issue, release)
EVENT_DEPENDENCIES = (*DEPENDENCIES, *(m for m in physical.EVENT_DEPENDENCIES if m not in DEPENDENCIES))
EVENT_AXES = True
FIELDS = scan_context.FIELDS


def binding(role):
    require(role in issue.SUPPLIED, "expected supplied role")
    return dict(**physical.binding(role), scan_context=getattr(release, role.upper()))


def columns(role):
    """Return verified receipt and named physical columns. Data read checks its own SHA."""
    require(role in (*issue.SUPPLIED, *issue.RAW), "unexpected scan role")
    source = "history" if role == "historical" else role
    root = issue.ROOT / source
    doc = path_archive._receipt(root, getattr(release, role.upper()), issue.binding(source))
    spec = issue._spec(source, doc["owners"], doc["scans"])
    objects = path_archive._columns("scan_context", root, spec, doc["files"])
    return doc, {x.path.name: x for x in objects}


def _virtual(doc, virtual, role, policy):
    require(
        role in issue.RAW
        and virtual is not None
        and virtual.role == role
        and virtual.policy in ("full", "products")
        and (policy is None or virtual.policy == policy),
        "unexpected observed table",
    )
    values = virtual.source.values
    ids = virtual.owner
    require(
        values.shape == (doc["owners"], 96, 16)
        and values.dtype == np.float32
        and data.sha(values) == doc["values"]
        and data.sha(virtual.source.owners) == doc["roster"]
        and ids.ndim == 1
        and ids.dtype.kind == "i"
        and (ids >= 0).all()
        and (ids < len(values)).all()
        and virtual.values.shape == (len(ids), 96, 16)
        and virtual.values.dtype == values.dtype,
        "different physical acquisition order",
    )
    # Carrier is the only per-candidate measurement column. Same-parent
    # features use precursor mass and polarity, never an assigned carrier.
    require(
        np.array_equal(virtual.values[:, :, :6], values[ids, :, :6])
        and np.array_equal(virtual.values[:, :, 7:], values[ids, :, 7:]),
        "virtual state changed physical measurement",
    )
    return ids


def _mount(column, device, index):
    _, stage, _ = column.read(lambda z: path_device._Bytes(z.size, device))
    require(stage.cursor == column.size, "short scan statistics")
    out = stage.data.view(torch.bfloat16).view(*column.shape)
    if index is None:
        return out
    ids = torch.from_numpy(np.array(index, dtype=np.int32)).to(device)
    return out.index_select(0, ids)


def attach(table, role, virtual=None, *, policy=None):
    """Add scan_context only, preserving the table's proof and existing fields."""
    require(not hasattr(table, "scan_context"), "scan context already present")
    doc, fields = columns(role)
    if role in issue.RAW:
        take = _virtual(doc, virtual, role, policy)
    else:
        require(
            virtual is None and policy is None and table.proof["role"] == role, "unexpected supplied table"
        )
        if role == "historical":
            require(table.proof["menu"] == doc["binding"]["historical"], "wrong supplied acquisition")
            take = fields["historical"].read()[0]
            require(np.array_equal(np.sort(take), np.arange(doc["owners"])), "incomplete historical mapping")
        else:
            require(table.proof["ions"] == doc["binding"]["ions"], "crossed ion exposure")
            take = None
    n = len(take) if take is not None else doc["owners"]
    require(
        table.peaks.shape == (n, 96, 16) and table.peaks.dtype == torch.float32, "misaligned physical axes"
    )
    table.scan_context = _mount(fields["features"], table.peaks.device, take)
    return table


class Table(physical.Table):
    def __init__(self, role, *, verify=False, stats=None):
        expected = binding(role)
        super().__init__(role, verify=verify, stats=stats)
        started = perf_counter()
        attach(self, role)
        self.proof = dict(self.proof, scan_context=expected["scan_context"])
        if stats is not None:
            stats.update(proof=self.proof, scan_context_s=perf_counter() - started)


class EventTable(physical.EventTable):
    def __init__(self, virtual, *, role, policy):
        super().__init__(virtual, role=role, policy=policy)
        attach(self, role, virtual, policy=policy)
