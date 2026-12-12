"""Retain the signed path batch and expose independent pricing inputs beside it."""

from __future__ import annotations

from time import perf_counter

import numpy as np
import torch
import triton

from casmi.inverse import path_counts, path_multiplicity, yield_reader
from scripts.discovery import (
    observed_counts_issue,
    observed_counts_release,
    observed_two_channel_release,
    path_archive,
    path_counts_issue,
    path_counts_release,
    path_device,
    path_reader_fit,
    path_reader_issue,
)
from scripts.discovery.refit_model_data import require

DEPENDENCIES = (
    path_counts,
    path_multiplicity,
    path_counts_issue,
    path_counts_release,
    yield_reader,
    path_archive,
    path_device,
    path_reader_fit,
    path_reader_issue,
    *path_reader_issue.DEPENDENCIES,
)
EVENT_DEPENDENCIES = (
    *DEPENDENCIES,
    observed_counts_issue,
    observed_counts_release,
    observed_two_channel_release,
)
EVENT_AXES = True


def binding(role):
    """The original signed physical locations plus the exact count projection."""
    require(role in path_counts_issue.ROLES, "unknown supplied role")
    return dict(**path_reader_fit.binding(role), multiplicity=getattr(path_counts_release, role.upper()))


def _manifest(root, pin, proof, drawings):
    doc = path_archive._receipt(root, pin, proof)
    require(
        doc["physical"] == drawings
        and 0 < doc["products"] < 2**31
        and 0 < len(doc["histogram"]) <= 256
        and "1" in doc["histogram"]
        and sum(doc["histogram"].values()) == doc["products"],
        "wrong physical multiplicity axes",
    )
    spec = {
        "codes": ("u1", (doc["products"],)),
        "offsets": ("<i4", (drawings + 1,)),
        "values": ("<u2", (len(doc["histogram"]),)),
    }
    return path_archive._columns("counts", root, spec, doc["files"])


class _Mounted(path_multiplicity.Store):
    """Extend the existing device mapping without reopening either upstream table."""

    def __init__(self, table, root, pin, proof):
        self.device = table.store.device
        columns = _manifest(root, pin, proof, len(table.store.whole))

        def allocate(column):
            return path_device._Bytes(column.size, self.device)

        # No byte is interpreted before SHA-256 and file-identity checks.
        code, offset, values = columns
        _, staged, _ = code.read(stage=allocate)
        offsets, _, _ = offset.read()
        levels, _, _ = values.read()
        require(
            staged.cursor == code.size == offsets[-1]
            and offsets[0] == offsets[1] == 0
            and np.all(offsets[1:] >= offsets[:-1])
            and levels[0] == 1
            and levels.min() > 0,
            "invalid route labels",
        )
        c = torch.diff(table.store.raw_off).amax()
        r = torch.diff(table.extra.raw).amax()
        self.width = triton.next_power_of_2(max(32, int(torch.maximum(c, r).item())))
        require(self.width <= 256, "unsupported drawing width")
        self.codes = staged.data
        self.offsets = path_device._upload(offsets)
        self.log = path_device._upload(np.log(levels.astype(np.float32)))


class Table(path_device.Table):
    """Fast FIT/receiver or exposed historical with both original offset policies."""

    def __init__(self, role, *, verify=False, stats=None):
        expected = binding(role)
        super().__init__(role, verify=verify, stats=stats)
        require(
            all(self.proof[key] == x for key, x in path_reader_fit.binding(role).items()),
            "unexpected upstream locations",
        )
        started = perf_counter()
        proof = path_counts_issue._binding(role)
        require(
            proof["bridge"] == self.proof["bridges"] and proof["two"] == self.proof["paths"],
            "crossed supplied physical keys",
        )
        self.counts = _Mounted(self, path_counts_issue.ROOT / role, expected["multiplicity"], proof)
        self.proof = dict(self.proof, multiplicity=expected["multiplicity"])
        self.joint = path_device._upload(self.offsets.joint)
        self.transfer = self.prior
        self.neighbors = yield_reader.cache(self.peaks)
        if stats is not None:
            stats.update(proof=self.proof, supplement_s=perf_counter() - started)


class EventTable(path_reader_issue.EventTable):
    """Use the original raw virtual rows for both full and products policies."""

    def __init__(self, virtual, *, role, policy):
        super().__init__(virtual, role=role, policy=policy)
        proof = observed_counts_issue.binding(role)
        require(
            virtual.role == role
            and virtual.policy == policy
            and virtual.sha256 == proof["bridge"]
            and proof["two"] == observed_two_channel_release.PIN,
            "crossed observed physical keys",
        )
        self.counts = _Mounted(
            self, observed_counts_issue.ROOT / role, getattr(observed_counts_release, role.upper()), proof
        )
        self.neighbors = yield_reader.cache(self.peaks)
