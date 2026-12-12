"""Attach unsigned-byte neutral-transition moments to the existing path ABI.

The FIT archive is already indexed by expanded signed cut position. Evaluation
projections obey that same contract on their respective menus. Counts and
neighbors, priors and original batch tuple all retain their previous meaning.
"""

from __future__ import annotations

from time import perf_counter

import torch
import triton
import triton.language as tl

from casmi.inverse import trajectory_ladder
from scripts.discovery import (
    path_archive,
    path_device,
    path_ladder_issue,
    path_ladder_release,
    trajectory_ladder_fit,
    trajectory_ladder_inputs,
)
from scripts.discovery import path_multiplicity_table as physical
from scripts.discovery.refit_model_data import require

DEPENDENCIES = (
    physical,
    *physical.DEPENDENCIES,
    trajectory_ladder,
    trajectory_ladder_fit,
    trajectory_ladder_inputs,
)
EVENT_DEPENDENCIES = (
    *DEPENDENCIES,
    *[m for m in physical.EVENT_DEPENDENCIES if m not in physical.DEPENDENCIES],
    path_ladder_issue,
    path_ladder_release,
)
EVENT_AXES = True


def binding(role):
    source = physical.binding(role)
    pin = trajectory_ladder_fit.PIN if role == "fit" else getattr(path_ladder_release, role.upper())
    require(len(pin) == 64, "no signed ladder input")
    return dict(**source, ladder=pin)


@triton.jit
def _owners(IDS, CUT, START, B: tl.constexpr, K: tl.constexpr, W: tl.constexpr):
    block = tl.arange(0, W)
    src = tl.load(IDS + block, block < B, 0) * K
    begin = tl.load(CUT + src)
    end = tl.load(CUT + src + K)
    tl.store(START + block, end - tl.cumsum(end - begin, 0), block < B)


@triton.jit
def _rows(
    START,
    CANDIDATE,
    LIVE,
    ALIAS,
    MOMENTS,
    OUT,
    C: tl.constexpr,
    K: tl.constexpr,
    ROWS: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    active = tl.load(LIVE + row, row < C, False)
    pos = tl.load(CANDIDATE + row, active, 0)
    slot = row + tl.load(START + pos // K)
    group = tl.load(ALIAS + slot, active, 0)
    col = tl.arange(0, 8)
    # Copy all 64 bytes of both orientations together. Rows can alias.
    src = group[:, None] * 8 + col[None, :]
    dest = row[:, None] * 8 + col[None, :]
    tl.store(OUT + dest, tl.load(MOMENTS + src, active[:, None], 0), row[:, None] < C)


class Ladder:
    def __init__(self, store, alias, moments):
        require(
            alias.ndim == 1
            and alias.dtype == torch.int32
            and alias.is_contiguous()
            and moments.shape == (len(moments), 2, 32)
            and moments.dtype == torch.uint8
            and moments.is_contiguous()
            and moments.device == alias.device == store.c_off.device
            and len(alias) == int(store.cost[:, 0].sum())
            and 0 < len(moments) < 2**28,
            "incorrect physical ladder projection",
        )
        self.width = store.width
        self.c_off = store.c_off
        self.alias = alias
        self.moments = moments

    def __call__(self, ids, b):
        """Return uint8 [capacity,2,32] in b.cut order, with inactive rows zeroed."""
        require(
            ids.device == b.cut.device == self.alias.device
            and ids.ndim == 1
            and len(ids) > 0
            and ids.dtype == torch.int32
            and ids.is_contiguous(),
            "expected the same contiguous int32 owner indices as path batch",
        )
        if not ids.is_cuda:
            return trajectory_ladder.gather(ids, self.width, b, self.c_off, self.alias, self.moments)
        out = self.moments.new_empty((len(b.cut), 2, 32))
        if len(b.cut):
            start = torch.empty_like(ids)
            with torch.cuda.device(ids.device):
                _owners[(1,)](
                    ids,
                    self.c_off,
                    start,
                    len(ids),
                    self.width,
                    triton.next_power_of_2(len(ids)),
                    num_warps=1,
                )
                _rows[(triton.cdiv(len(b.cut), 64),)](
                    start,
                    b.candidate,
                    b.cut_live,
                    self.alias,
                    self.moments.view(torch.int64),
                    out.view(torch.int64),
                    len(b.cut),
                    self.width,
                    64,
                    num_warps=2,
                )
        return out


def _mount(store, columns):
    def stage(column):
        return path_device._Bytes(column.size, store.device)

    def read(column):
        _, value, _ = column.read(stage)
        require(value.cursor == column.size, "incomplete neutral payload")
        return value.data

    # path_archive checks physical identity and SHA of the actual transferred
    # bytes before interpreting either dense tensor.
    alias, moments = map(read, columns)
    return Ladder(store, alias.view(torch.int32), moments.view(-1, 2, 32))


def _fit(upstream):
    fields, doc = trajectory_ladder_inputs.load("fit", trajectory_ladder_fit.PIN)
    source = doc["binding"]
    require(
        source["role"] == "fit"
        and source["menu"] == upstream["menu"]
        and source["bridge"] == upstream["bridges"]
        and source["ions"] == upstream["ions"],
        "crossed FIT physical release",
    )
    return [
        path_archive.Column(
            "ladder",
            trajectory_ladder_inputs.ROOT / "inputs-fit" / name,
            doc["files"][name][-1],
            fields[name].dtype.str,
            fields[name].shape,
        )
        for name in ("alias", "moments")
    ]


class Table(physical.Table):
    def __init__(self, role, *, verify=False, stats=None):
        expected = binding(role)
        super().__init__(role, verify=verify, stats=stats)
        started = perf_counter()
        columns = (
            _fit(self.proof)
            if role == "fit"
            else path_ladder_issue.columns(role, None, expected["ladder"], self.proof)
        )
        self.ladder = _mount(self.store, columns)
        self.proof = dict(self.proof, ladder=expected["ladder"])
        if stats is not None:
            stats.update(proof=self.proof, ladder_s=perf_counter() - started)


class EventTable(physical.EventTable):
    def __init__(self, virtual, *, role, policy):
        super().__init__(virtual, role=role, policy=policy)
        pin = getattr(path_ladder_release, role.upper())
        columns = path_ladder_issue.columns(role, policy, pin, virtual)
        self.ladder = _mount(self.store, columns)
