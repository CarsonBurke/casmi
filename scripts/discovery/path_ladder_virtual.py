"""Attach oriented neutral moments and exact primary-only ambiguity to a path table.

Use attach(t) for raw or supplied FIT, attach(t, role) on supplied eval and
attach(t, role, virtual) on observed eval. Existing batch and proof fields
stay unchanged. t.ladder(ids,b) returns uint8 [C,2,32] and t.primary(ids,b)
returns float32 [2*C] natural log counts in the same packed K1 order.
Pass rows.ids instead of physical ids when training on cross-formula FIT.
"""

from __future__ import annotations

from time import perf_counter

import numpy as np
import torch
import triton
import triton.language as tl

from scripts.discovery import path_archive, path_device
from scripts.discovery import path_ladder_table as ladder
from scripts.discovery import path_ladder_virtual_issue as issue
from scripts.discovery import path_primary_issue as primary
from scripts.discovery.refit_model_data import require

PIN = "eb2d86e3ebda1709aa64f2602cf5f67d99dbbb2b2188ad97f510869b4449f1a3"
PRIMARY = "83da1450c51070a2b0fa55c916c2c0ac1d452bdf3779335af10b22747964afba"
DEPENDENCIES = (
    issue,
    primary,
    ladder,
    *ladder.DEPENDENCIES,
    issue.fit_routes_two,
    issue.bridge,
    issue.marks,
    issue.operator,
)
EVENT_DEPENDENCIES = (*DEPENDENCIES, *(m for m in ladder.EVENT_DEPENDENCIES if m not in DEPENDENCIES))


@triton.jit
def _primary(
    IDS,
    START,
    INDEX,
    OFF,
    RAW,
    CODES,
    LOG,
    CAND,
    LIVE,
    OUT,
    C: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
):
    p = tl.program_id(0) * R + tl.arange(0, R)
    valid = tl.load(LIVE + p, p < C, False)
    cand = tl.load(CAND + p, valid, 0)
    q = cand // K
    pos = tl.load(IDS + q, valid, 0) * K + cand % K
    draw = tl.load(INDEX + pos, valid, 0)
    displacement = p + tl.load(START + q, valid, 0) - tl.load(OFF + pos, valid, 0)
    raw = tl.load(RAW + draw, valid, 0) + displacement
    code = tl.load(CODES + raw, valid, 0).to(tl.int32)
    x = tl.load(LOG + code)
    tl.store(OUT + 2 * p, x, p < C)
    tl.store(OUT + 2 * p + 1, x, p < C)


class Primary:
    def __init__(self, store, codes):
        require(
            codes.dtype == torch.uint8
            and codes.shape == (len(store.cuts),)
            and codes.device == store.c_off.device == store.raw_off.device == store.index.device
            and codes.is_contiguous()
            and store.index.is_contiguous(),
            "wrong primary count order",
        )
        self.store, self.codes = store, codes
        levels = np.log(np.maximum(1, np.arange(256, dtype=np.float32)))
        self.log = torch.from_numpy(levels).to(codes.device)

    def reference(self, ids, b):
        # Straight integer gather on direct addresses. Support CPU fixtures
        # and an independent device oracle without compacting live entries.
        K = self.store.width
        off = self.store.c_off
        base = ids * K
        lengths = off[base + K] - off[base]
        start = off[base + K] - lengths.cumsum(0, dtype=torch.int32)
        c = b.candidate
        q = c // K
        pos = base[q] + c % K
        draw = self.store.index.flatten()[pos]
        idx = torch.arange(len(c), device=c.device) + start[q] - off[pos] + self.store.raw_off[draw]
        if not len(self.codes):
            return torch.zeros(2 * len(c), device=c.device)
        code = self.codes[torch.where(b.cut_live, idx, 0)]
        return torch.where(b.cut_live, self.log[code.long()], 0.0).repeat_interleave(2)

    def __call__(self, ids, b):
        require(
            ids.ndim == 1
            and len(ids) > 0
            and ids.dtype == torch.int32
            and ids.is_contiguous()
            and ids.device == self.codes.device == b.candidate.device == b.cut_live.device
            and b.candidate.shape == b.cut_live.shape
            and b.candidate.is_contiguous()
            and b.cut_live.is_contiguous(),
            "expected ordered path row ids",
        )
        if not ids.is_cuda:
            return self.reference(ids, b)
        C = len(b.candidate)
        out = self.log.new_empty(2 * C)
        if C:
            with torch.cuda.device(ids.device):
                start = torch.empty_like(ids)
                K = self.store.width
                ladder._owners[(1,)](
                    ids, self.store.c_off, start, len(ids), K, triton.next_power_of_2(len(ids)), num_warps=1
                )
                _primary[(triton.cdiv(C, 256),)](
                    ids,
                    start,
                    self.store.index,
                    self.store.c_off,
                    self.store.raw_off,
                    self.codes,
                    self.log,
                    b.candidate,
                    b.cut_live,
                    out,
                    C,
                    K,
                    256,
                    num_warps=4,
                )
        return out


class _Block(path_device._Bytes):
    """A subspan of one immutable archive concatenation."""

    def __init__(self, x):
        self.data = x
        self.cursor = 0


def _mount(columns, device):
    x = torch.empty(sum(c.size for c in columns), dtype=torch.uint8, device=device)
    offset = 0
    for c in columns:
        part = _Block(x[offset : offset + c.size])
        c.read(lambda _, p=part: p)
        require(part.cursor == c.size, "short transport")
        offset += c.size
    return x


def _cross(store, proof):
    root = issue.ROOT / "issue"
    expected = issue.binding()
    doc = path_archive._receipt(root, PIN, expected)
    require(
        proof["menu"] == expected["menu"]
        and proof["bridges"] == expected["bridge"]
        and proof["paths"] == expected["paths"]
        and proof["virtual"] == doc["virtual"]
        and len(store.index) == doc["virtual"] + 1,
        "crossed virtual ladder support",
    )
    cols = path_archive._columns(
        "ladder",
        root,
        dict(alias=("<i4", (doc["occurrences"],)), moments=("u1", (doc["new"], 2, 32))),
        doc["files"],
    )
    _, prior = ladder._fit(ladder.physical.binding("fit"))
    require(prior.shape[0] == doc["levels"], "wrong previous transition interval")
    aliases = _mount(cols[:1], store.device).view(torch.int32)
    moments = _mount([prior, cols[1]], store.device).view(-1, 2, 32)
    return ladder.Ladder(store, aliases, moments)


def attach(table, role="fit", virtual=None, *, stats=None):
    """Return the same table with additive lookups. No mutation of table.proof."""
    start = perf_counter()
    require(role in primary.ROLES and role != "cross" and not hasattr(table, "primary"), "wrong table")
    doc = path_archive._receipt(primary.ROOT, PRIMARY, primary.binding())
    source = doc["binding"]["source"]
    if role in primary.observed_counts_issue.ROLES:
        require(
            virtual is not None
            and virtual.role == role
            and virtual.policy in ("full", "products")
            and virtual.sha256 == source[role],
            "wrong observed primary support",
        )
        key = role
    else:
        require(virtual is None and table.proof["role"] == role, "wrong supplied role")
        key = "cross" if role == "fit" and table.proof["paths"] == issue.PATHS else role
        require(table.proof["bridges"] == source[key], "wrong physical K1 support")
    spec = {k: ("u1", (v["cuts"],)) for k, v in doc["roles"].items()}
    cols = path_archive._columns("primary", primary.ROOT, spec, doc["files"])
    count = next(v for v in cols if v.path.name == key)
    store = table.store
    require(
        len(store.raw_off) == doc["roles"][key]["drawings"] + 1 and len(store.cuts) == count.size,
        "different physical dimensions",
    )
    prices = Primary(store, _mount([count], store.device))
    if key == "cross":
        require(not hasattr(table, "ladder"), "unexpected virtual ladder")
        moments = _cross(store, table.proof)
    elif not hasattr(table, "ladder"):
        if role == "fit":
            columns = ladder._fit(table.proof)
        else:
            policy = None if virtual is None else virtual.policy
            if virtual is None:
                # The original projection was signed with an additional
                # K1+K2 ambiguity table. Check that receipt binding against
                # this table's physical axes. No old count data are used.
                upstream = ladder.physical.binding(role)
                require(
                    all(
                        table.proof[k] == v
                        for k, v in upstream.items()
                        if k != "multiplicity" or k in table.proof
                    ),
                    "different supplied ladder release",
                )
            else:
                upstream = virtual
            columns = ladder.path_ladder_issue.columns(
                role, policy, getattr(ladder.path_ladder_release, role.upper()), upstream
            )
        moments = ladder._mount(store, columns)
    else:
        moments = table.ladder
    table.ladder = moments
    table.primary = prices
    if stats is not None:
        stats.update(primary_ladder_s=perf_counter() - start)
    return table
