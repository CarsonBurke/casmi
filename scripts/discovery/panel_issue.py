"""One label-free Direct comparison, with a separately pinned issue digest.

Supply the acquisition release and grouping commitments before generating any
proposals. The caller authenticates the physical bytes, spelling index and
loaders used by the three callbacks. Parent receipts bind each fitted source.
The portable judge needs only the closed output directory and external SHA.
"""

from __future__ import annotations

import hashlib
import json
import re
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np

from casmi.eval.replay import require
from casmi.v35 import ranking
from scripts.discovery import direct_issue, live_inverse, panel_ancestry
from scripts.v34 import slate_response

SCHEMA = "casmi.board.panel-issue.v1"
ROLES = ("direct", "forward", "reader", "search", "spec2fp", "writer")
_OPAQUE = re.compile("[0-9a-f]{20,64}").fullmatch


def _json(document):
    return (json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _digest(value):
    require(type(value) is str and re.fullmatch("[0-9a-f]{64}", value), "expected external SHA-256")
    return value


class Group(NamedTuple):
    owner: str
    scans: tuple[str, ...]


def grouping(groups):
    """Commit the ordered acquisition axis independently, including empty slates."""
    require(type(groups) is tuple and groups, "expected ordered acquisition groups")
    owners, scans = set(), set()
    for group in groups:
        require(
            type(group) is Group
            and type(group.owner) is str
            and _OPAQUE(group.owner)
            and group.owner not in owners
            and type(group.scans) is tuple
            and group.scans,
            "invalid or duplicate acquisition owner",
        )
        owners.add(group.owner)
        for scan in group.scans:
            require(type(scan) is str and _OPAQUE(scan) and scan not in scans, "invalid or duplicate scan")
            scans.add(scan)
    return _sha(_json(groups))


class Primary(NamedTuple):
    hit: live_inverse.SearchHit
    ll_E: float
    c1_term: float
    log_pi: float
    channel_term: float


class Proposals(NamedTuple):
    group: Group
    primary: tuple[Primary, ...]
    writer: tuple  # ordered LiveWriter Proposal objects
    projection: direct_issue.InverseProjection
    encoding: object


class Slot(NamedTuple):
    owner: str
    key: str
    drawing: str


class Response(NamedTuple):
    """Axis and actual V34 RawReader score columns, before rank exchange."""

    groups: tuple[Group, ...]
    slots: tuple[Slot, ...]
    n_scans: np.ndarray
    conditional: np.ndarray


def _clear(slate, best):
    """Change only the rank, gap and single-source fallback. Never retrim the slate."""
    if not best:
        return slate
    scores = np.sort(np.fromiter(best.values(), np.float64))
    idx = np.flatnonzero(np.isfinite(slate.search_rank))
    values = np.array([best[slate.keys[i]] for i in idx])
    left, right = (scores.searchsorted(values, side=side) for side in ("left", "right"))
    rank = len(scores) + 0.5 - 0.5 * (left + right)
    other = copy(slate)
    other.search_score = slate.search_score.copy()
    other.search_rank = slate.search_rank.copy()
    other.origin = slate.origin.copy()
    other.search_score[idx] = values
    other.search_rank[idx] = rank
    other.origin[idx, 0] = -np.log(rank)
    other.origin[idx, 1] = -np.log1p(scores[-1] - values)
    return other


def _controls(p, issuer):
    """Retain the native winning drawing and inverse evidence in both controls."""
    require(type(p.primary) is tuple and type(p.writer) is tuple, "bad offers")
    best = {}
    for row in p.primary:
        require(type(row) is Primary and type(row.hit) is live_inverse.SearchHit, "bad search record")
        hit = row.hit
        if hit.is_alt_precursor_hyp == 1:
            continue
        terms = tuple(map(direct_issue._number, row[1:]))
        require(abs(sum(terms) - hit.score) < 1e-11, "primary decomposition drift")
        best[hit.key] = max(best.get(hit.key, -np.inf), terms[0] + terms[1])
    result = live_inverse.resolve((row.hit for row in p.primary), p.writer, p.projection, p.encoding)
    slate = result.slate
    full = issuer.score(slate, result.evidence)
    cleared = issuer.score(_clear(slate, best), result.evidence)
    origin = np.where(np.isfinite(slate.writer_rank), np.where(np.isfinite(slate.search_rank), 1, 2), 0)
    return result, full, cleared, origin


def _exchange(start, keys, base, conditional, supported, partition):
    incumbent = ranking.validate(start, keys, base)
    proposal = partition.allocate(base, (base + conditional) * 0.5)
    return incumbent.apply(proposal, supported).scores


@dataclass(frozen=True, slots=True)
class Issue:
    """Flat arrays share one retained slot axis. Start includes the terminal offset."""

    sha: str
    lineage: bytes
    owner: np.ndarray
    scan_count: np.ndarray
    scans: tuple[str, ...]
    start: np.ndarray
    keys: np.ndarray
    drawings: tuple[str, ...]
    formulas: tuple[str, ...]
    origin: np.ndarray  # 0 primary, 1 shared, 2 Writer only
    n_scans: np.ndarray
    conditional: np.ndarray
    supported: np.ndarray
    fallback: np.ndarray
    direct: np.ndarray
    treatment: np.ndarray
    direct_cleared: np.ndarray
    treatment_cleared: np.ndarray


_TYPES = {
    "scan_count": "<i8",
    "start": "<i8",
    "origin": "u1",
    "n_scans": "<i8",
    "conditional": "<f8",
    "supported": "?",
    "fallback": "?",
    "direct": "<f8",
    "direct_cleared": "<f8",
    "treatment": "<f8",
    "treatment_cleared": "<f8",
}
_TEXT = ("owner", "scans", "keys", "drawings", "formulas")
_FILES = {"roster.json", *(name + ".bin" for name in _TYPES)}


def _code():
    modules = (direct_issue, live_inverse, panel_ancestry, ranking, slate_response)
    files = {m.__name__: Path(m.__file__) for m in modules}
    files["issuer"] = Path(__file__)
    return {name: _sha(file.read_bytes()) for name, file in files.items()}


def _receipt(lineage, files):
    return _json(
        dict(
            schema=SCHEMA,
            lineage=json.loads(lineage),
            code=_code(),
            allow_evaluation=False,
            allow_promotion=False,
            files={name: _sha(blob) for name, blob in files.items()},
        )
    )


def _files(text, arrays):
    files = {"roster.json": _json(text)}
    for name, dtype in _TYPES.items():
        a = arrays[name]
        require(a.ndim == 1 and a.dtype == np.dtype(dtype), f"invalid array {name}")
        files[name + ".bin"] = a.tobytes()
    return files


def _inspect(x):
    lineage = json.loads(x.lineage)
    require(
        set(lineage) == {"acquisitions", "grouping", "index", "parents"}
        and set(lineage["parents"]) == set(ROLES)
        and x.lineage == _json(lineage),
        "incomplete issuer lineage",
    )
    for name in ("acquisitions", "grouping", "index"):
        _digest(lineage[name])
    for parent in lineage["parents"].values():
        require(set(parent) == {"artifact", "receipt"}, "missing producer digest")
        _digest(parent["artifact"])
        _digest(parent["receipt"])

    n, k = len(x.owner), len(x.keys)
    require(
        x.scan_count.shape == x.fallback.shape == (n,)
        and x.start.shape == (n + 1,)
        and np.all((x.scan_count > 0) & (x.scan_count <= len(x.scans)))
        and x.scan_count.sum() == len(x.scans),
        "wrong acquisition shape",
    )
    offsets = np.r_[0, x.scan_count.cumsum()]
    groups = tuple(
        Group(str(o), x.scans[a:b]) for o, a, b in zip(x.owner, offsets[:-1], offsets[1:], strict=True)
    )
    require(grouping(groups) == lineage["grouping"], "changed acquisition axis")
    for name in _TYPES.keys() - {"scan_count", "start", "fallback"}:
        require(getattr(x, name).shape == (k,), f"changed slot count {name}")
    require(len(x.drawings) == len(x.formulas) == k and (x.origin <= 2).all(), "invalid candidate metadata")
    seen = {}
    for key, drawing, formula in zip(x.keys, x.drawings, x.formulas, strict=True):
        direct_issue._key(key)
        require(
            all(type(s) is str and re.fullmatch("[!-~]+", s) for s in (drawing, formula))
            and ";" not in drawing
            and seen.setdefault(drawing, (key, formula)) == (key, formula),
            "invalid or conflicting drawing",
        )
    require(
        x.start[0] == 0 and x.start[-1] == k and (x.start[1:] >= x.start[:-1]).all(),
        "invalid slot pointers",
    )
    owner = np.repeat(np.arange(n), np.diff(x.start))
    require(
        np.all((x.n_scans >= 0) & (x.n_scans <= x.scan_count[owner]))
        and np.array_equal(x.supported, x.n_scans > 0)
        and np.isfinite(x.conditional).all()
        and (x.conditional[~x.supported] == 0).all()
        and np.array_equal(x.fallback, np.bincount(owner[x.supported], minlength=n) == 0),
        "wrong support or fallback",
    )
    partition = slate_response.Partition(x.supported, owner, np.asarray(x.formulas, dtype=str))
    for base, issued in ((x.direct, x.treatment), (x.direct_cleared, x.treatment_cleared)):
        expected = _exchange(x.start, x.keys, base, x.conditional, x.supported, partition)
        require(np.array_equal(issued, expected), "changed rank exchange")


def validate(issue, sha256):
    """Check an already loaded Issue against an independently supplied digest."""
    require(type(issue) is Issue and issue.sha == _digest(sha256), "wrong issue identity")
    arrays = {name: getattr(issue, name) for name in _TYPES}
    text = {name: getattr(issue, name) for name in _TEXT}
    for name in ("keys", "owner"):
        a = text[name]
        require(a.dtype.kind == "U" and a.ndim == 1 and not a.flags.writeable, "invalid text axis")
        text[name] = a.tolist()
    require(all(not a.flags.writeable for a in arrays.values()), "mutable score axis")
    require(all(type(text[name]) is tuple for name in ("scans", "drawings", "formulas")), "mutable roster")
    require(_sha(_receipt(issue.lineage, _files(text, arrays))) == sha256, "changed issue contents")
    _inspect(issue)


def _decode(doc, blobs):
    spec = json.loads(doc)
    lineage = _json(spec["lineage"])
    require(_receipt(lineage, blobs) == doc, "changed issue payload or code")
    text = json.loads(blobs["roster.json"])
    require(set(text) == set(_TEXT) and _json(text) == blobs["roster.json"], "wrong roster fields")
    for name in _TEXT:
        require(
            type(text[name]) is list and all(type(s) is str and "\x00" not in s for s in text[name]),
            "bad text metadata",
        )
        if name in ("keys", "owner"):
            col = np.asarray(text[name], dtype=str)
            text[name] = np.frombuffer(col.tobytes(), dtype=col.dtype)
        else:
            text[name] = tuple(text[name])
    arrays = {name: np.frombuffer(blobs[name + ".bin"], dtype=dtype) for name, dtype in _TYPES.items()}
    x = Issue(_sha(doc), lineage, **text, **arrays)
    _inspect(x)
    return x


def load(root, sha256):
    """No implicit latest receipt or producer paths. All loaded arrays are immutable."""
    root = Path(root)
    _digest(sha256)
    require(root.is_dir() and not root.is_symlink(), "invalid issue directory")
    paths = tuple(root.iterdir())
    require(
        {p.name for p in paths} == _FILES | {"receipt.json"}
        and all(p.is_file() and not p.is_symlink() for p in paths),
        "changed issue inventory",
    )
    doc = (root / "receipt.json").read_bytes()
    require(_sha(doc) == sha256, "wrong issue receipt")
    return _decode(doc, {name: (root / name).read_bytes() for name in _FILES})


def publish(
    root,
    *,
    groups,
    grouping_sha256,
    acquisitions_sha256,
    index_sha256,
    parents,
    sources,
    packet,
    propose,
    lookup,
    reader,
):
    """Publish once and return the digest to record outside the judge directory.

    'propose(group)' returns Proposals with the input group and all primary rows before the cutoff.
    'lookup(drawings)' returns (key, formula) for each exact spelling from the
    authenticated drawing store. 'reader(groups, slots)' returns Response with
    the acquisition grouping, slot axis, scan counts and conditional logits in
    that same order. Return the actual axes from the respective producers.
    All callbacks are supplied by the trusted inference process.
    """
    root = Path(root)
    require(not root.exists() and not root.is_symlink(), "issue already exists")
    sources_at_start = _code()
    require(grouping(groups) == _digest(grouping_sha256), "changed acquisition grouping")
    require(set(parents) == set(ROLES), "missing parent role")
    verified = panel_ancestry.verify(parents=parents, **sources)
    lineage = _json(
        dict(
            acquisitions=_digest(acquisitions_sha256),
            grouping=grouping_sha256,
            index=_digest(index_sha256),
            parents={
                k: dict(artifact=_digest(verified[k]), receipt=_digest(parents[k].receipt_sha256))
                for k in ROLES
            },
        )
    )
    require(type(packet) is bytes and _sha(packet) == verified["direct"], "wrong Direct packet")
    issuer = direct_issue.DirectIssuer(packet)
    slots, origin, full, cleared = [], [], [], []
    start = [0]
    for group in groups:
        proposals = propose(group)
        require(type(proposals) is Proposals and proposals.group == group, "wrong proposal group")
        result, d, c, source = _controls(proposals, issuer)
        slots.extend(Slot(group.owner, key, result.drawings[key]) for key in result.slate.keys)
        full.append(d)
        cleared.append(c)
        origin.append(source)
        start.append(len(slots))
    names = tuple(dict.fromkeys(slot.drawing for slot in slots))
    descriptors = lookup(names) if names else {}
    formulas = []
    for slot in slots:
        require(slot.drawing in descriptors, "missing exact spelling")
        key, formula = descriptors[slot.drawing]
        require(key == slot.key, "canonical drawing mismatch")
        formulas.append(formula)

    slots = tuple(slots)
    obs = reader(groups, slots) if slots else Response(groups, (), np.empty(0, np.int64), np.empty(0))
    require(
        type(obs) is Response and obs.groups == groups and obs.slots == slots,
        "reader changed acquisition group, slot order or drawing",
    )
    counts, values = obs.n_scans, obs.conditional
    require(
        counts.dtype.kind in "iu"
        and values.dtype == np.float64
        and counts.shape == values.shape == (len(slots),)
        and np.all((counts >= 0) & (counts <= np.iinfo(np.int64).max)),
        "wrong reader score shape or type",
    )
    valid = counts > 0
    require(np.isfinite(values[valid]).all() and np.isnan(values[~valid]).all(), "wrong reader support")
    start = np.asarray(start, np.int64)
    owners = np.repeat(np.arange(len(groups)), np.diff(start))
    scan_count = np.asarray([len(g.scans) for g in groups], np.int64)
    require((counts <= scan_count[owners]).all(), "impossible reader scan count")
    text = dict(
        owner=[g.owner for g in groups],
        scans=[s for g in groups for s in g.scans],
        keys=[s.key for s in slots],
        drawings=[s.drawing for s in slots],
        formulas=formulas,
    )
    arrays = dict(
        scan_count=scan_count,
        start=start,
        origin=np.concatenate(origin).astype(np.uint8),
        n_scans=counts.astype(np.int64),
        conditional=np.where(valid, values, 0.0),
        supported=valid,
        fallback=np.bincount(owners[valid], minlength=len(groups)) == 0,
        direct=np.concatenate(full),
        direct_cleared=np.concatenate(cleared),
    )
    partition = slate_response.Partition(valid, owners, np.asarray(formulas, dtype=str))
    for suffix in ("", "_cleared"):
        arrays["treatment" + suffix] = _exchange(
            start, text["keys"], arrays["direct" + suffix], arrays["conditional"], valid, partition
        )
    files = _files(text, arrays)
    doc = _receipt(lineage, files)
    require(json.loads(doc)["code"] == sources_at_start, "producer source changed during issue")
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "publish"
        stage.mkdir()
        for name, blob in files.items():
            (stage / name).write_bytes(blob)
        (stage / "receipt.json").write_bytes(doc)
        digest = _sha(doc)
        load(stage, digest)
        stage.rename(root)
    return digest
