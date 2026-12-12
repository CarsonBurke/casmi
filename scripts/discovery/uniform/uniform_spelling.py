"""Source-independent as-drawn SMILES traversal on the pinned V5 development inputs.

Only the projected graph goes into the spelling rule. Opaque owner IDs, raw traversal
and elemental vectors are retained for binding, support checks and comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numba import njit

from casmi import usage
from casmi.cache import random_access, release_random
from casmi.chem import ELEMENT_INDEX, ELEMENTS
from casmi.eval.replay import require
from casmi.molstore import mol_cache
from casmi.structure import certify
from scripts.discovery import density_collisions as archive
from scripts.discovery import density_inputs as original
from scripts.discovery.system_policy import ORDER, SLOTS

ROOT = Path("data/tmp/discovery_uniform_spelling_20261211")
GRAPH = Path("data/tmp/v34_slate_20261211")
GRAPH_SHA = "7bf65f436df727abeb94423281bbb35d171189f98bbf9459db30088c61932617"
PREP_SHA = "f32c8ef004988237938c3f1ad2a04d02defe3768c66f0e81d4bd4891620fa5b4"
H = ELEMENT_INDEX["H"]
N, LIMIT = 34615, 162


def _digest(value):
    return hashlib.sha256(value).hexdigest()


def _read(path, sha):
    require(not path.parent.is_symlink() and not path.is_symlink(), "unexpected symlink")
    raw = path.read_bytes()
    require(_digest(raw) == sha, f"binding differs for {path.name}")
    return raw


def _base():
    require(archive.PREP == PREP_SHA and not archive.ROOT.is_symlink(), "different spelling preparation")
    _read(archive.ROOT / "prep.json", PREP_SHA)
    owner, tokens, length, formula = archive.prepared()
    arrays = dict(slot_owner=owner, tokens=tokens, length=length, formula=formula)
    for name, value in arrays.items():
        require(_digest(value) == archive.PINS[name], f"raw projection mismatch: {name}")
    return original.Inputs(owner, formula, tokens, length, SLOTS, ORDER)


@dataclass
class Graphs:
    """One record per distinct supported physical row, with local atom numbers."""

    atom: np.ndarray
    ends: np.ndarray
    order: np.ndarray
    aoff: np.ndarray
    boff: np.ndarray
    first: np.ndarray
    inverse: np.ndarray


def _graph_rows():
    meta = json.loads(_read(GRAPH / "receipt.json", GRAPH_SHA))
    rows = np.load(
        io.BytesIO(_read(GRAPH / "mol_rows.npy", meta["files"]["mol_rows.npy"])), allow_pickle=False
    )
    require(
        meta["schema"] == "casmi.v34.slate-inputs.v1"
        and meta["slots"] == SLOTS
        and meta["allow_promotion"] is False
        and rows.shape == (N,)
        and rows.dtype == np.int64
        and np.all(rows >= 0)
        and len(np.unique(rows)) == 34387,
        "changed physical projection",
    )
    return rows, meta["store"]


def _take(off, rows, *fields):
    """Coalesced gather from sorted rows. Release sparse mapped pages between chunks."""
    sizes = off[rows + 1] - off[rows]
    offsets = np.r_[0, sizes.cumsum()].astype(np.int64)
    out = [np.empty((offsets[-1], *v.shape[1:]), v.dtype) for v in fields]
    for lo in range(0, len(rows), 2048):
        hi = min(len(rows), lo + 2048)
        sl = slice(offsets[lo], offsets[hi])
        indices = np.arange(sl.start, sl.stop) + np.repeat(off[rows[lo:hi]] - offsets[lo:hi], sizes[lo:hi])
        for dest, field in zip(out, fields, strict=True):
            dest[sl] = field[indices]
        release_random()
    return (offsets, *out)


def _graphs(live):
    rows, store = _graph_rows()
    cache = mol_cache()
    require(cache.root.name == store, "wrong graph store")
    col = cache.columns()
    use = ("status", "atom_off", "bond_off", "atom_feat", "bond_feat", "bonds")
    for k in use:
        random_access(col[k])
    try:
        require((col["status"][rows] < 2).all(), "unavailable graph row")
        uniq, first, inverse = np.unique(rows[live], return_index=True, return_inverse=True)
        aoff, atom = _take(col["atom_off"], uniq, col["atom_feat"])
        boff, ends, bonds = _take(col["bond_off"], uniq, col["bonds"], col["bond_feat"])
        require((np.diff(aoff) > 0).all() and (np.diff(aoff) <= 128).all(), "bad atom offsets")
        return Graphs(
            atom, ends, bonds[:, 0].copy(), aoff, boff, np.flatnonzero(live)[first], inverse.ravel()
        )
    finally:
        release_random()


def _inventory(g, data, vocab):
    count = np.diff(g.aoff)
    slot = g.first
    live = data.length > 0
    elem = g.atom[:, 0]
    counts = np.bincount(
        np.repeat(np.arange(len(slot)), count) * len(ELEMENTS) + elem, minlength=len(slot) * len(ELEMENTS)
    ).reshape(len(slot), -1)
    counts[:, H] += np.add.reduceat(g.atom[:, 2].astype(np.int64), g.aoff[:-1])
    delta = counts[g.inverse] - data.formula[live]
    heavy = np.delete(delta, H, axis=1)
    atoms = vocab.atoms().sum(1)
    are_atoms = atoms[data.tokens[slot]] != 0
    require(np.array_equal(are_atoms.sum(1), count), "drawing size mismatch")
    raw = data.tokens[slot][are_atoms]
    raw_elements = np.array([ELEMENT_INDEX[s] for s in original.HEAVY])[vocab.atoms().argmax(1)]

    def graphs_with(what):
        return int(np.logical_or.reduceat(what, g.aoff[:-1])[g.inverse].sum())

    offsets = np.repeat(g.aoff[:-1], np.diff(g.boff))
    require(
        np.all(g.ends >= 0) and (g.ends < np.repeat(count, np.diff(g.boff))[:, None]).all(),
        "endpoints outside graph",
    )
    ends = g.ends + offsets[:, None]
    dynamic = np.column_stack((raw, g.atom[:, [0, 2, 3, 4, 8]]))
    pattern, freq = np.unique(dynamic, axis=0, return_counts=True)
    return dict(
        supported=int(live.sum()),
        distinct=len(count),
        atoms=len(elem),
        bonds=len(g.order),
        hydrogen_delta=archive.histogram(delta[:, H]),
        heavy_mismatch=int(heavy.any(axis=1).sum()),
        order_mismatch=graphs_with(raw_elements[raw] != elem),
        clipped_charge=graphs_with(np.abs(g.atom[:, 3] - 2) == 2),
        clipped_h=graphs_with(g.atom[:, 2] == 4),
        hydrogen_node=graphs_with(elem == H),
        bond_types=archive.histogram(g.order),
        malformed_aromatic=int(((g.order == 4) & (~g.atom[ends, 4].astype(bool).all(1))).sum()),
        patterns=[
            (vocab.tokens[i], ELEMENTS[e], int(h), int(c) - 2, int(a), int(v), int(k))
            for (i, e, h, c, a, v), k in zip(pattern, freq, strict=True)
        ],
    )


def inventory():
    vocab, _, _ = original._manifest()
    data = _base()
    graph = _graphs(data.length > 0)
    return _inventory(graph, data, vocab)


# Canonical labels encode the graph's exact atom features above the emitted token.
# Bit positions 8, 9, 12, 15, 18 and 25 hold aromatic, H, shifted charge,
# valence, atomic number and degree, respectively. No source atom index enters.
Z = dict(C=6, N=7, O=8, F=9, P=15, S=16, Cl=17, Br=35, I=53)
VALENCE = dict(C=(4,), N=(3,), O=(2,), F=(1,), P=(3, 5), S=(2, 4, 6), Cl=(1,), Br=(1,), I=(1, 3))
AROMATIC = {("C", 4): "c", ("N", 3): "n", ("O", 2): "o", ("S", 2): "s", ("P", 3): "p"}


def _atom_name(e, h, q, ar, valence):
    if e not in Z or not 0 <= h < 4 or abs(q) > 1 or valence < h:
        return ""
    if q:
        # Every charge is explicit, including H and aromaticity. Unrepresented
        # states (in particular [n-]) fail the vocabulary lookup below.
        elem = e.lower() if ar else e
        suffix = ("", "H", "H2", "H3")[h]
        return f"[{elem}{suffix}{'+' if q == 1 else '-'}]"
    if ar:
        if e == "N" and h == 1 and valence == 3:
            return "[nH]"
        if h > int(e == "C"):
            return ""
        return AROMATIC.get((e, valence), "")
    if valence in VALENCE[e]:
        return e
    # Undercoordinated atoms must keep the exact bracket form.
    return {("C", 0, 2): "[C]", ("C", 1, 2): "[CH]", ("N", 0, 1): "[N]"}.get((e, h, valence), "")


def _tables(vocab):
    import re

    require(len(vocab.tokens) <= 256 and vocab.tokens[:3] == ("<pad>", "<bos>", "<eos>"), "bad specials")
    tok = vocab.index
    punct = np.array(
        [tok[k] for k in ("(", ")", "-", "=", "#", *(str(i) for i in range(1, 10)), "%10", "%11", "%12")],
        np.int64,
    )
    labels = np.zeros((len(ELEMENTS), 5, 5, 2, 7), np.int64)
    for e, z in Z.items():
        for h in range(4):
            for q in (-1, 0, 1):
                for ar in (0, 1):
                    for v in range(7):
                        name = _atom_name(e, h, q, ar, v)
                        if name in tok:
                            labels[ELEMENT_INDEX[e], h, q + 2, ar, v] = (
                                (z << 18) | (v << 15) | ((q + 2) << 12) | (h << 9) | (ar << 8) | tok[name]
                            )
    # Decode lexical values independently, including explicit [H] states.
    read = np.zeros((len(vocab.tokens), 5), np.int64)
    for i, t in enumerate(vocab.tokens):
        if t in Z or t in ("c", "n", "o", "p", "s"):
            read[i, :4] = (Z[t.capitalize()], int(t.islower()), -1, 2)
        elif t.startswith("["):
            m = re.fullmatch(r"\[([CNOSPcn])(?:H([23]?))?([+-]?)\]", t)
            require(m is not None, "unknown explicit atom grammar")
            e, h, c = m.groups()
            read[i, :4] = (
                Z[e.upper()],
                int(e.islower()),
                0 if h is None else int(h or 1),
                2 + {"": 0, "+": 1, "-": -1}[c],
            )
    for j, k in enumerate(punct[5:]):
        read[k, 4] = j + 1
    return labels, punct, read


def _labels(atom, law):
    require(atom.ndim == 2 and atom.shape[1] == 9, "bad graph atom features")
    for col, cut in zip((0, 2, 3, 4, 8), law.shape, strict=True):
        require((atom[:, col] >= 0).all() and (atom[:, col] < cut).all(), "unknown atom metadata")
    low = law[atom[:, 0], atom[:, 2], atom[:, 3], atom[:, 4], atom[:, 8]]
    return low | (atom[:, 1].astype(np.int64) << 25)


@njit(cache=True)
def _write(cert, punct):
    """Deterministic DFS and ring allocation. Return the traversal and a proof permutation."""
    n = cert[0]
    labels = cert[1 : n + 1]
    bonds = cert[1 + n :]
    ends = np.empty((len(bonds), 2), np.int64)
    kinds = np.empty(len(bonds), np.int64)
    for i, x in enumerate(bonds):
        ij, kind = x // 8, x % 8
        ends[i, 0], ends[i, 1], kinds[i] = ij // n, ij % n, kind
    # The canonical certificate lists (i,j) in ascending order with i<j.
    # Therefore the CSR produced in this order has sorted neighbors at each vertex.
    off, nbr, edge = certify.csr_of(n, ends, kinds)
    pos = np.full(n, -1, np.int64)
    order = np.empty(n, np.int64)
    parent = np.full(n, -1, np.int64)
    parent_kind = np.zeros(n, np.int64)
    children = np.zeros(n, np.int64)
    at = off[:-1].copy()
    pos[0], order[0], v, size = 0, 0, 0, 1
    while v >= 0:
        if at[v] == off[v + 1]:
            v = parent[v]
            continue
        e = at[v]
        at[v] += 1
        w = nbr[e]
        if pos[w] >= 0:
            continue
        parent[w], parent_kind[w] = v, edge[e]
        children[v] += 1
        pos[w], order[size] = size, w
        v, size = w, size + 1
    # At most n atoms, two brackets per branch, two ring tokens per non-tree
    # edge, one explicit bond token per edge and BOS/EOS.
    out = np.empty(3 * n + 3 * len(bonds) + 2, np.uint8)
    if size != n:
        return out[:0], order, 3
    out[0] = 1
    p = 1
    close = np.zeros(n, np.bool_)
    # Every non-tree edge is active from its first visited atom to its last.
    pending = np.full(13, -1, np.int64)
    dest = np.full(13, -1, np.int64)
    for i in range(n):
        v = order[i]
        a = parent[v]
        if a >= 0:
            children[a] -= 1
            if children[a] > 0:
                close[v] = True
                out[p] = punct[0]
                p += 1
            kind = parent_kind[v]
            if kind == 2 or kind == 3 or (kind == 1 and (labels[a] & labels[v] & 256) != 0):
                out[p] = punct[kind + 1]
                p += 1
        out[p] = labels[v] & 255
        p += 1
        # Close before opening. Do not reuse a digit on the very same atom.
        freed = 0
        for e in range(off[v], off[v + 1]):
            w = nbr[e]
            if w == a or pos[w] > i:
                continue
            ring = 1
            while ring <= 12 and (pending[ring] != w or dest[ring] != v):
                ring += 1
            if ring > 12:
                raise ValueError("missing ring opening")
            kind = edge[e]
            if kind == 2 or kind == 3 or (kind == 1 and (labels[w] & labels[v] & 256) != 0):
                out[p] = punct[kind + 1]
                p += 1
            out[p] = punct[4 + ring]
            p += 1
            freed |= 1 << ring
        for e in range(off[v], off[v + 1]):
            w = nbr[e]
            if parent[w] == v or pos[w] < i:
                continue
            ring = 1
            while ring <= 12 and pending[ring] >= 0:
                ring += 1
            if ring > 12:
                return out[:0], order, 4
            pending[ring], dest[ring] = v, w
            out[p] = punct[4 + ring]
            p += 1
        if freed:
            for ring in range(1, 13):
                if freed & (1 << ring):
                    pending[ring] = -1
        until = parent[order[i + 1]] if i + 1 < n else -1
        while v != until:
            if close[v]:
                out[p] = punct[1]
                p += 1
            v = parent[v]
    out[p] = 2
    return out[: p + 1], order, 0


@njit(cache=True)
def _verified(cert, seq, perm, punct, read):
    """Read grammar from scratch and consume each canonical edge exactly once."""
    n = cert[0]
    if len(seq) < 3 or seq[0] != 1 or seq[-1] != 2 or len(perm) != n:
        return False
    labels = cert[1 : 1 + n]
    adjacency = np.zeros((n, n), np.uint8)
    need = len(cert) - 1 - n
    for x in cert[1 + n :]:
        ij, kind = x // 8, x % 8
        a, b = ij // n, ij % n
        if b <= a or kind < 1 or kind > 4 or adjacency[a, b] != 0:
            return False
        adjacency[a, b], adjacency[b, a] = kind, kind
    stack = np.empty(n, np.int64)
    rings = np.full(13, -1, np.int64)
    seen = np.zeros(n, np.uint8)
    degree = np.zeros(n, np.int64)
    triple = np.zeros(n, np.bool_)
    valence = np.zeros(n, np.int64)
    branch, depth, previous, marker, count = False, 0, -1, 0, 0
    for token in seq[1:-1]:
        if token >= len(read):
            return False
        z, ar, h, q, ring = read[token]
        if token == punct[0]:
            if previous < 0 or branch or marker != 0 or depth >= n:
                return False
            stack[depth] = previous
            depth += 1
            branch = True
            continue
        if token == punct[1]:
            if depth == 0 or branch or marker != 0:
                return False
            depth -= 1
            previous = stack[depth]
            continue
        if token == punct[2] or token == punct[3] or token == punct[4]:
            if previous < 0 or marker != 0:
                return False
            marker = 1 if token == punct[2] else (2 if token == punct[3] else 3)
            continue
        a = previous
        if ring:
            if a < 0 or branch:
                return False
            b = rings[ring]
            if b < 0:
                if marker != 0:
                    return False
                rings[ring] = a
                continue
            rings[ring] = -1
        elif z:
            if count >= n:
                return False
            b = perm[count]
            if b < 0 or b >= n or seen[b]:
                return False
            seen[b] = 1
            count += 1
            label = labels[b]
            if (
                (label & 255) != token
                or ((label >> 18) & 127) != z
                or ((label >> 8) & 1) != ar
                or ((label >> 12) & 7) != q
            ):
                return False
            if h >= 0 and ((label >> 9) & 7) != h:
                return False
            previous, branch = b, False
            if a < 0:
                continue
        else:
            return False
        if marker == 0:
            marker = 4 if (labels[a] & labels[b] & 256) != 0 else 1
        if a == b or adjacency[a, b] != marker:
            return False
        adjacency[a, b], adjacency[b, a] = 0, 0
        degree[a] += 1
        degree[b] += 1
        valence[a] += marker
        valence[b] += marker
        if marker == 3:
            triple[a] = triple[b] = True
        marker = 0
        need -= 1
    if count != n or need != 0 or depth != 0 or marker != 0 or branch or (rings >= 0).any():
        return False
    for i in range(n):
        label = labels[i]
        z, ar, h, q, _ = read[label & 255]
        actual = (label >> 9) & 7
        if degree[i] != (label >> 25):
            return False
        if ar:
            if h < 0 and actual != int(z == 6 and degree[i] == 2 and not triple[i]):
                return False
        elif valence[i] + actual != ((label >> 15) & 7):
            return False
    return True


@njit(cache=True)
def _serialize(labels, ends, kinds, aoff, boff, punct, read, limit):
    n = len(aoff) - 1
    tokens = np.zeros((n, limit), np.uint8)
    length = np.zeros(n, np.int64)
    status = np.zeros(n, np.uint8)
    for i in range(n):
        lo, hi = aoff[i], aoff[i + 1]
        a, b = boff[i], boff[i + 1]
        lab = labels[lo:hi]
        if ((lab & 255) == 0).any():
            status[i] = 1
            continue
        off, nbr, edge = certify.csr_of(hi - lo, ends[a:b], kinds[a:b])
        cert = certify.certificate(lab, off, nbr, edge)
        if not len(cert):
            status[i] = 2
            continue
        seq, permutation, why = _write(cert, punct)
        if why:
            status[i] = why
            continue
        if len(seq) > limit:
            status[i] = 5
            continue
        if not _verified(cert, seq, permutation, punct, read):
            status[i] = 6
            continue
        length[i] = len(seq)
        tokens[i, : len(seq)] = seq
    return tokens, length, status


REASON = ("ok", "atom", "certificate", "disconnected", "ring_limit", "length")


def _binding():
    return dict(
        schema="casmi.discovery.uniform.spelling.v1",
        code=_digest(Path(__file__).read_bytes()),
        certificate=_digest(Path(certify.__file__).read_bytes()),
        archive=_digest(Path(archive.__file__).read_bytes()),
        original=_digest(Path(original.__file__).read_bytes()),
        graph=GRAPH_SHA,
        prepared=PREP_SHA,
        slots=SLOTS,
        roster=ORDER,
        fit=original.FIT,
        allow_promotion=False,
    )


def _validate(base, tokens, length, vocab):
    """No new hypothesis and no lost heavy inventory. Copy the old formula unchanged on support."""
    live = length > 0
    require(
        length.dtype == np.int64
        and length.shape == (N,)
        and tokens.dtype == np.uint8
        and tokens.shape == (N, LIMIT)
        and (length >= 0).all()
        and (length <= LIMIT).all()
        and (length[live] >= 3).all()
        and (base.length[live] > 0).all()
        and tokens.max() < len(vocab.tokens)
        and np.array_equal(tokens != vocab.pad, np.arange(LIMIT) < length[:, None])
        and np.array_equal((tokens == vocab.bos).sum(1), live)
        and np.array_equal((tokens == vocab.eos).sum(1), live)
        and (tokens[live, 0] == vocab.bos).all()
        and (tokens[live, length[live] - 1] == vocab.eos).all(),
        "unsupported slot or invalid framing",
    )
    formula = base.formula.copy()
    formula[~live] = 0
    atoms = vocab.atoms()
    for lo in range(0, N, 1024):
        sl = slice(lo, lo + 1024)
        observed = atoms[tokens[sl]].sum(1, dtype=np.int32)
        require(np.array_equal(observed, formula[sl][:, original.COLUMNS]), "element constraint changed")
    return original.Inputs(base.owner, formula, tokens, length, SLOTS, ORDER)


def _build(vocab, max_len):
    expected, _, _ = original._manifest()
    require(max_len == LIMIT and vocab.tokens == expected.tokens, "different model vocabulary")
    base = _base()
    live = base.length > 0
    g = _graphs(live)
    inventory = _inventory(g, base, vocab)
    inventory.pop("patterns")
    require(
        all(
            inventory[k] == 0
            for k in (
                "heavy_mismatch",
                "order_mismatch",
                "clipped_charge",
                "clipped_h",
                "hydrogen_node",
                "malformed_aromatic",
            )
        )
        and set(inventory["bond_types"]) <= {1, 2, 3, 4},
        "ambiguous graph evidence",
    )
    law, punct, read = _tables(vocab)
    labels = _labels(g.atom, law)
    # Ensure the original literal used the same explicit atom state. An
    # aromatic state may be written by its uppercase Kekulé atom spelling.
    original_ids = base.tokens[g.first]
    raw = original_ids[vocab.atoms().sum(1)[original_ids] != 0]
    standard = labels & 255
    allowed = np.eye(len(vocab.tokens), dtype=bool)
    for key, alt in (
        ("c", "C"),
        ("n", "N"),
        ("[nH]", "N"),
        ("o", "O"),
        ("p", "P"),
        ("s", "S"),
        ("[n+]", "[N+]"),
    ):
        allowed[vocab.index[key], vocab.index[alt]] = True
    require(np.all((standard == 0) | allowed[standard, raw]), "mismatched source lexeme")
    inventory["uppercase_aromatic_c"] = int(
        ((raw == vocab.index["C"]) & (standard == vocab.index["c"])).sum()
    )
    inventory["lowercase_aromatic_c"] = int((raw == vocab.index["c"]).sum())
    short, n, reason = _serialize(labels, g.ends, g.order, g.aoff, g.boff, punct, read, max_len)
    require((reason != 6).all(), "emitted spelling failed graph round trip")
    require(np.array_equal(n > 0, reason == 0), "incorrect failure mask")
    tokens = np.zeros_like(base.tokens)
    length = np.zeros_like(base.length)
    tokens[live], length[live] = short[g.inverse], n[g.inverse]
    data = _validate(base, tokens, length, vocab)
    held = length > 0
    equal = held & (tokens == base.tokens).all(axis=1)
    collision = archive.widths(base.owner, archive.code(tokens))
    require((collision[held] == 1).all(), "uniform traversal collapsed distinct keys")
    inventory.update(
        totals={k: int((reason[g.inverse] == i).sum()) for i, k in enumerate(REASON)},
        raw_missing=int((~live).sum()),
        changed=int((held & ~equal).sum()),
        identical=int(equal.sum()),
        targets=int((length[held] - 1).sum()),
        owners=len(np.unique(data.owner[held])),
        complete=845 - len(np.unique(data.owner[~held])),
        shorter=int((held & (length < base.length)).sum()),
        longer=int((held & (length > base.length)).sum()),
        ambiguous_keys=int((collision[held] > 1).sum()),
        emitted_h_matches=int((data.formula[held, H] == base.formula[held, H]).sum()),
        graph_sha256=[_digest(v) for v in (g.atom, g.ends, g.order, g.aoff, g.boff)],
    )
    return data, inventory


def inputs(vocab, max_len):
    """Build once on the approved physical input. Downstream callers use load(sha)."""
    return _build(vocab, max_len)[0]


def _save(path, data, stats, binding):
    files = {}
    for k in ("tokens", "length"):
        name = k + ".npy"
        np.save(path / name, getattr(data, k), allow_pickle=False)
        files[name] = _digest((path / name).read_bytes())
    raw = (
        json.dumps(dict(binding=binding, stats=stats, files=files), sort_keys=True, allow_nan=False, indent=2)
        + "\n"
    ).encode()
    (path / "receipt.json").write_bytes(raw)
    return _digest(raw)


def load(sha):
    """Authenticate the immutable token sidecar and reconstruct the matched owner and formula axes."""
    require(
        not ROOT.is_symlink()
        and ROOT.is_dir()
        and {p.name for p in ROOT.iterdir()} == {"receipt.json", "length.npy", "tokens.npy"},
        "unexpected spelling bundle",
    )
    meta = json.loads(_read(ROOT / "receipt.json", sha))
    require(
        meta["binding"] == _binding() and set(meta["files"]) == {"tokens.npy", "length.npy"},
        "different spelling inputs",
    )

    def read(name):
        return np.load(io.BytesIO(_read(ROOT / name, meta["files"][name])), allow_pickle=False)

    vocab, _, _ = original._manifest()
    return _validate(_base(), read("tokens.npy"), read("length.npy"), vocab)


def publish():
    require(not ROOT.exists() and not ROOT.is_symlink(), "already published")
    binding = _binding()
    vocab, _, _ = original._manifest()
    data, stats = _build(vocab, LIMIT)
    with TemporaryDirectory(dir=ROOT.parent, prefix=".uniform-inputs-") as tmp:
        path = Path(tmp)
        require(_binding() == binding, "producer changed")
        sha = _save(path, data, stats, binding)
        path.rename(ROOT)
    check = load(sha)
    for k in ("tokens", "length", "owner", "formula"):
        require(np.array_equal(getattr(data, k), getattr(check, k)), "release mismatch")
    return dict(sha=sha, stats=stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("inventory", "publish"))
    mode = parser.parse_args().mode
    with usage.Scope() as scope:
        result = inventory() if mode == "inventory" else publish()
    print(json.dumps(result), usage.process(), scope.report())
