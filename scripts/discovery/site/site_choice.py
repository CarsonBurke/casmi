"""Score all one-end bridge moves from an intact slate before truncating by parent.

Graph indices follow the cached drawn arrays. A selected action contains the source
drawing, bond, departing site and destination. A parent carries no action.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix
from scipy.stats import rankdata

from casmi.eval.replay import require
from casmi.structure.certify import csr_of
from casmi.structure.pickled import ATOMIC_NUMBERS, M32, ONE, U32, _combine, _u32
from scripts.discovery.frontier_attach import _whole
from scripts.discovery.frontier_repair import Start, _atom_label, _component


@njit(cache=True)
def _bits(atoms, edges, feats, hs):
    """Morgan2 on a bridge-edited drawing. Use pickled._morgan's exact atom and bond rules.

    The only changed element of the radius-zero label is H. Ring membership
    and total degree including H are invariant to a single bridge relocation.
    Deduplicate equal bond neighborhoods before folding a code into 2,048 bits.
    """
    n, m = len(atoms), len(edges)
    off, nbr, edge = csr_of(n, edges, np.arange(m))
    cur = np.empty(n, np.uint64)
    out = np.empty(3 * n, np.int32)
    for i in range(n):
        h = _combine(np.uint64(0), np.uint64(ATOMIC_NUMBERS[atoms[i, 0]]))
        h = _combine(h, np.uint64(off[i + 1] - off[i] + hs[i]))
        hydrogens = hs[i]
        for j in range(off[i], off[i + 1]):
            hydrogens += ATOMIC_NUMBERS[atoms[nbr[j], 0]] == 1
        h = _combine(h, np.uint64(hydrogens))
        h = _combine(h, _u32(atoms[i, 3]))
        h = _combine(h, np.uint64(0))
        cur[i] = _combine(h, ONE) if atoms[i, 5] else h
        out[i] = np.int32(cur[i] & np.uint64(2047))
    count = n
    words = max(1, (m + 63) // 64)
    now = np.zeros((n, words), np.uint64)
    seen = np.zeros((2 * n, words), np.uint64)
    nseen = 0
    live = np.ones(n, np.bool_)
    for layer in range(2):
        nxt = np.zeros(n, np.uint64)
        expanded = now.copy()
        codes = np.empty(n, np.uint64)
        length = 0
        for i in range(n):
            if not live[i] or off[i] == off[i + 1]:
                continue
            pairs = np.empty(off[i + 1] - off[i], np.uint64)
            for j in range(off[i], off[i + 1]):
                e = edge[j]
                order = 12 if feats[e, 0] == 4 else feats[e, 0]
                pairs[j - off[i]] = (np.uint64(order) << U32) | cur[nbr[j]]
                expanded[i, e >> 6] |= ONE << np.uint64(e & 63)
                for w in range(words):
                    expanded[i, w] |= now[nbr[j], w]
            pairs.sort()
            code = _combine(np.uint64(layer), cur[i])
            for pair in pairs:
                code = _combine(code, _combine(_combine(np.uint64(0), pair >> U32), pair & M32))
            nxt[i] = code
            codes[length] = (code << U32) | np.uint64(i)
            length += 1
        # Tiny environments. With one machine word this scans at most 2*n integers.
        for code in np.sort(codes[:length]):
            i = np.int64(code & M32)
            for j in range(nseen):
                equal = True
                for w in range(words):
                    if seen[j, w] != expanded[i, w]:
                        equal = False
                        break
                if equal:
                    live[i] = False
                    break
            if live[i]:
                seen[nseen] = expanded[i]
                nseen += 1
                out[count] = np.int32(nxt[i] & np.uint64(2047))
                count += 1
        cur, now = nxt, expanded
    return np.unique(out[:count])


@njit(cache=True)
def _moves(atoms, ends, feats):
    """Enumerate one fixed endpoint at a time, with no two-moving-end Cartesian product."""
    n, m = len(atoms), len(ends)
    edges = ends.astype(np.int64)
    labels = np.empty(n, np.int64)
    for i in range(n):
        labels[i] = _atom_label(atoms[i], int(atoms[i, 2]))
    orders = feats[:, 0].astype(np.int64)
    original = _whole(labels, edges, orders)
    off, nbr, idx = csr_of(n, edges, np.arange(m))
    seen = np.zeros(n, np.bool_)
    queue = np.empty(n, np.int64)
    if _component(0, off, nbr, idx, -1, -1, seen, queue) != n:
        raise ValueError("disconnected parent graph")
    out = []
    h = 1 << 16
    for k in range(m):
        if orders[k] != 1 or feats[k, 2]:
            continue
        seen.fill(False)
        left = _component(edges[k, 0], off, nbr, idx, k, k, seen, queue)
        if seen[edges[k, 1]]:
            raise ValueError("incorrect ring flag")
        for dest in range(n):
            if not atoms[dest, 2]:
                continue
            side = 0 if seen[dest] else 1
            old = edges[k, side]
            if old == dest:
                continue
            fixed = n - left if side == 0 else left
            matched = atoms[old, 0] == atoms[dest, 0] and atoms[old, 4] == atoms[dest, 4]
            edges[k, side] = dest
            labels[old] += h
            labels[dest] -= h
            out.append((_whole(labels, edges, orders), k, side, dest, int(matched), -fixed))
            edges[k, side] = old
            labels[old] -= h
            labels[dest] += h
    return original, out


class Action(NamedTuple):
    smiles: str
    edge: int
    side: int
    dest: int

    def apply(self, graph):
        """Edited heavy-atom bonds and H counts, preserving bond order, charge and atom indices."""
        atoms, ends, feats = graph
        k, side, target = self.edge, self.side, self.dest
        old = ends[k, side]
        require(feats[k, 0] == 1 and not feats[k, 2] and atoms[target, 2] > 0, "incompatible edit")
        edges = ends.copy()
        hs = atoms[:, 2].copy()
        edges[k, side] = target
        hs[old] += 1
        hs[target] -= 1
        return edges, hs


@njit(cache=True)
def _batch(atoms, ends, feats, moves):
    edges = ends.astype(np.int64)
    hs = atoms[:, 2].astype(np.int64)
    out = []
    for i in range(len(moves)):
        k, side, dest = moves[i]
        if k >= 0:
            old = edges[k, side]
            edges[k, side] = dest
            hs[old] += 1
            hs[dest] -= 1
        out.append(_bits(atoms, edges, feats, hs))
        if k >= 0:
            edges[k, side] = old
            hs[old] -= 1
            hs[dest] += 1
    return out


class Expansion(NamedTuple):
    parent: bytes
    count: int
    actions: dict[bytes, tuple[Action, tuple[int, int]]]


def expand(smiles, graph):
    original, moves = _moves(*graph)
    actions = {}
    for raw, k, side, dest, match, compact in moves:
        key = raw.tobytes()
        quality = match, compact
        if key not in actions or actions[key][1] < quality:
            actions[key] = Action(smiles, k, side, dest), quality
    return Expansion(original.tobytes(), len(moves), actions)


@dataclass
class Menu:
    ids: dict[bytes, int]
    parents: dict[str, int]
    actions: dict[int, Action]
    fingerprints: csr_matrix

    def direct(self, enc, owners):
        """Frozen Spec2FP heads. Resolve all queries sharing this proposed set in one sparse projection."""
        fp = self.fingerprints
        emb = fp @ enc["mol_m2_weight_t"] + enc["mol_bias"]
        emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-6)
        cos = emb @ enc["z_spec"][owners].T
        bits = fp @ enc["z_rank"][owners].T
        return cos, bits, cos * float(enc["tau_joint"][0]) + bits * float(enc["nb_coeff"][0])


def pool(starts: list[Start], expansions: dict[str, Expansion], graphs) -> Menu:
    """Deduplicate first. Compute a fingerprint exactly once for each distinct product in the union."""
    ids, parents, actions = {}, {}, {}
    jobs = defaultdict(list)
    for s in starts:
        original = expansions[s.smiles].parent
        if original not in ids:
            ids[original] = len(ids)
            jobs[s.smiles].append((ids[original], -1, -1, -1))
        parents[s.smiles] = ids[original]
    for s in starts:
        for key, (move, _) in expansions[s.smiles].actions.items():
            if key in ids:
                continue
            i = ids[key] = len(ids)
            actions[i] = move
            jobs[s.smiles].append((i, move.edge, move.side, move.dest))
    bits = [None] * len(ids)
    for smiles, batch in jobs.items():
        moves = np.array(batch, dtype=np.int64)
        for i, fp in zip(moves[:, 0], _batch(*graphs[smiles], moves[:, 1:]), strict=True):
            bits[i] = fp
    ix = np.concatenate(bits)
    indptr = np.cumsum([0] + [len(b) for b in bits])
    fp = csr_matrix((np.ones(len(ix), np.float32), ix, indptr), shape=(len(bits), 2048))
    return Menu(ids, parents, actions, fp)


@dataclass
class Slate:
    ids: np.ndarray
    scores: dict[str, np.ndarray]
    moves: list[Action]
    keys: list[bytes]

    def shortlist(self, policy: str, budget: int):
        """Use certificate order within score ties, irrespective of parent or atom ordering."""
        scores = self.scores[policy]
        require(budget >= 0 and np.isfinite(scores).all(), "invalid edit budget or scores")
        order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), self.keys[i]))
        return [(self.keys[i], self.moves[i]) for i in order[:budget]]


def score(
    starts: list[Start],
    menu: Menu,
    expansions: dict[str, Expansion],
    bit_scores: np.ndarray,
    *,
    diagnostics: tuple[np.ndarray, np.ndarray] | None = None,
) -> Slate:
    """Score new graphs, optionally evaluating the embedding and paired foreign controls."""
    require(bit_scores.shape == (len(menu.ids),), "missing site evidence")
    parents = np.unique([menu.parents[s.smiles] for s in starts])
    seen = set(parents)
    sources, best, moves = defaultdict(dict), {}, {}
    within = np.full(len(menu.ids), np.inf)
    for s in starts:
        indexes = []
        require(1 <= s.rank <= 4, "expected a top-four prefix")
        for key, (action, quality) in expansions[s.smiles].actions.items():
            i = menu.ids[key]
            if i in seen:
                continue
            sources[i][s.key] = max(sources[i].get(s.key, 0), 12 // s.rank)
            if i not in best or quality > best[i]:
                best[i], moves[i] = quality, action
            indexes.append(i)
        if diagnostics is not None and indexes:
            within[indexes] = np.minimum(
                within[indexes], rankdata(-diagnostics[1][indexes, 0], method="average")
            )
    ids = np.array(list(sources), dtype=np.int64)
    support = np.array([sum(sources[i].values()) for i in ids], dtype=np.int32)
    # Exact lexicographic ordering as in the previous chemistry control, now on one-end moves.
    local = support * 512 + np.array([best[i][0] * 256 + best[i][1] for i in ids])
    fp = menu.fingerprints
    common = (fp[ids] @ fp[parents].T).toarray()
    pop = np.diff(fp.indptr)
    average = (common / (pop[ids, None] + pop[parents] - common)).mean(axis=1)
    scores = {"local": local, "central": average, "bits": bit_scores[ids]}
    if diagnostics is not None:
        cos, evidence = diagnostics
        raw = evidence[ids, 0]
        # Twice the rank is integral. The fractional term only breaks ties within one rank.
        scores.update(
            cos=cos[ids, 0],
            direct=raw,
            foreign=evidence[ids, 1],
            balanced=-2 * within[ids] + rankdata(raw) / (len(ids) + 1),
        )
    keys = list(menu.ids)
    return Slate(ids, scores, [moves[i] for i in ids], [keys[i] for i in ids])


def edit_queue(
    starts: list[Start], menu: Menu, expansions: dict[str, Expansion], logits: np.ndarray
) -> Slate:
    """Reserve every parent, then combine consensus and query-specific site evidence."""
    require(logits.shape == (2048,) and np.isfinite(logits).all(), "invalid inverse head")
    full = score(starts, menu, expansions, menu.fingerprints @ logits)
    first = {menu.ids[key] for s in starts if s.rank == 1 for key in expansions[s.smiles].actions}
    eligible = np.array([i in first for i in full.ids], dtype=bool)
    central = rankdata(-full.scores["central"]) + 4
    bits = full.scores["bits"]
    full.scores["geometric"] = -central * (4 + rankdata(-bits))
    complementary = 1.0 / central
    complementary[eligible] += 1.0 / (4 + rankdata(-bits[eligible]))
    full.scores["complementary"] = complementary
    return full
