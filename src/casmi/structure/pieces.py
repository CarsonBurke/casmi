"""Pieces of a drawn graph: what cutting one or two of its bridges leaves, hydrogen-capped, with exact identities.

An eligible bond is an acyclic single bond between two heavy atoms (a bridge of the heavy-atom graph that is a
single bond). Cutting k <= 2 of them leaves k + 1 components; a component with one hydrogen added at each atom that
lost a cut bond is a piece. Piece kinds: 0 the whole molecule, 1 a side of one bond, 2 the component between two
bonds (a middle). Capping by hydrogen is uniform and invertible: joining two pieces is "remove one H at a site of
each, add a single bond", so the pieces of a structure and the connections between them are one representation.

A piece's identity is the digest of its canonical certificate under the identity labels (`casmi.structure.certify`:
atomic number, formal charge, total H, so the drawn graph exactly, stereo-free; the whole molecule's digest is the
`DigestStore` identity). Its rooted identity marks its capped atom(s) as well: for a side, the piece together with
its attachment site. A certificate the search refuses (`certify.LEAVES`) gives digest 0 and is counted, never
matched.

`enumerate_pieces` lists every piece of one graph (the truths' side). `scan` streams store rows (the
vocabulary's side): every piece of every row whose atom-label multiset (an additive hash: exact filter before any
certificate) is a target's is certified, and each (target piece, owner structure) pair records the rows holding it
by the row's Morgan Tanimoto to the owner, and whether the row shares the owner's skeleton (`TAN_EDGES`, `SKEL_BIN`):
what a vocabulary built outside the owner's series would hold, for every series threshold at once.
"""

from __future__ import annotations

import numba
import numpy as np
from numba import njit, prange
from rdkit import Chem

from casmi.chem import ELEMENT_INDEX
from casmi.fragments import ONE, _adjacency, _flood
from casmi.structure.certify import BOND_LABELS, _mix, certificate, csr_of, digest
from casmi.structure.digests import ATOMIC_NUMBER

H = ELEMENT_INDEX["H"]
ROOT_BIT = np.int64(1) << np.int64(26)  # above `certify.atom_label`'s isotope field
TAN_EDGES = np.array([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])  # bin b holds Tanimoto in [edge b-1, edge b); bin 6 >= .9
SKEL_BIN = 7  # the row has the owner's heavy-atom skeleton (whatever its Tanimoto)
N_BINS = 8
SINGLE = 1


@njit(cache=True, inline="always")
def _label(atomic, element, charge, hs):
    return atomic[element] | (np.int64(charge) + 16) << 8 | np.int64(hs) << 13


@njit(cache=True, inline="always")
def _value(atomic, element, charge, hs):
    """An atom label's term in the additive multiset hash."""
    return _mix(np.uint64(_label(atomic, element, charge, hs)) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(1))


@njit(cache=True, inline="always")
def _has(m0, m1, a):
    return ((m0 if a < 64 else m1) >> np.uint64(a & 63)) & ONE


@njit(cache=True)
def eligible(element, ends, kind, ring):
    """Indices of the eligible bonds: single, in no ring, both atoms heavy."""
    out = np.empty(len(kind), np.int64)
    k = 0
    for b in range(len(kind)):
        if kind[b] == SINGLE and not ring[b] and element[ends[b, 0]] != H and element[ends[b, 1]] != H:
            out[k] = b
            k += 1
    return out[:k]


@njit(cache=True)
def _sides(n, ends, br):
    """(len(br), 2) masks of the side holding ends[b, 0] of each eligible bond."""
    adj = _adjacency(n, ends[:, 0].astype(np.int64), ends[:, 1].astype(np.int64))
    out = np.zeros((len(br), 2), np.uint64)
    for i in range(len(br)):
        u, v = np.int64(ends[br[i], 0]), np.int64(ends[br[i], 1])
        adj[u, v >> 6] &= ~(ONE << np.uint64(v & 63))
        adj[v, u >> 6] &= ~(ONE << np.uint64(u & 63))
        out[i, 0], out[i, 1] = _flood(adj, u)
        adj[u, v >> 6] |= ONE << np.uint64(v & 63)
        adj[v, u >> 6] |= ONE << np.uint64(u & 63)
    return out


@njit(cache=True)
def piece_digest(element, hs, charge, ends, kind, m0, m1, cap_a, cap_b, rooted, atomic):
    """Digest of the piece on atoms (m0, m1) capped at cap_a and cap_b (-1: none; equal: two H there); rooted marks
    the capped atoms. 0 if the certificate search refused it."""
    n = len(element)
    place = np.full(n, -1, np.int64)
    k = 0
    for a in range(n):
        if _has(m0, m1, a):
            place[a] = k
            k += 1
    label = np.empty(k, np.int64)
    for a in range(n):
        p = place[a]
        if p >= 0:
            h = np.int64(hs[a]) + (a == cap_a) + (a == cap_b)
            label[p] = _label(atomic, element[a], charge[a], h)
            if rooted and (a == cap_a or a == cap_b):
                label[p] |= ROOT_BIT
    m = 0
    for b in range(len(kind)):
        if place[ends[b, 0]] >= 0 and place[ends[b, 1]] >= 0:
            m += 1
    pair = np.empty((m, 2), np.int64)
    lab = np.empty(m, np.int64)
    e = 0
    for b in range(len(kind)):
        i, j = place[ends[b, 0]], place[ends[b, 1]]
        if i >= 0 and j >= 0:
            pair[e, 0], pair[e, 1], lab[e] = i, j, kind[b]
            e += 1
    off, nbr, bl = csr_of(k, pair, lab)
    cert = certificate(label, off, nbr, bl, BOND_LABELS)
    return digest(cert) if len(cert) else np.uint64(0)


@njit(cache=True)
def _layout(element, hs, charge, ends, kind, ring, atomic):
    """Per molecule: eligible bonds, their sides, each side's multiset hash, the whole's, the atom values."""
    n = len(element)
    br = eligible(element, ends, kind, ring)
    sides = _sides(n, ends, br)
    val = np.empty(n, np.uint64)
    whole = np.uint64(0)
    for a in range(n):
        val[a] = _value(atomic, element[a], charge[a], hs[a])
        whole += val[a]
    side_h = np.empty(len(br), np.uint64)
    for i in range(len(br)):
        s = np.uint64(0)
        for a in range(n):
            if _has(sides[i, 0], sides[i, 1], a):
                s += val[a]
        side_h[i] = s
    return br, sides, val, whole, side_h


@njit(cache=True, inline="always")
def _capped(base, a, val, element, charge, hs, atomic, extra):
    """`base` with atom a's term moved to its label with `extra` more H."""
    return base - val[a] + _value(atomic, element[a], charge[a], np.int64(hs[a]) + extra)


@njit(cache=True)
def _middle(sides, ends, br, i, j, n):
    """The middle between eligible bonds i and j: masks and the capped atom of each (on the middle's side)."""
    full0 = ~np.uint64(0) if n >= 64 else (ONE << np.uint64(n)) - ONE
    full1 = np.uint64(0) if n <= 64 else (~np.uint64(0) if n >= 128 else (ONE << np.uint64(n - 64)) - ONE)
    x = np.int64(ends[br[j], 0])  # bond j lies wholly on one side of bond i
    if _has(sides[i, 0], sides[i, 1], x):
        s0, s1, ci = sides[i, 0], sides[i, 1], np.int64(ends[br[i], 0])
    else:
        s0, s1, ci = full0 & ~sides[i, 0], full1 & ~sides[i, 1], np.int64(ends[br[i], 1])
    y = np.int64(ends[br[i], 0])
    if _has(sides[j, 0], sides[j, 1], y):
        t0, t1, cj = sides[j, 0], sides[j, 1], np.int64(ends[br[j], 0])
    else:
        t0, t1, cj = full0 & ~sides[j, 0], full1 & ~sides[j, 1], np.int64(ends[br[j], 1])
    return s0 & t0, s1 & t1, ci, cj, s0 == sides[i, 0] and s1 == sides[i, 1], t0 == sides[j, 0] and t1 == sides[j, 1]


@njit(cache=True)
def enumerate_pieces(element, hs, charge, ends, kind, ring, max_k, atomic):
    """Every piece of one graph with <= max_k cuts. Rows: (kind, cut bond 1, cut bond 2, cap atom 1, cap atom 2) in
    `info` (-1 where absent), masks (2 words), multiset hash, digest, rooted digest (0 for the whole)."""
    n = len(element)
    br, sides, val, whole, side_h = _layout(element, hs, charge, ends, kind, ring, atomic)
    nb = len(br)
    full0 = ~np.uint64(0) if n >= 64 else (ONE << np.uint64(n)) - ONE
    full1 = np.uint64(0) if n <= 64 else (~np.uint64(0) if n >= 128 else (ONE << np.uint64(n - 64)) - ONE)
    total = 1 + (2 * nb if max_k >= 1 else 0) + (nb * (nb - 1) // 2 if max_k >= 2 else 0)
    info = np.full((total, 5), -1, np.int64)
    masks = np.zeros((total, 2), np.uint64)
    mh = np.zeros(total, np.uint64)
    dig = np.zeros(total, np.uint64)
    rdig = np.zeros(total, np.uint64)
    info[0, 0] = 0
    masks[0, 0], masks[0, 1], mh[0] = full0, full1, whole
    dig[0] = piece_digest(element, hs, charge, ends, kind, full0, full1, -1, -1, False, atomic)
    r = 1
    if max_k >= 1:
        for i in range(nb):
            u, v = np.int64(ends[br[i], 0]), np.int64(ends[br[i], 1])
            for side in range(2):
                m0 = sides[i, 0] if side == 0 else full0 & ~sides[i, 0]
                m1 = sides[i, 1] if side == 0 else full1 & ~sides[i, 1]
                cap = u if side == 0 else v
                base = side_h[i] if side == 0 else whole - side_h[i]
                info[r, 0], info[r, 1], info[r, 3] = 1, br[i], cap
                masks[r, 0], masks[r, 1] = m0, m1
                mh[r] = _capped(base, cap, val, element, charge, hs, atomic, 1)
                dig[r] = piece_digest(element, hs, charge, ends, kind, m0, m1, cap, -1, False, atomic)
                rdig[r] = piece_digest(element, hs, charge, ends, kind, m0, m1, cap, -1, True, atomic)
                r += 1
    if max_k >= 2:
        for i in range(nb):
            for j in range(i + 1, nb):
                m0, m1, ci, cj, ii, jj = _middle(sides, ends, br, i, j, n)
                hi = side_h[i] if ii else whole - side_h[i]
                hj = side_h[j] if jj else whole - side_h[j]
                base = hi + hj - whole
                if ci == cj:
                    h = _capped(base, ci, val, element, charge, hs, atomic, 2)
                else:
                    h = _capped(_capped(base, ci, val, element, charge, hs, atomic, 1), cj, val, element, charge, hs, atomic, 1)
                info[r, 0], info[r, 1], info[r, 2], info[r, 3], info[r, 4] = 2, br[i], br[j], ci, cj
                masks[r, 0], masks[r, 1], mh[r] = m0, m1, h
                dig[r] = piece_digest(element, hs, charge, ends, kind, m0, m1, ci, cj, False, atomic)
                rdig[r] = piece_digest(element, hs, charge, ends, kind, m0, m1, ci, cj, True, atomic)
                r += 1
    return info, masks, mh, dig, rdig


@njit(cache=True, inline="always")
def _find(sorted_arr, x):
    i = np.searchsorted(sorted_arr, x)
    return i if i < len(sorted_arr) and sorted_arr[i] == x else -1


@njit(cache=True, inline="always")
def _popcount(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@njit(cache=True)
def _tan_bin(a, b, b_bits):
    inter, bits = np.uint64(0), np.uint64(0)
    for w in range(a.shape[0]):
        inter += _popcount(a[w] & b[w])
        bits += _popcount(a[w])
    if bits == 0 or b_bits == 0:
        return SKEL_BIN  # no fingerprint (unparsed by the fingerprinter): its distance is unknown, so it is series
    union = bits + b_bits - inter
    t = inter / union
    k = 0
    while k < len(TAN_EDGES) and t >= TAN_EDGES[k]:
        k += 1
    return k


@njit(cache=True)
def _hit(t, d, p_lo, p_hi, vkind, stamp_d, stamp_p, row_id, total, sat, hist, witness, pair_owner, fp_row,
         owner_fp, owner_bits, skel_row, owner_skel):
    if stamp_d[t, d] != row_id:
        stamp_d[t, d] = row_id
        total[t, d] += 1
    for p in range(p_lo, p_hi):
        if stamp_p[t, p] == row_id:
            continue
        stamp_p[t, p] = row_id
        if sat[p, 0] or (vkind == 1 and sat[p, 1]):
            continue
        o = pair_owner[p]
        k = SKEL_BIN if skel_row == owner_skel[o] else _tan_bin(fp_row, owner_fp[o], owner_bits[o])
        hist[t, p, vkind, k] += 1
        if k == 0:
            sat[p, vkind] = True  # held at every threshold: later rows cannot change what it holds
        if k < 3 and witness[p] < 0:
            witness[p] = row_id - 1


@njit(cache=True)
def _row(element, hs, charge, ends, kind, ring, atomic, t, row_id, fp_row, skel_row, tgt_mh, tgt_dig, tgt_poff,
         pair_owner, owner_fp, owner_bits, owner_skel, hist, total, sat, witness, stamp_d, stamp_p, refused):
    n = len(element)
    br, sides, val, whole, side_h = _layout(element, hs, charge, ends, kind, ring, atomic)
    nb = len(br)
    full0 = ~np.uint64(0) if n >= 64 else (ONE << np.uint64(n)) - ONE
    full1 = np.uint64(0) if n <= 64 else (~np.uint64(0) if n >= 128 else (ONE << np.uint64(n - 64)) - ONE)
    certified = 0
    # the whole, then the sides (vocabulary kind 0: at most one cut), then the middles (kind 1)
    if _find(tgt_mh, whole) >= 0:
        dg = piece_digest(element, hs, charge, ends, kind, full0, full1, -1, -1, False, atomic)
        certified += 1
        refused[t] += dg == 0
        d = _find(tgt_dig, dg) if dg else -1
        if d >= 0:
            _hit(t, d, tgt_poff[d], tgt_poff[d + 1], 0, stamp_d, stamp_p, row_id, total, sat, hist, witness, pair_owner,
                 fp_row, owner_fp, owner_bits, skel_row, owner_skel)
    for i in range(nb):
        u, v = np.int64(ends[br[i], 0]), np.int64(ends[br[i], 1])
        for side in range(2):
            cap = u if side == 0 else v
            base = side_h[i] if side == 0 else whole - side_h[i]
            if _find(tgt_mh, _capped(base, cap, val, element, charge, hs, atomic, 1)) < 0:
                continue
            m0 = sides[i, 0] if side == 0 else full0 & ~sides[i, 0]
            m1 = sides[i, 1] if side == 0 else full1 & ~sides[i, 1]
            for rooted in (False, True):
                dg = piece_digest(element, hs, charge, ends, kind, m0, m1, cap, -1, rooted, atomic)
                certified += 1
                refused[t] += dg == 0
                d = _find(tgt_dig, dg) if dg else -1
                if d >= 0:
                    _hit(t, d, tgt_poff[d], tgt_poff[d + 1], 0, stamp_d, stamp_p, row_id, total, sat, hist, witness,
                         pair_owner, fp_row, owner_fp, owner_bits, skel_row, owner_skel)
                elif not rooted:
                    break  # the rooted piece is a target only if the unrooted one is
    for i in range(nb):
        for j in range(i + 1, nb):
            m0, m1, ci, cj, ii, jj = _middle(sides, ends, br, i, j, n)
            base = (side_h[i] if ii else whole - side_h[i]) + (side_h[j] if jj else whole - side_h[j]) - whole
            if ci == cj:
                h = _capped(base, ci, val, element, charge, hs, atomic, 2)
            else:
                h = _capped(_capped(base, ci, val, element, charge, hs, atomic, 1), cj, val, element, charge, hs, atomic, 1)
            if _find(tgt_mh, h) < 0:
                continue
            dg = piece_digest(element, hs, charge, ends, kind, m0, m1, ci, cj, False, atomic)
            certified += 1
            refused[t] += dg == 0
            d = _find(tgt_dig, dg) if dg else -1
            if d >= 0:
                _hit(t, d, tgt_poff[d], tgt_poff[d + 1], 1, stamp_d, stamp_p, row_id, total, sat, hist, witness,
                     pair_owner, fp_row, owner_fp, owner_bits, skel_row, owner_skel)
    return certified


@njit(cache=True, parallel=True)
def scan(atom, atom_off, bond, bond_feat, bond_off, rows, ids, fps, skels, tgt_mh, tgt_dig, tgt_poff, pair_owner,
         owner_fp, owner_bits, owner_skel, hist, total, sat, witness, stamp_d, stamp_p, refused, atomic):
    """Accumulate every target piece's rows over store rows `rows` (graph store arrays; `ids` the row ids recorded,
    unique across calls; `fps`, `skels` each row's fingerprint and skeleton). Targets: sorted multiset hashes
    `tgt_mh`, sorted digests `tgt_dig` with their pairs tgt_poff[d]:tgt_poff[d + 1], pair p owned by structure
    pair_owner[p]. Per thread t: hist[t, p, vocabulary kind, bin] rows, total[t, d] rows holding digest d,
    refused[t] certificates refused. Shared: sat (pair already held below the lowest edge) and witness (a row
    holding the pair below the third edge). Returns the pieces certified per row."""
    out = np.zeros(len(rows), np.int64)
    for i in prange(len(rows)):
        t = numba.get_thread_id()
        r = rows[i]
        a0, a1, b0, b1 = atom_off[r], atom_off[r + 1], bond_off[r], bond_off[r + 1]
        n = a1 - a0
        if n == 0 or n > 128:
            continue
        element = atom[a0:a1, 0]
        skip = False
        for a in range(n):
            if element[a] == H:
                skip = True
        if skip:
            continue
        out[i] = _row(element, atom[a0:a1, 2], atom[a0:a1, 3], bond[b0:b1], bond_feat[b0:b1, 0], bond_feat[b0:b1, 2] != 0,
                      atomic, t, ids[i] + 1, fps[i], skels[i], tgt_mh, tgt_dig, tgt_poff, pair_owner, owner_fp,
                      owner_bits, owner_skel, hist, total, sat, witness, stamp_d, stamp_p, refused)
    return out


# --- formula-keyed scan: the same-formula competitors of target pieces ----------------------------------------------

FORMULA_H = np.uint64(0x9FB21C651E98DF25)  # hydrogen's term in the additive formula hash


@njit(cache=True, inline="always")
def _fvalue(atomic, element, hs):
    """An atom's term in the additive formula hash: its element, plus its hydrogens (charge ignored, as in mass)."""
    return _mix(np.uint64(atomic[element]) * np.uint64(0xD6E8FEB86659FD93) + np.uint64(7)) + np.uint64(hs) * FORMULA_H


@njit(cache=True)
def piece_formula(element, hs, m0, m1, caps, atomic):
    """Formula hash of the piece on atoms (m0, m1) with `caps` capping hydrogens: equal exactly when the molecular
    formulas are (up to a 64-bit collision)."""
    f = np.uint64(caps) * FORMULA_H
    for a in range(len(element)):
        if _has(m0, m1, a):
            f += _fvalue(atomic, element[a], hs[a])
    return f


@njit(cache=True)
def _formula_row(element, hs, charge, ends, kind, ring, atomic, fp_row, skel_row, tgt_fh, fh_off, side_owner,
                 owner_fp, owner_bits, owner_skel, tau_bin, fill, out_s, out_d, out_v, out_b, at):
    n = len(element)
    br = eligible(element, ends, kind, ring)
    nb = len(br)
    sides = _sides(n, ends, br)
    full0 = ~np.uint64(0) if n >= 64 else (ONE << np.uint64(n)) - ONE
    full1 = np.uint64(0) if n <= 64 else (~np.uint64(0) if n >= 128 else (ONE << np.uint64(n - 64)) - ONE)
    whole = np.uint64(0)
    for a in range(n):
        whole += _fvalue(atomic, element[a], hs[a])
    side_f = np.empty(nb, np.uint64)
    for i in range(nb):
        side_f[i] = piece_formula(element, hs, sides[i, 0], sides[i, 1], 0, atomic)
    k = 0
    # pieces in `enumerate_pieces`' order: the whole and the sides (vocabulary kind 0), then the middles (kind 1)
    for i in range(-1, nb):
        for side in range(2 if i >= 0 else 1):
            if i < 0:
                f, m0, m1, cap = whole, full0, full1, np.int64(-1)
            else:
                f = (side_f[i] if side == 0 else whole - side_f[i]) + FORMULA_H
                m0 = sides[i, 0] if side == 0 else full0 & ~sides[i, 0]
                m1 = sides[i, 1] if side == 0 else full1 & ~sides[i, 1]
                cap = np.int64(ends[br[i], side])
            d = _find(tgt_fh, f)
            if d >= 0:
                dg = piece_digest(element, hs, charge, ends, kind, m0, m1, cap, -1, False, atomic) if fill else np.uint64(0)
                k = _emit(d, dg, 0, fp_row, skel_row, fh_off, side_owner, owner_fp, owner_bits, owner_skel, tau_bin,
                          fill, out_s, out_d, out_v, out_b, at, k)
    for i in range(nb):
        for j in range(i + 1, nb):
            m0, m1, ci, cj, ii, jj = _middle(sides, ends, br, i, j, n)
            hi = side_f[i] if ii else whole - side_f[i]
            hj = side_f[j] if jj else whole - side_f[j]
            d = _find(tgt_fh, hi + hj - whole + np.uint64(2) * FORMULA_H)
            if d >= 0:
                dg = piece_digest(element, hs, charge, ends, kind, m0, m1, ci, cj, False, atomic) if fill else np.uint64(0)
                k = _emit(d, dg, 1, fp_row, skel_row, fh_off, side_owner, owner_fp, owner_bits, owner_skel, tau_bin,
                          fill, out_s, out_d, out_v, out_b, at, k)
    return k


@njit(cache=True, inline="always")
def _bin(s, fp_row, skel_row, side_owner, owner_fp, owner_bits, owner_skel):
    o = side_owner[s]
    return SKEL_BIN if skel_row == owner_skel[o] else _tan_bin(fp_row, owner_fp[o], owner_bits[o])


@njit(cache=True)
def _emit(d, dg, vkind, fp_row, skel_row, fh_off, side_owner, owner_fp, owner_bits, owner_skel, tau_bin, fill, out_s,
          out_d, out_v, out_b, at, k):
    """The records of one piece of formula d. A row outside the series of every side of formula d (bin <= tau_bin
    against each owner) holds it for all of them: one record, side -1 - d. Otherwise one record per side with the
    row's bin against that side's owner. A refused certificate is recorded with digest 0. Without `fill`, only
    counts."""
    near = False
    for s in range(fh_off[d], fh_off[d + 1]):
        if _bin(s, fp_row, skel_row, side_owner, owner_fp, owner_bits, owner_skel) > tau_bin:
            near = True
            break
    if not near:
        if fill:
            out_s[at + k], out_d[at + k], out_v[at + k], out_b[at + k] = -1 - d, dg, vkind, 0
        return k + 1
    for s in range(fh_off[d], fh_off[d + 1]):
        if fill:
            out_s[at + k], out_d[at + k], out_v[at + k] = s, dg, vkind
            out_b[at + k] = _bin(s, fp_row, skel_row, side_owner, owner_fp, owner_bits, owner_skel)
        k += 1
    return k


@njit(cache=True, parallel=True)
def formula_scan(atom, atom_off, bond, bond_feat, bond_off, rows, fps, skels, tgt_fh, fh_off, side_owner, owner_fp,
                 owner_bits, owner_skel, tau_bin, atomic, off, out_s, out_d, out_v, out_b, fill):
    """The same-formula pieces of store rows `rows` for target sides grouped by formula hash: sorted `tgt_fh`, the
    sides of formula d at fh_off[d]:fh_off[d + 1], side s owned by structure side_owner[s]. A side holds a piece
    when a row holding it has bin <= tau_bin against the side's owner (`_emit`'s records). With fill False,
    returns each row's record count and certifies nothing; with fill True, writes row i's records from off[i] (the
    counts' exclusive cumulative sum) and returns the counts again. Rows are skipped as `scan` skips them."""
    counts = np.zeros(len(rows), np.int64)
    for i in prange(len(rows)):
        r = rows[i]
        a0, a1, b0, b1 = atom_off[r], atom_off[r + 1], bond_off[r], bond_off[r + 1]
        n = a1 - a0
        if n == 0 or n > 128:
            continue
        element = atom[a0:a1, 0]
        skip = False
        for a in range(n):
            if element[a] == H:
                skip = True
        if skip:
            continue
        counts[i] = _formula_row(element, atom[a0:a1, 2], atom[a0:a1, 3], bond[b0:b1], bond_feat[b0:b1, 0],
                                 bond_feat[b0:b1, 2] != 0, atomic, fps[i], skels[i], tgt_fh, fh_off, side_owner,
                                 owner_fp, owner_bits, owner_skel, tau_bin, fill, out_s, out_d, out_v, out_b, off[i])
    return counts


def bits_of(fp: np.ndarray) -> np.ndarray:
    """Per fingerprint row its on-bit count, as `scan` takes the owners'."""
    return np.bitwise_count(fp).sum(1).astype(np.uint64)


def graph_of(columns: dict[str, np.ndarray], row: int) -> tuple[np.ndarray, ...]:
    """(element, hs, charge, ends, kind, ring) of a graph store row, as the kernels take them."""
    a = slice(int(columns["atom_off"][row]), int(columns["atom_off"][row + 1]))
    b = slice(int(columns["bond_off"][row]), int(columns["bond_off"][row + 1]))
    atom, feat = np.asarray(columns["atom"][a]), np.asarray(columns["bond_feat"][b])
    return (atom[:, 0].copy(), atom[:, 2].copy(), atom[:, 3].copy(), np.asarray(columns["bond"][b]).copy(),
            feat[:, 0].copy(), feat[:, 2] != 0)


def pieces_of(columns: dict[str, np.ndarray], row: int, max_k: int = 2) -> tuple[np.ndarray, ...]:
    """`enumerate_pieces` of a graph store row."""
    return enumerate_pieces(*graph_of(columns, row), max_k, ATOMIC_NUMBER)


def capped_smiles(mol: Chem.Mol, mask: tuple[int, int], caps: list[int]) -> str:
    """RDKit's canonical SMILES of the piece on atoms `mask` (two words) of `mol`, one H added per entry of `caps`:
    the cross-check of a digest, and the piece as a molecule. `mol` must be the parse the graph came from."""
    keep = [a for a in range(mol.GetNumAtoms()) if (int(mask[a >> 6]) >> (a & 63)) & 1]
    rw = Chem.RWMol(mol)
    for a in rw.GetAtoms():
        a.SetNumExplicitHs(a.GetTotalNumHs() + caps.count(a.GetIdx()))
        a.SetNoImplicit(True)
    for a in sorted(set(range(mol.GetNumAtoms())) - set(keep), reverse=True):
        rw.RemoveAtom(a)
    piece = rw.GetMol()
    Chem.SanitizeMol(piece)
    return Chem.MolToSmiles(piece)
