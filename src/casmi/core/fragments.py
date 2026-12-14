from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from rdkit import Chem

from casmi.core.chem import ELEMENT_INDEX, ELEMENT_MASSES, ELEMENTS

MAX_ATOMS = 128
H_INDEX = ELEMENT_INDEX["H"]


@dataclass(frozen=True)
class MolGraph:
    elements: np.ndarray
    hydrogens: np.ndarray
    charges: np.ndarray
    bonds: np.ndarray
    bond_types: np.ndarray
    bond_in_ring: np.ndarray

    @property
    def n_atoms(self) -> int:
        return len(self.elements)


_BOND_TYPE = {
    Chem.BondType.SINGLE: 1,
    Chem.BondType.DOUBLE: 2,
    Chem.BondType.TRIPLE: 3,
    Chem.BondType.AROMATIC: 4,
}


def mol_graph(mol: Chem.Mol) -> MolGraph | None:
    n = mol.GetNumAtoms()
    if n == 0 or n > MAX_ATOMS:
        return None
    try:
        elements = np.array([ELEMENT_INDEX[a.GetSymbol()] for a in mol.GetAtoms()], np.int8)
    except KeyError:
        return None
    hydrogens = np.array([a.GetTotalNumHs() for a in mol.GetAtoms()], np.int8)
    charges = np.array([a.GetFormalCharge() for a in mol.GetAtoms()], np.int8)
    bonds = np.array([(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()], np.int16).reshape(-1, 2)
    types = np.array([_BOND_TYPE.get(b.GetBondType(), 1) for b in mol.GetBonds()], np.int8)
    ring = np.array([b.IsInRing() for b in mol.GetBonds()], np.bool_)
    return MolGraph(elements, hydrogens, charges, bonds, types, ring)


ONE = np.uint64(1)
DEBRUIJN = np.uint64(0x03F79D71B4CB0A89)
DEBRUIJN_INDEX = np.zeros(64, np.int64)
for _i in range(64):
    DEBRUIJN_INDEX[((1 << _i) * int(DEBRUIJN) % (1 << 64)) >> 58] = _i


@njit(cache=True)
def _adjacency(n, bu, bv):
    adj = np.zeros((n, 2), np.uint64)
    for b in range(len(bu)):
        u, v = bu[b], bv[b]
        adj[u, v >> 6] |= ONE << np.uint64(v & 63)
        adj[v, u >> 6] |= ONE << np.uint64(u & 63)
    return adj


@njit(cache=True)
def _flood(adj, s):
    c0 = ONE << np.uint64(s & 63) if s < 64 else np.uint64(0)
    c1 = np.uint64(0) if s < 64 else ONE << np.uint64(s & 63)
    f0, f1 = c0, c1
    while f0 | f1:
        n0, n1 = np.uint64(0), np.uint64(0)
        while f0:
            low = f0 & (~f0 + ONE)
            a = DEBRUIJN_INDEX[(low * DEBRUIJN) >> np.uint64(58)]
            n0 |= adj[a, 0]
            n1 |= adj[a, 1]
            f0 ^= low
        while f1:
            low = f1 & (~f1 + ONE)
            a = DEBRUIJN_INDEX[(low * DEBRUIJN) >> np.uint64(58)] + 64
            n0 |= adj[a, 0]
            n1 |= adj[a, 1]
            f1 ^= low
        f0, f1 = n0 & ~c0, n1 & ~c1
        c0 |= f0
        c1 |= f1
    return c0, c1


@njit(cache=True)
def _cut_components(n, adj, bu, bv, cut, k, out_lo, out_hi, out_cuts, out_cut_idx, count):
    for t in range(k):
        u, v = bu[cut[t]], bv[cut[t]]
        adj[u, v >> 6] &= ~(ONE << np.uint64(v & 63))
        adj[v, u >> 6] &= ~(ONE << np.uint64(u & 63))
    seen0, seen1 = np.uint64(0), np.uint64(0)
    over = False
    for i in range(n if k == 0 else 2 * k):
        x = i if k == 0 else (bu[cut[i >> 1]] if i % 2 == 0 else bv[cut[i >> 1]])
        if ((seen0 if x < 64 else seen1) >> np.uint64(x & 63)) & ONE:
            continue
        c0, c1 = _flood(adj, x)
        seen0 |= c0
        seen1 |= c1
        ok = True
        for t in range(k):
            u, v = bu[cut[t]], bv[cut[t]]
            inu = ((c0 if u < 64 else c1) >> np.uint64(u & 63)) & ONE
            inv = ((c0 if v < 64 else c1) >> np.uint64(v & 63)) & ONE
            if inu == inv:
                ok = False
                break
        if not ok:
            continue
        if count >= len(out_lo):
            over = True
            break
        out_lo[count], out_hi[count], out_cuts[count] = c0, c1, k
        for t in range(out_cut_idx.shape[1]):
            out_cut_idx[count, t] = cut[t] if t < k else -1
        count += 1
    for t in range(k):
        u, v = bu[cut[t]], bv[cut[t]]
        adj[u, v >> 6] |= ONE << np.uint64(v & 63)
        adj[v, u >> 6] |= ONE << np.uint64(u & 63)
    return count, over


@njit(cache=True)
def _splitmix64(x):
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


@njit(cache=True)
def cut_labels(n, bu, bv):
    m = len(bu)
    deg = np.zeros(n + 1, np.int64)
    for b in range(m):
        deg[bu[b] + 1] += 1
        deg[bv[b] + 1] += 1
    start = np.cumsum(deg)
    fill = start[:-1].copy()
    nbr = np.empty(2 * m, np.int64)
    nbr_bond = np.empty(2 * m, np.int64)
    for b in range(m):
        nbr[fill[bu[b]]], nbr_bond[fill[bu[b]]] = bv[b], b
        fill[bu[b]] += 1
        nbr[fill[bv[b]]], nbr_bond[fill[bv[b]]] = bu[b], b
        fill[bv[b]] += 1
    up = np.full(n, -1, np.int64)
    seen = np.zeros(n, np.bool_)
    order = np.empty(n, np.int64)
    tree = np.zeros(m, np.bool_)
    t = 0
    for root in range(n):
        if seen[root]:
            continue
        seen[root] = True
        order[t] = root
        head, t = t, t + 1
        while head < t:
            a = order[head]
            head += 1
            for j in range(start[a], start[a + 1]):
                if not seen[nbr[j]]:
                    seen[nbr[j]] = True
                    up[nbr[j]] = nbr_bond[j]
                    tree[nbr_bond[j]] = True
                    order[t] = nbr[j]
                    t += 1
    label = np.zeros(m, np.uint64)
    acc = np.zeros(n, np.uint64)
    for b in range(m):
        if not tree[b]:
            label[b] = _splitmix64(np.uint64(b))
            acc[bu[b]] ^= label[b]
            acc[bv[b]] ^= label[b]
    for i in range(n - 1, -1, -1):
        c = order[i]
        e = up[c]
        if e >= 0:
            label[e] = acc[c]
            acc[bu[e] if bv[e] == c else bv[e]] ^= acc[c]
    return label


@njit(cache=True)
def _first_subset(cut, k):
    for t in range(k):
        cut[t] = t


@njit(cache=True)
def _next_subset(cut, k, m):
    t = k - 1
    while t >= 0 and cut[t] == m - k + t:
        t -= 1
    if t < 0:
        return False
    cut[t] += 1
    for j in range(t + 1, k):
        cut[j] = cut[j - 1] + 1
    return True


@njit(cache=True)
def _xor(label, cut, k):
    x = np.uint64(0)
    for t in range(k):
        x ^= label[cut[t]]
    return x


@njit(cache=True)
def _bridge_component(cut, k, bu, side):
    c0, c1 = ~np.uint64(0), ~np.uint64(0)
    for t in range(k):
        r = cut[t]
        which = -1
        for j in range(k):
            if j == t:
                continue
            x = bu[cut[j]]
            w = 0 if ((side[r, 0, x >> 6] >> np.uint64(x & 63)) & ONE) else 1
            if which == -1:
                which = w
            elif w != which:
                return np.uint64(0), np.uint64(0)
        c0 &= side[r, which, 0]
        c1 &= side[r, which, 1]
    return c0, c1


@njit(cache=True)
def _find_val(arr, lo, hi, target):
    while lo < hi:
        mid = (lo + hi) >> 1
        v = arr[mid]
        if v < target:
            lo = mid + 1
        elif v > target:
            hi = mid
        else:
            return mid
    return -1


@njit(cache=True)
def _upper_bound(arr, lo, hi, val):
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] <= val:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def _emit_3cut(out_lo, out_hi, out_cuts, out_cut_idx, count, cap, c0, c1, a, b, c):
    if count >= cap:
        return count, True
    out_lo[count], out_hi[count], out_cuts[count] = c0, c1, 3
    out_cut_idx[count, 0] = a
    out_cut_idx[count, 1] = b
    out_cut_idx[count, 2] = c
    for t in range(3, out_cut_idx.shape[1]):
        out_cut_idx[count, t] = -1
    return count + 1, False


@njit(cache=True)
def enumerate_fragments(n, bu, bv, max_k, max_fragments):
    m = len(bu)
    adj = _adjacency(n, bu, bv)
    label = cut_labels(n, bu, bv)
    zero = np.uint64(0)
    cut = np.zeros(max(max_k, 1), np.int64)
    ord_l = np.argsort(label, kind="mergesort")
    uniq_val = np.empty(m, np.uint64)
    uniq_start = np.empty(m + 1, np.int64)
    u = 0
    i = 0
    while i < m:
        v = label[ord_l[i]]
        uniq_val[u] = v
        uniq_start[u] = i
        j = i + 1
        while j < m and label[ord_l[j]] == v:
            j += 1
        u += 1
        i = j
    uniq_start[u] = m
    n_bridges = uniq_start[1] if (u > 0 and uniq_val[0] == zero) else 0
    start_nz = 1 if n_bridges > 0 else 0
    bound = n
    if max_k >= 1 and n_bridges > 0:
        bound += 2 * n_bridges
    if max_k >= 2 and m >= 2:
        if n_bridges >= 2:
            bound += n_bridges * (n_bridges - 1) // 2
        for r in range(start_nz, u):
            run = uniq_start[r + 1] - uniq_start[r]
            if run >= 2:
                bound += (run * (run - 1) // 2) * 3
    if max_k >= 3 and m >= 3 and bound < max_fragments:
        if n_bridges >= 3:
            bound += n_bridges * (n_bridges - 1) * (n_bridges - 2) // 6
        if n_bridges > 0 and bound < max_fragments:
            for r in range(start_nz, u):
                run = uniq_start[r + 1] - uniq_start[r]
                if run >= 2:
                    bound += n_bridges * (run * (run - 1) // 2)
                    if bound >= max_fragments:
                        break
        if bound < max_fragments:
            for r0 in range(start_nz, u):
                v0 = uniq_val[r0]
                c0_run = uniq_start[r0 + 1] - uniq_start[r0]
                for r1 in range(r0 + 1, u):
                    v1 = uniq_val[r1]
                    target = v0 ^ v1
                    if target > v1:
                        r2 = _find_val(uniq_val, r1 + 1, u, target)
                        if r2 >= 0:
                            c1_run = uniq_start[r1 + 1] - uniq_start[r1]
                            c2_run = uniq_start[r2 + 1] - uniq_start[r2]
                            bound += 4 * c0_run * c1_run * c2_run
                            if bound >= max_fragments:
                                break
                if bound >= max_fragments:
                    break
    for k in range(4, min(max_k, m) + 1):
        if bound >= max_fragments:
            break
        _first_subset(cut, k)
        while True:
            if _xor(label, cut, k) == zero:
                bound += k + 1
                if bound >= max_fragments:
                    break
            if not _next_subset(cut, k, m):
                break
    cap = min(bound, max_fragments)
    out_lo, out_hi = np.empty(cap, np.uint64), np.empty(cap, np.uint64)
    out_cuts, out_cut_idx = np.empty(cap, np.int8), np.empty((cap, max(max_k, 1)), np.int16)
    count, over = _cut_components(n, adj, bu, bv, cut, 0, out_lo, out_hi, out_cuts, out_cut_idx, 0)
    side = np.zeros((m, 2, 2), np.uint64)
    if max_k >= 2 and n_bridges > 0:
        for i in range(n_bridges):
            b = ord_l[i]
            u0, v0 = bu[b], bv[b]
            adj[u0, v0 >> 6] &= ~(ONE << np.uint64(v0 & 63))
            adj[v0, u0 >> 6] &= ~(ONE << np.uint64(u0 & 63))
            side[b, 0, 0], side[b, 0, 1] = _flood(adj, u0)
            side[b, 1, 0], side[b, 1, 1] = _flood(adj, v0)
            adj[u0, v0 >> 6] |= ONE << np.uint64(v0 & 63)
            adj[v0, u0 >> 6] |= ONE << np.uint64(u0 & 63)
    if max_k >= 1 and m >= 1 and not over:
        for i in range(n_bridges):
            b = ord_l[i]
            if max_k >= 2:
                for s in range(2):
                    if count >= cap:
                        over = True
                        break
                    out_lo[count], out_hi[count], out_cuts[count] = side[b, s, 0], side[b, s, 1], 1
                    out_cut_idx[count, 0] = b
                    for t in range(1, out_cut_idx.shape[1]):
                        out_cut_idx[count, t] = -1
                    count += 1
                if over:
                    break
            else:
                cut[0] = b
                count, over = _cut_components(n, adj, bu, bv, cut, 1, out_lo, out_hi, out_cuts, out_cut_idx, count)
                if over:
                    break
    record_pairs = max_k >= 3 and m >= 3 and n_bridges > 0 and not over
    if max_k >= 3 and m >= 3 and not over:
        ord_pos = np.empty(m, np.int64)
        bond_run = np.empty(m, np.int64)
        for r in range(u):
            for idx in range(uniq_start[r], uniq_start[r + 1]):
                e = ord_l[idx]
                ord_pos[e] = idx
                bond_run[e] = r
    else:
        ord_pos = np.empty(0, np.int64)
        bond_run = np.empty(0, np.int64)
    if record_pairs:
        pair_base = np.empty(u, np.int64)
        n_pairs = 0
        for r in range(u):
            pair_base[r] = n_pairs
            if r >= start_nz:
                run = uniq_start[r + 1] - uniq_start[r]
                if run >= 2:
                    n_pairs += run * (run - 1) // 2
        pair_comp = np.empty((n_pairs, 2, 2), np.uint64)
        pair_ok = np.zeros(n_pairs, np.uint8)
    else:
        pair_base = np.empty(0, np.int64)
        pair_comp = np.empty((0, 2, 2), np.uint64)
        pair_ok = np.empty(0, np.uint8)
    if max_k >= 2 and m >= 2 and not over:
        for a in range(n_bridges):
            if over:
                break
            b0 = ord_l[a]
            cut[0] = b0
            for c in range(a + 1, n_bridges):
                b1 = ord_l[c]
                cut[1] = b1
                c0, c1 = _bridge_component(cut, 2, bu, side)
                if c0 | c1:
                    if count >= cap:
                        over = True
                        break
                    out_lo[count], out_hi[count], out_cuts[count] = c0, c1, 2
                    out_cut_idx[count, 0] = b0
                    out_cut_idx[count, 1] = b1
                    for t in range(2, out_cut_idx.shape[1]):
                        out_cut_idx[count, t] = -1
                    count += 1
        pid = 0
        for r in range(start_nz, u):
            if over:
                break
            s_r = uniq_start[r]
            e_r = uniq_start[r + 1]
            for a in range(s_r, e_r):
                if over:
                    break
                cut[0] = ord_l[a]
                for c in range(a + 1, e_r):
                    cut[1] = ord_l[c]
                    prev = count
                    count, over = _cut_components(n, adj, bu, bv, cut, 2, out_lo, out_hi, out_cuts, out_cut_idx, count)
                    if over:
                        break
                    if record_pairs:
                        if count - prev == 2:
                            pair_comp[pid, 0, 0] = out_lo[prev]
                            pair_comp[pid, 0, 1] = out_hi[prev]
                            pair_comp[pid, 1, 0] = out_lo[prev + 1]
                            pair_comp[pid, 1, 1] = out_hi[prev + 1]
                            pair_ok[pid] = 1
                        pid += 1
    if max_k >= 3 and m >= 3 and not over:
        for a in range(m - 2):
            if over:
                break
            la = label[a]
            cut[0] = a
            ua = bu[a]
            ua_w = ua >> 6
            ua_bit = ONE << np.uint64(ua & 63)
            for b in range(a + 1, m - 1):
                if over:
                    break
                lb = label[b]
                cut[1] = b
                if la == zero and lb == zero:
                    p = ord_pos[b] + 1
                    if p >= n_bridges:
                        continue
                    ub = bu[b]
                    wa = 0 if ((side[a, 0, ub >> 6] >> np.uint64(ub & 63)) & ONE) else 1
                    wb = 0 if (side[b, 0, ua_w] & ua_bit) else 1
                    sab0 = side[a, wa, 0] & side[b, wb, 0]
                    sab1 = side[a, wa, 1] & side[b, wb, 1]
                    if (sab0 | sab1) == zero:
                        continue
                    ub_w = ub >> 6
                    ub_bit = ONE << np.uint64(ub & 63)
                    for idx in range(p, n_bridges):
                        c = ord_l[idx]
                        uc = bu[c]
                        if not (((sab0 if uc < 64 else sab1) >> np.uint64(uc & 63)) & ONE):
                            continue
                        wca = 0 if (side[c, 0, ua_w] & ua_bit) else 1
                        wcb = 0 if (side[c, 0, ub_w] & ub_bit) else 1
                        if wca != wcb:
                            continue
                        c0 = sab0 & side[c, wca, 0]
                        c1 = sab1 & side[c, wca, 1]
                        if c0 | c1:
                            count, over = _emit_3cut(out_lo, out_hi, out_cuts, out_cut_idx, count, cap, c0, c1, a, b, c)
                            if over:
                                break
                elif la == zero:
                    r = bond_run[b]
                    s_r = uniq_start[r]
                    e_r = uniq_start[r + 1]
                    p = ord_pos[b] + 1
                    if p >= e_r:
                        continue
                    ub = bu[b]
                    w = 0 if ((side[a, 0, ub >> 6] >> np.uint64(ub & 63)) & ONE) else 1
                    sa0, sa1 = side[a, w, 0], side[a, w, 1]
                    run_len = e_r - s_r
                    ib = ord_pos[b] - s_r
                    row_base = pair_base[r] + ib * (2 * run_len - ib - 1) // 2 - ord_pos[b] - 1
                    for idx in range(p, e_r):
                        c = ord_l[idx]
                        pid = row_base + idx
                        if pair_ok[pid]:
                            if pair_comp[pid, 0, ua_w] & ua_bit:
                                c0 = pair_comp[pid, 0, 0] & sa0
                                c1 = pair_comp[pid, 0, 1] & sa1
                            elif pair_comp[pid, 1, ua_w] & ua_bit:
                                c0 = pair_comp[pid, 1, 0] & sa0
                                c1 = pair_comp[pid, 1, 1] & sa1
                            else:
                                continue
                            if c0 | c1:
                                count, over = _emit_3cut(out_lo, out_hi, out_cuts, out_cut_idx, count, cap, c0, c1, a, b, c)
                                if over:
                                    break
                        else:
                            cut[2] = c
                            count, over = _cut_components(n, adj, bu, bv, cut, 3, out_lo, out_hi, out_cuts, out_cut_idx, count)
                            if over:
                                break
                elif lb == zero:
                    r = bond_run[a]
                    s_r = uniq_start[r]
                    e_r = uniq_start[r + 1]
                    s_search = ord_pos[a] + 1
                    if s_search >= e_r or ord_l[e_r - 1] <= b:
                        continue
                    p = s_search if ord_l[s_search] > b else _upper_bound(ord_l, s_search, e_r, b)
                    ub = bu[b]
                    ub_w = ub >> 6
                    ub_bit = ONE << np.uint64(ub & 63)
                    w = 0 if (side[b, 0, ua_w] & ua_bit) else 1
                    sb0, sb1 = side[b, w, 0], side[b, w, 1]
                    run_len = e_r - s_r
                    ia = ord_pos[a] - s_r
                    row_base = pair_base[r] + ia * (2 * run_len - ia - 1) // 2 - ord_pos[a] - 1
                    for idx in range(p, e_r):
                        c = ord_l[idx]
                        pid = row_base + idx
                        if pair_ok[pid]:
                            if pair_comp[pid, 0, ub_w] & ub_bit:
                                c0 = pair_comp[pid, 0, 0] & sb0
                                c1 = pair_comp[pid, 0, 1] & sb1
                            elif pair_comp[pid, 1, ub_w] & ub_bit:
                                c0 = pair_comp[pid, 1, 0] & sb0
                                c1 = pair_comp[pid, 1, 1] & sb1
                            else:
                                continue
                            if c0 | c1:
                                count, over = _emit_3cut(out_lo, out_hi, out_cuts, out_cut_idx, count, cap, c0, c1, a, b, c)
                                if over:
                                    break
                        else:
                            cut[2] = c
                            count, over = _cut_components(n, adj, bu, bv, cut, 3, out_lo, out_hi, out_cuts, out_cut_idx, count)
                            if over:
                                break
                elif la == lb:
                    if n_bridges == 0 or ord_l[n_bridges - 1] <= b:
                        continue
                    p = 0 if ord_l[0] > b else _upper_bound(ord_l, 0, n_bridges, b)
                    r = bond_run[a]
                    s_r = uniq_start[r]
                    run_len = uniq_start[r + 1] - s_r
                    ia = ord_pos[a] - s_r
                    ib = ord_pos[b] - s_r
                    pid = pair_base[r] + ia * (2 * run_len - ia - 1) // 2 + (ib - ia - 1)
                    if pair_ok[pid]:
                        p00, p01 = pair_comp[pid, 0, 0], pair_comp[pid, 0, 1]
                        p10, p11 = pair_comp[pid, 1, 0], pair_comp[pid, 1, 1]
                        for idx in range(p, n_bridges):
                            c = ord_l[idx]
                            uc = bu[c]
                            uc_bit = ONE << np.uint64(uc & 63)
                            if (p00 if uc < 64 else p01) & uc_bit:
                                w = 0 if (side[c, 0, ua_w] & ua_bit) else 1
                                c0, c1 = p00 & side[c, w, 0], p01 & side[c, w, 1]
                            elif (p10 if uc < 64 else p11) & uc_bit:
                                w = 0 if (side[c, 0, ua_w] & ua_bit) else 1
                                c0, c1 = p10 & side[c, w, 0], p11 & side[c, w, 1]
                            else:
                                continue
                            if c0 | c1:
                                count, over = _emit_3cut(out_lo, out_hi, out_cuts, out_cut_idx, count, cap, c0, c1, a, b, c)
                                if over:
                                    break
                    else:
                        for idx in range(p, n_bridges):
                            cut[2] = ord_l[idx]
                            count, over = _cut_components(n, adj, bu, bv, cut, 3, out_lo, out_hi, out_cuts, out_cut_idx, count)
                            if over:
                                break
                else:
                    target = la ^ lb
                    r = _find_val(uniq_val, start_nz, u, target)
                    if r < 0:
                        continue
                    s_r = uniq_start[r]
                    e_r = uniq_start[r + 1]
                    if ord_l[e_r - 1] <= b:
                        continue
                    p = s_r if ord_l[s_r] > b else _upper_bound(ord_l, s_r, e_r, b)
                    for idx in range(p, e_r):
                        cut[2] = ord_l[idx]
                        count, over = _cut_components(n, adj, bu, bv, cut, 3, out_lo, out_hi, out_cuts, out_cut_idx, count)
                        if over:
                            break
    for k in range(4, min(max_k, m) + 1):
        if over:
            break
        _first_subset(cut, k)
        while True:
            if _xor(label, cut, k) == zero:
                bridges = True
                for t in range(k):
                    bridges &= label[cut[t]] == zero
                if bridges:
                    c0, c1 = _bridge_component(cut, k, bu, side)
                    if c0 | c1:
                        if count >= cap:
                            over = True
                            break
                        out_lo[count], out_hi[count], out_cuts[count] = c0, c1, k
                        for t in range(out_cut_idx.shape[1]):
                            out_cut_idx[count, t] = cut[t] if t < k else -1
                        count += 1
                else:
                    count, over = _cut_components(n, adj, bu, bv, cut, k, out_lo, out_hi, out_cuts, out_cut_idx, count)
                    if over:
                        break
            if not _next_subset(cut, k, m):
                break
    return out_lo[:count], out_hi[:count], out_cuts[:count], out_cut_idx[:count], over


@njit(cache=True)
def fragment_formulas(lo, hi, elements, hydrogens, n_elements, h_index):
    nf = len(lo)
    n = len(elements)
    out = np.zeros((nf, n_elements), np.int16)
    for f in range(nf):
        for i in range(n):
            inside = (lo[f] >> np.uint64(i)) & np.uint64(1) if i < 64 else (hi[f] >> np.uint64(i - 64)) & np.uint64(1)
            if inside:
                out[f, elements[i]] += 1
                out[f, h_index] += hydrogens[i]
    return out


@dataclass(frozen=True)
class Fragments:
    lo: np.ndarray
    hi: np.ndarray
    n_cuts: np.ndarray
    cut_bonds: np.ndarray
    formulas: np.ndarray
    masses: np.ndarray
    overflowed: bool


def fragment(graph: MolGraph, max_k: int = 3, max_fragments: int = 1 << 15) -> Fragments:
    bu = graph.bonds[:, 0].astype(np.int64)
    bv = graph.bonds[:, 1].astype(np.int64)
    lo, hi, n_cuts, cut_idx, over = enumerate_fragments(graph.n_atoms, bu, bv, max_k, max_fragments)
    formulas = fragment_formulas(lo, hi, graph.elements.astype(np.int64), graph.hydrogens.astype(np.int64), len(ELEMENTS), H_INDEX)
    masses = formulas.astype(np.float64) @ ELEMENT_MASSES
    return Fragments(lo, hi, n_cuts, cut_idx, formulas, masses, bool(over))


def atom_mask(frags: Fragments, n_atoms: int) -> np.ndarray:
    bits = np.arange(n_atoms)
    lo_bits = (frags.lo[:, None] >> np.minimum(bits, 63).astype(np.uint64)[None, :]) & np.uint64(1)
    hi_bits = (frags.hi[:, None] >> np.maximum(bits - 64, 0).astype(np.uint64)[None, :]) & np.uint64(1)
    return np.where(bits[None, :] < 64, lo_bits, hi_bits).astype(bool)
