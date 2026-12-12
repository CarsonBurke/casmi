"""S's host half: the lattice rows of a batch's instances (`docs/history/omni-model-2026-11-15.md`, "The network";
target design, section 3), enumerated in the collator. Torch-free, so collator workers import no model code.

A lattice row of instance (molecule c, spectrum x) is a subformula u of c's formula M (0 <= u <= M elementwise) that
  (a) no fragment row of c reaches: u != f + s H - l H2O for every fragment formula f of c (its formula rows), every
      H shift s of `H_SHIFTS` and water loss l < N_LOSS (the items a formula row carries; any such u >= 0 is a valid
      item of f, so reach does not depend on the column), and
  (b) annotates a peak of x: its plain ion (H shift 0, no water loss) in the proton column or, where x has one, the
      carrier column is a valid item under `casmi.e2s.gpumatch.item_table` (n_H >= 0, m > 1, m within the precursor
      cap) and its m/z lies in the matching window of one of x's peaks, both computed as the device computes them.
Every H and H2O variant of u is a lattice subformula of its own, so a lattice row carries only those two columns.
These are an instance's selected rows. Its unselected lattice is every other u <= M that no fragment row reaches
and whose plain item is valid in a column (`item_table`'s validity, without the window): the subformulas that could
emit an item yet explain no peak. Its sampled rows are a uniform draw without replacement of min(sample, unseen) of
them, so their scores times unseen / rest estimate its mass in the normaliser without bias (exactly when every one
is drawn). The rows of an instance are its selected ones in mass order (the matching's order), ties by lattice
index, then its sampled ones in the same order; the instances' rows are contiguous in instance order (a CSR: per
instance its counts).

The mass of u is `mass(u)` below (a sum over `ELEMENTS` in order); the ion m/z of column k is
(mass(u) + delta_k) - charge * ELECTRON with delta_0 = sign(charge) M_H and delta_1 the carrier's mass, which is
`item_table`'s expression at shift 0 and no loss, bit for bit (adding 0.0 is exact).

Cost. Annotation depends on (M, x) only, so the instances of a formula group's list (one formula, many molecules)
share it; reach depends on c only. Per distinct formula the heavy part of the lattice (every non-H element's count
up to M's) is tabulated once, bucketed by its mass residue modulo M_H, with the terms of `mass` (so a candidate's
canonical mass is a few additions, bit for bit `mass(u)`: the terms in element order, zero terms adding nothing). A
peak's candidates are the combinations whose residue lies within its window over M_H of the target's (the buckets
the span covers, about 2 w / M_H of them), each with at most one H count. A spectrum's peaks come in m/z order, so per column
an insertion keeps the hits distinct and in (mass, index) order at little more than their count (any peak order is
still exact, only slower). Per molecule its reach is stamped with the molecule's generation in a table over M's
lattice that `Lattice` keeps across calls (nothing to unmark).
"""

from __future__ import annotations

import numpy as np
from numba import njit

from casmi.chem import ELECTRON, ELEMENT_MASSES, ELEMENTS
from casmi.forward.data import H_SHIFTS, I_H, I_O, M_H, MATCH_ABS, MATCH_PPM, N_LOSS

E = len(ELEMENTS)
SLACK = 1e-7  # Da: the residue search's margin over the exact window (the exact test decides)
GEN_MAX = np.iinfo(np.int32).max


@njit(cache=True)
def mass(u, masses):
    """mass(u): the canonical float64 mass of a composition (a sum over the elements in order)."""
    m = 0.0
    for e in range(u.shape[0]):
        m += u[e] * masses[e]
    return m


def box_counts(M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per formula (..., E) its lattice box prod_e (M_e + 1) and heavy combinations prod_{e != H} (M_e + 1) (each
    int64): its share of `contracts.OmniShape.lattice_box` and `lattice_combos`."""
    fac = np.asarray(M, np.int64) + 1
    combos = np.prod(np.delete(fac, I_H, axis=-1), axis=-1)
    return combos * fac[..., I_H], combos


@njit(cache=True)
def _grow(a, n):
    """`a` with room for at least n entries along its first axis (doubling; entries kept)."""
    if n <= a.shape[0]:
        return a
    out = np.empty((max(n, 2 * a.shape[0]),) + a.shape[1:], a.dtype)
    out[: a.shape[0]] = a
    return out


@njit(cache=True)
def _heavy(M):
    """M's heavy part: its non-H elements present (in element order), their mixed-radix strides (the first the
    slowest digit; H is the last, fastest digit of a lattice index), and the number of combinations."""
    heavy = np.empty(M.shape[0], np.int64)
    n = 0
    for e in range(M.shape[0]):
        if e != I_H and M[e] > 0:
            heavy[n] = e
            n += 1
    heavy = heavy[:n]
    stride = np.empty(n, np.int64)
    s = 1
    for i in range(n - 1, -1, -1):
        stride[i] = s
        s *= M[heavy[i]] + 1
    return heavy, stride, s


@njit(cache=True)
def _tables(M, heavy, n_combo, masses, mh):
    """M's heavy combinations: per combination (by index) its digits (n_combo, heavy) int16; and, grouped by mass
    residue modulo M_H into n_combo buckets of width 1 / n_combo (bucket b's at [b_off[b], b_off[b + 1])), the
    residues, the combination indices, the heavy masses (the H count's estimate) and the terms of `mass`: the sum of
    the elements before H (`pre`) and each heavy element's term after H (`post`); then the heavy masses and terms
    by combination index."""
    nhv = heavy.shape[0]
    n_post = 0
    for i in range(nhv):
        if heavy[i] > I_H:
            n_post += 1
    digits = np.empty((n_combo, nhv), np.int16)
    hm = np.empty(n_combo, np.float64)
    pre = np.empty(n_combo, np.float64)
    post = np.empty((n_combo, n_post), np.float64)
    res = np.empty(n_combo, np.float64)
    d = np.zeros(nhv, np.int64)
    for c in range(n_combo):  # in index order: an odometer over the digits, the last the fastest
        m = 0.0
        p = 0.0
        k = 0
        for i in range(nhv):
            e = heavy[i]
            term = d[i] * masses[e]
            digits[c, i] = d[i]
            m += term
            if e < I_H:
                p += term
            else:
                post[c, k] = term
                k += 1
        hm[c] = m
        pre[c] = p
        q = m / mh
        res[c] = q - np.floor(q)
        i = nhv - 1
        while i >= 0:
            d[i] += 1
            if d[i] <= M[heavy[i]]:
                break
            d[i] = 0
            i -= 1
    b_off = np.zeros(n_combo + 1, np.int64)  # a counting sort by bucket
    bucket = np.empty(n_combo, np.int64)
    for c in range(n_combo):
        bucket[c] = min(int(res[c] * n_combo), n_combo - 1)
        b_off[bucket[c] + 1] += 1
    for b in range(n_combo):
        b_off[b + 1] += b_off[b]
    fill = b_off[:-1].copy()
    order = np.empty(n_combo, np.int64)
    for c in range(n_combo):
        order[fill[bucket[c]]] = c
        fill[bucket[c]] += 1
    return digits, b_off, res[order], order, hm[order], pre[order], post[order], hm, pre, post


@njit(cache=True)
def _insert(bm, bL, n, mu, L):
    """Insert (mu, L) into the (mass, index)-sorted bm / bL [:n] (room for one more) unless there; the new n."""
    p = n
    while p > 0 and (bm[p - 1] > mu or (bm[p - 1] == mu and bL[p - 1] > L)):
        p -= 1
    if p > 0 and bm[p - 1] == mu and bL[p - 1] == L:
        return n
    for r in range(n, p, -1):
        bm[r] = bm[r - 1]
        bL[r] = bL[r - 1]
    bm[p] = mu
    bL[p] = L
    return n + 1


@njit(cache=True)
def _column(nh, b_off, rs, sc, shm, spre, spost, mz, q, delta, dh, cap, mh, h_mass, tol_ppm, tol_abs, bm, bL):
    """One column's hits over the peaks `mz` (lattice index c nh + j, mass mu), distinct and in (mass, index) order
    in bm / bL (grown as needed): (bm, bL, count)."""
    n = 0
    n_post = spost.shape[1]
    nb = b_off.shape[0] - 1
    for p in range(mz.shape[0]):
        x = mz[p]
        w = max(tol_ppm * 1e-6 * x, tol_abs)
        # neutral masses whose ion falls in [x - w, x + w], with margin
        lo = x - w + q * ELECTRON - delta - SLACK
        hi = x + w + q * ELECTRON - delta + SLACK
        if hi < 0.0:
            continue
        t = 0.5 * (lo + hi)
        r = t / mh
        f = r - np.floor(r)
        dd = 0.5 * (hi - lo) / mh
        # residues within dd of f, circularly: [f - dd, f + dd] (dd < 1/2)
        a, b = f - dd, f + dd
        spans = ((a, b), (a + 1.0, b + 1.0)) if a < 0.0 else ((a, b), (a - 1.0, b - 1.0))
        for s in range(2):
            lo_r, hi_r = spans[s]
            if not (hi_r >= 0.0 and lo_r < 1.0):  # also a NaN or infinite peak (no item matches it)
                continue
            b0 = int(lo_r * nb) if lo_r > 0.0 else 0
            b1 = nb - 1 if hi_r >= 1.0 else int(hi_r * nb)
            for i in range(b_off[b0], b_off[b1 + 1]):
                if rs[i] < lo_r or rs[i] > hi_r:  # the edge buckets' residues outside the span
                    continue
                j = int(np.floor((t - shm[i]) / mh + 0.5))
                if j < 0 or j >= nh:
                    continue
                mu = spre[i] + j * h_mass  # `mass(u)`, term by term in its order
                for k in range(n_post):
                    mu += spost[i, k]
                m = (mu + delta) - q * ELECTRON
                # the device's tests as it writes them (so a NaN anywhere rejects, as there)
                if not (m >= x - w and m <= x + w and m > 1.0 and m <= cap and j + dh >= 0):
                    continue
                bm = _grow(bm, n + 1)
                bL = _grow(bL, n + 1)
                n = _insert(bm, bL, n, mu, sc[i] * nh + j)
    return bm, bL, n


@njit(cache=True)
def _annotate(nh, b_off, rs, sc, shm, spre, spost, mz, charge, carrier_mass, carrier_h, pmz, masses, mh, tol_ppm, tol_abs,
              b0m, b0L, b1m, b1L, out_L, out_m, o):
    """The distinct lattice indices of M annotating a peak of one spectrum (peaks `mz`), in (mass, index) order,
    written from `o` into out_L / out_m (grown as needed): (b0m, b0L, b1m, b1L, out_L, out_m, count)."""
    q = float(charge)
    sign = 1.0 if charge > 0 else -1.0 if charge < 0 else 0.0  # torch.sign's
    cap = pmz + max(tol_ppm * 1e-6 * pmz, tol_abs)
    h_mass = masses[I_H]
    b0m, b0L, n0 = _column(nh, b_off, rs, sc, shm, spre, spost, mz, q, sign * mh, sign, cap, mh, h_mass, tol_ppm, tol_abs,
                           b0m, b0L)
    n1 = 0
    if not np.isnan(carrier_mass):
        b1m, b1L, n1 = _column(nh, b_off, rs, sc, shm, spre, spost, mz, q, carrier_mass, float(carrier_h), cap, mh, h_mass,
                               tol_ppm, tol_abs, b1m, b1L)
    out_L = _grow(out_L, o + n0 + n1)
    out_m = _grow(out_m, o + n0 + n1)
    i = j = n = 0
    while i < n0 or j < n1:  # merge the columns: one copy of a u both hit
        if j >= n1 or (i < n0 and (b0m[i] < b1m[j] or (b0m[i] == b1m[j] and b0L[i] <= b1L[j]))):
            if j < n1 and b0m[i] == b1m[j] and b0L[i] == b1L[j]:
                j += 1
            out_m[o + n], out_L[o + n] = b0m[i], b0L[i]
            i += 1
        else:
            out_m[o + n], out_L[o + n] = b1m[j], b1L[j]
            j += 1
        n += 1
    return b0m, b0L, b1m, b1L, out_L, out_m, n


@njit(cache=True)
def _ion(c, j, pre_c, post_c, h_mass, delta, q):
    """The plain ion m/z of u = (combination c, j H) in one column, as the device computes it: mass(u) from c's
    terms (`_tables`, bit for bit) plus the column's delta, less the charge's electrons."""
    mu = pre_c[c] + j * h_mass
    for k in range(post_c.shape[1]):
        mu += post_c[c, k]
    return (mu + delta) - q * ELECTRON


@njit(cache=True)
def _interval(c, nh, jmin, hm_c, pre_c, post_c, h_mass, mh, delta, q, cap):
    """The H counts j of combination c whose plain item is valid in one column (j >= jmin, m > 1, m <= cap): an
    interval (lo, hi), empty if lo > hi, as the ion rises with j. Estimated from the heavy mass (a margin of a
    whole H decides), else decided by the exact tests."""
    if jmin > nh - 1:
        return 1, 0
    est = (cap + q * ELECTRON - delta - hm_c) / mh  # the cap's H count
    if est < jmin - 1:
        return 1, 0
    if est >= nh:
        hi = nh - 1
    else:
        hi = max(min(nh - 1, int(np.floor(est))), jmin - 1)
        while hi >= jmin and not _ion(c, hi, pre_c, post_c, h_mass, delta, q) <= cap:
            hi -= 1
        while hi + 1 <= nh - 1 and _ion(c, hi + 1, pre_c, post_c, h_mass, delta, q) <= cap:
            hi += 1
    est = (1.0 + q * ELECTRON - delta - hm_c) / mh  # the m > 1 bound's H count
    if est < jmin - 1:
        lo = jmin
    else:
        lo = min(max(jmin, int(np.ceil(est))), hi + 1)
        while lo - 1 >= jmin and _ion(c, lo - 1, pre_c, post_c, h_mass, delta, q) > 1.0:
            lo -= 1
        while lo <= hi and not _ion(c, lo, pre_c, post_c, h_mass, delta, q) > 1.0:
            lo += 1
    return lo, hi


@njit(cache=True)
def _union_len(a0, a1, b0, b1):
    """|[a0, a1] u [b0, b1]| (either may be empty)."""
    la, lb = max(0, a1 - a0 + 1), max(0, b1 - b0 + 1)
    if la == 0 or lb == 0:
        return la + lb
    return la + lb - max(0, min(a1, b1) - max(a0, b0) + 1)


@njit(cache=True)
def _union_has(a0, a1, b0, b1, j):
    return (a0 <= j and j <= a1) or (b0 <= j and j <= b1)


@njit(cache=True)
def _union_kth(a0, a1, b0, b1, k):
    """The k-th (from 0) element of [a0, a1] u [b0, b1] in ascending order (k < `_union_len`)."""
    if a1 < a0 or (b1 >= b0 and b0 < a0):  # the earlier-starting nonempty interval first
        a0, a1, b0, b1 = b0, b1, a0, a1
    if b1 < b0 or b0 > a1 + 1:  # disjoint (or b empty): a's elements, then b's
        return a0 + k if k < a1 - a0 + 1 else b0 + k - (a1 - a0 + 1)
    return a0 + k  # overlapping or adjacent: one interval from a0


@njit(cache=True)
def _rand(state):
    """splitmix64: the next 64 random bits of `state` (a (1,) uint64 array)."""
    state[0] += np.uint64(0x9E3779B97F4A7C15)
    z = state[0]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@njit(cache=True)
def _below(state, n):
    """A uniform integer in [0, n) (53 random bits; n < 2^53)."""
    return min(int(float(_rand(state) >> np.uint64(11)) * (1.0 / 9007199254740992.0) * n), n - 1)


@njit(cache=True)
def pair_seeds(a, b):
    """Per pair (a[t], b[t]) of int64 keys a uint64 seed (splitmix64 of both): a read's deterministic draw, seeded
    by (molecule key, spectrum key)."""
    out = np.empty(a.shape[0], np.uint64)
    st = np.zeros(1, np.uint64)
    for t in range(a.shape[0]):
        st[0] = np.uint64(a[t])
        x = _rand(st)
        st[0] = x ^ np.uint64(b[t])
        out[t] = _rand(st)
    return out


@njit(cache=True)
def _lattice(inst_mol, inst_spec, inst_fid, order, fid_formula, formula_off, formulas, sp_off, sp_mz, sp_charge,
             sp_carrier_mass, sp_carrier_h, sp_pmz, masses, mh, tol_ppm, tol_abs, h_shifts, n_loss, n_sample, seeds,
             cap, out_n, out_rest, out_unseen, out_rows, out_mass, stamp, sel, gen, sgen):
    """Every instance's lattice rows (module docstring). Instances are visited in `order` (by formula, molecule,
    spectrum); `inst_fid` each one's formula (a row of `fid_formula`). Writes per instance its selected count into
    `out_n`, its sampled count (min(n_sample, unseen)) into `out_rest` and its unselected lattice's size into
    `out_unseen`; and, if cap >= 0 and the total is at most `cap`, the rows (compositions, masses) into `out_rows` /
    `out_mass` in instance order: per instance its selected rows in (mass, index) order, then its sampled ones
    (drawn from `seeds[t]`) in (mass, index) order. `stamp` / `sel` and `gen` / `sgen`: the reach table (per
    molecule) and the instance table (selected and drawn, per instance) with their generations, kept across calls.
    Returns (total, stamp, sel, gen, sgen)."""
    n_inst = inst_mol.shape[0]
    Ee = formulas.shape[1]
    write = cap >= 0
    h_mass = masses[I_H]
    st = np.zeros(1, np.uint64)
    # pass 1, in `order`: with `write` each instance's rows into a scratch, copied in instance order after
    start = np.zeros(n_inst, np.int64)
    sc_rows = np.empty((1024 if write else 0, Ee), np.int16)
    sc_m = np.empty(1024 if write else 0, np.float64)
    n_sc = 0
    b0m, b1m, a_m = np.empty(256, np.float64), np.empty(256, np.float64), np.empty(1024, np.float64)
    b0L, b1L, a_L = np.empty(256, np.int64), np.empty(256, np.int64), np.empty(1024, np.int64)
    rz = np.empty(64, np.int64)  # the molecule's distinct reached indices of combination 0 (no heavy atom): H counts
    low = np.zeros(8, np.int64)  # ... those of another combination, by H count below 8
    pick_L = np.empty(64, np.int64)  # an instance's unselected candidates (the scan) and its draws
    dL = np.empty(max(n_sample, 1), np.int64)
    order_m = np.empty(max(n_sample, 1), np.float64)
    order_L = np.empty(max(n_sample, 1), np.int64)
    c_delta = np.empty(2, np.float64)
    c_jmin = np.empty(2, np.int64)
    z = np.empty(4, np.int64)
    cols_lo = np.empty((2, 1), np.int64)
    cols_hi = np.empty((2, 1), np.int64)
    cum = np.empty(1, np.int64)
    i = 0
    while i < n_inst:
        fid = inst_fid[order[i]]
        M = fid_formula[fid].astype(np.int64)
        heavy, stride, n_combo = _heavy(M)
        nh = M[I_H] + 1
        if stamp.shape[0] < n_combo * nh:
            stamp = np.zeros(max(n_combo * nh, 2 * stamp.shape[0]), np.int32)
            sel = np.zeros(stamp.shape[0], np.int32)
            gen = 0
            sgen = 0
        digits, b_off, rs, sc, shm, spre, spost, hm_c, pre_c, post_c = _tables(M, heavy, n_combo, masses, mh)
        stride_o = 0  # a water loss's step in the heavy index (M without O: f has none to lose)
        for h in range(heavy.shape[0]):
            if heavy[h] == I_O:
                stride_o = stride[h]
        # the formula's block of instances
        b_end = i
        while b_end < n_inst and inst_fid[order[b_end]] == fid:
            b_end += 1
        # annotation once per distinct spectrum of the block
        specs = np.unique(inst_spec[order[i:b_end]])
        a_off = np.zeros(specs.shape[0] + 1, np.int64)
        for si in range(specs.shape[0]):
            s = specs[si]
            b0m, b0L, b1m, b1L, a_L, a_m, nc = _annotate(
                nh, b_off, rs, sc, shm, spre, spost, sp_mz[sp_off[s] : sp_off[s + 1]], sp_charge[s],
                sp_carrier_mass[s], sp_carrier_h[s], sp_pmz[s], masses, mh, tol_ppm, tol_abs, b0m, b0L, b1m, b1L,
                a_L, a_m, a_off[si])
            a_off[si + 1] = a_off[si] + nc
        # per molecule: stamp its reach with a new generation, filter its instances' candidates
        j = i
        while j < b_end:
            mol = inst_mol[order[j]]
            if gen == GEN_MAX:
                stamp[:] = 0
                gen = 0
            gen += 1
            n_rl = 0  # its distinct reached indices
            n_rz = 0
            low[:] = 0
            for r in range(formula_off[mol], formula_off[mol + 1]):
                ch = 0  # f's heavy combination index (f <= M: the store's fragments are subformulas)
                for h in range(heavy.shape[0]):
                    ch += formulas[r, heavy[h]] * stride[h]
                fh, fo = formulas[r, I_H], formulas[r, I_O]
                for loss in range(min(n_loss, fo + 1)):
                    co = ch - loss * stride_o
                    if co < 0 or co >= n_combo:  # never for subformulas; keeps a bad store in bounds
                        continue
                    for k in range(h_shifts.shape[0]):
                        uh = fh + h_shifts[k] - 2 * loss
                        if uh >= 0 and uh < nh:
                            L = co * nh + uh
                            if stamp[L] != gen:
                                stamp[L] = gen
                                n_rl += 1
                                if co == 0:
                                    rz = _grow(rz, n_rz + 1)
                                    rz[n_rz] = uh
                                    n_rz += 1
                                elif uh < 8:
                                    low[uh] += 1
            while j < b_end and inst_mol[order[j]] == mol:
                t = order[j]
                s = inst_spec[t]
                si = np.searchsorted(specs, s)
                start[t] = n_sc
                if write:
                    sc_rows = _grow(sc_rows, n_sc + a_off[si + 1] - a_off[si] + n_sample)
                    sc_m = _grow(sc_m, n_sc + a_off[si + 1] - a_off[si] + n_sample)
                for a in range(a_off[si], a_off[si + 1]):
                    L = a_L[a]
                    if stamp[L] == gen:
                        continue
                    if write:
                        c = L // nh
                        for e in range(Ee):
                            sc_rows[n_sc, e] = 0
                        for h in range(heavy.shape[0]):
                            sc_rows[n_sc, heavy[h]] = digits[c, h]
                        sc_rows[n_sc, I_H] = L - c * nh
                        sc_m[n_sc] = a_m[a]
                    n_sc += 1
                n_sel = n_sc - start[t]
                out_n[t] = n_sel
                # the valid plain items' lattice, per column (proton; carrier where there is one): its H intervals
                charge = sp_charge[s]
                q = float(charge)
                sign = 1.0 if charge > 0 else -1.0 if charge < 0 else 0.0
                cap_s = sp_pmz[s] + max(tol_ppm * 1e-6 * sp_pmz[s], tol_abs)
                n_col = 0
                if cap_s == cap_s:  # a NaN precursor: no valid item
                    c_delta[0], c_jmin[0] = sign * mh, max(0, -int(sign))
                    n_col = 1
                    if not np.isnan(sp_carrier_mass[s]):
                        c_delta[1], c_jmin[1] = sp_carrier_mass[s], max(0, -int(sp_carrier_h[s]))
                        n_col = 2
                # simple: every combination but 0 valid exactly at j >= jmin (M's ion under the cap; the lightest
                # one-atom combinations' ions above 1); else per combination intervals
                simple = True
                jmin_u = nh
                for k in range(n_col):
                    jmin_u = min(jmin_u, c_jmin[k])
                    if n_combo > 1 and c_jmin[k] <= nh - 1:
                        if not _ion(n_combo - 1, nh - 1, pre_c, post_c, h_mass, c_delta[k], q) <= cap_s:
                            simple = False
                        for h in range(heavy.shape[0]):
                            if not _ion(stride[h], c_jmin[k], pre_c, post_c, h_mass, c_delta[k], q) > 1.0:
                                simple = False
                if jmin_u > 7:
                    simple = False
                # combination 0's intervals, per column
                z[0], z[1], z[2], z[3] = 1, 0, 1, 0
                for k in range(n_col):
                    lo, hi = _interval(0, nh, c_jmin[k], hm_c[0], pre_c, post_c, h_mass, mh, c_delta[k], q, cap_s)
                    z[2 * k], z[2 * k + 1] = lo, hi
                if simple:
                    width = max(0, nh - jmin_u) if n_col else 0
                    valid = _union_len(z[0], z[1], z[2], z[3]) + (n_combo - 1) * width
                    reached = n_rl - n_rz
                    for h in range(min(jmin_u, 8)):
                        reached -= low[h]
                    for a in range(n_rz):
                        if _union_has(z[0], z[1], z[2], z[3], rz[a]):
                            reached += 1
                else:
                    if cols_lo.shape[1] < n_combo:
                        cols_lo = np.empty((2, n_combo), np.int64)
                        cols_hi = np.empty((2, n_combo), np.int64)
                        cum = np.empty(n_combo + 1, np.int64)
                    cum[0] = 0
                    for c in range(n_combo):
                        for k in range(2):
                            if k < n_col:
                                lo, hi = _interval(c, nh, c_jmin[k], hm_c[c], pre_c, post_c, h_mass, mh, c_delta[k],
                                                   q, cap_s)
                            else:
                                lo, hi = 1, 0
                            cols_lo[k, c], cols_hi[k, c] = lo, hi
                        cum[c + 1] = cum[c] + _union_len(cols_lo[0, c], cols_hi[0, c], cols_lo[1, c], cols_hi[1, c])
                    valid = cum[n_combo]
                    # the reached ones valid here: the reach again, each index once (a visit generation of `sel`)
                    if sgen == GEN_MAX:
                        sel[:] = 0
                        sgen = 0
                    sgen += 1
                    reached = 0
                    for r in range(formula_off[mol], formula_off[mol + 1]):
                        ch = 0
                        for h in range(heavy.shape[0]):
                            ch += formulas[r, heavy[h]] * stride[h]
                        fh, fo = formulas[r, I_H], formulas[r, I_O]
                        for loss in range(min(n_loss, fo + 1)):
                            co = ch - loss * stride_o
                            if co < 0 or co >= n_combo:
                                continue
                            for k in range(h_shifts.shape[0]):
                                uh = fh + h_shifts[k] - 2 * loss
                                if uh >= 0 and uh < nh and sel[co * nh + uh] != sgen:
                                    sel[co * nh + uh] = sgen
                                    if _union_has(cols_lo[0, co], cols_hi[0, co], cols_lo[1, co], cols_hi[1, co], uh):
                                        reached += 1
                unseen = valid - reached - n_sel
                if unseen < 0:
                    raise AssertionError("lattice: negative unselected count")
                rest = min(n_sample, unseen)
                out_unseen[t] = unseen
                out_rest[t] = rest
                if write and rest > 0:
                    if sgen == GEN_MAX:
                        sel[:] = 0
                        sgen = 0
                    sgen += 1
                    for a in range(start[t], start[t] + n_sel):  # the selected: their rows are in the scratch
                        L = 0
                        for h in range(heavy.shape[0]):
                            L += sc_rows[a, heavy[h]] * stride[h]
                        sel[L * nh + sc_rows[a, I_H]] = sgen
                    st[0] = seeds[t]
                    got = 0
                    if unseen <= n_sample or 2 * unseen < valid:  # scan the valid lattice for the unselected
                        n_pick = 0
                        for c in range(n_combo):
                            if simple:
                                if c == 0:
                                    a0, a1, b0, b1 = z[0], z[1], z[2], z[3]
                                else:
                                    a0, a1, b0, b1 = jmin_u, nh - 1 if n_col else -1, 1, 0
                            else:
                                a0, a1, b0, b1 = cols_lo[0, c], cols_hi[0, c], cols_lo[1, c], cols_hi[1, c]
                            for kk in range(_union_len(a0, a1, b0, b1)):
                                L = c * nh + _union_kth(a0, a1, b0, b1, kk)
                                if stamp[L] != gen and sel[L] != sgen:
                                    pick_L = _grow(pick_L, n_pick + 1)
                                    pick_L[n_pick] = L
                                    n_pick += 1
                        if n_pick != unseen:
                            raise AssertionError("lattice: the scan disagrees with the unselected count")
                        for a in range(rest):  # a partial Fisher-Yates draw (all of them when rest == unseen)
                            b = a + _below(st, n_pick - a) if rest < n_pick else a
                            pick_L[a], pick_L[b] = pick_L[b], pick_L[a]
                        for a in range(rest):
                            dL[a] = pick_L[a]
                        got = rest
                    else:  # rejection: at least half the valid lattice is unselected
                        while got < rest:
                            kq = _below(st, valid)
                            if simple:
                                nz = _union_len(z[0], z[1], z[2], z[3])
                                if kq < nz:
                                    c, jj = 0, _union_kth(z[0], z[1], z[2], z[3], kq)
                                else:
                                    c, jj = 1 + (kq - nz) // width, jmin_u + (kq - nz) % width
                            else:
                                c = np.searchsorted(cum[: n_combo + 1], kq, side="right") - 1
                                jj = _union_kth(cols_lo[0, c], cols_hi[0, c], cols_lo[1, c], cols_hi[1, c],
                                                kq - cum[c])
                            L = c * nh + jj
                            if stamp[L] == gen or sel[L] == sgen:
                                continue
                            sel[L] = sgen
                            dL[got] = L
                            got += 1
                    nd = 0  # the draws in (mass, index) order
                    for a in range(got):
                        c = dL[a] // nh
                        mu = pre_c[c] + (dL[a] - c * nh) * h_mass
                        for k in range(post_c.shape[1]):
                            mu += post_c[c, k]
                        nd = _insert(order_m, order_L, nd, mu, dL[a])
                    for a in range(nd):
                        L = order_L[a]
                        c = L // nh
                        for e in range(Ee):
                            sc_rows[n_sc, e] = 0
                        for h in range(heavy.shape[0]):
                            sc_rows[n_sc, heavy[h]] = digits[c, h]
                        sc_rows[n_sc, I_H] = L - c * nh
                        sc_m[n_sc] = order_m[a]
                        n_sc += 1
                elif rest > 0:
                    n_sc += rest
                j += 1
        i = b_end
    total = n_sc
    if not write or total > cap:
        return total, stamp, sel, gen, sgen
    # pass 2: rows in instance order
    pos = 0
    for t in range(n_inst):
        for a in range(start[t], start[t] + out_n[t] + out_rest[t]):
            for e in range(Ee):
                out_rows[pos, e] = sc_rows[a, e]
            out_mass[pos] = sc_m[a]
            pos += 1
    return total, stamp, sel, gen, sgen


class Lattice:
    """The lattice rows of instances of a `casmi.e2s.kpack.PackedStore` and `PackedSpectra` (module docstring):
    per instance its selected rows, then `sample` sampled ones at most (the batch shape's
    `contracts.OmniShape.lattice_sample`: no default here, so a collator cannot drift from its shape).
    `__call__` writes them into a batch's fields; `counts` gives each instance's row count alone (the packer's
    cost; the same pass, so always `__call__`'s). Not thread-safe: it keeps its reach and instance tables across
    calls (one per collator worker)."""

    def __init__(self, store, spectra, sample: int, tol_ppm: float = MATCH_PPM, tol_abs: float = MATCH_ABS):
        self.formula_off = np.asarray(store.formula_off, np.int64)
        self.formulas = np.asarray(store.formula_counts())  # a compact store's narrower dtype: the kernel widens
        self.sp_off = np.asarray(spectra.off, np.int64)
        self.sp_mz = np.asarray(spectra.mz, np.float64)
        self.charge = np.asarray(spectra.charge, np.int64)
        self.carrier_mass = np.asarray(spectra.carrier_mass, np.float64)
        self.carrier_h = np.asarray(spectra.carrier_h, np.int64)
        self.pmz = np.asarray(spectra.precursor_mz, np.float64)
        self.sample, self.tol_ppm, self.tol_abs = int(sample), float(tol_ppm), float(tol_abs)
        self._stamp, self._sel, self._gen, self._sgen = np.zeros(1 << 16, np.int32), np.zeros(1 << 16, np.int32), 0, 0

    def _run(self, i_mol, i_spec, seeds, cap, n, rest, unseen, rows, masses):
        i_mol, i_spec = np.asarray(i_mol, np.int64), np.asarray(i_spec, np.int64)
        own = self.formulas[self.formula_off[i_mol + 1] - 1]
        fid_formula, fid = np.unique(own, axis=0, return_inverse=True)
        fid = fid.reshape(-1).astype(np.int64)
        order = np.lexsort((i_spec, i_mol, fid))
        total, self._stamp, self._sel, self._gen, self._sgen = _lattice(
            i_mol, i_spec, fid, order, fid_formula, self.formula_off, self.formulas, self.sp_off, self.sp_mz,
            self.charge, self.carrier_mass, self.carrier_h, self.pmz, ELEMENT_MASSES, M_H, self.tol_ppm, self.tol_abs,
            H_SHIFTS.astype(np.int64), N_LOSS, self.sample, np.asarray(seeds, np.uint64), cap, n, rest, unseen, rows,
            masses, self._stamp, self._sel, self._gen, self._sgen)
        return total

    def sizes(self, i_mol: np.ndarray, i_spec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per instance (store row i_mol[t], spectrum i_spec[t]) its selected rows, sampled rows
        (min(sample, unseen)) and unselected lattice size (each int64)."""
        k = len(i_mol)
        n, rest, unseen = np.zeros(k, np.int64), np.zeros(k, np.int64), np.zeros(k, np.int64)
        self._run(i_mol, i_spec, np.zeros(k, np.uint64), -1, n, rest, unseen, np.zeros((0, E), np.int16),
                  np.zeros(0, np.float64))
        return n, rest, unseen

    def counts(self, i_mol: np.ndarray, i_spec: np.ndarray) -> np.ndarray:
        """Per instance its lattice rows, selected and sampled (int64): what a batch's capacity must hold."""
        n, rest, _ = self.sizes(i_mol, i_spec)
        return n + rest

    def __call__(self, i_mol: np.ndarray, i_spec: np.ndarray, seeds: np.ndarray, v: dict[str, np.ndarray]) -> int:
        """Fills a batch's lattice fields whole (`v`, the buffer's views: i_lattice, i_lattice_rest, i_lattice_unseen
        (spectra,), lattice (cap, E), lattice_mass (cap,)): per instance its counts (0 for the padding instances
        past len(i_mol)) and its rows, instance by instance, each its selected rows in mass order then its sampled
        ones (a uniform draw without replacement from its unselected lattice, from its seed `seeds[t]`: fresh in
        training, `pair_seeds` of its keys in reads), and 0 in the padding rows past them (the collator's buffer is
        uninitialised: padding must hold numbers). Returns the total. Raises `casmi.e2s.kpack.BatchOverflow` if the
        rows exceed the capacity."""
        from casmi.e2s.kpack import BatchOverflow

        k = len(i_mol)
        n, rest, unseen, rows, masses = (v[f] for f in ("i_lattice", "i_lattice_rest", "i_lattice_unseen", "lattice",
                                                         "lattice_mass"))
        if len(n) < k or len(seeds) != k:
            raise ValueError(f"{len(n)} count slots and {len(seeds)} seeds for {k} instances")
        total = self._run(i_mol, i_spec, seeds, len(rows), n[:k], rest[:k], unseen[:k], rows, masses)
        if total > len(rows):
            raise BatchOverflow("lattice rows")
        for f in (n, rest, unseen):
            f[k:] = 0
        rows[total:] = 0
        masses[total:] = 0
        return int(total)
