"""Portable measured identity evidence, independent of the candidate energy model."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
from numba import njit, prange

from casmi.data import corpus
from scripts.discovery import raw_references_match as match
from scripts.discovery import reference_odds as model

FORMAT = "casmi.reference.public.1"
TILE = 4096


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_index(root, pin):
    """No project filesystem, corpus, identity cache or access to answers required."""
    root = Path(root)
    blob = (root / "manifest.json").read_bytes()
    require(hashlib.sha256(blob).hexdigest() == pin, "unknown measured index")
    doc = json.loads(blob)
    require(
        doc["schema"] == FORMAT and set(doc["files"]) == {"records.npz", "mz.bin", "power.bin"},
        "index schema",
    )
    for name, meta in doc["files"].items():
        path = root / name
        require(
            path.stat().st_size == meta["size"] and digest(path) == meta["sha256"], "changed reference data"
        )
    with np.load(io.BytesIO((root / "records.npz").read_bytes()), allow_pickle=False) as f:
        x = SimpleNamespace(**dict(f))
    n = len(x.pmz)
    k = len(x.key)
    require(
        n == doc["measurements"]["scans"]
        and k == doc["measurements"]["keys"]
        and len(x.identity) == len(x.mode) == len(x.source) == len(x.carrier) == len(x.provenance) == n
        and len(x.off) == n + 1
        and x.off[0] == 0
        and (np.diff(x.off) > 0).all()
        and (np.diff(x.pmz) >= 0).all()
        and np.isfinite(x.pmz).all()
        and (x.pmz > 0).all()
        and np.isin(x.mode, [-1, 1]).all()
        and (x.identity >= 0).all()
        and (x.identity < k).all()
        and len(x.slot_off) == k + 1
        and x.slot_off[0] == 0
        and x.slot_off[-1] == len(x.sid) == len(x.group)
        and (np.diff(x.slot_off) >= 0).all()
        and len(np.unique(x.sid)) == len(x.sid)
        and (x.source >= 0).all()
        and (x.source < len(x.names)).all()
        and (x.carrier >= 0).all()
        and (x.carrier < len(x.adducts)).all(),
        "reference axis mismatch",
    )
    x.mz = np.memmap(root / "mz.bin", np.float64, "r")
    x.power = np.memmap(root / "power.bin", np.float32, "r")
    require(len(x.mz) == len(x.power) == x.off[-1], "wrong spectral width")
    x.by_key = np.argsort(x.identity, kind="stable")
    x.is_neg = x.mode < 0
    x.precursor_mz = x.pmz
    return x


def observations(path):
    """Every measured acquisition is eligible to veto a contact, including unsupported carriers."""
    cols = [
        "molecule_id",
        "precursor_mz",
        "adduct",
        "ionization_mode",
        "ms2_mzs",
        "ms2_normalized_intensities",
    ]
    frame = pl.read_parquet(path, columns=cols)
    roster = frame.group_by("molecule_id", maintain_order=True).len()
    ids = roster["molecule_id"].to_numpy()
    require(len(ids) > 0 and not frame["molecule_id"].null_count(), "no observed owners")
    group = (
        frame["molecule_id"].replace_strict(dict(zip(ids.tolist(), range(len(ids)), strict=True))).to_numpy()
    )
    order = np.argsort(group, kind="stable")
    raw = frame[order]
    pmz = raw["precursor_mz"].to_numpy().astype(np.float64)
    mz, power = raw["ms2_mzs"], raw["ms2_normalized_intensities"]
    require(mz.list.len().equals(power.list.len()), "peak counts")
    off = np.r_[np.int64(0), mz.list.len().to_numpy().cumsum(dtype=np.int64)]
    m, y = [v.explode(empty_as_null=False).to_numpy().astype(np.float64) for v in (mz, power)]
    require(
        np.isfinite(pmz).all()
        and (pmz > 0).all()
        and np.isfinite(m).all()
        and np.isfinite(y).all()
        and len(m) == len(y) == off[-1]
        and (y >= 0).all(),
        "invalid acquired peaks",
    )
    for a, b in zip(off[:-1], off[1:], strict=True):
        if np.any(np.diff(m[a:b]) < 0):
            at = np.argsort(m[a:b], kind="stable")
            m[a:b], y[a:b] = m[a:b][at], y[a:b][at]
    return SimpleNamespace(
        ids=ids,
        owner=group[order].astype(np.int64),
        pmz=pmz,
        starts=np.r_[np.int64(0), roster["len"].to_numpy().cumsum(dtype=np.int64)],
        adduct=raw["adduct"].fill_null("").to_numpy(),
        mode=match.modes(raw["ionization_mode"]),
        native=(off, m, y),
        clean=corpus.clean_peaks(off, m, y, pmz),
    )


@njit(cache=True, parallel=True)
def contacts(owner, local, starts, raw, clean, peaks, full, trimmed, reference):
    """Symmetric cross-carrier screen. Rows already share a nominated identity."""
    result = np.zeros(len(local), np.uint8)
    for i in prange(len(local)):
        d = local[i]
        a, b = peaks[0][d], peaks[0][d + 1]
        mz, power = peaks[1][a:b], peaks[2][a:b]
        for j in range(starts[owner[i]], starts[owner[i] + 1]):
            u, v = raw[0][j], raw[0][j + 1]
            w, z = clean[0][j], clean[0][j + 1]
            # No additional mass gate. Reject processed copies even with revised
            # precursor, polarity or adduct after an identity is nominated.
            flag = match.processed(raw[1][u:v], mz, raw[2][u:v], power, 0.0)
            flag |= match.processed(clean[1][w:z], mz, clean[2][w:z], power, 0.0)
            if flag:
                result[i] = flag
                break
            if match._mirror(full, j, reference, d) or match._mirror(reference, d, full, j):
                result[i] = 4
                break
            if match._mirror(trimmed, j, reference, d) or match._mirror(reference, d, trimmed, j):
                result[i] = 8
                break
    return result


def packed(index, ids):
    length = index.off[ids + 1] - index.off[ids]
    off = np.r_[np.int64(0), length.cumsum(dtype=np.int64)]
    gather = np.repeat(index.off[ids] - off[:-1], length)
    gather += np.arange(len(gather))
    return off, index.mz[gather], index.power[gather]


def nominations(index, q, allowed):
    qi, ri = match.windows(index, q, allowed, False)
    code, link = np.unique(q.owner[qi] * len(index.key) + index.identity[ri], return_inverse=True)
    owner, key = np.divmod(code, len(index.key))
    # Search every public acquisition of each nominated key, including other
    # instruments and carriers outside the precursor window.
    by_key = index.by_key[allowed[index.by_key]]
    grouped = index.identity[by_key]
    start = np.searchsorted(grouped, key)
    width = np.searchsorted(grouped, key, side="right") - start
    require((width > 0).all(), "nomination without approved measurement")
    full_link = np.repeat(np.arange(len(key)), width)
    idx = np.repeat(start - width.cumsum() + width, width)
    all_rows = by_key[idx + np.arange(len(idx))]
    return SimpleNamespace(
        qi=qi, ri=ri, link=link, owner=owner, key=key, all_rows=all_rows, full_link=full_link
    )


def boundaries(donors, selection):
    index = np.searchsorted(donors, selection)
    order = np.argsort(index, kind="stable")
    offsets = np.searchsorted(index[order], np.arange(0, len(donors) + TILE, TILE))
    return index, order, offsets


def evaluate(index, q, n):
    """Bound working storage independently of query and database sizes."""
    rows = np.arange(len(q.pmz))
    full = match._prepare(rows, q.native, q.pmz)
    trimmed = full if q.native is q.clean else match._prepare(rows, q.clean, q.pmz)
    donors = np.unique(n.all_rows)
    all_index, all_seq, all_off = boundaries(donors, n.all_rows)
    index_pair, seq, off = boundaries(donors, n.ri)
    veto = np.zeros(len(n.owner), np.uint8)
    out = np.zeros((len(n.ri), 4), np.float32)
    for j, a in enumerate(range(0, len(donors), TILE)):
        ids = donors[a : a + TILE]
        peaks = packed(index, ids)
        reference = match._prepare(np.arange(len(ids)), peaks, index.pmz[ids])
        cell = all_seq[all_off[j] : all_off[j + 1]]
        group = n.full_link[cell]
        flags = contacts(
            n.owner[group], all_index[cell] - a, q.starts, q.native, q.clean, peaks, full, trimmed, reference
        )
        np.bitwise_or.at(veto, group, flags)
        at = seq[off[j] : off[j + 1]]
        at = at[veto[n.link[at]] == 0]
        if len(at):
            out[at] = match._pairs(n.qi[at], index_pair[at] - a, full, reference)
    return veto, out


def measure(index, q, allowed=None):
    if allowed is None:
        allowed = np.ones(len(index.pmz), bool)
    require(allowed.dtype == bool and allowed.shape == index.pmz.shape, "unbound donor restriction")
    n = nominations(index, q, allowed)
    veto, out = evaluate(index, q, n)
    keep = veto == 0
    select = keep[n.link]
    qi, ri = n.qi[select], n.ri[select]
    ids = np.cumsum(keep) - 1
    link = ids[n.link[select]]
    values = np.empty((len(qi), 6), np.float32)
    values[:, :4] = out[select]
    values[:, 4] = (index.pmz[ri] / q.pmz[qi] - 1) * 1.0e6
    values[:, 5] = index.adducts[index.carrier[ri]] == q.adduct[qi]
    require((values[:, :2] < 0.950001).all() and np.isfinite(values).all(), "invalid measurement")
    owner = n.owner[keep]
    features = (
        model.encode(link, qi, ri, values, np.diff(q.native[0])[qi], index.off[ri + 1] - index.off[ri])
        if len(owner)
        else np.empty((0, 36))
    )
    sizes = np.diff(q.native[0][q.starts])
    return SimpleNamespace(
        ids=q.ids,
        owner=owner,
        key=n.key[keep],
        x=features,
        peaks=sizes,
        pairs=np.bincount(n.owner[n.link], minlength=len(q.ids)),
        measurements=np.bincount(q.owner[qi], minlength=len(q.ids)),
        direct=np.bincount(n.owner[(veto & 3) != 0], minlength=len(q.ids)),
        entropy=np.bincount(n.owner[(veto & 12) != 0], minlength=len(q.ids)),
        removed=np.bincount(n.owner[veto != 0], minlength=len(q.ids)),
    )


def address(index, table, bank):
    """Join all canonical representatives under exactly the active bank and exclusions."""
    require(np.array_equal(table.ids, bank.ids), "query order drift")
    routes = bank.search.routes
    active = bank.selected
    owner = routes.owner[active].astype(np.int64)
    groups = routes.group[active]
    group_key = owner * (1 << 32) + groups
    require((np.diff(group_key) > 0).all() and (np.diff(bank.sid) > 0).all(), "unordered physical inventory")
    start = index.slot_off[table.key]
    count = index.slot_off[table.key + 1] - start
    address = np.repeat(start - count.cumsum() + count, count)
    address += np.arange(len(address))
    links = np.repeat(np.arange(len(table.key)), count)
    group = index.group[address]
    sid = index.sid[address]
    pair = table.owner[links] * (1 << 32) + group
    i = np.searchsorted(group_key, pair)
    ok = i < len(group_key)
    ok[ok] = group_key[i[ok]] == pair[ok]
    ok &= ~np.isin(sid, bank.search.banned)
    sid, group, links, i = sid[ok], group[ok], links[ok], i[ok]
    r = np.searchsorted(bank.group, group)
    local = np.searchsorted(bank.sid, sid)
    require(
        (local < len(bank.sid)).all()
        and np.array_equal(bank.sid[local], sid)
        and (local >= bank.off[r]).all()
        and (local < bank.off[r + 1]).all(),
        "wrong group or slot",
    )
    slot = np.r_[np.int64(0), routes.visible[active].cumsum(dtype=np.int64)]
    position = slot[i] + local - bank.off[r]
    return SimpleNamespace(sid=sid, groups=group, positions=position, link=links, owner=table.owner[links])


def scores(table, weights):
    require(weights.shape == (36,) and np.isfinite(weights).all(), "wrong density parameters")
    lr, total = model.access(table.owner, table.x @ weights, len(table.ids))
    return SimpleNamespace(link=lr, total=total)


def increment(table, opportunity, edges, chosen, energy, prior):
    """Access log-odds for an arbitrary K-column physical readout without branch labels."""
    require(
        0 < prior < 1
        and chosen.sid.shape == energy.shape == chosen.positions.shape
        and len(energy) == len(table.ids),
        "incompatible measurement readout",
    )
    valid = chosen.sid >= 0
    require(np.isfinite(energy[valid]).all(), "nonfinite physical energy")
    x = np.where(valid, energy, -np.inf).astype(np.float64)
    z = np.logaddexp.reduce(x, axis=1)
    order = np.argsort(edges.positions)
    at = np.searchsorted(edges.positions[order], chosen.positions[valid])
    pos = chosen.positions[valid]
    ids = np.flatnonzero(valid)
    hit = at < len(order)
    hit[hit] = edges.positions[order[at[hit]]] == pos[hit]
    select = ids[hit]
    ref = order[at[hit]]
    row, col = np.unravel_index(select, valid.shape)
    require(
        np.array_equal(row, edges.owner[ref]) and np.array_equal(chosen.sid[row, col], edges.sid[ref]),
        "crossed measurement identity",
    )
    key = edges.link[ref]
    require(len(np.unique(key)) == len(key), "duplicate candidate identity")
    out = np.zeros_like(x)
    out[row, col] = np.logaddexp(0.0, z[row] + model.logit(prior) + opportunity.link[key] - x[row, col])
    return out


def conditional_tail(total, peaks, null):
    """Log tail evidence under one-sided excess, using finite-sample null ranks.

    Under an exchangeable null, (1 + #null at least as high)/(m+1) is a
    conservative p-value in each fixed peak stratum. Integrating a*p**(a-1)
    for 0<a<1 gives an e-value without choosing a single alternative strength.
    The index and query distribution can differ from this calibration set.
    """
    require(total.shape == peaks.shape and not np.isnan(total).any(), "invalid access observations")
    bins = np.searchsorted(null.cuts, peaks)
    result = np.zeros(len(total))
    for i in range(len(null.off) - 1):
        x = null.values[null.off[i] : null.off[i + 1]]
        row = bins == i
        rank = len(x) + 1 - np.searchsorted(x, total[row], side="left")
        t = -np.log(rank / (len(x) + 1))
        active = t > 1.0e-5
        e = 0.5 + t / 6 + t * t / 24
        e[active] = (np.expm1(t[active]) - t[active]) / (t[active] * t[active])
        result[row] = np.log(e)
    return result


def constrained(table, original, null):
    """Require both predictive support and sufficient evidence against the empirical null."""
    upper = conditional_tail(original.total, table.peaks, null)
    new = np.minimum(original.total, upper)
    supported = np.isfinite(original.total)
    delta = np.zeros_like(new)
    delta[supported] = new[supported] - original.total[supported]
    return SimpleNamespace(total=new, link=original.link + delta[table.owner])
