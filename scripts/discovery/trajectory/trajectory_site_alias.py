"""Compare leading same-formula rivals at identical measured ion assignments.

The census has no answers. A row counts assignment pairs with multiplicity,
including chemically symmetric assignments, as in the opportunity integral.
"""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import numpy as np
from numba import njit

from casmi import usage
from scripts.discovery import (
    observed_bridge_issue,
    observed_physical_resolve,
    observed_sites,
    observed_two_channel,
    path_opportunity,
)
from scripts.discovery import refit_model_data as data
from scripts.discovery import trajectory_site_graph as graph
from scripts.discovery.refit_model_data import require
from scripts.discovery.trajectory_site_graph import mix

ROOT = Path("data/tmp/discovery_trajectory_site_20261212")
FIELDS = ("mass", "shells", "bond", "two", "four", "six", "nearest", "span", "nearest_span")
KINDS = ("bridge", "central", "ring")
GROUPS = ("all", "second")


class Graphs(NamedTuple):
    ao: np.ndarray
    head: np.ndarray
    links: np.ndarray
    off: np.ndarray
    codes: np.ndarray
    pos: np.ndarray


@njit(cache=True, nogil=True)
def _tile(buffer, draws, atoms, bonds, feat, ao, bo, sites, c0, c1, r0, r1):
    for i, draw in enumerate(draws):
        a = atoms[ao[i] : ao[i + 1]]
        b = bonds[bo[i] : bo[i + 1]]
        f = feat[bo[i] : bo[i + 1]]
        head, links = graph.native(a, b, f)
        states = graph.refine(a, head, links)
        lo, hi = buffer.ao[draw], buffer.ao[draw + 1]
        if len(head) != hi - lo or len(links) > len(a) * 6:
            raise ValueError("wrong draw size")
        buffer.head[lo:hi] = head
        buffer.links[6 * lo : 6 * lo + len(links)] = links
        dst = buffer.off[draw]
        for cuts in (c1[c0[draw] : c0[draw + 1]], r1[r0[draw] : r0[draw + 1]]):
            code, pos = graph.describe(sites[draw], a, head, links, cuts, states)
            buffer.codes[dst : dst + len(pos)] = code
            buffer.pos[dst : dst + len(pos)] = pos
            dst += len(pos)
        if dst != buffer.off[draw + 1]:
            raise ValueError("wrong physical extent")


def _prefix(length):
    return np.r_[np.int32(0), length.cumsum(dtype=np.int32)]


def _readonly(x):
    view = np.asarray(x).view()
    view.setflags(write=False)
    return view


def collect(v, two, selected):
    active = np.zeros(len(v.sid), np.bool_)
    active[v.index.ravel()[selected]] = True
    rows = np.flatnonzero(active)
    require(not active[0] and len(rows) > 0, "invalid live drawing")
    ao = _prefix(active * v.whole[:, 5])
    extent = _prefix(active * (np.diff(v.cut_off) + np.diff(two.ring_off)))
    buf = Graphs(
        ao,
        np.empty(ao[-1], np.int16),
        np.empty((6 * ao[-1], 4), np.int16),
        extent,
        np.empty((extent[-1], 2, 6), np.uint64),
        np.empty(extent[-1], np.int16),
    )
    written = 0
    for sl, col in observed_sites.ordered(
        observed_bridge_issue.GRAPH, v.sid[rows], observed_bridge_issue.GRAPH_PIN
    ):
        _tile(
            buf,
            rows[sl],
            col["atom"],
            col["bond"],
            col["bond_feat"],
            col["atom_off"],
            col["bond_off"],
            v.sites,
            v.cut_off,
            _readonly(v.cuts),
            two.ring_off,
            _readonly(two.ring),
        )
        written += len(rows[sl])
    require(written == len(rows), "incomplete native projection")
    return buf


@njit(cache=True)
def _side(parent, part, d):
    x = np.uint64(0)
    for i in range(5, 24):
        a = np.int32(part[i])
        if d:
            a = np.int32(parent[i]) - a + 128 * (i == 6)
        x = mix(x, a)
    return x


@njit(cache=True)
def _mass(kind, hit, iso, parent, a, b, mode):
    transfer = hit[3] if not kind else hit[1] & 31
    key = np.uint64(kind + 4 * (hit[0] + 128 * (transfer + 32 * iso)))
    for i in range(4, 8):
        key = mix(key, hit[i])
    local = np.uint64(0)
    for i in range(5, 24):
        p, x, y = np.int32(parent[i]), np.int32(a[i]), np.int32(b[i])
        if not kind:
            t = x if not mode else p - x
        elif mode == 1:
            t = p - x - y
        elif mode == 3:
            t = p - x + y
        else:
            t = x - y
        if i == 6:
            t += 128 if (not kind and mode) or (kind and mode != 3) else 0
            if kind and mode == 1:
                t += 128
        if i < 8:
            local = mix(local, p * 512 + t)
        else:
            if not (0 <= t <= p):
                raise ValueError("impossible product")
            key = mix(key, p * 256 + t)
    return key, local


@njit(cache=True)
def _counts(keys, counts, k, x, start):
    """Linear-probed multiset, with one column per equality question."""
    mask = keys.shape[0] - 1
    idx = np.int64(x & np.uint64(mask))
    while counts[idx, k] and keys[idx, k] != x:
        idx = (idx + 1) & mask
    if start:
        keys[idx, k] = x
        counts[idx, k] += 1
    return counts[idx, k]


@njit(cache=True)
def _scan(hits, isotope, primary, parent, cuts, ring, code, edge, head, links, start, keys, counts, out):
    queue = np.empty(len(head), np.int32)
    dist = np.empty(len(head), np.uint8)
    previous, span = -1, 0
    x = np.empty(6, np.uint64)
    for i, h in enumerate(hits):
        if primary:
            a = np.int64(h[1])
            mode = np.int64(h[2])
            key, local = _mass(0, h, isotope[i], parent, cuts[a], cuts[a], mode)
            kind, d, b, e = 0, mode, 0, 0
        else:
            mode = h[1] >> 5
            kind = 1 + (mode >= 2)
            d, e = mode & 1, np.int64(mode != 3)
            a, b = np.int64(h[2]), np.int64(h[3])
            if kind == 1:
                key, local = _mass(kind, h, isotope[i], parent, cuts[a], cuts[b], mode)
            else:
                key, local = _mass(kind, h, isotope[i], parent, ring[a], ring[b], mode)
                a, b = len(cuts) + a, len(cuts) + b
        row = out[kind]
        n = _counts(keys, counts, 0, key, start)
        if not n:
            continue
        row[0] += n
        sa = _side(parent, cuts[a], d) if kind == 1 else np.uint64(0)
        sb = _side(parent, cuts[b], e) if kind == 1 else np.uint64(0)
        for step in range(6):
            left = mix(code[a, d, 0], sa)
            if step:
                left = mix(left, code[a, d, step])
            if not primary:
                right = mix(code[b, e, 0], sb)
                if step:
                    right = mix(right, code[b, e, step])
                left = mix(min(left, right), max(left, right))
            x[step] = mix(mix(key, local), left)
            n = _counts(keys, counts, step + 1, x[step], start)
            row[step + 1] += n
            if not step and not n:
                break
        if not n and step == 0:
            continue
        if not primary:
            pair = (a << 12) + (b << 2) + mode
            if pair != previous:
                span = graph.separation(head, links, edge[a] ^ d, edge[b] ^ e, queue, dist)
                previous = pair
        row[7] += _counts(keys, counts, 7, mix(x[0], span), start)
        row[8] += _counts(keys, counts, 8, mix(x[5], span), start)


@njit(cache=True, nogil=True)
def census(buf, selected, index, c0, c1, r0, r1, whole, off, hits, iso, off2, hits2, iso2):
    answer = np.zeros((len(selected), 2, 3, 9), np.int64)
    for q, slots in enumerate(selected):
        lead = slots[0]
        if lead < 0:
            continue
        size = 8
        while size < 2 * (off[lead + 1] - off[lead] + off2[lead + 1] - off2[lead]):
            size *= 2
        keys = np.empty((size, 9), np.uint64)
        counts = np.zeros((size, 9), np.int32)
        temp = np.empty((3, 9), np.int64)
        for k, s in enumerate(slots):
            if s < 0:
                break
            draw = index[s]
            a, b = buf.ao[draw], buf.ao[draw + 1]
            i, j = buf.off[draw], buf.off[draw + 1]
            temp.fill(0)
            for primary in (True, False):
                if primary:
                    h = hits[off[s] : off[s + 1]]
                    isotope = iso[off[s] : off[s + 1]]
                else:
                    h = hits2[off2[s] : off2[s + 1]]
                    isotope = iso2[off2[s] : off2[s + 1]]
                _scan(
                    h,
                    isotope,
                    primary,
                    whole[draw],
                    c1[c0[draw] : c0[draw + 1]],
                    r1[r0[draw] : r0[draw + 1]],
                    buf.codes[i:j],
                    buf.pos[i:j],
                    buf.head[a:b],
                    buf.links[6 * a : 6 * b],
                    k == 0,
                    keys,
                    counts,
                    temp,
                )
            if k:
                answer[q, 0] += temp
                if k == 1:
                    answer[q, 1] += temp
    return answer


def choose(v, menu, score):
    require(
        np.array_equal(menu.sid, v.sid[v.source.index])
        and np.array_equal(menu.groups, v.source.groups)
        and np.isfinite(score[menu.sid >= 0]).all(),
        "changed product axes",
    )
    ranks = np.argsort(-np.where(menu.sid >= 0, score, -np.inf), axis=1, kind="stable")
    original = np.full(menu.sid.size, -1, np.int64)
    good = v.position >= 0
    original[v.position[good]] = np.flatnonzero(good)
    selected = np.full(score.shape, -1, np.int64)
    gap = np.full(len(score), np.inf)
    for q, order in enumerate(ranks):
        live = order[menu.sid[q, order] >= 0]
        if not len(live):
            continue
        cols = live[menu.groups[q, live] == menu.groups[q, live[0]]]
        if len(cols) < 2:
            continue
        dest = original[q * len(order) + cols]
        require(
            (dest >= 0).all()
            and len(np.unique(dest // v.index.shape[1])) == 1
            and np.array_equal(v.sid[v.index.ravel()[dest]], menu.sid[q, cols]),
            "different carrier or physical slot",
        )
        selected[q, : len(cols)] = dest
        gap[q] = score[q, cols[0]] - score[q, cols[1]]
    return selected, gap


def report(out):
    ans = {}
    for k, name in enumerate(KINDS):
        p = out[:, k]
        require((p[:, 1] <= p[:, 0]).all() and (p[:, 2:] <= p[:, 1:2]).all(), "non-nested alias counts")
        ans[name] = dict(
            pairs=dict(zip(FIELDS, p.sum(0).tolist(), strict=True)),
            aliases=int((p[:, 1] > 0).sum()),
            splits=dict(zip(FIELDS[2:], (p[:, 2:] != p[:, 1:2]).sum(0).tolist(), strict=True)),
        )
    return ans


def audit(role, menu, score):
    begin = perf_counter()
    v = observed_physical_resolve.load(role)["products"]
    two = observed_two_channel.load(role, "products", bridge=v)
    selected, gap = choose(v, menu, score)
    rows = selected[selected >= 0]
    opened = perf_counter()
    buf = collect(v, two, rows)
    ready = perf_counter()
    clock = dict(
        open_s=opened - begin,
        graph_s=ready - opened,
        draws=int(np.count_nonzero(np.diff(buf.ao))),
        slots=len(rows),
    )
    print(role, clock, flush=True)
    counts = census(
        buf,
        selected,
        v.index.ravel(),
        v.cut_off,
        v.cuts,
        two.ring_off,
        two.ring,
        v.whole,
        v.hit_off,
        v.hits,
        v.isotope,
        two.off,
        two.hits,
        two.isotope,
    )
    clock["counts_s"] = perf_counter() - ready
    pmz = v.source.values[:, :, 2].max(1)
    live = selected[:, 0] >= 0
    return dict(
        **clock,
        owners=len(selected),
        scores=data.sha(score),
        menu=data.sha(menu.sid),
        counts=data.sha(counts),
        blocks={
            k: dict(
                owners=int(mask.sum()),
                **{name: report(counts[mask, i]) for i, name in enumerate(GROUPS)},
            )
            for k, mask in dict(
                all=live, heavy=live & (pmz >= 550), close=gap <= 2, heavy_close=(pmz >= 550) & (gap <= 2)
            ).items()
        },
    )


def main():
    trial = path_opportunity
    run = trial.direct.event.trial(trial.MODEL)
    raw, menus, _ = trial.direct.prices(run, trial.FIT, trial.CONTROL)
    root = ROOT / "alias.json"
    require(not root.exists(), "existing census")
    with usage.Scope() as scope:
        doc = dict(
            control=trial.CONTROL,
            fit=trial.FIT,
            graph=observed_bridge_issue.GRAPH_PIN,
            code=data.digest(__file__),
            implementation=data.digest(graph.__file__),
            roles={
                role: audit(role, menus[role]["products"], raw[role]["products"]["independent"])
                for role in ("history", "prospective")
            },
        )
        doc.update(process=usage.process(), scope=scope.report())
    ROOT.mkdir(parents=True, exist_ok=True)
    with root.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
    print(root, data.digest(root), doc["process"], doc["scope"])


if __name__ == "__main__":
    main()
