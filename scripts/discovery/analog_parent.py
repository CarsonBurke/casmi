"""Public parent writer for fresh measured precursors, without spectral donor anchors.

This module receives the same catalogue, unaided measured projection and Structure
reader used for retrieval. Width controls acquisition only. Unobserved slots stay
in the writer normalizer, and catalogue membership is checked before acquisition.
"""

from __future__ import annotations

import hashlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import pyarrow as pa

from casmi.inverse import analog_parent as law
from casmi.inverse import analog_parent_graphs as graphs
from casmi.inverse import local_drawings
from scripts.discovery import observed_sites
from scripts.discovery.analog_parent_bank import open_assets as open_assets
from scripts.discovery.observed_bank_codec import TILE, require


def _sha(value):
    return hashlib.sha256(np.ascontiguousarray(value)).hexdigest()


def _bounded(pool, work, fn, limit):
    pending = deque()
    for item in work:
        pending.append(pool.submit(fn, *item))
        if len(pending) >= limit:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()


def parent_values(asset, plans, price, workers):
    """One physical embedding per requested parent, reused across all measured displacements."""
    import torch

    start = perf_counter()
    sid, plan = law.spans(plans, TILE)
    if plan is None:
        return np.empty(0, np.float32), dict(parents=0, prices=0)
    ptr, q_ptr, owners, source, dest = plan
    require(sum(len(p.ptr) - 1 for p in plans) == len(price.query), "foreign parent owner axis")
    query = price.query
    device = query.device
    require(device.type == "cuda" and query.dtype == torch.float32, "expected native Structure reader")
    with torch.inference_mode():
        q = torch.as_tensor(owners, device=device)
        a = torch.as_tensor(source, device=device)
        b = torch.as_tensor(dest, device=device)
        costs = query.new_full((len(a),), float("nan"))
        del plan, source, dest
        ready = perf_counter()
        seen = 0
        probes = []
        for i, packed in enumerate(asset.bits(sid, workers)):
            selected = query.index_select(0, q[q_ptr[i] : q_ptr[i + 1]])
            code = price.embed(torch.as_tensor(packed, device=device))
            block = selected @ code.T
            sl = slice(ptr[i], ptr[i + 1])
            costs[b[sl]] = block.view(-1)[a[sl]]
            if i % 19 == 0:
                test = a[sl][:: max(1, (sl.stop - sl.start) // 16)]
                direct = (selected[test // len(code)] * code[test % len(code)]).sum(1)
                probes.append(torch.stack([direct, block.view(-1)[test]]))
            seen += len(code)
            del code, block, selected
        sample = torch.cat(probes, dim=1)
        values = costs.cpu().numpy()
        require(
            seen == len(sid) and np.isfinite(values).all()
            and torch.allclose(*sample, atol=2e-5, rtol=1e-5),
            "missing or inconsistent parent price",
        )
        error = float((sample[0] - sample[1]).abs().max())
    return values, dict(
        parents=len(sid), prices=len(values), sid=_sha(sid), checks=sample.size(1), maximum=error,
        layout_s=ready - start, price_s=perf_counter() - ready,
    )


def select(plans, asset, scores):
    start = 0
    selected = []
    for plan in plans:
        positions = asset.rows(plan.sid)
        stop = start + int(plan.width.sum())
        selected.append(law.nominate(plan, scores[start:stop], asset.skeleton[positions], asset.natural[positions]))
        start = stop
    require(start == len(scores), "extra parent scores")
    return law.combine(selected, asset.sid, asset.skeleton)


def _native_blocks(asset, rows):
    sid, inverse = np.unique(rows["sid"], return_inverse=True)
    inverse = inverse.ravel()
    start = np.r_[np.searchsorted(rows["sid"], sid), len(inverse)]
    for sl, table in observed_sites.ordered(asset.graph, sid, asset.graph_pin):
        compact = graphs.compact(
            table["atom_off"], table["atom"], table["bond_off"], table["bond"], table["bond_feat"]
        )
        for left in range(start[sl.start], start[sl.stop], 768):
            stop = min(left + 768, start[sl.stop])
            yield left, (inverse[left:stop] - sl.start).astype(np.int32), rows["shift"][left:stop], compact


def _screen(left, index, shift, native):
    lengths, keys = graphs.screen(index, shift, native)
    return (left, index, shift, native), lengths, keys


def _certify(parts, ptr, mask):
    for left, index, shift, native in parts:
        off = ptr[left : left + len(index) + 1]
        yield index, shift, native, off - off[0], mask[off[0] : off[-1]]


def _packed_exact(*args):
    """Do not retain worst-case word buffers for every proxy collision."""
    widths, legal, lengths, keys, words, certified, refused = graphs.exact(*args)
    payload = pa.Codec("zstd", compression_level=1).compress(words, asbytes=True) if len(words) else b""
    return widths, legal, lengths, keys, payload, certified, refused


def _accepted(rows, chunks):
    """A wide-only singleton digest cannot contribute, even when its proxy matched.

    Keep the exact sibling counts and the original order of every surviving site.
    Each chunk is inflated at most once, directly into the final incidence stream
    if all its certificates survived. Digest collisions are checked by collapse.
    """
    widths, legal, lengths, keys = (np.concatenate([x[i] for x in chunks]) for i in range(4))
    ptr = np.r_[0, widths.cumsum()]
    mask = graphs.common(rows["ptr"], rows["eq"], rows["narrow_ptr"], rows["narrow_eq"], ptr, keys)
    widths = np.diff(np.r_[0, mask.cumsum()][ptr]).astype(np.int32)
    words = np.empty(lengths[mask].sum(), np.int32)
    pos = cursor = 0
    for chunk in chunks:
        size, payload = chunk[2], chunk[4]
        live = mask[pos : pos + len(size)]
        pos += len(size)
        if not live.any():
            continue
        raw = np.frombuffer(pa.decompress(payload, int(size.sum()) * 4, codec="zstd"), np.int32)
        if not live.all():
            raw, _ = local_drawings.trim(raw, np.r_[0, size.cumsum()], np.flatnonzero(live))
        words[cursor : cursor + len(raw)] = raw
        cursor += len(raw)
    require(pos == len(mask) and cursor == len(words), "incomplete exact certificate stream")
    return widths, legal, lengths[mask], keys[mask], words


def _empty():
    return dict(
        ptr=np.zeros(1, np.int64), legal=np.empty(0, np.int32), digest=np.empty(0, np.uint64),
        first=np.empty(0, np.uint64), slots=np.empty(0, np.int32), raw=np.empty(0, np.int32),
        off=np.zeros(1, np.int64), formula=np.empty((0, 16), np.int16),
    )


def expand(rows, grid, blocks, workers):
    """Generate each public equation once and verify all possible joint reconstructions."""
    if not len(rows["sid"]):
        return _empty(), dict(equations=0)
    start = perf_counter()
    compact, lengths, hashes = [], [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for part, counts, keys in _bounded(pool, blocks, _screen, 3 * workers):
            compact.append(part)
            lengths.append(counts)
            hashes.append(keys)
        ptr = np.r_[0, np.concatenate(lengths).cumsum()]
        key = np.concatenate(hashes)
        del hashes, lengths
        require(len(ptr) == len(rows["sid"]) + 1 and ptr[-1] == len(key), "incomplete equation axis")
        scanned = perf_counter()
        mask = graphs.common(rows["ptr"], rows["eq"], rows["narrow_ptr"], rows["narrow_eq"], ptr, key)
        del key
        hits = int(mask.sum())
        screened = perf_counter()
        work = _certify(compact, ptr, mask)
        chunks = list(_bounded(pool, work, _packed_exact, 3 * workers))
        del compact, work, mask
    certified = perf_counter()
    report = dict(
        equations=len(rows["sid"]), actions=int(ptr[-1]), promising=hits,
        certified=sum(x[5] for x in chunks), refused=sum(x[6] for x in chunks),
        scan_s=scanned - start, screen_s=screened - scanned, certificate_s=certified - screened,
    )
    report.update(encoded_bytes=sum(len(x[4]) for x in chunks), proxy_products=sum(len(x[3]) for x in chunks))
    widths, legal, lengths, keys, words = _accepted(rows, chunks)
    del chunks
    access = np.r_[0, widths.cumsum()]
    if not len(keys):
        result = _empty()
        result.update(ptr=access, legal=legal)
        return result, report
    off = np.r_[0, lengths.cumsum()]
    require(len(keys) == access[-1] and np.all(widths <= legal), "incomplete source opportunities")
    take, slots = local_drawings.collapse(words, off, keys)
    stream, length = local_drawings.trim(words, off, take)
    del words, off
    off = np.r_[0, length.cumsum()]
    formula = graphs.formulas(stream, off)
    group = np.searchsorted(grid.off, rows["sid"], side="right") - 1
    source = np.repeat(np.arange(len(widths), dtype=np.int32), widths)
    expected = grid.formula[group].astype(np.int16) + law.law.DELTA[rows["shift"]]
    require(np.array_equal(formula[slots], expected[source]), "changed owner composition")
    original = np.zeros(len(widths), bool)
    original[rows["narrow_eq"]] = True
    first = np.full(len(take), np.iinfo(np.uint64).max, np.uint64)
    old = np.flatnonzero(original[source])
    np.minimum.at(first, slots[old], old.astype(np.uint64))
    report.update(physical=len(take), occurrences=len(slots), resolve_s=perf_counter() - certified)
    return dict(
        ptr=access, legal=legal, digest=keys[take], first=first, slots=slots,
        raw=stream, off=off, formula=formula,
    ), report


def private(rows, products, inventories, counts):
    """Bind all retained proposals to a role-specific catalogue, then remove listed drawings."""
    start = perf_counter()
    positions = law.agreements(rows, products)
    eligible = perf_counter()
    ptr = positions["ptr"]
    slots = positions["slots"]
    valid = np.ones(len(slots), bool)
    begin = 0
    for table, n in zip(inventories, counts, strict=True):
        sl = slice(ptr[begin], ptr[begin + n])
        ids = slots[sl]
        if len(ids):
            # A deployment has one global mask. Shared local replay may have
            # different physical inventories for its disjoint owner groups.
            if len(inventories) == 1:
                listed = table.listed(products["digest"], products["raw"], products["off"])
                valid[sl] = ~listed[ids]
            else:
                used, inverse = np.unique(ids, return_inverse=True)
                raw, length = local_drawings.trim(products["raw"], products["off"], used)
                listed = table.listed(products["digest"][used], raw, np.r_[0, length.cumsum()])
                valid[sl] = ~listed[inverse.ravel()]
        begin += n
    require(begin + 1 == len(ptr), "incomplete inventory coverage")
    picked = np.flatnonzero(valid)
    dest = np.searchsorted(picked, ptr)
    physical, active = np.unique(slots[picked], return_inverse=True)
    raw, size = local_drawings.trim(products["raw"], products["off"], physical)
    result = dict(
        ptr=dest, slots=active.ravel().astype(np.int32), raw=raw, off=np.r_[0, size.cumsum()],
        formula=products["formula"][physical], digest=products["digest"][physical],
        **{name: positions[name][picked] for name in ("precursor", "log_mass", "gain")},
    )
    return result, dict(
        pairs=positions["pairs"], corroborated=positions["corroborated"], proposed=len(slots),
        unlisted=len(picked), physical=len(physical), agreement_s=eligible - start, inventory_s=perf_counter() - eligible,
    )


def features(data, workers, *, block=4096):
    ids = np.arange(len(data["digest"]), dtype=np.int32)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        work = ((data["raw"], data["off"], ids[k : k + block]) for k in range(0, len(ids), block))
        yield from _bounded(pool, work, graphs.encode, 2 * workers)


def acquire(data, values, width=128):
    selected, payload = law.prefix(
        data["ptr"], values, data["precursor"], data["log_mass"], data["gain"], width,
    )
    index = np.zeros_like(selected, np.int32)
    available = np.flatnonzero(selected >= 0)
    selected_slot = data["slots"][selected.ravel()[available]]
    supported = data["raw"][data["off"][selected_slot]] <= 128
    physical, inv = np.unique(selected_slot[supported], return_inverse=True)
    index.ravel()[available[supported]] = inv.ravel() + 1
    raw, size = local_drawings.trim(data["raw"], data["off"], physical)
    invalid = index == 0
    payload["before"][invalid] = -np.inf
    payload["gain"][invalid] = 0
    payload["structure"][invalid] = 0
    return dict(
        raw=raw, off=np.r_[0, size.cumsum()], formula=data["formula"][physical], index=index,
        digest=data["digest"][physical], valid=~invalid, **payload,
    )


def issue(assets, catalogue, raw, price, *, width=128, workers=1):
    """Return canonical graphs, physical slots and unconditional prior and gain fields."""
    start = perf_counter()
    plans = [law.routes(assets.sid, catalogue, raw)]
    routed = perf_counter()
    score, parent = parent_values(assets, plans, price, workers)
    rows = select(plans, assets, score)
    del score, plans
    selected = perf_counter()
    products, graph = expand(rows, catalogue, _native_blocks(assets, rows), workers)
    data, control = private(rows, products, [assets.inventory], [len(raw)])
    del products, rows
    nominated = perf_counter()
    owner = np.repeat(np.arange(len(raw), dtype=np.int32), np.diff(data["ptr"]))
    encoded = np.empty((len(data["digest"]), 1152), np.uint8)
    n = 0
    for part in features(data, workers):
        encoded[n : n + len(part)] = part
        n += len(part)
    require(n == len(encoded), "unprojected private drawing")
    assembled = perf_counter()
    values = price(encoded, owner, data["slots"])
    require(np.isfinite(values).all(), "invalid private Structure price")
    result = acquire(data, values, width)
    result["receipt"] = dict(
        source=assets.pin, width=width, owners=_sha(raw.ids), active=int(result["valid"].sum()),
        positions=_sha(result["index"]), digest=_sha(result["digest"]), before=_sha(result["before"]),
        gain=_sha(result["gain"]), native=_sha(result["structure"]), parent=parent, graph=graph, private=control,
        route_s=routed - start, select_s=selected - routed, generate_s=nominated - selected,
        project_s=assembled - nominated, price_s=perf_counter() - assembled,
    )
    return result
