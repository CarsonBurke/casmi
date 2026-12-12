"""Authenticate source *inventory columns only* and issue their multiplicity dictionary."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.inverse import path_counts
from scripts.discovery import ion_bridge_live_release, ion_bridge_release, ion_two_cut_release

ROOT = Path("data/tmp/discovery_path_multiplicity_20261212")
ROLES = ("fit", "receiver", "historical")


def _sha(file):
    with Path(file).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _binding(role):
    if role not in ROLES:
        raise ValueError("unreleased physical role")
    return dict(
        schema="casmi.discovery.path-counts.v1",
        role=role,
        bridge=ion_bridge_live_release.PIN
        if role == "historical"
        else getattr(ion_bridge_release, role.upper()),
        two=getattr(ion_two_cut_release, role.upper()),
        publisher=_sha(__file__),
        generator=_sha(path_counts.__file__),
        allow_promotion=False,
    )


def _check(path):
    if (
        path.resolve() != path.absolute()
        or not path.is_file()
        or path.stat().st_nlink != 1
        or path.stat().st_mode & 0o222
    ):
        raise ValueError("unreleased physical payload")


def _receipt(root, pin):
    path = root / "receipt.json"
    _check(path)
    with path.open("rb") as file:
        raw = file.read(16385)
    if len(raw) > 16384 or hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("physical receipt changed")
    return json.loads(raw)


def _array(root, doc, name, dtype, shape):
    path = root / name
    _check(path)
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != doc["files"][name]:
            raise ValueError("physical data changed")
        return np.memmap(file, dtype=dtype, mode="r").reshape(shape)


def physical(role):
    # Avoid the >6 GB of irrelevant measured-hit files in a full FIT mount.
    # Both immutable receipts authenticate the drawing order and all columns.
    base = Path("data/tmp")
    br = base / "discovery_ion_bridge_20261212" / role
    if role == "historical":
        br = base / "discovery_ion_bridge_live_20261212/projection"
    tr = base / "discovery_ion_two_cut_20261212" / role
    bind = _binding(role)
    a, b = _receipt(br, bind["bridge"]), _receipt(tr, bind["two"])
    if (a["binding"]["role"], a["sid"], bind["bridge"]) != (
        b["binding"]["role"],
        b["sid"],
        b["binding"]["bridge"],
    ):
        raise ValueError("crossed physical axes")
    bridge = SimpleNamespace(
        sha256=bind["bridge"],
        role=role,
        whole=_array(br, a, "whole", "u1", (-1, 24)),
        cut_off=_array(br, a, "cut_off", "<i4", (-1,)),
        cuts=_array(br, a, "cuts", "u1", (-1, 24)),
        mask=_array(br, a, "mask", "<u8", (-1, 2)),
    )
    two = SimpleNamespace(
        sha256=bind["two"],
        bridge=bridge.sha256,
        role=role,
        ring_off=_array(tr, b, "ring_off", "<i4", (-1,)),
        ring=_array(tr, b, "ring", "u1", (-1, 24)),
        group=_array(tr, b, "group", "u1", (-1,)),
        exposure=_array(tr, b, "exposure", "<i4", (-1, 2)),
    )
    return bridge, two


def enumerate_products(bridge, two, draw):
    """Independent signed coordinate arithmetic, without packed words or hashing."""
    parent = bridge.whole[draw, 8:].astype(np.int16)
    a, b = bridge.cut_off[draw : draw + 2]
    c, d = two.ring_off[draw : draw + 2]
    cut = bridge.cuts[a:b, 8:].astype(np.int16)
    mask = bridge.mask[a:b]
    ring = two.ring[c:d, 8:].astype(np.int16)
    group = two.group[c:d]
    result = [v for x in cut for v in (x, parent - x)]
    for i, x in enumerate(cut):
        for j, y in enumerate(cut[:i]):
            inter = mask[i] & mask[j]
            if not inter.any():
                result.append(parent - x - y)
            elif np.array_equal(inter, mask[j]):
                result.append(x - y)
            elif np.array_equal(inter, mask[i]):
                result.append(y - x)
            else:
                raise ValueError("nonlaminar masks")
    for i, x in enumerate(ring):
        for j, y in enumerate(ring[:i]):
            if group[i] == group[j]:
                result.extend((x - y, parent + y - x))
    if result:
        matrix = np.stack(result)
        if np.any(matrix < 0) or np.any(matrix > parent):
            raise ValueError("impossible composition")
    return [v.tobytes() for v in result]


def verify(bridge, two, counts):
    length = np.diff(counts.offsets)
    draws = np.unique(
        np.r_[
            np.linspace(0, len(length) - 1, 160, dtype=int),
            np.argpartition(length, -min(len(length), 12))[-12:],
        ]
    )
    rows = 0
    for d in draws:
        products = enumerate_products(bridge, two, d)
        freq = Counter(products)
        start, stop = counts.offsets[d : d + 2]
        actual = counts.values[counts.codes[start:stop]]
        if not np.array_equal(actual, [freq[v] for v in products]):
            raise ValueError(f"wrong product counts drawing {d}")
        rows += len(products)
    return dict(drawings=len(draws), rows=rows)


@njit(cache=True, nogil=True)
def _summary(co, offsets, codes, values):
    mult = np.zeros(2, np.int64)
    freq = np.zeros(256, np.int64)
    for d in range(len(co) - 1):
        t = offsets[d] + 2 * (co[d + 1] - co[d])
        for i in range(offsets[d], offsets[d + 1]):
            c = codes[i]
            freq[c] += 1
            if c:
                mult[int(i >= t)] += 1
    return mult, freq


def publish(role):
    target = ROOT / role
    if target.exists() or target.is_symlink():
        raise ValueError("already issued")
    ROOT.mkdir(exist_ok=True, parents=True)
    started = perf_counter()
    bridge, two = physical(role)
    loaded = perf_counter()
    print(role, "loaded", loaded - started, flush=True)
    with TemporaryDirectory(dir=ROOT) as temp:
        path = Path(temp)
        overlap = np.zeros(len(bridge.whole), bool)
        counts = path_counts.build(
            bridge, two, workers=min(grant(), 4), destination=path / "codes", overlap_draw=overlap
        )
        counts.codes.flush()
        built = perf_counter()
        print(
            role, "projected", len(counts.codes), "s", built - loaded, "max", counts.values.max(), flush=True
        )
        checks = verify(bridge, two, counts)
        mult, freq = _summary(bridge.cut_off, *counts)
        counts.values.tofile(path / "values")
        counts.offsets.tofile(path / "offsets")
        freq = {str(k): int(v) for k, v in zip(counts.values, freq, strict=False)}
        doc = dict(
            binding=_binding(role),
            physical=len(bridge.whole),
            products=len(counts.codes),
            overlap_drawings=int(overlap.sum()),
            primary=2 * len(bridge.cuts),
            repeated=mult.tolist(),
            histogram=freq,
            verification=checks,
            files={k: _sha(path / k) for k in counts._fields},
            load_s=loaded - started,
            build_s=built - loaded,
            check_s=perf_counter() - built,
            process=usage.process(),
        )
        receipt = path / "receipt.json"
        receipt.write_text(json.dumps(doc, indent=2))
        pin = _sha(receipt)
        for item in path.iterdir():
            item.chmod(0o444)
        result = _open(path, bridge, two, pin)
        os.rename(path, target)
        print(role, pin, "repeated", mult, "checked", checks, "codebook", len(result.values), usage.process())


def _open(path, bridge, two, pin):
    doc = _receipt(path, pin)
    bind = _binding(bridge.role)
    if (
        doc["binding"] != bind
        or bridge.sha256 != bind["bridge"]
        or two.bridge != bridge.sha256
        or two.sha256 != bind["two"]
        or two.role != bridge.role
        or doc["physical"] != len(bridge.whole)
    ):
        raise ValueError("wrong multiplicity projection")
    n = doc["physical"]
    return path_counts.Counts(
        _array(path, doc, "offsets", "<i4", (n + 1,)),
        _array(path, doc, "codes", "u1", (doc["products"],)),
        _array(path, doc, "values", "<u2", (len(doc["histogram"]),)),
    )


def load(bridge, two):
    from scripts.discovery import path_counts_release

    return _open(ROOT / bridge.role, bridge, two, getattr(path_counts_release, bridge.role.upper()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=ROLES)
    with usage.Scope() as scope:
        publish(p.parse_args().role)
    print(scope.report())
