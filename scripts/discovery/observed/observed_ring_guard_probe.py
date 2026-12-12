"""Verify the portable graph repair only on public structural counterexamples, without observations."""

from __future__ import annotations

import hashlib
import io
import json
import os
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np

PACKAGE = runpy.run_path("scripts/discovery/observed/observed_product_mount.py")
GUARD = runpy.run_path("scripts/discovery/observed/observed_ring_guard.py")
ROOT = Path("data/tmp/discovery_observed_ring_guard_20261212").resolve()
WITNESSES = (17_407_455, 19_548_573, 27_743_390, 31_436_168, 35_954_061, 44_025_410)
require = PACKAGE["require"]
checked = PACKAGE["checked"]


def extract(work):
    require(sys.flags.isolated and not {"casmi", "scripts"} & sys.modules.keys(), "expected isolation")
    folder = PACKAGE["RELEASE"]
    release = json.loads(checked(folder / "release.json", PACKAGE["LOCK"]))
    manifest = json.loads(checked(folder / "reader/manifest.json", release["manifest"]))
    pins = manifest["pins"]
    src = checked(folder / "reader/serve.zip", pins["source"])
    update = GUARD["bind"](src)
    with ZipFile(io.BytesIO(src)) as before, ZipFile(io.BytesIO(update)) as after:
        diff = [p for p in before.namelist() if before.read(p) != after.read(p)]
        require(diff == [GUARD["PATHS"]], "unexpected native mutation")
        after.extractall(work)
    os.environ.update(NUMBA_CACHE_DIR=str(work / "compiled"), CASMI_CACHE_ROOT=str(work / "empty"))
    os.chdir(work)
    sys.path.insert(0, str(work))
    return pins["graph"], dict(
        source=pins["source"],
        patched=hashlib.sha256(update).hexdigest(),
        delta=len(update) - len(src),
    )


def connectivity(n, edges):
    """Reference deletion by breadth-first search over raw endpoint pairs."""
    out = np.zeros(len(edges), bool)
    neighbors = [[] for _ in range(n)]
    for i, (u, v) in enumerate(edges):
        neighbors[u].append((i, v))
        neighbors[v].append((i, u))
    for j, (u, v) in enumerate(edges):
        seen = {u}
        queue = [u]
        for s in queue:
            for k, dst in neighbors[s]:
                if k != j and dst not in seen:
                    seen.add(dst)
                    queue.append(dst)
        out[j] = v in seen
    return out


def verify(cols, path, fix):
    span = slice(0, len(cols["status"]))
    layout = np.full(span.stop, -1, np.int32)
    first, restored, _, rows = fix.inventory(cols, layout, None)
    require(len(rows) and np.all(rows[:, 0] == 1), "unexpected discrepancy")
    bo = cols["bond_off"]
    ao = cols["atom_off"]
    original = cols["bond_feat"]
    expect = original.copy()
    for i in range(span.stop):
        s = slice(bo[i], bo[i + 1])
        expect[s, 2] = connectivity(ao[i + 1] - ao[i], cols["bond"][s])
    changed = original != expect
    require(
        np.array_equal(restored["bond_feat"], expect)
        and changed.sum() == len(rows)
        and np.all(original[changed] == 0),
        "wrong connectivity repair",
    )
    target = path._tile(span, cols)
    _, site, bridge, second, graph = target
    for i in range(span.stop):
        as_drawn = cols["bond"][bo[i] : bo[i + 1]]
        is_bridge = expect[bo[i] : bo[i + 1], 2] == 0
        selected = bridge.cuts[bridge.cut_off[i] : bridge.cut_off[i + 1]]
        if not bridge.whole[i, 0]:
            require(
                np.array_equal(np.sort(as_drawn[is_bridge], axis=1), np.sort(selected[:, 2:4], axis=1)),
                "different bridge endpoints",
            )

    def unexpected(*_):
        raise AssertionError("correction applied on consistent input")

    fn, fix._ring_flags = fix._ring_flags, unexpected
    try:
        _, actual, one, pair, other = path._tile(span, restored)
        require(np.array_equal(site, actual), "different local observations")
        for a, b, fields in (
            (bridge, one, "cut_off cuts mask whole"),
            (first, one, "cut_off cuts mask whole"),
            (second, pair, "ring ring_off group exposure"),
            (graph, other, "offset pairs words span degree"),
        ):
            for name in fields.split():
                require(np.array_equal(getattr(a, name), getattr(b, name)), "changed " + name)
        invalid = dict(cols, status=np.ones(span.stop, np.uint8))
        try:
            fix.inventory(invalid, layout, None)
        except ValueError as exc:
            require(str(exc) == "unavailable raw graph", "unexpected rejection")
        else:
            raise AssertionError("invalid native row accepted")
    finally:
        fix._ring_flags = fn
    return np.array([len(rows), len(bridge.cuts), len(second.ring), len(graph.words)], np.int64)


def run(work):
    start = perf_counter()
    pin, report = extract(work)
    from scripts.discovery import observed_geometry_paths as physical
    from scripts.discovery import observed_native_inventory as certify

    base = PACKAGE["CATALOGUE"] / "graph"
    doc = json.loads(checked(base / "identity.json", pin))
    offset = np.r_[0, np.cumsum([s[0] for s in doc["blocks"]])]
    total = np.zeros(4, np.int64)
    compressed = 0
    witnesses = []
    with (base / "native.zst").open("rb") as frame:
        for sid in WITNESSES:
            tile, row = divmod(sid, doc["tile"])
            size, plain, sha = doc["blocks"][tile]
            frame.seek(int(offset[tile]))
            wire = frame.read(size)
            compressed += size
            require(hashlib.sha256(wire).hexdigest() == sha, "different graph records")
            raw = physical.native.pa.decompress(wire, plain, codec="zstd")
            rows = [row]
            if sid == WITNESSES[0]:
                cols = physical.native.unpack(raw, doc["tile"], np.arange(doc["tile"]))
                corrected = certify._ring_flags(
                    cols["atom_off"], cols["bond_off"], cols["bond"], cols["bond_feat"]
                )
                changed = np.flatnonzero(corrected[:, 2] != cols["bond_feat"][:, 2])
                rows = np.unique(np.searchsorted(cols["bond_off"][1:], changed, side="right")).tolist()
                require(row in rows, "missing disclosed witness")
            for r in rows:
                columns = physical.native.unpack(raw, doc["tile"], np.arange(r - 1, r + 2))
                total += verify(columns, physical, certify)
                witnesses.append(tile * doc["tile"] + r)
    require(total[0] >= 9, "unexpected count")
    return dict(
        **report,
        counts=total.tolist(),
        witnesses=witnesses,
        graph=pin,
        raw=compressed,
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    marker = ROOT / "probe.json"
    usage = runpy.run_path("src/casmi/core/usage.py")
    producer = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    adapter = hashlib.sha256(Path(GUARD["__file__"]).read_bytes()).hexdigest()
    with usage["Scope"]() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        require(not marker.exists(), "existing probe")
        result = run(Path(tmp))
        result.update(driver=producer, adapter=adapter, usage=usage["process"](), scope=scope.report())
        with marker.open("x") as f:
            json.dump(result, f, indent=2)
    print(hashlib.sha256(marker.read_bytes()).hexdigest(), result)
