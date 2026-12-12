"""Single-boundary FIT projection under the signed raw search and product policy."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.molstore import mol_cache
from scripts.discovery import fit_routes_bridge as release
from scripts.discovery import fit_routes_bridge_graph as geometry
from scripts.discovery import fit_routes_bridge_match as match
from scripts.discovery import fit_routes_bridge_profile as prior
from scripts.discovery import (
    fit_routes_two_graph,
    ion_bridge_issue,
    ion_bridge_release,
    ion_two_cut_build,
    ion_two_cut_graph,
    observed_sites,
    rel_ions,
    rel_site_inputs,
    trajectory_ladder_raw,
)
from scripts.discovery import observed_bridge as bridge
from scripts.discovery import observed_bridge_channel as channel
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require


def binding(pin):
    from scripts.discovery import fit_routes_menu

    return dict(
        schema="discovery.fit-routes-bridge.v1",
        menu=pin,
        role="fit",
        policy="products",
        ions=rel_ions.FIT,
        old=ion_bridge_release.FIT,
        geometry=ion_two_cut_build.PIN,
        prefixes=ion_bridge_issue._header("fit"),
        producer=data.digest(__file__),
        sources={
            m.__name__: data.digest(m.__file__)
            for m in (
                release,
                geometry,
                match,
                prior,
                fit_routes_menu,
                fit_routes_two_graph,
                ion_two_cut_build,
                ion_two_cut_graph,
                trajectory_ladder_raw,
                bridge,
                channel,
                channel.lattice,
                channel.search,
                observed_sites,
            )
        },
        allow_promotion=False,
    )


def _wide(out, key, counts, start):
    require(
        counts.dtype == np.int32
        and counts[0] == 0
        and (counts[:-1] <= counts[1:]).all()
        and int(counts[-1]) + start < 2**31,
        "invalid CSR extent",
    )
    (counts[1:] + np.int32(start)).tofile(out[key])
    return start + int(counts[-1])


def _files(stage, stack, keys):
    out = {k: stack.enter_context((stage / k).open("xb")) for k in keys}
    for k in keys:
        if k.endswith("_off"):
            np.zeros(1, np.int32).tofile(out[k])
    return out


def _range(part, start, stop):
    a, b = part.cut_off[start], part.cut_off[stop]
    return geometry.graph.Inventory(
        part.whole[start:stop], part.cut_off[start : stop + 1] - a, part.cuts[a:b], part.mask[a:b]
    )


def _merge(out, old, existing, fresh, part, new_sites, left, right, cuts):
    """Bound memory even across long ranges with no novel physical rows."""
    for begin in range(left, right, observed_sites.TILE):
        end = min(begin + observed_sites.TILE, right)
        a, b = np.searchsorted(fresh, [begin, end])
        new = _range(part, a, b)
        inv, tokens = geometry.interleave(old, old.sites, existing[begin:end], new, new_sites[a:b])
        cuts = _wide(out, "cut_off", inv.cut_off, cuts)
        inv.whole.tofile(out["whole"])
        inv.cuts.tofile(out["cuts"])
        inv.mask.tofile(out["mask"])
        tokens.tofile(out["unique"])
    return cuts


def draw(stage, old, sid, existing, cache, stats):
    new = np.flatnonzero(existing < 0)
    sid[new].tofile(stage / "novel")
    keys = ("whole", "cut_off", "cuts", "mask", "unique", "ring_off", "ring", "group", "exposure")
    t = perf_counter()
    with ExitStack() as files:
        out = _files(stage, files, keys)
        n = first = cuts = rings = 0
        witness = []
        for span, part, sites, second, rows in geometry.portions(sid[new], cache):
            require(n == span.start and len(part.whole) == span.stop - span.start, "changed graph block")
            n = span.stop
            stop = int(new[n]) if n < len(new) else len(sid)
            cuts = _merge(out, old, existing, new[span], part, sites, first, stop, cuts)
            first = stop
            offsets, ring, group, exposure = second
            rings = _wide(out, "ring_off", offsets, rings)
            ring.tofile(out["ring"])
            group.tofile(out["group"])
            exposure.tofile(out["exposure"])
            if len(rows):
                rows[:, 0] = sid[new[span][rows[:, 0]]]
                witness.extend(rows.tolist())
        if not len(new):
            cuts = _merge(out, old, existing, new, *geometry.empty(), 0, len(sid), 0)
            first = len(sid)
        require(n == len(new) and first == len(sid), "uncovered physical support")
    stats.update(cuts=cuts, novel_rings=rings, witnesses=witness, graph_s=perf_counter() - t)
    return dict(n=len(sid), c=cuts, a=len(new), b=rings)


def raw_table(stage, size, old, sid, index, menu):
    cols = release.layout(**size, v=0, e=0)

    def read(key):
        _, dtype, shape = cols[key]
        return np.memmap(stage / key, dtype, "r", shape=shape)

    raw = bridge.Inputs(
        sid,
        read("unique"),
        old.values,
        read("whole"),
        read("cut_off"),
        read("cuts"),
        read("mask"),
        index,
        None,
        None,
        role="fit",
        policy="products",
        menu=menu.sha256,
        owners=menu.owners,
        native=menu.native,
        scores=menu.scores,
        groups=menu.groups,
    )
    bridge.match.validate(raw.index, raw.values, raw)
    require(
        not raw.whole[0].any()
        and (raw.whole[1:, 5] > 0).all()
        and not raw.sites[0].any()
        and raw.cut_off[1] == 0,
        "incomplete virtual graph inventory",
    )
    return raw


def project(stage, raw, old, existing, stats):
    """Original physical rows and grouped event rows share one structural index."""
    width = raw.index.shape[1]

    def run(start):
        return match.assign(raw, old, existing, start, min(start + 384, len(raw.index)))

    keys = ("owner", "position", "index", "code", "channel", "heavy", "hit_off", "hits", "isotope", "reuse")
    t = perf_counter()
    digest = hashlib.sha256()
    occupied = supported = reused = changed_carrier = heavy = largest = events = virtual = 0
    with ExitStack() as files:
        out = _files(stage, files, keys)
        for chunk in geometry.parallel(run, range(0, len(raw.index), 384)):
            signed = chunk.pop("values")
            digest.update(signed)
            chunk["code"] = signed[:, :, 6].astype(np.uint8)
            width_slot = chunk["index"] > 0
            sizes = np.diff(chunk["hit_off"])
            supported += int(np.count_nonzero(sizes))
            largest = max(largest, int(sizes.max()))
            events = _wide(out, "hit_off", chunk.pop("hit_off"), events)
            virtual += len(chunk["owner"])
            occupied += int(np.count_nonzero(width_slot))
            reused += int(np.count_nonzero(chunk["reuse"] >= 0))
            heavy += int(np.count_nonzero(width_slot & chunk["heavy"].any(1)[:, None]))
            different = (signed[:, :, 6] != raw.values[chunk["owner"], :, 6]).any(1)
            changed_carrier += int(np.count_nonzero(width_slot & different[:, None]))
            for k, v in chunk.items():
                v.tofile(out[k])
    require(
        occupied == np.count_nonzero(raw.index) and virtual * width < 2**31, "nonconserved virtual positions"
    )
    stats.update(
        positions=occupied,
        reused=reused,
        changed_carrier=changed_carrier,
        heavy=heavy,
        largest=largest,
        supported=supported,
        events=events,
        virtual=virtual,
        match_s=perf_counter() - t,
    )
    return dict(v=virtual, e=events), digest.hexdigest()


def finalize(stage, size, stats):
    spec = release.layout(**size)
    require({p.name for p in stage.iterdir()} == set(spec), "inconsistent physical files")
    files = {}
    total = 0
    for key, (_, dtype, shape) in spec.items():
        path = stage / key
        count = int(np.prod(shape)) * np.dtype(dtype).itemsize
        require(path.stat().st_size == count, "different physical extent " + key)
        total += count
        path.chmod(0o444)
    with ThreadPoolExecutor(max_workers=min(4, grant())) as pool:
        tasks = {
            key: pool.submit(data.digest, stage / key)
            for key in sorted(spec, key=lambda s: -(stage / s).stat().st_size)
        }
        for k, h in tasks.items():
            files[k] = h.result()
    stats.update(bytes=total)
    return files


def publish(menu_pin, scope):
    from scripts.discovery import fit_routes_menu

    start = perf_counter()
    root = release.ISSUE
    require(
        not root.exists() and not root.is_symlink() and root.parent.absolute() == root.parent.resolve(),
        "existing or aliased FIT bridge",
    )
    root.parent.mkdir(exist_ok=True, parents=True)
    proof = binding(menu_pin)
    old = prior.source()
    menu = fit_routes_menu.load(menu_pin)
    require(
        menu.role == "fit"
        and menu.sha256 == menu_pin
        and menu.sid.dtype == np.int32
        and menu.sid.shape == (release.N, release.K)
        and np.array_equal(menu.valid, menu.sid >= 0)
        and np.array_equal(menu.owners, old.owners),
        "wrong FIT pickup",
    )
    sid, index = rel_site_inputs._partition(menu.sid)
    existing = geometry.addresses(old.sid, sid)
    new = sid[existing < 0]
    stats = dict(unique=len(sid) - 1, novel=len(new), opened_s=perf_counter() - start)
    print("opened", stats, usage.process(), flush=True)
    with TemporaryDirectory(dir=root.parent) as tmp:
        stage = Path(tmp) / "issue"
        stage.mkdir()
        sid.tofile(stage / "sid")
        index.tofile(stage / "physical")
        with TemporaryDirectory(dir=tmp) as prefix:
            generation = mol_cache().generation()
            cache = geometry.masks(Path(prefix), new, stats)
            require(generation == mol_cache().generation(), "changed MolStore generation")
            print("cached", stats, usage.process(), flush=True)
            size = draw(stage, old, sid, existing, cache, stats)
            del cache
        print("drawn", size, stats, usage.process(), flush=True)
        raw = raw_table(stage, size, old, sid, index, menu)
        extent, observations = project(stage, raw, old, existing, stats)
        size.update(extent)
        print("projected", size, stats, usage.process(), flush=True)
        del raw, old
        files = finalize(stage, size, stats)
        require(binding(menu_pin) == proof, "physical producer changed")
        stats.update(elapsed=perf_counter() - start)
        doc = dict(
            binding=proof,
            size=size,
            stats=stats,
            files=files,
            sid=files["sid"],
            index=files["index"],
            values=observations,
            generation=generation,
            usage=usage.process(),
            scope=scope.report(),
        )
        receipt = stage / "receipt.json"
        receipt.write_text(json.dumps(doc, indent=2, allow_nan=False))
        receipt.chmod(0o444)
        stage.rename(root)
    print("issued", data.digest(root / "receipt.json"), doc["stats"], doc["usage"], doc["scope"], flush=True)


def verify(pin):
    stats = {}
    v = release.load(pin, stats=stats)
    require(np.array_equal(v.restore(v.index), v.source.index), "virtual restoration failed")
    prior = release.reused(pin, v)
    novel = release.novel(pin, v)
    require(
        (prior[v.index == 0] == -1).all()
        and np.all(novel.sid[1:] > novel.sid[:-1])
        and novel.ring_off[0] == 0
        and novel.ring_off[-1] == len(novel.ring),
        "invalid K2 build aids",
    )
    print("verified", v.index.shape, len(v.hits), len(novel.sid), stats, usage.process(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pin")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    with usage.Scope() as scope:
        if args.verify:
            verify(args.pin)
        else:
            publish(args.pin, scope)
    print(scope.report(), flush=True)
