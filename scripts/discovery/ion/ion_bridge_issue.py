"""Immutable, role-local projection of physical bridges against measured ions."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import chem, fragments, usage
from casmi.compile_cache import grant
from scripts.discovery import ion_bridge as bridge
from scripts.discovery import ion_bridge_graph as graphs
from scripts.discovery import ion_bridge_match as match
from scripts.discovery import ion_bridge_source as source
from scripts.discovery import refit_model_data as data
from scripts.discovery import (
    rel_ions,
    rel_issue,
    rel_issue_release,
    rel_site_inputs,
    rel_sites,
    rel_sites_release,
)
from scripts.discovery.refit_model_data import require

LIMIT = np.iinfo(np.int32).max
ROLES = ("fit", "receiver")


def _header(role):
    require(role in ROLES, "unknown role")
    return dict(
        schema="casmi.discovery.ion-bridge.v1",
        role=role,
        menu=getattr(rel_issue_release, role.upper()),
        sites=getattr(rel_sites_release, role.upper()),
        ions=getattr(rel_ions, role.upper()),
        channel_table=data.sha(match.carriers()),
        elements=list(chem.ELEMENTS),
        masses=chem.ELEMENT_MASSES.tolist(),
        electron=chem.ELECTRON,
        tolerance_min=match.MIN_DA,
        tolerance_relative=match.RELATIVE,
        residual_unit=match.UNIT,
        max_transfer=match.TRANSFER,
        source_code={
            m.__name__: data.digest(m.__file__)
            for m in (
                bridge,
                graphs,
                match,
                source,
                fragments,
                rel_issue,
                rel_ions,
                rel_site_inputs,
                rel_sites,
            )
        },
        producer=data.digest(__file__),
        allow_promotion=False,
        allow_evaluation=False,
    )


def _physical(header):
    role = header["role"]
    menu = rel_issue.load_fit() if role == "fit" else rel_issue.load_receiver()
    ions = rel_ions.load_fit() if role == "fit" else rel_ions.load_receiver()
    sites = rel_site_inputs.load(role)
    unique = np.unique(menu.sid)
    require(
        ions.sha256 == header["ions"]
        and menu.role == role
        and menu.sha256 == sites.menu == header["menu"]
        and sites.sha256 == header["sites"]
        and np.array_equal(ions.owners, menu.owners)
        and len(unique) == len(sites.unique)
        and unique[0] == -1
        and np.array_equal(unique[sites.index], menu.sid),
        "different physical role axes",
    )
    return unique, sites.index, ions.values


def _project(stage, unique, role, pin):
    graph = graphs.columns()
    row, frag = source.open_staged(role, pin, unique[1:])
    whole = np.zeros((len(unique), 24), np.uint8)
    off = np.zeros(len(unique) + 1, np.int32)

    def run(first):
        stop = min(first + graphs.BLOCK, len(unique))
        partial, total = graphs._part(unique[first:stop], row[first - 1 : stop - 1], graph, frag, True)
        return first, partial, total

    timings = np.zeros(4)
    workers = min(4, grant())
    with (
        (stage / "cuts").open("xb") as cuts_file,
        (stage / "mask").open("xb") as mask_file,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        starts = range(1, len(unique), graphs.BLOCK)
        for start in range(0, len(starts), 2 * workers):
            for first, part, total in pool.map(run, starts[start : start + 2 * workers]):
                end = first + len(part.whole)
                whole[first:end] = part.whole
                require(int(off[first]) + len(part.cuts) <= LIMIT, "bridge CSR overflow")
                off[first + 1 : end + 1] = off[first] + part.cut_off[1:]
                cuts_file.write(memoryview(part.cuts))
                mask_file.write(memoryview(part.mask))
                timings += total
    require(np.all(whole[1:, 5] > 0) and off[-1] > 0, "incomplete drawing projection")
    whole.tofile(stage / "whole")
    off.tofile(stage / "cut_off")
    return dict(
        cuts=int(off[-1]),
        disconnected=int(np.count_nonzero(whole[:, 0])),
        over48=int(np.count_nonzero(whole[:, 5] > 48)),
        max_atoms=int(whole[:, 5].max()),
        max_cuts=int(np.diff(off).max()),
        cached=int(np.count_nonzero(row >= 0)),
        gather_worker_s=timings[0],
        prefix_worker_s=timings[1],
        side_worker_s=timings[2],
        used_prefix_bytes=int(timings[3]),
    )


def _align(stage, index, values, inventory):
    match.validate(index, values, inventory)
    off = np.zeros(index.size + 1, np.int32)

    def run(first):
        batch = slice(first, first + match.BLOCK)
        return first, match.block(index[batch], values[batch], inventory)

    workers = min(4, grant())
    count = np.zeros(6, np.int64)
    with (stage / "hits").open("xb") as out, ThreadPoolExecutor(max_workers=workers) as pool:
        starts = range(0, len(index), match.BLOCK)
        for a in range(0, len(starts), 2 * workers):
            for first, (offset, hits) in pool.map(run, starts[a : a + 2 * workers]):
                begin = first * index.shape[1]
                end = begin + len(offset) - 1
                require(int(off[begin]) + len(hits) <= LIMIT, "hit CSR overflow")
                off[begin + 1 : end + 1] = off[begin] + offset[1:]
                out.write(memoryview(hits))
                count[0] += np.count_nonzero(hits[:, 2])
                count[1] += np.count_nonzero(hits[:, 3] >= 8)
                count[2] += np.count_nonzero(hits[:, 3] % 8 != 4)
                count[3] += np.count_nonzero((hits[:, 4:8:2] == 0) & (hits[:, 5:8:2] == 128))
                count[4] += np.count_nonzero((hits[:, 4:8:2] == 255) & (hits[:, 5:8:2] == 127))
                count[5] += np.count_nonzero(hits[:, 0] >= 96)
    require(count[5] == 0 and off[-1] > 0, "invalid event support")
    off.tofile(stage / "hit_off")
    sizes = np.diff(off).reshape(index.shape)
    require(not sizes[index == 0].any(), "pad hit")
    return dict(
        hits=int(off[-1]),
        max_hits=int(sizes.max()),
        supported=int(np.count_nonzero(sizes)),
        reverse=int(count[0]),
        declared=int(count[1]),
        h_transfer=int(count[2]),
        residual_rail=int(count[3] + count[4]),
    )


def _layout(n, positions, cuts, hits):
    return dict(
        whole=("u1", (n, 24)),
        cut_off=("<i4", (n + 1,)),
        cuts=("u1", (cuts, 24)),
        mask=("<u8", (cuts, 2)),
        hit_off=("<i4", (positions + 1,)),
        hits=("u1", (hits, 8)),
    )


def _inventory(stage, unique, stats):
    spec = _layout(len(unique), 0, stats["cuts"], 1)
    return graphs.Inventory(
        **{
            k: np.memmap(stage / k, dtype, "r", shape=shape)
            for k, (dtype, shape) in spec.items()
            if k not in ("hits", "hit_off")
        }
    )


def publish(role, pin, scope):
    header = _header(role)
    target = bridge.ROOT / role
    require(not target.exists() and not target.is_symlink(), "existing bridge role")
    start = perf_counter()
    unique, index, values = _physical(header)
    with TemporaryDirectory(dir=bridge.ROOT) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        gathered = perf_counter()
        stats = _project(stage, unique, role, pin)
        inventory = _inventory(stage, unique, stats)
        aligned = perf_counter()
        print("inventory", json.dumps(stats), aligned - gathered)
        stats.update(_align(stage, index, values, inventory))
        files = {f.name: data.digest(f) for f in stage.iterdir()}
        require(_header(role) == header, "changed bridge code or bindings")
        doc = dict(
            binding=header,
            stats=stats,
            source=pin,
            sid=data.sha(unique),
            files=files,
            load_s=gathered - start,
            project_s=aligned - gathered,
            match_and_hash_s=perf_counter() - aligned,
            process=usage.process(),
            scope=scope.report(),
        )
        receipt = stage / "receipt.json"
        receipt.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        for item in stage.iterdir():
            item.chmod(0o444)
        stage.rename(target)
    print("published", role, data.digest(target / "receipt.json"), json.dumps(doc))


def _open(root, pin, header, unique, index, values):
    require(
        len(pin) == 64
        and not root.is_symlink()
        and all(
            p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 and not p.stat().st_mode & 0o222
            for p in root.iterdir()
        ),
        "unreleased or aliased bridge inputs",
    )
    with (root / "receipt.json").open("rb") as f:
        raw = f.read(16385)
    require(len(raw) <= 16384 and hashlib.sha256(raw).hexdigest() == pin, "changed bridge receipt")
    doc = json.loads(raw)
    require(doc["binding"] == header and doc["sid"] == data.sha(unique), "wrong bridge menu or role")
    stats = doc["stats"]
    spec = _layout(len(unique), index.size, stats["cuts"], stats["hits"])
    require(
        set(doc["files"]) == set(spec) and {p.name for p in root.iterdir()} == set(spec) | {"receipt.json"},
        "incomplete bridge files",
    )
    cols = {}
    for k, (dtype, shape) in spec.items():
        with (root / k).open("rb") as f:
            require(
                os.fstat(f.fileno()).st_size == np.prod(shape) * np.dtype(dtype).itemsize
                and hashlib.file_digest(f, "sha256").hexdigest() == doc["files"][k],
                "changed bridge payload",
            )
            cols[k] = np.memmap(f, dtype, "r", shape=shape)
    require(
        cols["cut_off"][0] == cols["cut_off"][1] == cols["hit_off"][0] == 0
        and cols["cut_off"][-1] == len(cols["cuts"])
        and cols["hit_off"][-1] == len(cols["hits"])
        and not cols["whole"][0].any(),
        "invalid signed bridge padding or offsets",
    )
    unique.setflags(write=False)
    return bridge.Inputs(
        index=index, values=values, sid=unique, role=header["role"], menu=header["menu"], sha256=pin, **cols
    )


def load(role):
    from scripts.discovery import ion_bridge_release

    header = _header(role)
    root = bridge.ROOT / role
    require(root.resolve() == root.absolute(), "noncanonical bridge path")
    return _open(root, getattr(ion_bridge_release, role.upper(), ""), header, *_physical(header))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=ROLES)
    parser.add_argument("--source")
    args = parser.parse_args()
    with usage.Scope() as scope:
        if args.source:
            publish(args.role, args.source, scope)
        else:
            x = load(args.role)
            print("verified", args.role, x.sha256, len(x.hits), usage.process())
    print(scope.report())
