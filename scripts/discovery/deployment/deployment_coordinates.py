"""Materialize physical carrier provenance and immutable incidence on one measured menu."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.molstore import mol_cache
from scripts.discovery import (
    deployment_drawings as drawings,
)
from scripts.discovery import (
    deployment_menu as menu,
)
from scripts.discovery import (
    deployment_menu_input as source,
)
from scripts.discovery import (
    ion_bridge,
    ion_bridge_issue,
    ion_bridge_match,
    ion_two_cut,
    ion_two_cut_issue,
    ion_two_cut_release,
    ion_two_cut_reuse,
    observed_bridge,
    observed_bundle,
    rel_issue,
    rel_site_inputs,
    rel_sites_release,
)
from scripts.discovery import (
    refit_model_data as data,
)
from scripts.discovery.refit_model_data import require

ROOT = source.ROOT / "coordinates"
IDENTITY = Path("data/tmp/discovery_observed_bundle_20261212/identity")
PUBLIC = "38fb15b8ba6c68c9c40d0369623042b3dd142ab5b80eb474d568fda3b90f8591"


@dataclass(frozen=True, slots=True, eq=False)
class Inputs:
    menu: menu.Menu
    ions: source.rel_ions_encode.Ions
    sites: np.ndarray
    bridge: ion_bridge.Inputs
    two: ion_two_cut.Inputs
    sha256: str


def binding(pin):
    table = ion_bridge_match.carriers()
    require(np.array_equal(table, observed_bridge.carriers()), "portable and local carrier mismatch")
    return dict(
        **source.POLICY,
        schema="casmi.deployment.coordinates.v1",
        menu=pin,
        public=PUBLIC,
        graph=drawings.ion_two_cut_build.PIN,
        carriers=data.sha(table),
        fragments=mol_cache().root.name,
        reuse=[rel_sites_release.FIT, ion_two_cut_release.FIT],
        issuer=data.digest(__file__),
        modules={
            m.__name__: data.digest(m.__file__)
            for m in (
                drawings,
                menu,
                source,
                observed_bridge,
                observed_bundle,
                rel_site_inputs,
                drawings.ion_bridge_graph,
                drawings.ion_bridge_source,
                drawings.ion_two_cut_build,
                drawings.ion_two_cut_graph,
                drawings.observed_sites,
                drawings.rel_sites,
                ion_bridge,
                ion_bridge_issue,
                ion_bridge_match,
                ion_two_cut,
                ion_two_cut_issue,
                ion_two_cut_issue.match,
                ion_two_cut_reuse,
            )
        },
    )


@njit(cache=True, nogil=True)
def _carrier_hits(values, width, offsets, hits, column, bit):
    result = np.zeros((22, 2), np.int64)
    for i in range(len(values)):
        for j in range(offsets[i * width], offsets[(i + 1) * width]):
            p = hits[j, 0]
            if p >= values.shape[1] or not values[i, p, 0] > 0:
                raise ValueError("incidence on a padded ion")
            adduct = int(values[i, p, 6])
            if not 0 <= adduct < len(result):
                raise ValueError("incidence outside carrier table")
            result[adduct, int((hits[j, column] & bit) != 0)] += 1
    return result


def provenance(index, values, a, b):
    width = index.shape[1]
    first = _carrier_hits(values, width, a.hit_off, a.hits, 3, 8)
    second = _carrier_hits(values, width, b.off, b.hits, 1, 16)
    valid = values[:, :, 0] > 0
    adduct = values[:, :, 6][valid].astype(np.int32)
    table = observed_bridge.carriers()
    require(
        (adduct >= 0).all()
        and (adduct < len(table)).all()
        and np.array_equal(values[:, :, 6][valid], adduct)
        and np.array_equal(values[:, :, 7][valid], table[adduct, -1]),
        "unrecognized measured carrier",
    )
    measured = np.bincount(adduct, minlength=len(table))
    left = np.diff(a.hit_off) > 0
    right = np.diff(b.off) > 0
    require(not np.any((left | right) & (index.ravel() == 0)), "hit on padding")
    return dict(
        measured=measured.tolist(),
        keys=list(observed_bridge.ADDUCTS),
        product_carriers=["proton", "declared"],
        first=first.tolist(),
        second=second.tolist(),
        offered=int((index != 0).sum()),
        covered=int((left | right).sum()),
        only_second=int((~left & right).sum()),
        owner_covered=int((left | right).reshape(index.shape).any(axis=1).sum()),
    )


def layout(n, positions, stats):
    geo = stats["graph"]
    one = ion_bridge_issue._layout(n, positions, geo["cuts"], stats["one"]["hits"])
    two = ion_two_cut_issue.layout(n, positions, geo["rings"], stats["two"]["hits"])
    two["events"] = two.pop("hits")
    return dict(**one, **two, sites=("u1", (n, *rel_site_inputs.SHAPE)), public=("u1", (n, 7)))


def _mapped(stage, info):
    result = {}
    for key, (dt, shape) in info.items():
        expected = np.prod(shape) * np.dtype(dt).itemsize
        require((stage / key).stat().st_size == expected, "wrong geometry size")
        result[key] = np.memmap(stage / key, dt, "r", shape=shape) if expected else np.empty(shape, dt)
    return result


def physical(index, sid, ions, arrays, menu_pin="", pin=""):
    one = ion_bridge.Inputs(
        index,
        ions.values,
        sid,
        **{k: arrays[k] for k in ("whole", "cut_off", "cuts", "mask", "hit_off", "hits")},
        role=source.ROLE,
        menu=menu_pin,
        sha256=pin,
    )
    two = ion_two_cut.Inputs(
        **{k: arrays[k] for k in ("ring_off", "ring", "group", "exposure", "off")},
        hits=arrays["events"],
        role=source.ROLE,
        menu=menu_pin,
        bridge=pin,
        sha256=pin,
    )
    return one, two


def align(stage, index, sid, ions, graph):
    n = len(sid)
    start = perf_counter()
    first = ion_bridge_issue._inventory(stage, sid, graph)
    one = ion_bridge_issue._align(stage, index, ions.values, first)
    one["seconds"] = perf_counter() - start
    print("K1", one, flush=True)
    middle = perf_counter()
    inputs = ion_bridge.Inputs(
        index,
        ions.values,
        sid,
        first.whole,
        first.cut_off,
        first.cuts,
        first.mask,
        np.memmap(stage / "hit_off", "<i4", "r"),
        np.memmap(stage / "hits", "u1", "r", shape=(one["hits"], 8)),
    )
    fields = ion_two_cut_issue.layout(n, 0, graph["rings"], 0)
    inventory = ion_two_cut.Inventory(
        **_mapped(stage, {k: v for k, v in fields.items() if k not in ("off", "hits")})
    )
    with TemporaryDirectory(dir=stage.parent) as tmp:
        two = ion_two_cut_issue._align(Path(tmp), inputs, inventory, min(6, grant()))
        (Path(tmp) / "hits").rename(stage / "events")
        (Path(tmp) / "off").rename(stage / "off")
    two["seconds"] = perf_counter() - middle
    print("K2", two, flush=True)
    return dict(graph=graph, one=one, two=two)


def publish(pin, scope):
    proof = binding(pin)
    require(not ROOT.exists() and not ROOT.is_symlink(), "coordinates already issued")
    proposals, ions = menu.load(pin)
    sid, index = rel_site_inputs._partition(proposals.sid)
    require(len(sid) > 1 and np.array_equal(proposals.owners, ions.owners), "unsupported menu")
    generation = mol_cache().generation()
    with TemporaryDirectory(dir=source.ROOT) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        graph = drawings.publish(stage, sid)
        require(generation == mol_cache().generation(), "fragment source changed during projection")
        public = observed_bundle.read_public(IDENTITY, sid[1:], PUBLIC)
        with (stage / "public").open("xb") as f:
            f.write(bytes(7))
            f.write(memoryview(public))
        del public
        stats = align(stage, index, sid, ions, graph)
        spec = layout(len(sid), index.size, stats)
        require(set(p.name for p in stage.iterdir()) == set(spec), "foreign physical columns")
        columns = _mapped(stage, spec)
        records = provenance(index, ions.values, *physical(index, sid, ions, columns))
        for k in ("one", "two"):
            rows = np.asarray(records["first" if k == "one" else "second"])
            require(
                int(rows.sum()) == stats[k]["hits"] and int(rows[:, 1].sum()) == stats[k]["declared"],
                "wrong product carrier provenance",
            )
        require(binding(pin) == proof, "changed projection contract")
        files = {k: data.digest(stage / k) for k in spec}
        doc = dict(
            binding=proof,
            carriers=records,
            stats=stats,
            sid=data.sha(sid),
            index=data.sha(index),
            store_generation=generation,
            files=files,
            bytes=sum(int(x.nbytes) for x in columns.values()),
            usage=usage.process(),
            scope=scope.report(),
        )
        (stage / "receipt.json").write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")
        for item in stage.iterdir():
            item.chmod(0o444)
        stage.rename(ROOT)
    print("Coordinates", data.digest(ROOT / "receipt.json"), records, doc["bytes"], flush=True)


def _open(pin, *, partial=False):
    doc = json.loads(rel_issue._read(ROOT / "receipt.json", pin, 65536))
    menu_pin = doc["binding"]["menu"]
    require(
        doc["binding"] == binding(menu_pin) and ROOT.resolve() == ROOT.absolute(), "changed geometry receipt"
    )
    proposals, ions = menu.load(menu_pin)
    sid, index = rel_site_inputs._partition(proposals.sid)
    spec = layout(len(sid), index.size, doc["stats"])
    require(
        set(doc["files"]) == set(spec)
        and {p.name for p in ROOT.iterdir()} == {"receipt.json", *spec}
        and data.sha(sid) == doc["sid"]
        and data.sha(index) == doc["index"]
        and np.array_equal(ions.owners, proposals.owners),
        "wrong deployment physical axis",
    )
    chosen = ("sites", "public") if partial else [k for k in spec if k != "public"]
    columns = {k: ion_two_cut_reuse._column(ROOT / k, doc["files"][k], *spec[k]) for k in chosen}
    sid.flags.writeable = index.flags.writeable = False
    return proposals, ions, sid, index, columns


def load(pin):
    proposals, ions, sid, index, arrays = _open(pin)
    one, two = physical(index, sid, ions, arrays, proposals.sha256, pin)
    return Inputs(proposals, ions, arrays["sites"], one, two, pin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--menu", required=True)
    args = parser.parse_args()
    with usage.Scope() as scope:
        publish(args.menu, scope)
    print(usage.process(), scope.report())
