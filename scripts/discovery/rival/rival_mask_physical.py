"""Reuse K1 and K2 operators on the authenticated compact native graph table."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import atom_sibling_build as build
from scripts.discovery import rival_mask_render as render
from scripts.discovery.refit_model_data import digest, require

ROOT = render.ROOT
blind = render.blind


def table(g, index):
    return SimpleNamespace(
        index=index,
        atom=g.atom,
        bond=g.bond,
        atom_off=np.r_[np.int32(0), g.atom_off],
        bond_off=np.r_[np.int32(0), g.bond_off],
    )


def load(pin):
    doc = json.loads(checked(ROOT / "physical.json", pin).read_bytes())
    require(
        doc["program"] == digest(__file__)
        and doc["topology"] == digest(build.__file__)
        and not doc["promotion"],
        "foreign topology",
    )
    return doc


def issue(scope, pin):
    g = render.read(pin, "render")
    d = render.draw.load(render.PIN)
    valid = np.r_[False, np.diff(g.off) > 0]
    index = np.zeros((len(d.index), 16), np.int32)
    index[:, :12] = np.where(valid[d.index], valid.cumsum()[d.index], 0)
    graph = table(g, index)
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        first, second, stats = build.coordinates(pool, graph)
    print(stats, flush=True)
    graphs = blind.io.save(ROOT / "graphs.npz", index=index)
    bridges = blind.io.save(ROOT / "bridges.npz", **first)
    pairs = blind.io.save(ROOT / "pairs.npz", **second)
    blind.io.publish(
        ROOT / "physical.json",
        scope,
        program=digest(__file__),
        render=pin,
        topology=digest(build.__file__),
        graphs=graphs,
        bridges=bridges,
        pairs=pairs,
        stats=stats,
        drawings=int(valid.sum()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pin")
    with usage.Scope() as scope:
        issue(scope, parser.parse_args().pin)
