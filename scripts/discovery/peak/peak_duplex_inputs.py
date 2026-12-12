"""Restore deleted Duplex geometry archives from signed immutable menus and graph arrays."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import duplex_regate_writer as writer
from scripts.discovery import writer_balanced as io
from scripts.discovery import writer_balanced_inputs as inputs
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_peak_duplex_20261212")
PIN = "d3586493c634aeb355bce8d1952b4f9c923190527d13e5ec7ccfb9c3ed31219e"


def receipt(filename, pin):
    return json.loads(checked(writer.ROOT / (filename + ".json"), pin).read_bytes())


def upstream():
    joint = receipt("prices", PIN)
    effects = receipt("writer_effects", joint["issue"])
    pins = {r["catalogue"] for r in joint["reports"].values()}
    require(len(pins) == 1, "different database supports")
    db = receipt("catalogue", pins.pop())
    physical = receipt("effects", db["effects"])
    shape = receipt("geometry", physical["geometry"])
    require(shape["gate"] == db["gate"] and shape["graph"] == writer.physics.graph.GRAPH, "graph drift")
    tasks = {}
    for role in io.ROLES:
        ref = writer.read(role, "writer_geometry", effects["pins"][role])
        require(ref["render"] == joint["reports"][role]["render"], "different writer geometry")
        tasks[role] = dict(db=shape["tiles"][role], **ref["tiles"])
    return tasks, joint, effects


def prepare():
    tasks, joint, _ = upstream()
    menu = {r: writer.catalogue.catalogue(r, joint["reports"][r]["catalogue"])[0] for r in io.ROLES}
    union = np.unique(np.concatenate([m.sid[m.sid >= 0] for m in menu.values()]))
    graph = writer.physics.graph
    columns = graph.reader.join(
        inputs.novel.physical.native.ordered(graph.mount.CATALOGUE / "graph", union, graph.GRAPH)
    )
    with ThreadPoolExecutor(max_workers=grant()) as pool:

        def make(role, key, cols, index):
            ref = tasks[role][key]
            geometry = inputs.novel.prepare(cols, index, menu[role].values)
            got = inputs.pack(ROOT / role, key, geometry, pool)
            require(all(ref[k] == v for k, v in got.items()), f"changed pack {role}/{key}")
            print(role, key, got, flush=True)

        for role, m in menu.items():
            (ROOT / role).mkdir(parents=True, exist_ok=False)
            require(sha(m.sid) == tasks[role]["db"]["sid"], "changed catalogue")
            unique = np.unique(m.sid[m.sid >= 0])
            local = writer.joint.drawings.gather(columns, np.searchsorted(union, unique))
            index = np.where(m.sid >= 0, np.searchsorted(unique, m.sid) + 1, 0).astype(np.int32)
            make(role, "db", local, index)
            del local
        del columns
        for role in io.ROLES:
            render = writer.read(role, "render", joint["reports"][role]["render"])
            folder = writer.ROOT / role
            raw = io.load(folder / "columns.npz", render["graph"])
            with np.load(checked(folder / "support.npz", render["support"])) as f:
                index = f["index"]
            drawings = writer.joint.drawings.Result(vars(raw), index, index, np.arange(render["drawings"]))
            for i, key in enumerate(inputs.STAGES):
                part = writer.joint.drawings.subset(drawings, slice(i * 128, (i + 1) * 128))
                make(role, key, part.columns, part.index)
                del part
            del raw, drawings
    return dict(program=digest(__file__), tiles=tasks, basis=PIN)


if __name__ == "__main__":
    with usage.Scope() as scope:
        record = prepare()
    io.publish(ROOT / "geometry.json", scope, **record)
