"""Recover the failed 41507 W projection by witnessed connectivity, keeping all assignments."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import fit_routes_bridge_graph as bridge
from scripts.discovery import observed_ring_guard_probe as probe
from scripts.discovery import retrieval_race_generated as writer
from scripts.discovery.refit_model_data import digest, require, sha

RENDER = "dc7f01ec829cb4ec20f8cddee2035a2631df4280917cbf4e4c63adede251ca93"
C = {
    "payload": "494be339b46eb1179c274f345a6732fb2860b98c557cddda048ed3d1277c16c5",
    "size": 541052589,
    "degree": 4,
    "active": 177487,
    "profiles": 1510,
    "positions": "6839cdcb0f28d5fe2320c3a5d7eb9a89175789b7501bc04f0463bf92086410bb",
    "primary": 2977138,
    "secondary": 15295517,
}
ROLE = "prospective"
ROOT = writer.ROOT / ROLE


def run():
    proof = writer.read(ROLE, "render", RENDER)
    db, _ = writer.opened(ROLE, proof["catalogue"])
    require((ROOT / "c.npz").stat().st_size == C["size"], "C extent")
    v, pair, _, _ = writer.inputs.unpack(ROOT, "c", C)
    require(len(v.hits) == C["primary"] and len(pair.hits) == C["secondary"], "incorrect C inventory")
    del v, pair
    with np.load(checked(ROOT / "support.npz", proof["support"]), allow_pickle=False) as f:
        index = f["index"]
        off = f["off"]
        raw = f["raw"].tobytes()
    cols = writer.io.load(ROOT / "columns.npz", proof["graph"])
    drawings = writer.joint.drawings.Result(vars(cols), index, index, np.arange(proof["drawings"]))
    w = writer.joint.drawings.subset(drawings, slice(128, 256))
    for value in w.columns.values():
        value.flags.writeable = False
    n = len(w.columns["status"])
    first, corrected, _, witnesses = bridge.inventory(w.columns, np.full(n, -1, np.int32), None)
    del first
    require(len(witnesses) > 0, "no witnessed inconsistency")
    affected = np.unique(witnesses[:, 0])
    bo = corrected["bond_off"]
    ao = corrected["atom_off"]
    details = []
    for i in affected:
        edges = corrected["bond"][bo[i] : bo[i + 1]]
        expect = probe.connectivity(int(ao[i + 1] - ao[i]), edges)
        require(np.array_equal(expect, corrected["bond_feat"][bo[i] : bo[i + 1], 2]), "BFS mismatch")
        key = int(w.selected[i] + 1)
        smi = raw[off[key] : off[key + 1]].decode("ascii")
        locations = np.argwhere(w.index == i + 1)
        require(len(locations) and np.all(index[:, 128:][w.index == i + 1] == key), "owner witness")
        details.append(dict(row=int(i), id=key, smiles=smi, locations=locations.tolist()))
    print("Recovered", witnesses.tolist(), details, flush=True)
    fixture = writer.joint.drawings.gather(w.columns, affected)
    fixture_pin = writer.io.save(ROOT / "counterexample.npz", **fixture)
    geometry = writer.inputs.novel.prepare(corrected, w.index, db.values)
    with ThreadPoolExecutor(max_workers=grant()) as pool:
        info = writer.inputs.pack(ROOT, "w", geometry, pool)
    require(info["active"] == np.count_nonzero(w.index), "lost assignment")
    return dict(
        render=RENDER,
        catalogue=proof["catalogue"],
        role=ROLE,
        joint=digest(writer.joint.__file__),
        tiles={"c": C, "w": info},
        producer=digest(__file__),
        recovery=digest(bridge.__file__),
        repaired=sha(corrected["bond_feat"]),
        witnesses=witnesses.tolist(),
        details=details,
        fixture=fixture_pin,
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        writer.io.publish(ROOT / "writer_geometry.json", scope, **run())
