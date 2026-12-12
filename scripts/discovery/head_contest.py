"""Matched molecular contests on existing exposed v13 archives. CPU only."""

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.discovery import atom_bridge_store as bridges
from scripts.discovery import atom_context_store as graphs
from scripts.discovery import atom_measurement_release as scans
from scripts.discovery import challenger_stress as c
from scripts.discovery import v13_weights_replay as legacy
from scripts.discovery.challenger_origin import PINS
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_head_contest_20261212")
COLUMNS = (
    "prior",
    "q",
    "pmi",
    "s",
    "s2",
    "release",
    "a",
    "f0",
    "e2e_v2_score",
    "tc_v3_rag",
    "tc_v3_norag",
    "fwd45_tta_ll",
    "fwd5_lce_bilat",
    "fwd6_lce_bilat",
)


def structure(name):
    if name == "w1":
        menu = c.menus.w1()
        g = graphs.load(name, graphs.PINS[name], menu, device="cpu")
        b = bridges.load(name, bridges.PINS[name], device="cpu")
        x = scans.load("history")
        require(np.array_equal(x.owners, menu.owners), "unaligned spectra")
        return (
            x,
            g.index.numpy().reshape(menu.sid.shape),
            SimpleNamespace(**{k: getattr(g, k).numpy() for k in ("atom_off", "atom")}),
            SimpleNamespace(**{k: v.numpy() for k, v in b._asdict().items()}),
        )
    local = c.local
    root = local.data.ROOT
    files = c.read_receipt(root / "inputs.json", local.literal.INPUT)["files"]
    x = local.data.archive.load(root / (name + ".npz"), files[name])
    g = local.data.archive.load(root / "graphs.npz", files["graphs"])
    b = local.data.archive.load(
        local.ROOT / "bridges.npz", c.read_receipt(local.ROOT / "bridges.json", local.BRIDGES)["sha256"]
    )
    return x, x.index, g, b


def offsets(start, length):
    stop = length.cumsum()
    return np.arange(length.sum()) + np.repeat(start - stop + length, length)


def inventory(ids, g, b):
    start = g.atom_off[ids]
    finish = g.atom_off[ids + 1]
    mol = [Counter(g.atom[a:z].tolist()) for a, z in zip(start, finish, strict=True)]
    overlap = np.array([sum((mol[0] & v).values()) for v in mol])
    atom_dice = 2 * overlap / (finish - start + finish[0] - start[0])
    edges = b.offsets[ids + 1] - b.offsets[ids]
    row = offsets(b.offsets[ids], edges)
    slot = np.repeat(np.arange(len(ids)), edges)
    mass = b.mass[row].astype(float).ravel()
    near = g.atom[start[slot] + b.u[row]]
    far = g.atom[start[slot] + b.v[row]]
    pair = np.column_stack((near, far)).astype(np.uint64)
    code = ((pair << 32) + pair[:, ::-1]).ravel()
    # Commutative hashed endpoint multiset preserves multiplicity at a single observed m/z.
    code = (code ^ (code >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    code = (code ^ (code >> 27)) * np.uint64(0x94D049BB133111EB)
    code ^= code >> 31
    counts = [
        Counter(np.round(b.mass[a:z].ravel().astype(float), 3).tolist())
        for a, z in zip(b.offsets[ids], b.offsets[ids + 1], strict=True)
    ]
    denom = edges + edges[0]
    common = np.array([sum((counts[0] & v).values()) for v in counts])
    cover = np.divide(common, denom, out=np.ones_like(common, float), where=denom > 0)
    return dict(environment=atom_dice, bridges=edges, side=cover), mass, slot.repeat(2), code


def spectrum(x, owner):
    a, z = x.owner_offsets[owner : owner + 2]
    require(z > a, "owner has no spectra")
    size = np.diff(x.peak_off[a : z + 1])
    i = slice(x.peak_off[a], x.peak_off[z])
    mz = x.mz[i].astype(float)
    intensity = x.intensity[i].astype(float)
    start = x.peak_off[a:z] - x.peak_off[a]
    base = np.repeat(np.maximum.reduceat(intensity, start), size)
    weight = intensity / np.repeat(np.add.reduceat(intensity, start), size) / (z - a)
    shifted = mz - np.repeat(np.sign(x.charge[a:z]), size) * 1.00727647
    return shifted, weight, intensity >= base * 0.1


def observed(mass, slot, code, peaks, weight, strong, n):
    # Sorted targets and a range query keep every possible hydrogen shift and coincident match.
    idx = np.argsort(peaks)
    centers = peaks[idx]
    ions = (mass[:, None] + np.array([-1, 0, 1]) * 1.00782503).ravel()
    tol = np.maximum(0.003, ions * 1.0e-5)
    left = centers.searchsorted(ions - tol)
    right = centers.searchsorted(ions + tol, side="right")
    row = np.repeat(np.arange(len(ions)) // 3, right - left)
    p = idx[offsets(left, right - left)]
    shape = (n, len(peaks))
    paths = np.zeros(shape, np.uint64)
    np.add.at(paths, (slot[row], p), code[row])
    seen = paths != 0
    unique = seen & ~seen[:1]
    lost = ~seen & seen[:1]
    shared = seen & seen[:1]
    changed = shared & (paths != paths[:1])
    return dict(
        explained=seen @ weight,
        exclusive=unique @ weight,
        lost=lost @ weight,
        changed=changed @ weight,
        changed_any=changed.any(1),
        changed_strong=(changed & strong).any(1),
        shared=shared @ weight,
        shared_any=shared.any(1),
        neither=(~seen & ~seen[:1]) @ weight,
        strong=(unique & strong).sum(1),
        opposed=(lost & strong).sum(1),
    )


def chemistry(x, owner, ids, g, b):
    base, mass, slot, code = inventory(ids, g, b)
    peaks, weight, strong = spectrum(x, owner)
    result = observed(mass, slot, code, peaks, weight, strong, len(ids))
    placebo = observed(mass + 0.37, slot, code, peaks, weight, strong, len(ids))
    return dict(**base, **result, decoy=placebo["explained"])


def inputs(name):
    doc = c.read_receipt(c.ROOT / (name + ".json"), PINS[name])
    require(doc["program"] == digest(c.__file__), "unrecognized ordering")
    hashes, ranks, scores, take, member, formula, w, family, c3 = c.inputs(name)
    require(hashes == doc["input_hashes"], "different archive")
    x, draw, g, b = structure(name)
    if name == "w1":
        owners, slots, _, loc, _ = c.menus.literal(("score", "mk"))
        axis = loc[0]
        draw = draw[loc]
        require(np.array_equal(owners, x.owners), "W1 order")
        stage, saved = legacy.offers(slots["qid"].unique().to_list())
        require(saved.select("qid", "ik14").equals(slots.select("qid", "ik14")), "different W1 engines")
        z = slots["score"].to_numpy()
        key = slots["mk"].to_numpy().astype("S14")
        owner = np.arange(len(w))
    else:
        stage, people, _ = c.legacy.acquire(name, corrected=True)
        qid = people["qid"].sort().to_numpy()
        axis = np.searchsorted(qid, stage["qid"].to_numpy())
        require(np.array_equal(x.owners[x.owner], stage["qid"].to_numpy()), "graph axes")
        owner = x.owners.argsort()
        require(np.array_equal(x.owners[owner], qid), "scan axes")
        (module, bundle), _, weights = c.legacy.readers()
        z, _ = c.v13_replay.score_by_owner(module, stage.drop("smiles"), bundle, weights)
        key = c.MetricKeys().keys(stage["smiles"], require_cached=True).astype("S14")
    order = c.ordered(axis, key, stage["ik14"].to_numpy().astype("S14"), z)
    require([sha(z), sha(axis[order]), sha(key[order])] == hashes["v13"], "key authentication")
    sizes = np.bincount(axis[order], minlength=len(w))
    valid = take[:, :15]
    address = order[np.where(valid, (sizes.cumsum() - sizes)[:, None] + np.arange(15), 0)]
    require(np.array_equal(scores["v13"][:, :15], z[address]), "changed winners")
    values = {k: stage[k].to_numpy().astype(float)[address] for k in COLUMNS}
    values.update({k: v[:, :15] for k, v in scores.items()})
    require((draw[address] > 0).all(), "missing graph")
    chemistry_rows = [chemistry(x, i, draw[row], g, b) for i, row in zip(owner, address, strict=True)]
    values.update({k: np.stack([v[k] for v in chemistry_rows]) for k in chemistry_rows[0]})
    require(
        np.allclose(values["exclusive"] - values["lost"], values["explained"] - values["explained"][:, :1]),
        "peak conservation",
    )
    require(
        np.allclose(values["shared"] + values["exclusive"] + values["lost"] + values["neither"], 1),
        "missing peak",
    )
    values.update(valid=valid, member=member[:, :15], same=formula[:, :15] == formula[:, :1])
    pins = {k: sha(v) for k, v in values.items()}
    print("sealed evidence", sha(np.array(list(pins.values()), "S64")), flush=True)
    values.update(rank=ranks["v13"], family=np.unique(family, return_inverse=True)[1], c3=c3, weight=w)
    return values, pins


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=PINS)
    panel = p.parse_args().name
    program = digest(__file__)
    ROOT.mkdir(exist_ok=True)
    with c.usage.Scope() as scope, c.threadpool_limits(limits=1):
        values, pins = inputs(panel)
    require(digest(__file__) == program, "source drift")
    target = ROOT / (panel + ".npz")
    with target.open("xb") as f:
        np.savez_compressed(f, **values)
    receipt = dict(
        panel=panel,
        program=program,
        parent=PINS[panel],
        sha256=digest(target),
        pins=pins,
        scope=scope.report(),
        process=c.usage.process(),
        allow_evaluation=False,
        allow_promotion=False,
    )
    path = target.with_suffix(".json")
    with path.open("x") as f:
        json.dump(receipt, f, indent=2)
    print(digest(path), receipt["scope"], receipt["process"])
