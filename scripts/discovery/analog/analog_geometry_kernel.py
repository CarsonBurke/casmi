"""Geometry of nearest measured analogs and offered drawings on exact public addresses."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from casmi.inverse import analog_memory_support as drawing
from scripts.discovery import (
    analog_memory,
    analog_memory_raw_release,
    observed_bank_io,
    observed_bank_release,
    observed_search,
    route_training,
)
from scripts.discovery import (
    analog_memory_raw as raw,
)
from scripts.discovery import (
    observed_bank as bank,
)
from scripts.discovery import (
    reference_scalar_issue as scalar,
)
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = Path("data/tmp/discovery_analog_geometry_kernel_20261212")
FIT = "076c1962467efb9d15576b1e217f63fabde3974637fc2c976b2b00d8e7f135ba"
SCALAR = "a1822d4c0307a2ffc2a4172ee5f9cea9ee07e804d1ebf28f731a4b79ee752dd0"
ROLES = ("fit", "history", "prospective")
SIZES = (70902, 845, 1438)
K = 128
D = 8
SCALE = 65535


def binding():
    return dict(
        issuer=digest(__file__),
        fit=FIT,
        scalar=SCALAR,
        roles=list(ROLES),
        sizes=list(SIZES),
        measured=analog_memory.NEIGHBORS["fit"],
        raw=analog_memory_raw_release.PINS,
        public=observed_bank_release.SHA,
        inputs=observed_search.PINS,
        scale=SCALE,
        code={
            m.__name__: digest(m.__file__)
            for m in (bank, observed_bank_io, drawing, analog_memory, raw, route_training)
        },
        allow_promotion=False,
    )


def axes():
    menu = route_training.extras(FIT, ("sid", "groups"))
    donors = analog_memory.measured.load("fit", analog_memory.NEIGHBORS["fit"])
    ids, routes = analog_memory.inputs.groups()
    require(
        sha(ids) == analog_memory.fit_projection.OWNERS_SHA
        and ((donors.rows < 0) | (routes[donors.rows] != routes[:, None])).all(),
        "incorrect family routing",
    )
    rows = [donors.rows]
    features = [donors.features]
    sid = [menu["sid"]]
    groups = [menu["groups"]]
    names = [sha(ids)]
    path = scalar.ROOT / "receipt.json"
    require(digest(path) == SCALAR, "different reference archive")
    proof = json.loads(path.read_bytes())
    require(proof["binding"]["scalar"] == scalar.SCALAR, "different product archive")
    for role in ROLES[1:]:
        anchor = proof["reports"][role + "_" + role]
        path = scalar.ROOT / (role + "_" + role + ".npz")
        require(digest(path) == anchor["sha"], "changed calibrated menu")
        with np.load(path, allow_pickle=False) as z:
            require(int(z["width"]) == K and sha(z["sid"][:, :K]) == anchor["sid"], "changed original slots")
            sid.append(z["sid"][:, :K])
            groups.append(z["groups"][:, :K])
        view = raw.load(role)
        require(sha(view.owners) == anchor["owners"], "wrong measured order")
        names.append(anchor["owners"])
        with np.load(raw.ROOT / role / "inputs.npz", allow_pickle=False) as z:
            rows.append(z["rows"])
            features.append(z["features"])
    require(tuple(map(len, sid)) == tuple(map(len, rows)) == SIZES, "changed cohort sizes")
    return dict(
        rows=np.vstack(rows),
        features=np.vstack(features),
        sid=np.vstack(sid),
        groups=np.vstack(groups),
        owners=np.asarray(names),
    )


@njit(cache=True, inline="always")
def pairs(x, y, s, t, z):
    common = drawing._groups(x, y)
    total = 0
    both = 0
    for j in range(4):
        union = s[j] + t[j] - common[j]
        z[j] = round(SCALE * common[j] / max(1, union))
        total += union
        both += common[j]
    z[4] = round(SCALE * both / max(1, total))


@njit(cache=True, nogil=True)
def gram(rows, lib, counts):
    n, d = rows.shape
    out = np.zeros((n, d, d, 5), np.uint16)
    for i in range(n):
        for j in range(d):
            a = rows[i, j]
            if a < 0:
                continue
            for k in range(j + 1):
                b = rows[i, k]
                if b >= 0:
                    pairs(lib[a], lib[b], counts[a], counts[b], out[i, j, k])
                    out[i, k, j] = out[i, j, k]
    return out


@njit(cache=True, nogil=True)
def measure(slots, local, block, rows, lib, counts, out):
    for i in range(len(slots)):
        slot = slots[i]
        x = block[local[i]]
        size = drawing._groups(x, x)
        for j in range(rows.shape[1]):
            d = rows[slot // K, j]
            if d >= 0:
                pairs(x, lib[d], size, counts[d], out[slot, j])


def addresses(sid, groups):
    grid = observed_search.catalogue()
    off = np.r_[np.int64(0), grid.reps.cumsum(dtype=np.int64)]
    require(off[-1] == bank.ROWS and np.array_equal(groups >= 0, sid >= 0), "invalid physical support")
    slots = np.flatnonzero(sid.ravel() >= 0).astype(np.int32)
    g = groups.ravel()[slots]
    offset = sid.ravel()[slots] - grid.off[g]
    require(((offset >= 0) & (offset < grid.reps[g])).all(), "nonrepresentative")
    index = (off[g] + offset).astype(np.int32)
    order = np.argsort(index, kind="stable")
    return slots[order], index[order]


def extract(plan, lib, counts, profile):
    index = bank.index(bank.ROOT, observed_bank_release.SHA)
    loc = plan["index"]
    selected = (loc // bank.TILE % 64 == 0) == profile
    which = loc[selected]
    slots = plan["slots"][selected]
    bits = bank.Packed(index, which, False)
    start = perf_counter()
    n = len(plan["sid"]) * K
    out = np.zeros((n, D, 5), np.uint16)
    volume = 0
    calls = 0
    cost = 0.0
    for i, a, b, block in observed_bank_io.blocks(bits, 0, len(which), workers=max(1, grant() - 1)):
        t = perf_counter()
        local = which[a:b] - i * bank.TILE
        measure(slots[a:b], local, drawing.words(block), plan["rows"], lib, counts, out)
        cost += perf_counter() - t
        volume += int(index.off[i + 1] - index.off[i])
        calls += 1
        if profile:
            s = slots[a]
            x = block[local[0]]
            for j, d in enumerate(plan["rows"][s // K]):
                if d < 0:
                    continue
                y = lib[d].view(np.uint8)
                overlap = np.bitwise_count(x & y).sum()
                total = np.bitwise_count(x | y).sum()
                require(
                    abs(float(out[s, j, 4]) - SCALE * float(overlap) / max(int(total), 1)) <= 0.500001,
                    "bad bit count",
                )
    stats = dict(seconds=perf_counter() - start, kernel=cost, bytes=volume, blocks=calls, rows=len(which))
    print(stats, usage.process(), flush=True)
    if profile:
        return dict(selected=slots, gram=gram(plan["rows"], lib, counts), values=out[slots]), stats
    require(np.array_equal(plan["slots"][~selected], plan["selected"]), "profile address drift")
    out[plan["selected"]] = plan["values"]
    return dict(geometry=out.reshape(-1, K, D, 5)), stats


def run(profile, pin):
    ROOT.mkdir(exist_ok=True)
    name = "profile" if profile else "geometry"
    target = ROOT / (name + ".npz")
    require(not target.exists(), "duplicate projection")
    lib, counts, _ = analog_memory.references()
    if profile:
        plan = axes()
        plan["slots"], plan["index"] = addresses(plan["sid"], plan["groups"])
    else:
        meta = load("profile", pin)
        with np.load(ROOT / "profile.npz", allow_pickle=False) as data:
            plan = dict(data)
        require(meta["sid"] == sha(plan["sid"]), "profile order drift")
    print(name, len(plan["slots"]), usage.process(), flush=True)
    result, stats = extract(plan, drawing.words(lib), counts, profile)
    if profile:
        result.update(plan)
    with target.open("xb") as f:
        np.savez(f, **result)
    return dict(binding=binding(), source=pin, sha=digest(target), sid=sha(plan["sid"]), cost=stats)


def load(name, pin):
    path = ROOT / (name + ".json")
    require(digest(path) == pin, "receipt mismatch")
    doc = json.loads(path.read_bytes())
    require(
        doc["binding"] == binding() and doc["sha"] == digest(ROOT / (name + ".npz")), "different geometry"
    )
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["profile", "geometry"])
    parser.add_argument("--profile-pin")
    args = parser.parse_args()
    with usage.Scope() as scope:
        report = run(args.stage == "profile", args.profile_pin)
    report.update(scope=scope.report(), process=usage.process())
    path = ROOT / (args.stage + ".json")
    with path.open("x") as f:
        json.dump(report, f, indent=2)
    print(digest(path), report["scope"], report["process"])
