"""Signed, layout-blind FIT orbit blocks with the held partition processed last."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
from numba import njit

from casmi import usage
from casmi.compile_cache import grant
from scripts.discovery import atom_three_verify as check3
from scripts.discovery import atom_twins_census as census
from scripts.discovery import atom_twins_graph as edits
from scripts.discovery import atom_twins_physics as physics
from scripts.discovery import atom_twins_symmetry as sym
from scripts.discovery import atom_two_oracle as check2
from scripts.discovery import fit_routes_menu as fit
from scripts.discovery import writer_balanced as archive
from scripts.discovery.refit_model_data import digest, require, sha
from scripts.discovery.rotation_grade_issue import read_receipt

ROOT = census.ROOT
RULE = "db61570e2641ba787a3d312875d3ba44853ae284c909ef860f58431bed101533"
PROFILE = 2048


def binding():
    return dict(
        selection=RULE,
        training=sym.PIN,
        rule=census.binding(),
        generator=digest(__file__),
        physics=digest(physics.__file__),
        graph=census.PIN,
        one=physics.one.PINS["fit"],
        two=physics.two.PINS["fit"],
        three=physics.three.PINS["fit"],
    )


@njit(cache=True, nogil=True)
def modify(graph, moves, keys):
    ao, bo, atom, bond = graph
    for d in range(1, len(keys)):
        a = atom[ao[d] : ao[d + 1]]
        b = bond[bo[d] : bo[d + 1]]
        i, s, t, j, _ = moves[d]
        edits.edit(a, b, i, s, t, j)
        if edits.fingerprint(a, b, False) != keys[d]:
            raise ValueError("edited signature")


@njit(cache=True, nogil=True)
def compare(graph, src, original, keys):
    ao, bo, a, b = graph
    x, y, p, q = src
    for d in range(1, len(keys)):
        r = original[d]
        atom = a[ao[d] : ao[d + 1]]
        bond = b[bo[d] : bo[d + 1]]
        if edits.fingerprint(atom, bond, False) != keys[d]:
            raise ValueError("lost constitution")
        if not np.array_equal(np.sort(atom), np.sort(p[x[r] : x[r + 1]])) or not np.array_equal(
            np.sort(bond >> 16), np.sort(q[y[r] : y[r + 1]] >> 16)
        ):
            raise ValueError("changed field multiset")
        deg = np.zeros(len(atom), np.int32)
        for w in bond:
            deg[w & 255] += 1
            deg[(w >> 8) & 255] += 1
        for k, w in enumerate(atom):
            if min(6, deg[k]) != ((w >> 4) & 7):
                raise ValueError("changed degree")


def block(pool, name, src, y, sid, source, x, which, scope):
    rows = x.rows[which]
    ix = x.restore[which]
    available = x.moves[ix, :, 0] >= 0
    require(available[:, 0].all() and (available.sum(1) >= 2).all(), "invalid orbit")
    rng = np.random.default_rng(dict(sample=615273, train=778024, held=724755)[name])
    rr, cc = np.nonzero(available)
    perm = rng.permutation(len(rr))
    rr, cc = rr[perm], cc[perm]
    index = np.zeros_like(available, dtype=np.int32)
    index[rr, cc] = np.arange(1, len(rr) + 1, dtype=np.int32)
    s = ix[rr]
    moves = np.vstack([np.zeros((1, 5), np.int16), x.moves[s, cc]])
    keys = np.r_[np.uint64(0), x.keys[s, cc]]
    original = np.r_[np.int32(0), x.ids[s]]
    catalogue = np.r_[np.int32(-1), sid[rows[rr], y.target[rows[rr]]]]
    novel = np.flatnonzero(cc != 0).astype(np.int32) + 1
    ids = original.copy()
    ids[novel] = 0
    graph = physics.rows(src, original)
    modify(graph, moves, keys)
    first, second = physics.low(pool, graph, ids, novel, source)
    print("low", name, len(keys) - 1, usage.process(), flush=True)
    third, stats = physics.high(pool, graph, ids, catalogue, first, second, source[2])
    layout = rng.bit_generator.random_raw((len(keys), 3))
    physics.shuffle(pool, graph, first, second, third, layout)
    compare(graph, src, original, keys)
    for count in (
        np.diff(graph[0]),
        np.diff(graph[1]),
        first["total"],
        np.diff(first["offsets"]),
        second["layout"][:, 1],
    ):
        require(
            np.all((count[index] == count[index[:, 0], None]) | ~available),
            "different counts or mass within menu",
        )
    top = np.diff(third["offsets"]).argmax()
    picks = np.unique(np.r_[index[np.linspace(0, len(rows) - 1, 14, dtype=int), :2].ravel(), top])
    a, b = SimpleNamespace(**first), SimpleNamespace(**second)
    checks = [check2.compare(graph, a, b, d) for d in picks]
    k3, error = check3.verify(picks, graph, third["offsets"], third["path"], third["mass"])
    stats.update(
        owners=len(rows),
        positions=len(rr),
        histogram=np.bincount(available.sum(1), minlength=9).tolist(),
        max_length=int(np.diff(graph[0]).max()),
        checked=len(picks),
        k2=int(sum(v + w for v, w, _ in checks)),
        k3_checked=int(k3.sum()),
        k2_error=float(max(e for _, _, e in checks)),
        k3_error=float(error),
    )
    print(name, stats, usage.process(), flush=True)
    root = ROOT / name
    root.mkdir(exist_ok=True)
    files = {}
    for label, data in dict(
        graph=dict(
            atom_off=graph[0], bond_off=graph[1], atom=graph[2], bond=graph[3], index=index, rows=rows
        ),
        one=first,
        two=second,
        three=third,
        provenance=dict(original=original, moves=moves, keys=keys, layout=layout),
    ).items():
        if label == "three":
            data["paths"] = data.pop("path")
        file = root / f"{label}.npz"
        if file.exists():
            # Reuse only if the interrupted output equals the new projection exactly.
            with np.load(file) as old:
                require(
                    set(old.files) == set(data) and all(np.array_equal(old[k], v) for k, v in data.items()),
                    "incomplete previous block",
                )
            files[label] = digest(file)
        else:
            files[label] = archive.save(file, **data)
    archive.publish(
        root / "receipt.json",
        scope,
        role=name,
        binding=binding(),
        files=files,
        stats=stats,
        allow_evaluation=False,
        allow_promotion=False,
    )
    return digest(root / "receipt.json")


def run(pool, scope, pin):
    owners, y, index, graph = census.targets(pool)
    x = sym.training(owners, y, index)
    doc = read_receipt(ROOT / "reciprocal.json", RULE)
    require(doc["code"] == digest(sym.__file__) and doc["source"] == sym.PIN, "wrong reciprocal rule")
    ok = archive.load(ROOT / "reciprocal.npz", doc["sha256"]).ok
    selected = np.flatnonzero(ok[x.restore])
    sid = census.native.read(
        fit.ROOT, read_receipt(fit.ROOT / "receipt.json", census.inputs.MENU), "sid", "<i4", index.shape
    )
    source = physics.source()
    if not pin:
        block(pool, "sample", graph, y, sid, source, x, selected[:PROFILE], scope)
        return
    old = read_receipt(ROOT / "sample/receipt.json", pin)
    require(old["binding"] == binding() and old["role"] == "sample", "different sample")
    a = block(pool, "train", graph, y, sid, source, x, selected[PROFILE:], scope)
    data, base = census.select(pool, y, index, graph, True)
    z = SimpleNamespace(**data)
    keep, stats = sym.screen(pool, z, graph)
    b = block(pool, "held", graph, y, sid, source, z, np.flatnonzero(keep[z.restore]), scope)
    proof = archive.save(ROOT / "menu.npz", owners=owners, train=y.train, validation=y.validation)
    archive.publish(
        ROOT / "release.json",
        scope,
        binding=binding(),
        sample=pin,
        train=a,
        held=b,
        menu=proof,
        owners=sha(owners),
        validation_census=base,
        validation_retained=stats,
        training_retained=doc["stats"],
        fit_only=True,
        allow_evaluation=False,
        allow_promotion=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample")
    with usage.Scope() as scope, ThreadPoolExecutor(max_workers=min(4, grant())) as pool:
        run(pool, scope, parser.parse_args().sample)
