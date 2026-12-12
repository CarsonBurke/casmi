"""Rehearse the isolated Duplex kernel and retain one shared measured acquisition."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

SEAL = "2f677f5ed4ea36dccaa39d3c9f1f9b54289c16fef2ef1faf428c0d012ee23042"
CONTROL = "871dc1c069cd753b870872ce3f11ce8b4e1dc6fcce6de0ab4cff4e94ca0798d2"
if __name__ != "__mp_main__":
    mount = runpy.run_path("scripts/discovery/observed/observed_writer_mount.py")
    usage = runpy.run_path("src/casmi/core/usage.py")
    require = mount["require"]
    RAW = mount["RAW"]
    ROOT = mount["ROOT"].parent / "discovery_observed_duplex_20261212"
    RELEASE = ROOT / "release"
    OUT = ROOT / "visible"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(key, value):
    path = OUT / (key + ".json")
    with path.open("x") as f:
        json.dump(value, f, indent=2, allow_nan=False)
    print(key, digest(path), value, flush=True)


def read(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    data = {r["molecule_id"]: r["smiles"].split(";") for r in rows}
    require(
        len(data) == len(rows) == 400 and all(len(set(seq)) == len(seq) == 25 for seq in data.values()),
        "bad output",
    )
    return data


def comparison(order, ids, before, after):
    require(digest(before) == CONTROL, "changed control")
    control, issue = read(before), read(after)
    require(
        list(control) == list(issue) and set(ids) == set(issue) and order.shape == (400, 25),
        "inconsistent roster",
    )
    return dict(
        changed_first=sum(control[i][0] != issue[i][0] for i in ids),
        changed_lists=sum(control[i] != issue[i] for i in ids),
        changed_slots=sum(a != b for i in ids for a, b in zip(control[i], issue[i], strict=True)),
    )


def install(work):
    service, root, pins, command = mount["install"](work, SEAL, release=RELEASE, inverse=RELEASE / "inverse")
    require(
        (root / "inverse.pt").samefile(RELEASE / "inverse/inverse.pt")
        and pins["contract"]["inverse"] == "duplex",
        "wrong inverse",
    )
    service.scalar.contract(pins, "products", "scalar", "absolute")
    print("isolated", command, flush=True)
    return service, root, pins


def issue(work):
    start = perf_counter()
    service, root, pins = install(work)
    import numpy as np
    import torch

    OUT.mkdir()
    paths = {}

    def save(key, **arrays):
        path = OUT / (key + ".npz")
        require(all(np.asarray(x).dtype.kind != "O" for x in arrays.values()), "object column")
        with path.open("xb") as f:
            np.savez(f, **arrays)
        paths[key] = digest(path)
        print(key, paths[key], perf_counter() - start, flush=True)

    def watch(module, name, check):
        fn = getattr(module, name)

        def measure(*args, **kwargs):
            result = fn(*args, **kwargs)
            check(result)
            return result

        setattr(module, name, measure)

    def fields(x, names):
        return {k: getattr(x, k) for k in names.split()}

    def search(result):
        menu, _, sweep, scorer = result
        save(
            "search",
            ids=sweep.ids,
            z=sweep.z,
            query=scorer.query.cpu().numpy(),
            **fields(sweep.layout, "offsets route_off routes slot"),
            **fields(sweep.menu, "sid groups scores"),
        )
        write(
            "search",
            dict(
                owners=hashlib.sha256(np.ascontiguousarray(sweep.ids)).hexdigest(),
                sha256=paths["search"],
                release=SEAL,
            ),
        )
        save("catalogue", ids=sweep.ids, **fields(menu, "sid groups scores native"))

    watch(service.scalar.catalog, "search", search)
    for name, module in (("c", service.completion), ("w", service.parent)):
        watch(
            module,
            "propose",
            lambda x, key=name: save(key, **fields(x, "raw off index formula native before gain")),
        )
    watch(
        service.joint.drawings, "render", lambda x: save("drawing", names=x.names.astype("S"), index=x.index)
    )
    original = service.joint.posterior

    def priced(grid, menu, base, absolute, c, w, drawn, alias, effects, settings):
        result = original(grid, menu, base, absolute, c, w, drawn, alias, effects, settings)
        save("inputs", base=base, absolute=absolute, alias=alias, effects=effects)
        return result

    service.joint.posterior = priced

    decision = {}
    watch(service.joint.analog_memory_scalar.Posterior, "price", lambda x: decision.update(price=x))
    watch(service, "assemble", lambda x: decision.update(order=x[1]))
    output = OUT / "submission.csv"
    report = service.run(
        root,
        pins,
        RAW / "test.parquet",
        output,
        "products",
        "scalar",
        "absolute",
        RAW / "sample_submission.csv",
    )
    save("decision", **decision)
    price, order = decision["price"], decision["order"]
    ranked = np.array([sorted(range(len(v)), key=lambda k: -v[k])[:25] for v in price])
    require(
        np.array_equal(order, ranked) and np.isfinite(np.take_along_axis(price, order, axis=1)).all(),
        "bad order or short row",
    )
    with np.load(OUT / "catalogue.npz", allow_pickle=False) as f:
        ids, sid = f["ids"], f["sid"]
    contrast = comparison(order, ids, mount["ROOT"] / "reference/submission.csv", output)
    with np.load(OUT / "drawing.npz", allow_pickle=False) as f:
        names = f["names"]
    text = np.empty(order.shape, object)
    i, j = np.nonzero(order < 128)
    text[i, j] = service.read_smiles(root / "identity", sid[i, order[i, j]], pins["identity"])
    i, j = np.nonzero(order >= 128)
    text[i, j] = np.char.decode(names[i, order[i, j] - 128], "ascii")
    issued = read(output)
    require(all(issued[uid] == row for uid, row in zip(ids, text.tolist(), strict=True)), "wrong output")
    return dict(
        release=SEAL,
        paths=paths,
        summary=report,
        sha256=digest(output),
        contrast=contrast,
        elapsed=perf_counter() - start,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--install-only", action="store_true")
    args = p.parse_args()
    code = digest(Path(__file__))
    with usage["Scope"]() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        if args.install_only:
            install(Path(tmp))
        else:
            result = issue(Path(tmp))
    if args.install_only:
        print(scope.report(), usage["process"]())
    else:
        result.update(scope=scope.report(), usage=usage["process"](), code=code)
        write("result", result)
