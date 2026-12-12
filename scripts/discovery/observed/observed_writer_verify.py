"""Audit every independent mounted writer boundary while leaving the bytes and outputs unchanged."""

from __future__ import annotations

import hashlib
import json
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

if __name__ != "__mp_main__":
    mount = runpy.run_path("scripts/discovery/observed/observed_writer_mount.py")
    usage = runpy.run_path("src/casmi/core/usage.py")
    ROOT, RAW, require, checked = (mount[k] for k in ("ROOT", "RAW", "require", "checked"))
RELEASE = "9445d4ee7d958250b2a535186e04d0e0e27571ed827f93bb946b1a3afaa1fae1"
PRICE = "2325782226e252eb7dc8205499c7054f3417efed96b7c3ecc5d383c01226bbf8"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sources():
    parent = ROOT.parent
    price = json.loads(checked(ROOT / "reference/price.json", PRICE))
    render = json.loads(checked(ROOT / "reference/render.json", price["render"]))
    proposal = parent / "discovery_portable_c_20261212/test"
    donor = parent / "discovery_live_donors_20261212/visible"
    c = json.loads(checked(proposal / "rank.json", render["c"]))
    w = json.loads(checked(donor / "acquire.json", render["w"]))
    return dict(
        c=(proposal / "proposals.npz", c["proposals"]),
        w=(donor / "test.npz", w["reports"]["test"]["sha256"]),
        spelling=(ROOT / "reference/drawing.npz", render["sha"]),
        decision=(ROOT / "reference/joint.npz", price["sha"]),
        catalogue=(
            parent / "discovery_observed_product_20261212/visible/prices.npz",
            "00899e6b3a86ff04c336aecaf65ef08740ba51ec4ca3c55e1e491adfcb297e90",
        ),
    )


EXPECTED = "871dc1c069cd753b870872ce3f11ce8b4e1dc6fcce6de0ab4cff4e94ca0798d2"


def contrast(part, field, x, y):
    """Only the two 40923 entropy-dependent FP64 fields admit finite roundoff."""
    import numpy as np

    if x.shape != y.shape:
        return dict(exact=False, accepted=False, shapes=[x.shape, y.shape])
    different = x != y
    count = int(np.count_nonzero(different))
    result = dict(exact=not count, accepted=not count, count=count)
    if count and (part, field) in (("c", "before"), ("decision", "price")):
        a, b = x[different], y[different]
        if a.dtype == b.dtype == np.float64 and np.isfinite(a).all() and np.isfinite(b).all():
            maximum = float(np.max(np.abs(a - b)))
            result.update(maximum=maximum, accepted=maximum <= 1e-10)
    return result


def verify(work):
    paths = sources()
    start = perf_counter()
    service, root, pins, _ = mount["install"](work, RELEASE)
    import numpy as np
    import torch

    valid = {}

    def match(part, data):
        path, seal = paths[part]
        require(digest(path) == seal, "different witness " + part)
        with np.load(path, allow_pickle=False) as src:
            result = {}
            for k, x in data.items():
                y = src[k]
                result[k] = contrast(part, k, x, y)
        valid.setdefault(part, {}).update(result)
        print("verified", part, result, perf_counter() - start, flush=True)

    def watch(module, name, check):
        fn = getattr(module, name)

        def measured(*args, **kw):
            value = fn(*args, **kw)
            check(value)
            return value

        setattr(module, name, measured)

    def proposal(key, x):
        match(key, {k: getattr(x, k) for k in ("raw", "off", "index", "formula", "native", "before", "gain")})

    watch(
        service.scalar.catalog,
        "search",
        lambda x: match("catalogue", {k: getattr(x[0], k) for k in ("sid", "groups", "native", "scores")}),
    )
    watch(service.completion, "propose", lambda x: proposal("c", x))
    watch(service.parent, "propose", lambda x: proposal("w", x))
    watch(
        service.joint.drawings,
        "render",
        lambda x: match("spelling", dict(index=x.index, names=x.names.astype("S"), **x.columns)),
    )
    watch(service.joint, "aliases", lambda x: match("spelling", dict(alias=x[0])))
    watch(service, "physical", lambda x: match("decision", dict(effects=x)))

    def price(x):
        match("decision", dict(price=x))

    watch(service.joint.analog_memory_scalar.Posterior, "price", price)
    watch(service, "assemble", lambda x: match("decision", dict(order=x[1])))
    output = work / "submission.csv"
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
    stamp = digest(output)
    accepted = (
        all(r["accepted"] for fields in valid.values() for r in fields.values())
        and set(valid) == set(paths)
        and "order" in valid["decision"]
        and stamp == EXPECTED
    )
    return dict(
        accepted=accepted,
        verified=valid,
        summary=report,
        sha256=stamp,
        elapsed=perf_counter() - start,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
    )


if __name__ == "__main__":
    target = ROOT / "visible.json"
    code = digest(Path(__file__))
    with usage["Scope"]() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        result = verify(Path(tmp))
        result.update(scope=scope.report(), usage=usage["process"](), code=code, release=RELEASE, price=PRICE)
    with target.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(digest(target), result)
    require(result["accepted"], "changed issue")
