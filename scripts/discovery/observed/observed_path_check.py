"""Mount rehearsal. Run outside the repository import path in an isolated Kaggle interpreter."""

import hashlib
import io
import json
import os
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import ModuleType, SimpleNamespace

PARENT = Path("data/tmp/discovery_observed_physical_20261212").resolve()
ROOT = PARENT / "path"
RAW = Path("data/raw/competition").resolve()
KERNEL = PARENT / "environment/delivery/kernel/observed_physical_kaggle.py"
PIN = "afe4a4a11ac7071f52fa35215337495873e71b3fe87c4690d9a93a6a42e1276b"
PROFILE = "5492b1bc8f6599b80faad23e1023bb6b8ded177739bf50f7f873709e39bde8d0"
SECONDARY = "4c1a3f13f3a6bd0fb205048522dfe47240c48fe93c146641b7ed8a0e3bdbcaa9"
AUTHORITY = "e71a904497000f597b92c6d3529de69653b43e11b6337daa68e9efc56d739cf3"
READER = {"manifest.json", "serve.zip", "run.py", "products.npy", "independent.pt"}
PROOF = "61b688151c365b4a18108133983f1ca7dec3e046359416997534ccafb6fe58f4"


def checked(path, digest):
    body = path.read_bytes()
    if hashlib.sha256(body).hexdigest() != digest:
        raise ValueError("changed artifact " + path.name)
    return body


def render():
    doc = json.loads(checked(KERNEL.parent.parent / "local-proof.json", PROOF))
    src = checked(KERNEL, doc["entry"]).decode()
    for old, new in ((doc["manifest"], PIN), ('"environment"', '"independent"')):
        if src.count(old) != 1:
            raise ValueError("changed kernel")
        src = src.replace(old, new)
    return src.encode()


def mount(work):
    kernel = ModuleType("launch")
    exec(compile(render(), "launch.py", "exec"), vars(kernel))
    mount = work / "input"
    base = mount / "datasets/owner/catalogue"
    reader = mount / "datasets/owner/reader"
    base.mkdir(parents=True)
    reader.mkdir(parents=True)
    (mount / kernel.COMPETITION).symlink_to(RAW)
    for path in (PARENT / "environment/bundle").iterdir():
        if path.name not in READER | {"environment.pt"}:
            (base / path.name).symlink_to(path)
    for name in READER:
        (reader / ("serve.bin" if name == "serve.zip" else name)).symlink_to(ROOT / "bundle" / name)
    bulk, patch, doc, test = kernel.paths(mount)
    launcher = kernel.assemble(bulk, patch, doc, work / "mounted")
    cmd = kernel.command(launcher, test, work / "submission.csv")
    if (
        test.resolve() != RAW / "test.parquet"
        or cmd[cmd.index("--arm") + 1] != "independent"
        or cmd[cmd.index("--pin") + 1] != PIN
    ):
        raise ValueError("incorrect mounted inputs")
    return launcher.parent


def check(root, work):
    begin = perf_counter()
    os.chdir(work)
    pins = runpy.run_path(str(root / "run.py"))["install"](root, PIN, work)
    import numpy as np
    import torch

    from casmi.inverse import cleavage_pack, cleavage_two_pack, path_reader
    from scripts.discovery import observed_path_runtime as runtime
    from scripts.discovery import observed_physical_runtime as program
    from scripts.discovery.observed_bundle import require

    print("cold", perf_counter() - begin, torch.__version__, np.__version__, flush=True)

    def arrays(path, digest):
        with np.load(io.BytesIO(checked(path, digest)), allow_pickle=False) as f:
            return {k: f[k] for k in f.files}

    ref = PARENT / "reference"
    doc = json.loads(checked(ref / "receipt.json", PROFILE))
    first = arrays(ref / "profile.npz", doc["profile"])
    draws = arrays(ref / "drawing.npz", doc["inputs"]["sha256"])
    second = arrays(ROOT / "secondary.npz", json.loads(checked(ROOT / "secondary.json", SECONDARY))["sha256"])
    names = ("owner", "position", "index", "values", "hits", "hit_off", "channel", "heavy", "isotope")
    if "--reader-only" in sys.argv:
        source = SimpleNamespace(index=first["raw"], values=first["ions"], **draws)
        v = program.observed_bridge_channel.Conditional(source=source, **{k: first[k] for k in names})
        two = SimpleNamespace(**second)
    else:
        _, bank = program.measurements(root, pins, RAW / "test.parquet")
        print("observations", perf_counter() - begin, len(bank.ids), flush=True)
        require(
            np.array_equal(first["ions"], bank.search.ions.values) and np.array_equal(first["ids"], bank.ids),
            "changed queries",
        )
        start = perf_counter()
        v, two = program.physical(root, pins, draws["sid"][first["raw"]], bank.search.ions.values)
        print("geometry", perf_counter() - start, len(v.hits), len(two.hits), flush=True)
        for key, x in [*draws.items(), *((k, first[k]) for k in names)]:
            require(np.array_equal(getattr(v, key), x), "changed primary " + key)
        for key, x in second.items():
            require(np.array_equal(getattr(two, key), x), "changed secondary " + key)
    require(np.array_equal(v.restore(v.index), first["raw"]), "crossed owners")
    model = path_reader.Reader("independent")
    model.load_state_dict(program.weight(root, pins, "independent"))
    u = cleavage_pack.Store(v, v.sites, "cpu")
    w = cleavage_two_pack.Store(u, v, two, v.sites)
    ids = np.array([(u.cost + w.cost).sum(1).argmax()], np.int32)
    c, h = map(int, u.cost[ids[0]])
    r, e = map(int, w.cost[ids[0]])
    a = u.batch(torch.from_numpy(ids), c, h)
    b = w.batch(torch.from_numpy(ids), c, r, e)
    with torch.no_grad():
        args = runtime.arguments(
            a,
            b,
            torch.as_tensor(v.values[ids]),
            torch.as_tensor(v.sites),
            torch.as_tensor(v.index[ids]),
            u.width,
            False,
        )
        out = program._portable(model.eval())(*args)
    require(torch.isfinite(out).all(), "invalid reference response")
    print("fallback", out.shape, perf_counter() - begin, flush=True)


if __name__ == "__main__":
    usage = runpy.run_path("src/casmi/core/usage.py")
    with usage["Scope"]() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        work = Path(tmp)
        check(mount(work), work)
    print(usage["process"](), scope.report())
