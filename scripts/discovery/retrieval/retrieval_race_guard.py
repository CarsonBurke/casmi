"""Bind the archived native connectivity check to the generated drawing tile as well."""

import hashlib
import io
import json
import os
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

ROOT = Path("data/tmp/discovery_retrieval_race_physical_20261212").resolve()
GEOMETRY = "b8740ab2a3bd9d7fafee5c9fd4f1cfd3def8f3e1e402b89e07b63a86294fa546"
RELEASE = {
    "scalar": "5185362cc5615f459dbaf05c10e921d1d27dd44a591d2e0ab5f52440b025daf3",
    "duplex": "2f677f5ed4ea36dccaa39d3c9f1f9b54289c16fef2ef1faf428c0d012ee23042",
}
PREFIX = "scripts/discovery/"
TILE = PREFIX + "observed_two_portable.py"
GUARD = PREFIX + "observed_native_inventory.py"
RUNTIME = PREFIX + "observed_writer_runtime.py"
NATIVE = PREFIX + "observed_geometry_paths.py"
OLD = b"    first, _ = bridge.graph._part(rows, np.full(n, -1, np.int32), cols, None, False)"
NEW = (
    b"    from scripts.discovery.observed_native_inventory import inventory\n"
    b"    first, cols, _, _ = inventory(cols, np.full(n, -1, np.int32), None)"
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path, pin):
    raw = path.read_bytes()
    require(sha(raw) == pin, "changed " + str(path))
    return raw


def bind(source):
    """Produce a new deterministic archive only when the original guard and tile agree."""
    output = io.BytesIO()
    with ZipFile(io.BytesIO(source)) as src, ZipFile(output, "w") as dst:
        require(
            sha(src.read(GUARD)) == "ed28f51be06349d3a6f0edb2d0998d5fa35fdf2c480fb87d2af8c0e2d128e76e"
            and NEW in src.read(NATIVE)
            and RUNTIME in src.namelist()
            and src.read(TILE).count(OLD) == 1,
            "wrong reader archive",
        )
        for name in sorted(src.namelist()):
            raw = src.read(name)
            if name == TILE:
                raw = raw.replace(OLD, NEW)
                compile(raw, TILE, "exec")
            dst.writestr(ZipInfo(name), raw, compress_type=ZIP_DEFLATED)
    return output.getvalue()


def compare(a, b):
    require(np.array_equal(a[1], b[1]), "different local sites")
    for i, fields in (
        (2, "cut_off cuts mask whole"),
        (3, "ring ring_off group exposure"),
        (-1, "offset pairs words span degree"),
    ):
        for key in fields.split():
            require(np.array_equal(getattr(a[i], key), getattr(b[i], key)), "changed " + key)


def exercise(kind, work):
    require(
        sys.flags.isolated and not {"scripts", "casmi"} & sys.modules.keys(), "isolated invocation required"
    )
    root = ROOT.parent / f"discovery_observed_{kind}_20261212" / "release"
    release = json.loads(read(root / "release.json", RELEASE[kind]))
    manifest = json.loads(read(root / "reader/manifest.json", release["manifest"]))
    source = read(root / "reader/serve.zip", manifest["pins"]["source"])
    proof = json.loads(read(ROOT / "prospective/writer_geometry.json", GEOMETRY))
    fixture = read(ROOT / "prospective/counterexample.npz", proof["fixture"])
    with np.load(io.BytesIO(fixture), allow_pickle=False) as f:
        cols = {k: np.ascontiguousarray(f[k]) for k in f.files}
    for x in cols.values():
        x.flags.writeable = False
    report = dict(
        source=sha(source), release=RELEASE[kind], manifest=release["manifest"], fixture=proof["fixture"]
    )
    with ZipFile(io.BytesIO(source)) as src:
        require(
            NEW in src.read(NATIVE) and (RUNTIME in src.namelist()) == (kind == "duplex"), "path mismatch"
        )
        if kind == "duplex":
            require(b"scalar.physical.prepare(block.columns" in src.read(RUNTIME), "changed writer")
            patched = bind(source)
            report.update(patched=sha(patched))
            with ZipFile(io.BytesIO(patched)) as out:
                require([p for p in src.namelist() if src.read(p) != out.read(p)] == [TILE], "unrelated edit")
                (work / "guarded.py").write_bytes(out.read(TILE))
        src.extractall(work)
    os.environ.update(NUMBA_CACHE_DIR=str(work / "compiled"), CASMI_CACHE_ROOT=str(work / "empty"))
    sys.path.insert(0, str(work))
    os.chdir(work)
    from scripts.discovery import observed_geometry_novel as novel
    from scripts.discovery import observed_geometry_paths as native
    from scripts.discovery import observed_native_inventory as guard

    require(
        all(Path(m.__file__).is_relative_to(work) for m in (native, guard, novel, novel.physical)),
        "non-archive dependency",
    )
    span = slice(0, len(cols["status"]))
    active = np.full(span.stop, -1, np.int32)
    _, corrected, _, witnesses = guard.inventory(cols, active, None)
    require(witnesses[:, 1:].tolist() == [row[1:] for row in proof["witnesses"]], "different native repairs")
    reference = native._tile(span, corrected)
    actual = native._tile(span, cols)
    compare(reference, actual)
    report.update(witnesses=witnesses.tolist(), bridges=len(actual[2].cuts), rings=len(actual[3].ring))
    if kind == "duplex":
        import guarded

        try:
            novel.physical._tile(span, cols)
        except ValueError as exc:
            require(str(exc) == "K1 membership and physical endpoints disagree", "other failure")
            report["writer_error"] = str(exc)
        else:
            raise ValueError("unexpected original pass")
        for case in (cols, corrected):
            out = guarded._tile(span, case)
            compare(reference, (*out, novel.geometry.topology(corrected, out[2], out[3])))
        invalid = dict(cols, status=np.ones(span.stop, np.uint8))
        try:
            guarded._tile(span, invalid)
        except ValueError as exc:
            report["unrelated_error"] = str(exc)
        else:
            raise ValueError("unavailable graph accepted")
    return report


if __name__ == "__main__":
    usage = runpy.run_path("src/casmi/core/usage.py")
    kind = sys.argv[1]
    source = sha(Path(__file__).read_bytes())
    with TemporaryDirectory(dir=ROOT) as tmp, usage["Scope"]() as scope:
        result = exercise(kind, Path(tmp))
        result.update(program=source, scope=scope.report(), process=usage["process"]())
    marker = ROOT / (kind + "_guard.json")
    with marker.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(sha(marker.read_bytes()), result)
