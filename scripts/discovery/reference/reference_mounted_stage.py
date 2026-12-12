"""Stage an ordinal lookup and any independently public acquisitions outside competition train."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import polars as pl

from casmi import disk, usage
from scripts.discovery import reference_mounted as program
from scripts.discovery import reference_production as public
from scripts.discovery.refit_model_data import digest, require

ROOT = Path("data/tmp/discovery_reference_mounted_20261212")
FULL = public.ROOT / "portable"
PIN = "62703aa72e33650068ccef2af7841e7ee471e89569471625e24ba04b86eb3f6e"


def data(profile):
    sys.path.insert(0, str(FULL.absolute()))
    import measured

    require(Path(measured.__file__).parent.resolve() == (FULL / "measured").resolve(), "package mismatch")
    index = measured.load(FULL, PIN).index
    path = public.LIB / "meta.parquet"
    require(digest(path) == public.PINS[path], "changed ordinal lookup")
    train = index.provenance < public.base.ROW
    origin = np.full(len(train), -1, np.int32)
    ordinal = pl.read_parquet(path, columns=["spec_id"])["spec_id"].head(public.base.ROW).to_numpy()
    origin[train] = ordinal[index.provenance[train]]
    require(
        (origin[train] >= 0).all() and len(np.unique(origin[train])) == 1507208 == train.sum(),
        "wrong raw rows",
    )
    ext = np.flatnonzero(~train)
    selected = np.arange(0, len(train), 64) if profile else np.arange(len(train))
    ext_off, ext_mz, ext_power = measured.runtime.packed(index, ext)
    checks = np.zeros(len(train), "V16")
    start = perf_counter()
    if profile:
        checks[selected] = program.signatures(*measured.runtime.packed(index, selected))
    else:
        checks[:] = program.signatures(index.off, index.mz, index.power)
    sidecar = SimpleNamespace(ordinal=origin, off=ext_off, mz=ext_mz, power=ext_power, digest=checks)
    print(
        "signatures",
        len(selected),
        perf_counter() - start,
        sidecar.mz.size,
        usage.process(),
        flush=True,
    )
    if profile:
        start = perf_counter()
        resolved = program.hydrate(index, selected, sidecar, public.RAW, measured.runtime.corpus.clean_peaks)
        print("profile", len(resolved.mz), perf_counter() - start, usage.process(), flush=True)
    return sidecar


def stage(work, sidecar):
    doc = json.loads((FULL / "reference.json").read_bytes())
    require(digest(FULL / "reference.json") == PIN, "changed reference")
    folder = work / "measured"
    folder.mkdir()
    for source in doc["module"]:
        if source != "__init__.py":
            disk.clone(FULL / "measured" / source, folder / source)
    (folder / "__init__.py").write_bytes(Path(program.__file__).read_bytes())
    disk.clone(FULL / "law.npz", work / "law.npz")
    disk.clone(FULL / "index" / "records.npz", work / "records.npz")
    np.savez(work / "sidecar.npz", **vars(sidecar))
    info = {str(p.relative_to(work)): digest(p) for p in work.rglob("*") if p.is_file()}
    manifest = work / "mounted.json"
    manifest.write_text(
        json.dumps(dict(schema=program.SCHEMA, release=PIN, files=info), sort_keys=True, indent=2)
    )
    return dict(
        pin=digest(manifest),
        measurements=PIN,
        stage=digest(__file__),
        code=digest(program.__file__),
        bytes=sum(p.stat().st_size for p in work.rglob("*") if p.is_file()),
        allow_evaluation=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["profile", "stage"])
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    with usage.Scope() as scope:
        sidecar = data(args.mode == "profile")
        if args.mode == "stage":
            require(not (ROOT / "portable").exists(), "duplicate program")
            with TemporaryDirectory(dir=ROOT) as tmp:
                work = Path(tmp)
                report = stage(work, sidecar)
                work.rename(ROOT / "portable")
    if args.mode == "stage":
        report.update(scope=scope.report(), process=usage.process())
        with (ROOT / "receipt.json").open("x") as f:
            json.dump(report, f, indent=2)
        print(report)
    else:
        print(scope.report(), usage.process())
