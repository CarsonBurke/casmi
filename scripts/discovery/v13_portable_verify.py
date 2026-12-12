"""Replay the signed parent and staged full launcher from the same seven archived FP16 reads."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType

ROOT = Path("data/tmp/discovery_v13_portable_20261212").resolve()
RELEASE = ROOT / "baseline"
SEAL = "329ee45b845af83d7cc03591dc267c30ebfc6517688fa37a40c0a82eed09fc63"
BUNDLE = Path("data/kaggle/casmi-v13-v8contract").resolve()
LIVE = Path("data/tmp/v13_v8contract_ship_20261205/h1_8q_2shard/v8_work").resolve()
DRY = Path("data/tmp/v8_release_20261129/dryrun_h1").resolve()
TEST = Path("data/tmp/lead/h1e2e/run/tree/data/test").resolve()
EXPECTED = {
    LIVE / "sub_slot_fill.parquet": "850ad55c812eeca3b63448c940a0d41e8373b3dc2c24c0881f12d0022bbb0d70",
    LIVE / "out/answers.parquet": "431ccbc99fa912808559e0afb533ad97f72436d85288a92e76a9b4abaf3067de",
    LIVE / "out/top25.parquet": "b116c3e35590bc0c5a11267a60372cbf7f385ae7a495fdd80bfd28735bac361a",
    LIVE / "out/submission.csv": "c23ac768e0426e70db477bc44da469361fff7c1596b005177c3fa43b09755ca3",
    DRY / "writer_work/ranked.parquet": "e2895275a61da1c83c186e791faf4fe84a717b3867947e7da04ea11afcd3e2b6",
    DRY / "sample_submission.csv": "34047779337882dd5a1dcca7ed2dce0d67f146644792151542cf9139647effd0",
    TEST / "queries.parquet": "6512693c38417cb3e590fe95f306ffe808530b2240adfa42e26b6a1c5f8321f4",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def code(path, pin):
    require(digest(path) == pin, str(path))
    m = ModuleType(path.stem)
    m.__file__ = str(path)
    exec(compile(path.read_bytes(), str(path), "exec"), vars(m))
    return m


def plugins(module):
    # Use the exact merger table from the release, including archived column names.
    script = ast.parse(Path(module.__file__).read_bytes())
    (table,) = [
        ast.literal_eval(n.iter)
        for n in ast.walk(script)
        if isinstance(n, ast.For) and ast.unparse(n.target) == "(fname, cname, colmap)"
    ]
    (pins,) = [
        ast.literal_eval(n.value)
        for n in ast.parse(Path("scripts/discovery/release_features_inputs.py").read_bytes()).body
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "SHARDS"
    ]
    entries = []
    for filename, name, cols in table:
        key = Path(filename).stem
        if key not in pins:
            continue
        paths = tuple(LIVE / f"out/shard_{i}/live_scores" / filename for i in range(2))
        require(tuple(map(digest, paths)) == pins[key], key)
        schema = module.pl.read_parquet_schema(paths[0])
        entries.append(module.EnginePlugin(name, paths, {k: v for k, v in cols.items() if k in schema}))
    require(len(entries) == 7, "missing engines")
    return entries


def compare(work):
    require(sys.flags.isolated and "casmi" not in sys.modules, "expected isolated interpreter")
    require(digest(RELEASE / "release.json") == SEAL, "changed release")
    doc = json.loads((RELEASE / "release.json").read_text())
    kernel = code(RELEASE / "kernel/v13_discovery.py", doc["files"]["v13_discovery.py"])
    for path, pin in EXPECTED.items():
        require(digest(path) == pin, str(path))
    folder = work / "package"
    runpy.run_path("src/casmi/disk.py")["clone"](BUNDLE, folder, keep_times=True)
    os.environ.update(
        CASMI_SRC=str(folder / "src"),
        CASMI_CACHE_ROOT=str(Path("data/cache").resolve()),
        CASMI_DISCOVERY_TEST=str(TEST / "queries.parquet"),
        CASMI_DISCOVERY_INPUT=str(work),
    )
    sys.path.insert(0, os.environ["CASMI_SRC"])
    before = code(folder / kernel.SERVE, kernel.PINS[kernel.SERVE])
    kernel.localize(folder, kernel.SERVE_PIN, kernel.BRIDGE_SOURCE, kernel.PROVIDER)
    after = code(folder / kernel.SERVE, doc["stage"])
    import numpy as np
    import polars as pl

    from casmi import submit
    from casmi.v8_unify import decision, replay

    require(all(Path(m.__file__).is_relative_to(folder) for m in (submit, decision, replay)), "shadow import")
    entries = plugins(after)
    old = pl.read_parquet(LIVE / "out/answers.parquet")
    top = pl.read_parquet(LIVE / "out/top25.parquet")
    require(old.height == 4166 and top.height == 8, "wrong archive")
    report = {}
    previous = None
    for mode, module in [("parent", before), ("hook", after)]:
        out = work / mode
        result = module.run_v8_on_v7fix(
            slots_path=LIVE / "sub_slot_fill.parquet",
            ranked_path=DRY / "writer_work/ranked.parquet",
            bundle_json=folder / "model_bundle.json",
            out_dir=out,
            slot_fill_weights_path=folder / "slot_fill.json",
            extra_plugins=entries,
            workers=2,
            queries_path=TEST / "queries.parquet",
            query_store_dir=TEST / "spectra_store",
            sample_path=DRY / "sample_submission.csv",
            qids_filter=set(top["qid"]),
        )
        actual = pl.read_parquet(out / "answers.parquet")
        issued = pl.read_parquet(out / "top25.parquet")
        require(actual.drop("score").equals(old.drop("score")) and issued.equals(top), "changed literal rows")
        if previous is not None:
            require(actual.equals(previous), "different scores between parent and bridge")
        previous = actual
        difference = np.abs(actual["score"].to_numpy() - old["score"].to_numpy())
        maximum = float(difference.max())
        require(maximum <= 1e-12, "archived scores changed")

        def order(frame):
            return frame.with_row_index().sort(["qid", "score", "ik14"], descending=[False, True, False])[
                "index"
            ]

        require(order(old).equals(order(actual)), "order changed")
        stamp = digest(out / "submission.csv")
        require(stamp == EXPECTED[LIVE / "out/submission.csv"], "changed CSV")
        report[mode] = dict(
            maximum=maximum,
            different=int(np.count_nonzero(difference)),
            rows=actual.height,
            positions=sum(map(len, issued["smiles"])),
            sha256=stamp,
            seconds=result["wall_s"],
        )
    return report


if __name__ == "__main__":
    usage = runpy.run_path("src/casmi/usage.py")
    with TemporaryDirectory(dir=ROOT) as tmp, usage["Scope"]() as scope:
        result = compare(Path(tmp))
    result.update(code=digest(Path(__file__)), seal=SEAL, scope=scope.report(), usage=usage["process"]())
    target = RELEASE / "parity.json"
    with target.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(digest(target), result)
