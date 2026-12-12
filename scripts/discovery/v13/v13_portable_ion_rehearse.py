"""Run the actual staged launcher hook on signed archived live8 native engine outputs."""

import json
import os
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

verify = runpy.run_path(str(Path(__file__).with_name("v13_portable_verify.py")))
ROOT = Path("data/tmp/discovery_v13_portable_ion_20261212/offline").resolve()
PIN = "54f8622d2fd1588196185a16e4c8b0dc5185eb51da58b211d87bbd8060040be5"
digest = verify["digest"]
require = verify["require"]


def run(work):
    require(sys.flags.isolated and "casmi" not in sys.modules, "use python -I")
    require(digest(ROOT / "release.json") == PIN, "different release")
    doc = json.loads((ROOT / "release.json").read_text())
    kernel = verify["code"](ROOT / "kernel/v13_discovery.py", doc["files"]["v13_discovery.py"])
    live, dry, test = (verify[key] for key in ("LIVE", "DRY", "TEST"))
    for path, pin in verify["EXPECTED"].items():
        require(digest(path) == pin, str(path))
    raw = Path("data/tmp/lead/h1e2e/mount/test.parquet").resolve()
    require(digest(raw) == "0614e9997c01f7d35ccda995f8255b550316bb983291460d2942da957747956b", "raw")
    path = work / "models" / doc["mount"]
    path.parent.mkdir(parents=True)
    path.symlink_to(ROOT / "model")
    folder = work / "package"
    runpy.run_path("src/casmi/core/disk.py")["clone"](verify["BUNDLE"], folder, keep_times=True)
    os.environ.update(
        CASMI_SRC=str(folder / "src"),
        CASMI_CACHE_ROOT=str(Path("data/cache").resolve()),
        CASMI_DISCOVERY_TEST=str(raw),
        CASMI_DISCOVERY_INPUT=str(work),
        CASMI_DISCOVERY_VISIBLE="1",
    )
    sys.path.insert(0, os.environ["CASMI_SRC"])
    kernel.localize(
        folder, kernel.SERVE_PIN, kernel.BRIDGE_SOURCE, kernel.PROVIDER, kernel.CAPTURE, kernel.MODULES
    )
    after = verify["code"](folder / kernel.SERVE, doc["stage"])
    import numpy as np
    import polars as pl

    from casmi import submit

    require(Path(submit.__file__).is_relative_to(folder), "shadowed import")
    base = pl.read_parquet(live / "out/answers.parquet")
    top = pl.read_parquet(live / "out/top25.parquet")
    out = work / "output"
    result = after.run_v8_on_v7fix(
        slots_path=live / "sub_slot_fill.parquet",
        ranked_path=dry / "writer_work/ranked.parquet",
        bundle_json=folder / "model_bundle.json",
        out_dir=out,
        slot_fill_weights_path=folder / "slot_fill.json",
        extra_plugins=verify["plugins"](after),
        workers=2,
        queries_path=test / "queries.parquet",
        query_store_dir=test / "spectra_store",
        sample_path=dry / "sample_submission.csv",
        qids_filter=set(top["qid"]),
    )
    import torch
    from casmi.discovery_triad import runtime

    require(Path(runtime.__file__).is_relative_to(folder), "shadowed reader")
    actual = pl.read_parquet(out / "answers.parquet")
    issued = pl.read_parquet(out / "top25.parquet")
    require(actual.drop("score").equals(base.drop("score")) and actual.height == 4166, "different rows")
    require(issued["qid"].equals(top["qid"]) and top.height == 8, "wrong owners")
    changes = heads = 0
    for a, b in zip(top["smiles"].to_list(), issued["smiles"].to_list(), strict=True):
        require(sorted(a[:15]) == sorted(b[:15]) and a[15:] == b[15:], "prefix escaped")
        changes += sum(x != y for x, y in zip(a, b, strict=True))
        heads += a[0] != b[0]
    scores = actual["score"].to_numpy()
    old = base["score"].to_numpy()
    np.testing.assert_allclose(np.sort(scores), np.sort(old), rtol=0, atol=1e-12)
    require(changes == np.count_nonzero(np.abs(scores - old) > 1e-12) == 10, "different policy")
    return dict(
        rows=actual.height,
        changes=changes,
        heads=heads,
        seconds=result["wall_s"],
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        submission=digest(out / "submission.csv"),
    )


if __name__ == "__main__":
    usage = runpy.run_path("src/casmi/core/usage.py")
    with TemporaryDirectory(dir=ROOT) as tmp, usage["Scope"]() as scope:
        report = run(Path(tmp))
    report.update(pin=PIN, code=digest(Path(__file__)), scope=scope.report(), process=usage["process"]())
    target = ROOT / "integration.json"
    with target.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(digest(target), report)
