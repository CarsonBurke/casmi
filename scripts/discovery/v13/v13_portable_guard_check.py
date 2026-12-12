"""Qualify the guarded stage using the same archived v13 issuance as 41726."""

import io
import json
import os
import runpy
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

PARENT = Path(__file__).with_name("v13_portable_ion_rehearse.py")
ROOT = Path("data/tmp/discovery_v13_portable_ion_20261212/guarded").resolve()
PIN = "a8b6f1600f3318cff4acde01aec33b86eae8b7937cae6db45b0599258b21a44f"
SUBMISSION = "657769334ee23ef06572e13633a32c9302ebb0975f86288f50315106635cb412"
parent = runpy.run_path(str(PARENT))
digest = parent["digest"]
require = parent["require"]
verify = parent["verify"]
require(digest(PARENT) == "4e76c7802759eea12795119f3e1140f5615c7b8f1d52bf570a4f47b1a4dc428c", "parent")


def integration(work):
    # Use exactly the previous merger and archive assertions, feeding the same path as main().
    run = parent["run"]
    run.__globals__.update(ROOT=ROOT, PIN=PIN)
    original = verify["code"]

    def code(path, pin):
        module = original(path, pin)
        if path.name == "v13_discovery.py":
            localize = module.localize

            def start(folder, *args):
                module.TREE = folder
                raw = Path(os.environ["CASMI_DISCOVERY_TEST"])
                hardened = module.harden(raw, work / "hardened/test.parquet")
                os.environ["CASMI_DISCOVERY_TEST"] = str(hardened.resolve())
                localize(folder, *args)

            module.localize = start
        return module

    verify["code"] = code
    capture = io.StringIO()
    try:
        with redirect_stdout(capture):
            report = run(work)
    finally:
        print(capture.getvalue(), flush=True)
    (audit,) = [
        json.loads(s.removeprefix("Ion result "))
        for s in capture.getvalue().splitlines()
        if s.startswith("Ion result ")
    ]
    require(audit["applied"] == 8 and audit["abstained"] == 0, "incomplete comparison")
    require(report["submission"] == SUBMISSION, "different CSV")
    return dict(report, audit=audit)


def fixtures(work):
    """Test actual embedded modules, harden(), same query lookup and split alignment."""
    import numpy as np
    import polars as pl

    require(digest(ROOT / "release.json") == PIN, "release")
    spec = json.loads((ROOT / "release.json").read_bytes())
    kernel = verify["code"](ROOT / "kernel/v13_discovery.py", spec["files"]["v13_discovery.py"])
    kernel.TREE = verify["BUNDLE"]
    sys.path.insert(0, str(kernel.TREE / "src"))
    import casmi

    path = work / "models" / spec["mount"]
    path.parent.mkdir(parents=True)
    path.symlink_to(ROOT / "model")
    os.environ["CASMI_CACHE_ROOT"] = str(Path("data/cache").resolve())
    casmi.__path__.append(str(work))
    mod = work / "discovery_ion.py"
    mod.write_bytes(kernel.MODULES["ion"])
    provider = verify["code"](mod, spec["modules"]["ion"])
    runtime, _ = provider.install(work)
    from casmi.discovery_triad import geometry, guard

    raw, query = work / "test.parquet", work / "queries.parquet"
    qids = np.arange(4)
    pl.DataFrame({"molecule_id": ["23", "42", "77", "3"]}).write_parquet(query)
    frame = pl.DataFrame(
        dict(
            molecule_id=[42, 3, 23, 42, 77],
            adduct=["[M+H]+"] * 5,
            precursor_mz=["300.0"] * 5,
            ms2_mzs=[[v] for v in (51, 52, 53, 54, 55)],
            ms2_normalized_intensities=[[v] for v in (1, 1, 1, 0.9, 0.0)],
        ),
        strict=False,
    )
    for i, table in enumerate((frame, frame.with_columns(collision_energy_ev=pl.lit(23)))):
        table.write_parquet(raw)
        typed = kernel.harden(raw, work / f"hardened{i}.parquet")
        keep, m = runtime.measurements(typed, query, qids)
        np.testing.assert_array_equal(keep, [0, 1, 3])
        np.testing.assert_array_equal(m.mz, [53, 51, 54, 52])
        assert np.isnan(m.ce).all() if i == 0 else (m.ce[:, 0] == 23).all()
        tail = guard.subset(m, 1, 3)
        np.testing.assert_array_equal(tail.owners, [1, 3])
        np.testing.assert_array_equal(tail.owner_offsets, [0, 2, 3])
        np.testing.assert_array_equal(tail.scan, [0, 1, 2])
        np.testing.assert_array_equal(tail.peak_off, [0, 1, 2, 3])
        np.testing.assert_array_equal(tail.mz, [51, 54, 52])
    from collections import Counter

    audit = Counter()

    def build(lo, hi):
        assert hi - lo <= 32
        if hi - lo > 4 or lo <= 37 < hi:
            raise guard.PathBudgetExceeded
        if lo <= 7 < hi:
            raise ValueError("unsupported geometry")
        return list(range(lo, hi))

    parts = [v for _, _, block in guard.chunks(83, build, audit) for v in block]
    assert parts == [i for i in range(83) if i not in (7, 37)]
    assert audit["path_limit"] == audit["geometry"] == 1
    z = np.ones((2, 4, 15))
    z[1, 2, 11] = np.nan
    z[0, 3, 3] = np.inf
    out = guard.accept(np.zeros_like(z), z, np.array([1, 0, 1, 1], bool), audit)
    assert out[:, 0].all() and not out[:, 1:].any() and audit["nonfinite"] == 2
    guard.MAX_PATHS = 0
    try:
        geometry.build(["CC(C)(C)C"], np.zeros((1, 15), np.int64), device="cpu")
    except guard.PathBudgetExceeded:
        audit["checked_preallocation"] = 1
    else:
        raise ValueError("no census guard")
    return dict(audit)


if __name__ == "__main__":
    require(sys.flags.isolated and "casmi" not in sys.modules, "use python -I")
    mode = {"fixtures": fixtures, "integration": integration}[sys.argv[1]]
    usage = runpy.run_path("src/casmi/core/usage.py")
    with TemporaryDirectory(dir=ROOT) as tmp, usage["Scope"]() as scope:
        result = mode(Path(tmp))
    result.update(pin=PIN, code=digest(Path(__file__)), scope=scope.report(), process=usage["process"]())
    path = ROOT / (sys.argv[1] + ".json")
    with path.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(digest(path), result)
