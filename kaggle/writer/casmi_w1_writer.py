"""Kaggle submission kernel: the frozen W1 release with a writer's stage between its ranking and its answers.

Three private datasets are attached: W1's assets (`casmi-assets.json`) and overlay (`casmi-overlay.json`), which are
the datasets its scored submission ran from, and a writer release (`casmi-writer.json`; `kaggle/build_assets.py
--writer`): a checkpoint, the source that reads it and the stage's arguments. W1's pipeline is laid out and run
exactly as its own kernel did, through the writer release's `w1.py`, which takes the answers from what
`casmi.aligned.serve` makes of the ranking: its stage-2 shortlist reordered within formula by the writer's
likelihood, or under a writing policy the writer's own structures (alone, or placed in that ranking). A different
checkpoint or policy is a different writer release attached to this kernel (`dataset_sources`), nothing else.

Every run is the whole pipeline, on whatever test set is attached: a commit run answers the visible placeholder
(400 molecules) and is the release's rehearsal on the competition's hardware; it also leaves W1's own answers and the
stage's report in the output (`writer/`). The scoring rerun leaves submission.csv alone.

A writer release whose header sets `commit_queries` (`build_assets.py --commit-queries N`) shortens the commit run: when
the attached test set is the visible placeholder it pins by digest, only its first N molecules (by molecule_id) are
answered and the rest get the fallback, so a seam variant reaches the scoring rerun hours sooner. Any other test set,
and every scoring rerun, is answered whole.

A probe dataset (`casmi-probe.json`: `{"probe": NAME}`; `kaggle/build_assets.py --probe-release`) makes the run a
leaderboard probe: its answers are cut as `w1.py --probe NAME` describes, on the commit run and the scoring rerun alike.
A token probe dataset (`casmi-token-probe.json`: `{"inverse_domain": D}`; `kaggle/build_assets.py --token-probe`)
beside an unchanged release makes the run rank each query's database candidates by the inverse model alone
(`casmi.submit --mode inverse`, no ranker or writer stage), reading every test spectrum under domain D's token. Two
such runs differing only in D are a paired read of the token on the hidden set. With `"stack": "full"` (and
`"omni_domain"`) the run is the release's whole stack instead, with only the inverse and omni reading every test
spectrum under their domains (`casmi.submit.INVERSE_DOMAIN`, `OMNI_DOMAIN`): paired with the release itself, a read of
the domain route on the hidden set.

A fourth dataset marked `casmi-ranked.json` (a served ranking of the visible test, `ranked.parquet`) makes the run a
check of the writer stage alone: the stage's output and report are left in `writer/` and no submission is written,
so such a version cannot be submitted.

A runtime dataset (`casmi-torch.json`; `kaggle/build_assets.py --runtime`) holds the torch the project locks and its
CUDA libraries as wheels, and is required: they are installed over the image's torch (2.10, whose Inductor fails
omni's compiled edge count), so the release serves under the torch dev measured, which is logged.

The run fails if anything does: there is no fallback file, whose score would read as the method's.

CASMI_INPUT / CASMI_WORK / CASMI_TREE override the roots for local runs, and CASMI_WORKERS the worker count (Kaggle's
4 CPUs give 4).
An optional casmi-writer-compiler.json dataset restores a matching archive.
A writer-only check exports one if its casmi-ranked.json sets export_writer_compiler.
"""

import glob
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

INPUT = Path(os.environ.get("CASMI_INPUT", "/kaggle/input"))
WORK = Path(os.environ.get("CASMI_WORK", "/kaggle/working"))  # notebook output
TREE = Path(os.environ.get("CASMI_TREE", "/tmp/casmi"))  # code and intermediate data
RERUN = "KAGGLE_IS_COMPETITION_RERUN"
START = time.monotonic()
CATALOGUE_MANIFEST = "casmi-inverse-catalogue.json"
QUALIFICATION = "casmi-t4-qualification.json"  # gpufast's T4 serving qualification manifest, beside its runner
LIMIT_S = 9 * 3600  # Kaggle's run limit
QUALIFICATION_MARGIN_S = 30 * 60  # left between the qualification's deadline and the limit
ENTROPY_REFERENCE = Path("data/analog_reference")
RUNTIME = "casmi-torch.json"  # the torch runtime dataset (kaggle/build_assets.py --runtime)
TOKEN_PROBE = "casmi-token-probe.json"  # a token probe's switch (kaggle/build_assets.py --token-probe)
# Run in a fresh interpreter after the runtime's install: what it serves under, against what the runtime pins.
RUNTIME_REPORT = r"""
import ctypes, importlib.metadata, json, sys, time


def driver_version():  # the CUDA version the driver supports, by the driver API's own call (13000 for 13.0)
    version = ctypes.c_int()
    return version.value if ctypes.CDLL("libcuda.so.1").cuDriverGetVersion(ctypes.byref(version)) == 0 else None


start = time.monotonic()
import torch
seconds = time.monotonic() - start
devices = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
print(json.dumps({
    "packages": {name: importlib.metadata.version(name) for name in json.loads(sys.argv[1])},
    "torch": torch.__version__, "torch_file": torch.__file__,
    "import_s": round(seconds, 2), "cuda": torch.version.cuda, "arch": torch.cuda.get_arch_list(),
    "driver": driver_version() if devices else None,
    "devices": [{"name": d.name, "capability": [d.major, d.minor]} for d in devices]}))
"""


def find(name: str, required: bool = True) -> Path | None:
    """By name anywhere under the input root: mount paths differ between competition and dataset versions."""
    hits = sorted(glob.glob(f"{INPUT}/**/{name}", recursive=True))
    if len(hits) > 1:
        raise ValueError(f"multiple {name} files under {INPUT}: {hits}")
    if required and not hits:
        raise FileNotFoundError(f"{name} not found under {INPUT}")
    return Path(hits[0]) if hits else None


def verify(root: Path, what: str = "writer release") -> None:
    """A staged bundle's files are the ones staged (`casmi-release.json`: sha256 and size of each)."""
    expected = json.loads((root / "casmi-release.json").read_text())["files"]
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()} - {"casmi-release.json", "dataset-metadata.json"}
    if actual != set(expected):
        raise ValueError(f"{what} mismatch: missing={sorted(set(expected) - actual)}, unexpected={sorted(actual - set(expected))}")
    for name, receipt in expected.items():
        with (root / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != receipt["sha256"]:
                raise ValueError(f"{what}: SHA256 mismatch for {name}")


def stamp(what: str) -> None:
    """A log line: the run's clock and the free disk under the tree, where the stages' intermediates land."""
    root = next((p for p in (TREE, *TREE.parents) if p.exists()), TREE.anchor)
    free = shutil.disk_usage(root).free / 2**30
    print(f"[{time.monotonic() - START:7.0f}s] [{free:6.1f} GiB free] {what}", flush=True)


def commit_subset(header: dict, test: Path, rerun: bool, check: Path | None) -> Path:
    """The test set this run answers: `test`, or for a reduced commit run (`commit_queries`) the pinned visible
    placeholder's first molecules, every spectrum of each, written under the tree."""
    if (spec := header.get("commit_queries")) is None or check is not None:
        return test
    if rerun:
        print("commit_queries: scoring rerun, answering the whole test set", flush=True)
        return test
    with test.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != spec["test_sha256"]:
            print("commit_queries: the test set is not the pinned visible placeholder, answering all of it", flush=True)
            return test
    # After the release's wheels are installed, like everything the pipeline imports.
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    table = pq.read_table(test)
    molecules = sorted(set(table.column("molecule_id").to_pylist()))
    kept = molecules[:spec["molecules"]]
    subset = TREE / "commit/test.parquet"
    subset.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.filter(pc.is_in(table["molecule_id"], value_set=pa.array(kept))), subset)
    print(f"commit_queries: commit run answers {len(kept)} of {len(molecules)} visible molecules; "
          "the rest get the fallback, and the scoring rerun answers the whole test set", flush=True)
    return subset


def inverse_catalogue_env(header: dict, overlay: Path, assets: Path) -> dict[str, str]:
    if (pin := header.get("inverse_catalogue_sha256")) is None:
        return {}
    marker = find(CATALOGUE_MANIFEST)
    raw = marker.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("inverse catalogue manifest does not match the W1 overlay pin")
    db = "data/db/structures.parquet"
    bundle = overlay if (overlay / db).is_file() else assets
    receipt = json.loads((bundle / "casmi-release.json").read_text())["files"][db]
    if json.loads(raw)["catalogue_sha256"] != receipt["sha256"]:
        raise ValueError("inverse catalogue manifest belongs to another W1 database")
    return {"CASMI_INVERSE_CATALOGUE": str(marker.parent), "CASMI_INVERSE_CATALOGUE_SHA256": pin}


def token_env(marker: Path, header: dict) -> tuple[bool, dict[str, str]]:
    """A token probe (`TOKEN_PROBE`: `{"inverse_domain": D, "omni_domain": D2, "stack": "inverse" | "full"}`, omni's
    and the stack optional): whether it runs the whole stack (`"full"`) rather than the inverse alone (the default),
    and the environment under which the served submit.py reads every test spectrum under domain D in the inverse model
    (`casmi.submit.INVERSE_DOMAIN`) and, in a full stack, under D2 in omni (`OMNI_DOMAIN`). Only S2o's submit.py reads
    the switches and has the inverse-only mode, so an overlay without S2o (`stage2_omni` in its header) refuses one."""
    spec = json.loads(marker.read_text())
    if "stage2_omni" not in header:
        raise ValueError("a token probe needs an S2o overlay, whose submit.py reads the inverse domain")
    stack = spec.get("stack", "inverse")
    if stack not in ("inverse", "full") or ("omni_domain" in spec and stack != "full"):
        raise ValueError(f"a token probe's stack is 'inverse' or 'full', and only a full one sets omni's: {spec}")
    env = {"CASMI_INVERSE_DOMAIN": spec["inverse_domain"]}
    if "omni_domain" in spec:
        env["CASMI_OMNI_DOMAIN"] = spec["omni_domain"]
    print(f"token probe ({stack} stack): {json.dumps(env)}", flush=True)
    return stack == "full", env


def install_runtime() -> None:
    """The torch the release serves under: the runtime dataset's (`RUNTIME`), installed over the image's. Its version,
    CUDA, kernels and the devices are logged; the run fails if the runtime is not attached, if an installed package or
    the torch a fresh interpreter imports is not the runtime's pin, or if no device has kernels in this torch."""
    manifest = find(RUNTIME)
    verify(manifest.parent, "torch runtime")
    runtime = json.loads(manifest.read_text())
    pinned = runtime["packages"]
    wheels = [str(manifest.parent / "wheels" / name) for name in runtime["wheels"]]
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", *wheels], check=True)
    stamp(f"torch runtime installed: {len(wheels)} wheels")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    check = subprocess.run([sys.executable, "-c", RUNTIME_REPORT, json.dumps(sorted(pinned))], env=env,
                           capture_output=True, text=True)
    if check.returncode:
        raise RuntimeError(f"torch does not import as served:\n{check.stderr[-4000:]}")
    report = json.loads(check.stdout.strip().splitlines()[-1])
    print("torch runtime:", manifest.parent, json.dumps(report), flush=True)
    wrong = {n: (v, report["packages"][n]) for n, v in pinned.items() if report["packages"][n] != v}
    if report["torch"] != pinned["torch"]:
        wrong["torch (imported)"] = (pinned["torch"], f"{report['torch']} from {report['torch_file']}")
    if wrong:
        raise ValueError(f"the torch runtime's install did not take: {wrong} (pinned, installed)")
    for device in report["devices"]:
        major, minor = device["capability"]
        ptx = [int(a.removeprefix("compute_")) for a in report["arch"] if a.startswith("compute_")]
        if f"sm_{major}{minor}" not in report["arch"] and not any(p <= 10 * major + minor for p in ptx):
            raise ValueError(f"torch {report['torch']} has no kernels for {device['name']} "
                             f"(sm_{major}{minor}; built for {report['arch']})")


def reported(value: object, key: str):
    """Every value of `key` anywhere in a nested report."""
    if isinstance(value, dict):
        for k, v in value.items():
            if k == key:
                yield v
            yield from reported(v, key)
    elif isinstance(value, list):
        for v in value:
            yield from reported(v, key)


def qualify(rerun: bool) -> None:
    """gpufast's T4 serving qualification (`t4_qualification.py` beside its manifest, its readers' trees and inputs in
    its own dataset), on the commit run only and after the submission is written. It is a diagnostic: its failure or
    overrun is logged and its receipts kept in the output, never the run's failure, and it stops (with every reader
    process it started) at a deadline that leaves `QUALIFICATION_MARGIN_S` of the limit."""
    if rerun:
        return
    try:
        if (spec := find(QUALIFICATION, required=False)) is None:
            return
        bundle = spec.parent
        verify(bundle, "T4 qualification bundle")
    except (OSError, ValueError) as error:
        stamp(f"T4 serving qualification skipped: its bundle does not verify ({error}); the submission stands")
        return
    budget = LIMIT_S - QUALIFICATION_MARGIN_S - (time.monotonic() - START)
    if budget < 600:
        stamp(f"T4 serving qualification skipped: {budget:.0f}s left before its deadline")
        return
    command = [sys.executable, str(bundle / "t4_qualification.py"), "--spec", str(spec), "--bench-src",
               str(bundle / "bench"), "--out", str(WORK / "t4-qualification"), "--trace", "--enforce"]
    print("+", *command, flush=True)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}  # each arm sets its own reader's tree
    env["TORCHINDUCTOR_COMPILE_THREADS"] = "2"  # gpufast's: compile workers within the host's memory
    try:
        process = subprocess.Popen(command, cwd=TREE, env=env, start_new_session=True)
    except OSError as error:
        stamp(f"T4 serving qualification did not start ({error}); the submission stands")
        return
    try:
        code = process.wait(timeout=budget)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        stamp(f"T4 serving qualification stopped at its {budget:.0f}s deadline; the submission stands")
        return
    stamp("T4 serving qualification written" if code == 0 else
          f"T4 serving qualification failed (exit {code}); the submission stands, receipts in t4-qualification")


def mount_entropy_reference(header: dict, overlay: Path, assets: Path, tree: Path) -> None:
    if (binding := header.get("entropy_reference")) is None:
        return
    reference = overlay / ENTROPY_REFERENCE
    raw = (reference / "complete.json").read_bytes()
    assets_manifest = (assets / "casmi-release.json").read_bytes()
    if (hashlib.sha256(raw).hexdigest() != binding["receipt_sha256"]
            or hashlib.sha256(assets_manifest).hexdigest() != binding["assets_sha256"]):
        raise ValueError("entropy reference does not match the W1 overlay and base pins")
    for name, receipt in json.loads(raw)["outputs"].items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"entropy reference payload mismatch: {name}")
        mounted = reference / path
        check_digest = path.name in {"usable.sha256", "information.json"}
        if (mounted.stat().st_size != receipt["bytes"]
                or (check_digest and hashlib.sha256(mounted.read_bytes()).hexdigest() != receipt["sha256"])):
            raise ValueError(f"entropy reference payload mismatch: {name}")
    index = tree / "data/test/work/analog_index"
    if index.is_symlink() and index.resolve() == reference.resolve():
        return
    index.parent.mkdir(parents=True, exist_ok=True)
    index.symlink_to(reference.resolve(), target_is_directory=True)


def main() -> None:
    test = find("test.parquet")
    assets, overlay, writer = (find(name).parent for name in ("casmi-assets.json", "casmi-overlay.json", "casmi-writer.json"))
    check = find("casmi-ranked.json", required=False)
    archive = find("casmi-writer-compiler.json", required=False)
    marker = find("casmi-probe.json", required=False)
    probe = None if marker is None else json.loads(marker.read_text())["probe"]
    token = find(TOKEN_PROBE, required=False)
    if (probe is not None or token is not None) and check is not None:
        raise ValueError("a probe cuts a submission; a writer-stage check writes none")
    verify(writer)
    header = json.loads((writer / "casmi-writer.json").read_text())
    wheels = sorted(glob.glob(f"{assets}/wheels/*.whl"))
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", *wheels], check=True)
    install_runtime()

    # W1's tree, as its own kernel laid it out: the overlay's source, the assets' data under the overlay's models.
    shutil.copytree(overlay / "src", TREE / "src")
    own_models = (overlay / "data/models").exists()
    for root in (assets, overlay):
        for f in (root / "data").rglob("*"):
            if not f.is_file() or (root == assets and own_models and "models" in f.relative_to(root / "data").parts[:1]):
                continue
            dst = TREE / f.relative_to(root)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.unlink(missing_ok=True)
            dst.symlink_to(f)
    w1_header = json.loads((overlay / "casmi-overlay.json").read_text())
    mode = w1_header["mode"]
    # The writer's source beside W1's, copied so that its compiled caches have somewhere to go. Its modules find their
    # data from their own location (`casmi.cache.ROOT`, two levels up), so beside W1's `src` that is W1's tree: one
    # molecule cache and drawn-graph store for W1, omni and the writer, and F0 reads the records omni made in place.
    source = TREE / "src-writer"
    shutil.copytree(writer / "src", source)
    rerun = bool(os.environ.get(RERUN))
    workers = int(os.environ.get("CASMI_WORKERS", min(len(os.sched_getaffinity(0)), 8)))
    compiler = writer / "compile_cache.py"
    work, keep = TREE / "writer/work", WORK / "writer"
    writer_env = {}
    export_compiler = check is not None and json.loads(check.read_text()).get("export_writer_compiler") is True
    if archive is not None and export_compiler:
        raise ValueError("run the writer-only archive export with an empty compiler cache")
    if archive is not None:
        if not compiler.is_file():
            raise ValueError("attached compiler archive requires a writer bundle with compile_cache.py")
        writer_env["CASMI_WRITER_COMPILER_ARCHIVE"] = str(archive.parent)
    elif export_compiler:
        if not compiler.is_file():
            raise ValueError("compiler archive export requires a writer bundle with compile_cache.py")
        writer_env["CASMI_WRITER_COMPILER_OUT"] = str(keep / "compiler")
    print("W1:", overlay, "mode:", mode, "writer:", json.dumps(header), "probe:", probe, "rerun:", rerun, flush=True)

    def run(*args: object, path: Path = TREE / "src", module: bool = True, extra_env: dict | None = None) -> None:
        print("+", *args, flush=True)
        subprocess.run([sys.executable, *(["-m"] if module else []), *map(str, args)], check=True, cwd=TREE,
                       env={**os.environ, **writer_env, **(extra_env or {}), "PYTHONPATH": str(path)})

    sample = test.parent / "sample_submission.csv"
    run("casmi.data.test_set", "--src", commit_subset(header, test, rerun, check))
    stamp("test set converted")
    if check is not None:
        keep.mkdir(parents=True)
        serve = (compiler, writer) if compiler.is_file() else ("casmi.aligned.serve",)
        run(*serve, "--ranked", check.parent / "ranked.parquet", "--test", TREE / "data/test", "--run", writer / "run",
            *(x for k, v in header["arguments"].items() for x in (f"--{k}", v)), "--work", work,
            "--workers", workers, "--out", keep / "answers.parquet", path=source, module=not compiler.is_file())
        for name in ("report.json", "written.parquet"):
            if (work / name).exists():
                shutil.copy(work / name, keep / name)
        stamp("writer stage checked; no submission")
        return
    full, domains = (False, {}) if token is None else token_env(token, w1_header)
    if token is not None and not full:
        # The inverse alone over the database candidates (`casmi.submit --mode inverse`): no ranker, no writer stage.
        run("casmi.submit", "--test", TREE / "data/test", "--mode", "inverse", "--sample", sample, "--workers", workers,
            "--work", TREE / "data/test/work", "--out", WORK / "submission.csv",
            extra_env={**inverse_catalogue_env(w1_header, overlay, assets), **domains})
        stamp("submission written (token probe)")
        qualify(rerun)
        return
    mount_entropy_reference(w1_header, overlay, assets, TREE)
    run(writer / "w1.py", "--release", writer, "--source", source, "--test", TREE / "data/test", "--work", work,
        "--workers", workers, *([] if probe is None else ["--probe", probe]),
        *([] if rerun else ["--keep", keep]), "--", "--mode", mode, "--sample", sample,
        "--workers", workers, "--out", WORK / "submission.csv", module=False,
        extra_env={**inverse_catalogue_env(w1_header, overlay, assets), **domains})
    stamp("submission written")
    if (report := keep / "report.json").is_file():  # F0 sums a query's spectra of known adduct only; dev had no others
        stamp(f"writer stage: spectra of unknown adduct {list(reported(json.loads(report.read_text()), 'spectra_unknown_adduct'))}")
    qualify(rerun)


if __name__ == "__main__":
    main()
