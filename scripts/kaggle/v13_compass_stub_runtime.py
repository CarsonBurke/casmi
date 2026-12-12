"""Visible-only Compass exercise. The release builder embeds these functions verbatim."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def prepare_runtime(root, assets, runtime, unpack):
    """Isolate the same signed PyTorch site and offline native wheels as live inference."""
    import zipfile

    def manifest(folder, expected):
        raw = (folder / "casmi-release.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("different serving manifest")
        return json.loads(raw)["files"]

    rt = manifest(runtime, "fde5b884b71ca9e1cd5c07ff6be0f13f799824cb4a1571c9d8b3c1df34967492")
    wheels = manifest(assets, "185c70f5a69bc9b3ccf0f582c4afba4b6aa03a764fe666f2b98e8c57cdfc86bd")
    if (
        hashlib.sha256((runtime / "casmi-torch.json").read_bytes()).hexdigest()
        != rt["casmi-torch.json"]["sha256"]
    ):
        raise ValueError("different torch metadata")
    unpack(runtime / "torch-site.bin", rt["torch-site.bin"]["sha256"], root / "site")
    for name, record in wheels.items():
        if not name.startswith("wheels/") or not name.endswith(".whl"):
            continue
        with (assets / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != record["sha256"]:
                raise ValueError("different wheel " + name)
            with zipfile.ZipFile(f) as archive:
                archive.extractall(root / "wheels")


def fixture(root, raw, runtime, capture):
    """Use the exact final Compass call site with a mixed menu and a short-list control."""
    import importlib.metadata
    import textwrap

    sys.path[:0] = [str(root / k) for k in ("src", "site", "wheels")]
    import numpy as np
    import polars as pl
    import rdkit
    import torch
    import triton

    import casmi
    from casmi import usage
    from casmi.v8_unify.replay import issue_top25_from_scores

    for module, relative in (
        (casmi, "src"),
        (torch, "site"),
        (triton, "site"),
        (pl, "wheels"),
        (rdkit, "wheels"),
    ):
        if not Path(module.__file__).is_relative_to(root / relative):
            raise ValueError("shadowed package: " + module.__name__)
    packages = json.loads(runtime.read_bytes())["packages"]
    if (
        any(importlib.metadata.version(k) != v for k, v in packages.items())
        or torch.__version__ != packages["torch"]
    ):
        raise ValueError("wrong mounted runtime")
    if not torch.cuda.is_available():
        raise RuntimeError("Compass requires CUDA")
    sample = pl.read_parquet(raw, columns=["molecule_id"]).unique(maintain_order=True).head(3)
    queries = root / "queries.parquet"
    sample.with_row_index("qid").write_parquet(queries)
    # Deliberately unrelated to the acquisition identities. Two mixed 25-candidate
    # menus exercise distinct graph buckets and cuts. A third short list must abstain.
    mols = [
        "CCO",
        "c1ccccc1",
        "CC(=O)O",
        "OC1CCCCC1",
        "CCN",
        "COC",
        "O=C1CCCCC1",
        "Cc1ccccc1",
        "CC(=O)NC1CCCCC1",
        "CCN(CC)CC",
        "O=C(O)c1ccccc1",
        "CC(C)O",
        "Oc1ccccc1",
        "c1ccc2ccccc2c1",
        "CC(C)(C)O",
    ] + ["C" * j for j in range(4, 14)]
    names = mols + ["C" * 30] + mols[1:] + mols[:10]
    owner = np.repeat([0, 1, 2], [25, 25, 10])
    slot = np.r_[np.arange(25), np.arange(25), np.arange(10)]
    scores = np.ascontiguousarray(-slot.astype(np.float64) * 0.025)
    slots = pl.DataFrame(
        dict(
            qid=owner,
            smiles=names,
            ik14=[f"{j:014d}" for j in slot],
            member=(slot % 2 == 1),
            written=(slot % 4 == 0),
        )
    )
    original, _ = issue_top25_from_scores(slots, scores, workers=1)
    code = (
        "def run(slots,final_scores,queries_path,query_store_dir,workers):\n"
        + textwrap.indent(textwrap.dedent(capture), "    ")
        + "\n    return slots,final_scores,issued"
    )
    scope = dict(issue_top25_from_scores=issue_top25_from_scores, os=os, Path=Path)
    exec(compile(code, "<Compass capture>", "exec"), scope)
    actual, values, issued = scope["run"](slots, scores, queries, None, 1)
    if not slots.equals(actual) or not issued["qid"].equals(original["qid"]):
        raise ValueError("changed offer axes")
    for i, (a, b) in enumerate(zip(original["smiles"].to_list(), issued["smiles"].to_list(), strict=True)):
        if (
            len(a) != (10 if i == 2 else 25)
            or sorted(a[:15]) != sorted(b[:15])
            or a[15:] != b[15:]
            or (i == 2 and a != b)
        ):
            raise ValueError("invalid fixture permutation")
        np.testing.assert_allclose(
            np.sort(scores[owner == i]), np.sort(values[owner == i]), atol=1e-12, rtol=0
        )
    print(
        "Fixture runtime",
        json.dumps(
            dict(
                torch=torch.__version__,
                triton=triton.__version__,
                rdkit=rdkit.__version__,
                polars=pl.__version__,
                device=torch.cuda.get_device_name(),
                reserved=torch.cuda.max_memory_reserved(),
                process=usage.process(),
            )
        ),
        flush=True,
    )


def report(text):
    def read(marker):
        rows = [json.loads(line[len(marker) :]) for line in text.splitlines() if line.startswith(marker)]
        if len(rows) != 1:
            raise ValueError("missing or repeated " + marker)
        return rows[0]

    audit = read("Ion result ")
    policy = read("Compass result ")
    changes = read("v13 contrasts ")
    original = changes["comparisons"]["original"]
    if not (
        audit["owners"] == 3
        and audit["applied"] == 2
        and audit["short_or_tied"] == audit["abstained"] == 1
        and 0 < audit["largest_paths"] <= 8000000
        and audit["largest_atoms"] == 30
        and policy["mixed"] == policy["applied"] == 2
        and policy["missing_flags"] == 0
        and changes["selected"] == "compass"
        and changes["issue"]["active"]
        and 0 < policy["positions"] == original["positions"]
        and original["output"] == 60
        and original["new"] == 0
        and policy["first"] == original["first"]
    ):
        raise ValueError("incomplete Compass exercise")
    return dict(ion=audit, policy=policy, contrast=changes, runtime=read("Fixture runtime "))


def exercise(root, raw, runtime, release):
    """Stage the signed hook in a private source directory. Only the copied launcher is patched."""
    env = globals()
    package = root / "src/casmi"
    package.mkdir(parents=True)
    for p in (release / "src/casmi").iterdir():
        if p.name != "__pycache__":
            (package / p.name).symlink_to(p.resolve())
    for name in env["PINS"]:
        path = root / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            if name == env["SERVE"]:
                path.write_bytes((release / name).read_bytes())
            else:
                path.symlink_to((release / name).resolve())
    env["localize"](
        root, env["SERVE_PIN"], env["BRIDGE_SOURCE"], env["PROVIDER"], env["CAPTURE"], env["MODULES"]
    )
    source = (
        "import os,sys,json\nfrom pathlib import Path\n"
        + env["FIXTURE"]
        + "\nfixture(*map(Path,sys.argv[1:4]),sys.argv[4])"
    )
    child = dict(
        os.environ,
        CASMI_SRC=str(root / "src"),
        CASMI_CACHE_ROOT=str(root / "cache"),
        CASMI_DISCOVERY_INPUT=str(env["INPUT"].resolve()),
        CASMI_DISCOVERY_VISIBLE="1",
        CASMI_DISCOVERY_TEST=str(raw),
        NUMBA_CACHE_DIR=str(root / "numba"),
        TRITON_CACHE_DIR=str(root / "triton"),
        POLARS_MAX_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    run = subprocess.run(
        [sys.executable, "-I", "-B", "-c", source, root, raw, runtime, env["CAPTURE"]],
        capture_output=True,
        text=True,
        env=child,
        cwd=root,
        timeout=145,
    )
    if run.returncode:
        print(run.stdout[-2000:], run.stderr[-5000:], flush=True)
        run.check_returncode()
    print(run.stdout, flush=True)
    return report(run.stdout)


def visible(directory):
    """Only the authenticated non-rerun branch may enter here."""
    env = globals()
    find = env["find"]
    start = time.monotonic()
    with env["_stub_deadline"](60):
        test = find("test.parquet", allow_recursive_fallback=False)
        release = find(env["V8_RELEASE"], allow_recursive_fallback=False)
        assets = find("casmi-assets.json", allow_recursive_fallback=False).parent
        runtime = find(env["RUNTIME"], allow_recursive_fallback=False)
        marker = find("casmi-probe.json", required=False, allow_recursive_fallback=False)
        locked = env["run_commit_stub_preflight"](
            raw_test=test,
            raw_sample=test.parent / "sample_submission.csv",
            raw_assets=assets,
            raw_overlay=find("casmi-overlay.json", allow_recursive_fallback=False).parent,
            raw_writer=find("casmi-writer.json", allow_recursive_fallback=False).parent,
            raw_v8=release.parent,
            v8_header=json.loads(release.read_bytes()),
            v7_marker=find(env["V7_PACKAGE"], allow_recursive_fallback=False),
            runtime_marker=runtime,
            isomers_marker=find(env["ISOMERS"], allow_recursive_fallback=False),
            check=find("casmi-ranked.json", required=False, allow_recursive_fallback=False),
            probe=marker,
            token=find(env["TOKEN_PROBE"], required=False, allow_recursive_fallback=False),
            out_dir=directory,
            stub_required=True,
        )
        if not locked or locked["submission_rows"] != 400:
            raise ValueError("failed stub locks")
    return dict(test=test, release=release.parent, assets=assets, runtime=runtime, locked=locked, start=start)


def publish(directory, setup, result):
    env = globals()
    work = env["WORK"]
    receipt = dict(
        setup["locked"],
        fixture=result,
        full_visible=False,
        total_seconds=round(time.monotonic() - setup["start"], 3),
        hook=env["SERVE_PIN"],
        original=env["COMPASS_SOURCE"],
        model=env["COMPASS_MODEL"],
    )
    path = directory / "commit_stub_receipt.json"
    path.write_text(json.dumps(receipt, sort_keys=True, indent=2))
    os.replace(path, work / path.name)
    os.replace(directory / "submission.csv", work / "submission.csv")
    print("Compass preflight complete", receipt["total_seconds"], flush=True)


def dispatch():
    env = globals()
    if env["_parse_rerun_flag"]():
        return env["main"]()
    work = env["WORK"]
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        root = Path(tmp)
        setup = visible(root)
        remaining = int(300 - (time.monotonic() - setup["start"]))
        if remaining <= 0:
            raise TimeoutError("stub preflight budget exhausted")
        with env["_stub_deadline"](remaining):
            prepare_runtime(root, setup["assets"], setup["runtime"].parent, env["unpack"])
            result = exercise(root, setup["test"], setup["runtime"], setup["release"])
            publish(root, setup, result)
