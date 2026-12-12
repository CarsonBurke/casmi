"""Produce a local Compass kernel with the incumbent v13 non-rerun quota guard."""

import hashlib
import inspect
import json
from pathlib import Path

from scripts.kaggle import v13_compass_stub_runtime as exercise
from scripts.kaggle import v13_no_fwd5 as parent

BASE = Path("data/tmp/discovery_compass_stub_20261212").resolve()
ROOT = BASE / "final"
COMPASS = BASE.parent / "discovery_v13_compass_20261212"
RELEASE = "85bc3f071273510f8675daa9c01b73cd08b3e68692f212903dbbeef6cdc88d71"
ENTRY = 'if __name__ == "__main__":\n    main()\n'
SLUG = "casmi-v13-compass-stub"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def material():
    release = json.loads(parent._verified(COMPASS / "release.json", RELEASE))
    metadata = json.loads(
        parent._verified(COMPASS / "kernel/kernel-metadata.json", release["files"]["kernel-metadata.json"])
    )
    source = parent._verified(
        COMPASS / "kernel" / metadata["code_file"], release["files"][metadata["code_file"]]
    ).decode()
    original = parent._verified(parent.BASE / "casmi_arm_v13_v8contract.py", parent.PARENT).decode()
    return release, metadata, source, original


def wrap(source, original, weights):
    if not source.endswith(ENTRY) or source.count(ENTRY) != 1:
        raise ValueError("unexpected Compass entry point")

    def block(first, last):
        start = original.index(first)
        return original[start : original.index(last, start)]

    guard = "".join(
        [
            block("COMMIT_STUB_REQUIRED_ENV =", "START = time.monotonic()"),
            block("class CommitStubTimeout", "def _resolve_slot_fill_weights_path("),
            block("def _build_staged_stage_parser(", "def _read_csv_header_and_ids("),
            block("def run_commit_stub_preflight(", "def harden("),
        ]
    )
    guard = parent._once(
        guard, "exiting 0 without full copy or inference", "pending actual Compass GPU fixture"
    )
    worker = inspect.getsource(exercise.fixture)
    support = "\n\n".join(
        inspect.getsource(f)
        for f in (
            exercise.prepare_runtime,
            exercise.report,
            exercise.exercise,
            exercise.visible,
            exercise.publish,
            exercise.dispatch,
        )
    )
    kernel = (
        source.removesuffix(ENTRY)
        + guard
        + f"\nFIXTURE={worker!r}\nCOMPASS_SOURCE={sha(source.encode())!r}\nCOMPASS_MODEL={weights!r}\n"
        + support
        + '\n\nif __name__ == "__main__":\n    dispatch()\n'
    )
    compile(kernel, "v13_discovery.py", "exec")
    return kernel


def build():
    spec, metadata, source, original = material()
    body = wrap(source, original, spec["weights"])
    folder = ROOT / "kernel"
    folder.mkdir(parents=True)
    meta = dict(metadata, id="marvintmb/" + SLUG, title=SLUG)
    files = {
        meta["code_file"]: body.encode(),
        "kernel-metadata.json": (json.dumps(meta, indent=2) + "\n").encode(),
    }
    for name, data in files.items():
        with (folder / name).open("xb") as dst:
            dst.write(data)
    result = dict(
        source=RELEASE,
        original=parent.PARENT,
        files={k: sha(v) for k, v in files.items()},
        weights=spec["weights"],
        image=spec["image"],
        model=spec["mount"],
        allow_promotion=False,
    )
    with (ROOT / "release.json").open("x") as f:
        json.dump(result, f, indent=2, sort_keys=True)
    print("prepared", sha((ROOT / "release.json").read_bytes()), len(body.encode()), result)


if __name__ == "__main__":
    build()
