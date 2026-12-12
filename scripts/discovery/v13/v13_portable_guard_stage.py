"""Guard the exact offline Triad package without modifying any signed source or weight."""

import base64
import inspect
import json
import os
import zlib
from pathlib import Path

from scripts.discovery import v13_portable as stage
from scripts.discovery import v13_portable_ion_provider as parent

ROOT = parent.ROOT / "guarded"
IMAGE = "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
ORIGINAL = "54f8622d2fd1588196185a16e4c8b0dc5185eb51da58b211d87bbd8060040be5"
once = stage._once


def render():
    candidate = parent.ROOT / "candidate"
    spec = json.loads(stage.parent._verified(candidate / "release.json", parent.PIN))
    files = {
        file: stage.parent._verified(candidate / "ion" / file, pin).decode()
        for file, pin in spec["files"].items()
    }
    files["guard.py"] = Path(__file__).with_name("v13_portable_guard.py").read_text()
    files["geometry.py"] = once(
        files["geometry.py"],
        "    require(count.sum() < 2 ** 31, 'oversized K3 menu')",
        """    from .guard import MAX_PATHS, PathBudgetExceeded
    if count.sum() > MAX_PATHS:
        raise PathBudgetExceeded("path limit")""",
    )
    body = files["runtime.py"].split("def evaluate(")[0]
    body = once(
        body,
        """    if not np.isfinite(out).all():
        raise ValueError("nonfinite ion evidence")
""",
        "",
    )
    body = once(
        body,
        """    ids = [lookup[q] for q in qids]
    if len(set(ids)) != len(ids):
        raise ValueError("repeated raw ID")""",
        """    from collections import Counter
    ids = [str(lookup[q]) if lookup.get(q) is not None else None for q in qids]
    counts = Counter(ids)""",
    )
    body = once(body, "if (key,) not in by_id:", "if key is None or counts[key] != 1 or (key,) not in by_id:")
    files["runtime.py"] = body + "from .guard import evaluate\n"
    for file, content in files.items():
        compile(content, file, "exec")
    data = base64.b64encode(zlib.compress(json.dumps(files, sort_keys=True).encode(), 9))
    source = parent.render().decode()
    start = source.index("PAYLOAD = ")
    stop = source.index(inspect.getsource(parent.install))
    return (source[:start] + f"PAYLOAD = {data!r}\n" + source[stop:]).encode()


def launcher(body):
    body = once(
        body, "def run_v8_release_stage(\n    *,", "def run_v8_release_stage(\n    *,\n    hardened: Path,"
    )
    body = once(
        body, "    run_v8_release_stage(\n", "    run_v8_release_stage(\n        hardened=hardened,\n"
    )
    return once(
        body,
        '"CASMI_DISCOVERY_TEST": str(sample.with_name("test.parquet").resolve()),',
        '"CASMI_DISCOVERY_TEST": str(hardened.resolve()),',
    )


def build():
    original = json.loads(stage.parent._verified(parent.ROOT / "offline/release.json", ORIGINAL))
    stage.parent._verified(parent.ROOT / "triad.pt", original["weights"])
    model = ROOT / "model"
    model.mkdir(parents=True)
    os.link(parent.ROOT / "triad.pt", model / "triad.pt")
    recipe = parent.recipe()
    if stage.checksum(recipe["modules"]["ion"]) != original["modules"]["ion"]:
        raise ValueError("different base provider")
    recipe["modules"]["ion"] = render()
    kernel = ROOT / "kernel"
    proof = stage.build(kernel, "casmi-v13-triad", **recipe)
    meta = json.loads((kernel / "kernel-metadata.json").read_bytes())
    if (
        meta["docker_image"] != IMAGE
        or proof["stage"] != original["stage"]
        or proof["files"]["kernel-metadata.json"] != original["files"]["kernel-metadata.json"]
    ):
        raise ValueError("changed image, hook or source list")
    path = kernel / meta["code_file"]
    text = launcher(path.read_text())
    compile(text, str(path), "exec")
    path.write_text(text)
    proof["files"][path.name] = stage.checksum(path.read_bytes())
    proof.update(original=ORIGINAL, weights=parent.WEIGHTS, mount=parent.MODEL, image=IMAGE)
    receipt = ROOT / "release.json"
    with receipt.open("x") as dst:
        json.dump(proof, dst, indent=2, sort_keys=True)
    print(stage.checksum(receipt.read_bytes()), proof)


if __name__ == "__main__":
    build()
