"""Stage Compass by binding one joint policy to a verified guarded Triad provider."""

import ast
import base64
import json
import os
import zlib
from pathlib import Path

from scripts.discovery import v13_portable as stage
from scripts.discovery import v13_portable_guard_stage as guard

ROOT = Path("data/tmp/discovery_v13_compass_20261212").resolve()
GUARDED = "a8b6f1600f3318cff4acde01aec33b86eae8b7937cae6db45b0599258b21a44f"
TREATMENT = "6342920b98b1398dfa06d933bc74bc98a9cdb7efe0dbe9699a5894cea943e835"
SLUG = "casmi-v13-compass"
once = stage._once
verified = stage.parent._verified


def render(spec):
    provider = guard.render()
    if stage.checksum(provider) != spec["modules"]["ion"]:
        raise ValueError("changed guarded provider")
    body = provider.decode()
    (payload,) = [
        ast.literal_eval(node.value)
        for node in ast.parse(body).body
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "PAYLOAD"
    ]
    files = json.loads(zlib.decompress(base64.b64decode(payload)))
    guarded = once(
        files["guard.py"],
        "    if len(head.qids):",
        "    applied = np.zeros(len(head.qids), bool)\n    if len(head.qids):",
    )
    guarded = once(
        guarded,
        "                update[:, ix] = accept",
        "                applied[ix] = valid & np.isfinite(z).all(axis=(0, 2))\n                update[:, ix] = accept",
    )
    files["guard.py"] = once(
        guarded,
        "    return head, update",
        """    if int(applied.sum()) != audit["applied"]:
        raise ValueError("different guard population")
    return head, update, applied""",
    )
    files["compass.py"] = Path(__file__).with_name("v13_compass.py").read_text()
    for name, text in files.items():
        compile(text, name, "exec")
    packed = base64.b64encode(zlib.compress(json.dumps(files, sort_keys=True).encode(), 9))
    body = once(body, repr(payload), repr(packed))
    body = once(
        body,
        "    head, updates = runtime.evaluate(",
        "    from casmi.discovery_triad.compass import assign\n    head, updates, applied = runtime.evaluate(",
    )
    return once(
        body,
        "    return head.delta(scores, updates[1], slope=0.25), None",
        "    return assign(slots, scores, head, updates[1], applied), None",
    ).encode()


def build():
    spec = json.loads(verified(guard.ROOT / "release.json", GUARDED))
    treatment = json.loads(
        verified(ROOT.parent / "discovery_portfolio_ceiling_20261212/treatment.json", TREATMENT)
    )
    verified(Path(__file__).parents[1].joinpath("portfolio/portfolio_treatment.py"), treatment["code"])
    verified(guard.ROOT / "model/triad.pt", spec["weights"])
    base = json.loads(
        verified(guard.ROOT / "kernel/kernel-metadata.json", spec["files"]["kernel-metadata.json"])
    )
    kernel = ROOT / "kernel"
    proof = stage.build(
        kernel,
        SLUG,
        models=[spec["mount"]],
        selected="compass",
        plans={"original": {}, "compass": {"ion": 1.0}},
        modules={"ion": render(spec)},
    )
    meta = json.loads((kernel / "kernel-metadata.json").read_bytes())
    if meta != dict(base, id="marvintmb/" + SLUG, title=SLUG) or any(
        proof[k] != spec[k] for k in ("parent", "bridge", "provider", "remote")
    ):
        raise ValueError("unexpected changes to deployment")
    path = kernel / meta["code_file"]
    body = guard.launcher(path.read_text())
    compile(body, str(path), "exec")
    path.write_text(body)
    proof["files"][path.name] = stage.checksum(path.read_bytes())
    proof.update(
        guarded=GUARDED,
        treatment=TREATMENT,
        mount=spec["mount"],
        weights=spec["weights"],
        image=spec["image"],
    )
    (ROOT / "model").mkdir()
    os.link(guard.ROOT / "model/triad.pt", ROOT / "model/triad.pt")
    receipt = ROOT / "release.json"
    with receipt.open("x") as f:
        json.dump(proof, f, indent=2, sort_keys=True)
    print(stage.checksum(receipt.read_bytes()), proof)


if __name__ == "__main__":
    build()
