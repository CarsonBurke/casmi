"""Build one private competition kernel from the exact deployed v13 launcher.

The seven existing datasets stay read-only. Bind the small new Arm1 fit into
the generated script, and specialize only the verified private working copy.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path

BASE = Path("kaggle/v13_v8contract")
DATA = Path("data/kaggle/casmi-v13-v8contract")
WORK = Path("data/tmp/kaggle_v13_no_fwd5_20261211")
MODEL = Path("data/tmp/v13_ko_refit_20261211/model_bundle.json")
SLUG = "casmi-v13-dual-forward"
FILE = "casmi_v13_dual_forward.py"
PARENT = "af5a0c74773828415666f8e3783644f756a18c6d2a521dc63e419f906ac107de"
META = "1ea88e7addaa1ffcd757c92b50ab19def463f662cab554a84298e9f9328dc83c"
DECISION = "src/casmi/pipeline/v8_unify/decision.py"
PINS = {
    DECISION: "6450538ffe50d3b4aabebe842e2fad91d752d67dc86eb0e5c64575e8676c6d84",
    "model_bundle.json": "d1679ad58d1d2b970c0a7cd47a8636f53707d23de3bf1e33ef807ce1bc8b3d99",
    "casmi-v8-release.json": "c525285ee8961d34242629d6124d26c50d96b4188cc0cae983c1fbf0c08ea961",
    "scripts/v8_release/run_v8_stage.py": "311c6a77f4861f1b956d73ad5e4cec986554db13276a05ea3e1be6685282db9d",
    "scripts/v8_release/serve_v8_on_v7fix.py": "0a5b13c8a5d7914fb316fde5a1d1863fb63c4888991c373108074887ac770a8e",
}


def _verified(path: Path, digest: str) -> bytes:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Changed release input {path.name}")
    return raw


def _once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"Ambiguous v13 specialization: {old!r}")
    return text.replace(old, new)


def _reader(source: str) -> str:
    # Preserve the original per-candidate finite-value normalization.
    source = _once(source, '("fwd5_eff", 0.325), ("fwd6_eff", 0.325)', '("fwd6_eff", 0.325)')
    source = _once(
        source,
        '    "fwd_v13_family": (\n        ("fwd5_lce_bilat", "fwd5_bilat", "fwd5_ll"),\n',
        '    "fwd_v13_family": (\n',
    )
    source = _once(source, "Require ALL THREE Forward-v5, Forward-v6b, AND", "Require both Forward-v6b and")
    return _once(source, "50/50 (Fwd5-LCE + Fwd6b-LCE) at 0.65", "Fwd6b-LCE at 0.325")


def _prepare(root: Path, model: bytes, expected: str, write: bool) -> str:
    base = {name: _verified(root / name, sha) for name, sha in PINS.items()}
    if hashlib.sha256(model).hexdigest() != expected or b"pc_sid" in model.lower():
        raise ValueError("Invalid Arm1 payload")
    before, after = json.loads(base["model_bundle.json"]), json.loads(model)
    if after["selected_arm"] != "ko_fwd5" or after["arm2_cross_channel"] != before["arm2_cross_channel"]:
        raise ValueError("Wrong arm or changed cross-channel weights")
    physics = after["pure_physics"]
    if (
        physics != after["arm1_within_formula"]["physics_model"]
        or physics["engine_cols"] != before["pure_physics"]["engine_cols"]
        or any(
            abs(x - y) > 1e-12
            for x, y in zip(physics["weights"], [0.22, 0.18, 0.12, 0.08, 0.40], strict=True)
        )
    ):
        raise ValueError("Changed physics ensemble")
    source = _reader(base[DECISION].decode())
    compile(source, DECISION, "exec")
    digest = hashlib.sha256(source.encode()).hexdigest()
    if write:
        (root / DECISION).write_text(source, encoding="utf-8")
        (root / "model_bundle.json").write_bytes(model)
        _verified(root / DECISION, digest)
        _verified(root / "model_bundle.json", expected)
    return digest


def _check_engines(receipt: dict) -> None:
    live = receipt["live"]
    engines = {"forward_v6", "forward_v4_5_tta", "e2e_tta", "e2e_v2", "treecross_tta", "treecross_v3"}
    votes = live.get("shards", [live])
    if not votes or ("sharded_devices" in live and len(votes) != len(live["sharded_devices"])):
        raise ValueError("Incomplete serving telemetry")
    for part in votes:
        if set(part["engines"]) != engines:
            raise ValueError("Unexpected physics inputs")
    if any("fwd5" in p for p in receipt["attached_plugins"]):
        raise ValueError("Stale v5 scores")


def render(model: bytes, sha: str) -> str:
    decision_sha = _prepare(DATA, model, sha, False)
    kernel = _verified(BASE / "casmi_arm_v13_v8contract.py", PARENT).decode()
    helpers = "\n\n".join(inspect.getsource(f) for f in (_verified, _once, _reader, _prepare, _check_engines))
    patch = (
        f"DECISION = {DECISION!r}\nPINS = {PINS!r}\nKO = {model!r}\nKO_SHA = {sha!r}\n"
        f"EXPECTED_READER = {decision_sha!r}\n\n{helpers}\n\n"
    )
    kernel = _once(kernel, "def _build_v8_stage_cmd(", patch + "def _build_v8_stage_cmd(")
    kernel = _once(
        kernel,
        """    if v8_header.get("fwd5_relpath"):
        cmd.extend(["--fwd5-ckpt", str(v8_local / str(v8_header["fwd5_relpath"]))])
    if bool(v8_header.get("fwd5_latent_ce", False)):
        cmd.append("--fwd5-latent-ce")
""",
        "",
    )
    kernel = _once(
        kernel,
        "    planned_cmd = _build_v8_stage_cmd(",
        """    if _prepare(raw_v8, KO, KO_SHA, False) != EXPECTED_READER:
        raise ValueError("Unexpected reader at preflight")
    planned_cmd = _build_v8_stage_cmd(""",
    )
    kernel = _once(
        kernel,
        '        "stub_active": True,',
        """        "stub_active": True,
        "arm": "ko_fwd5",
        "refit_sha256": KO_SHA,
        "reader_sha256": EXPECTED_READER,""",
    )
    kernel = _once(
        kernel,
        '    v8_work = TREE / "v8"',
        """    if _prepare(v8_local, KO, KO_SHA, True) != EXPECTED_READER:
        raise ValueError("Unexpected localized reader")
    v8_work = TREE / "v8"
    if v8_work.exists() and any(v8_work.iterdir()):
        raise ValueError("Refusing to mix Stage B outputs")""",
    )
    kernel = _once(
        kernel,
        '    nan_scores = rec_inner.get("nan_scores")',
        '    _check_engines(rec_inner)\n    nan_scores = rec_inner.get("nan_scores")',
    )
    compile(kernel, FILE, "exec")
    return kernel


def build(sha: str, dest: Path):
    model = _verified(MODEL, sha)
    source = render(model, sha)
    meta = json.loads(_verified(BASE / "kernel-metadata.json", META))
    meta.update(id=f"marvintmb/{SLUG}", title=SLUG, code_file=FILE)
    if not meta["is_private"] or meta["enable_internet"] or not meta["enable_gpu"]:
        raise ValueError("Expected private offline GPU execution")
    dest.mkdir(exist_ok=False, parents=True)
    (dest / FILE).write_text(source)
    (dest / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(dest.iterdir())}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sha", required=True)
    parser.add_argument("--dest", type=Path, default=WORK / "kernel")
    args = parser.parse_args()
    print(json.dumps(build(args.sha, args.dest)))
