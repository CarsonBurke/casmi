"""Stage the qualified clean Writer V5 inference assets with portable byte receipts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from casmi import disk, receipt

FORMAT = "casmi-clean-v5-serving-bundle-v1"
FIT_SHA256 = "922b6e8572bc795dfca234517776a525915d9f3cac7ea914cda64b44df4e8879"
CHECKPOINT_SHA256 = "8bed6d3381a0c9372ab2792330ca34e14d4ce29db7ae7096719aef08c4cf108b"
DECODE_SHA256 = "29ee723031b894276eb9835b7322217c56ea5be0a44d1099950d255a6b3172fb"
CONTEXT_FILES = ("vocab.json", "adduct_deltas.npy", "m_formula.npy", "m_sp.npy", "sp_off.npy", "sp_tok.npy")
FORMULA_FILES = ("f_mass.npy", "f_formula.npy")
# The first portable manifest (6042680f71ec...) bound these bytes after checking
# the fit's complete file identities, before hard-link staging changed ctimes.
CONTEXT_SHA256 = {
    "adduct_deltas.npy": "08228cf1ce4a9b6764bbed960de1239a76517fde14bd50533f0712ba82fe84b2",
    "m_formula.npy": "53961b702c58db57e12c2a469159f936ea7e71ca891aa73def12c59da1931555",
    "m_sp.npy": "8756a68b68281e64c48ba43da818cd8738a333f3eaa8002d27acf0d5b657aa6d",
    "sp_off.npy": "d0bc6c9a7389b5ddff4e92f2fc4df114e3ca01551d114e0cf5b4beeeabdb6244",
    "sp_tok.npy": "aea3c6800d661f39156175489cc4a8fd76b209ef8e3f69530ad79f588fb5ab2a",
}


def stage(fit: Path, guard: Path, decode: Path, adducts: Path, out: Path) -> dict:
    """Reflink only the immutable bytes needed for fresh guarded inference."""
    from scripts.aligned.writer_v5_v4_analogs import OUTPUTS

    if out.exists() or out.is_symlink():
        raise FileExistsError(out)

    sources: dict[str, tuple[Path, list[int], dict]] = {}

    def bind(name: str, path: Path, expected: dict | str) -> dict:
        path = path.resolve(strict=True)
        identity = receipt.raw_file_identity(path)
        digest = receipt.file_digest(path)
        if expected not in (digest, digest["sha256"]):
            raise ValueError(f"{name} differs from its signed content")
        sources[name] = (path, identity, digest)
        return digest

    fit_digest = bind("fit/fit.json", fit / "fit.json", FIT_SHA256)
    selected = json.loads(sources["fit/fit.json"][0].read_text())
    if selected["format"] != "casmi-writer-v5-v4-fit-v1" or selected["plateau_reached"] is not True:
        raise ValueError("expected the qualified clean Writer V5 plateau fit")
    checkpoint = bind("fit/best.pt", fit / "best.pt", selected["outputs"]["generator_checkpoint"])
    if checkpoint["sha256"] != CHECKPOINT_SHA256:
        raise ValueError("the selected checkpoint differs from the qualified release")
    if receipt.file_digest(decode)["sha256"] != DECODE_SHA256:
        raise ValueError("expected the signed label-free clean Writer V5 decode receipt")
    evaluated = json.loads(decode.read_text())
    if evaluated["fit"] != fit_digest or evaluated["checkpoint"] != checkpoint:
        raise ValueError("decode receipt binds a different fit or checkpoint")

    fit_inputs = selected["inputs"]
    roles_digest = bind("guard/roles.json", guard / "roles.json", fit_inputs["roles"])
    roles = json.loads(sources["guard/roles.json"][0].read_text())
    if roles["zero_exposure"] is not True:
        raise ValueError("writer roles lack the zero-exposure admission")
    analog = guard / "analog"
    bind("guard/analog/meta.json", analog / "meta.json", fit_inputs["analog"])
    bank = json.loads(sources["guard/analog/meta.json"][0].read_text())
    if (bank["format"] != "casmi-writer-v5-v4-analogs-v1" or bank["roles"] != roles_digest
            or bank["pack_cohort_sha256"] != roles["cohort_sha256"] or set(bank["outputs"]) != set(OUTPUTS)):
        raise ValueError("guarded analog bank belongs to another fit role or has an incomplete schema")
    for name in OUTPUTS:
        if name.endswith(".npy"):
            bind(f"guard/analog/{name}", analog / name, bank["outputs"][name])

    pack = guard / "pack"
    bind("context/fit_guard.json", pack / "fit_guard.json", fit_inputs["writer_pack"])
    context_guard = json.loads(sources["context/fit_guard.json"][0].read_text())
    if context_guard["cohort_sha256"] != roles["cohort_sha256"]:
        raise ValueError("writer context belongs to another guarded cohort")
    evaluated_vocab = Path(evaluated["vocab"])
    evaluated_inputs = evaluated["inputs"]
    for name in CONTEXT_FILES + FORMULA_FILES:
        path = pack / name
        if receipt.file_identity(path)[:4] != roles["pack"][name][:4]:
            raise ValueError(f"guarded writer pack member changed: {name}")
        folder = "formulas" if name in FORMULA_FILES else "context"
        expected = CONTEXT_SHA256.get(name) or evaluated_inputs[str(evaluated_vocab.with_name(name))]
        bind(f"{folder}/{name}", path, expected)
    expected_adducts = [witness for path, witness in evaluated_inputs.items() if Path(path).name == "adducts.txt"]
    if not expected_adducts or any(witness != expected_adducts[0] for witness in expected_adducts):
        raise ValueError("the signed decode contains conflicting training adduct orders")
    bind("adducts.txt", adducts, expected_adducts[0])

    manifest = {
        "format": FORMAT,
        "files": {name: digest for name, (_, _, digest) in sorted(sources.items())},
        "checkpoint": checkpoint,
        "fit": fit_digest,
        "roles": roles_digest,
        "cohort_sha256": roles["cohort_sha256"],
        "decode_sha256": DECODE_SHA256,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as temporary:
        stage = Path(temporary) / "bundle"
        for name, (source, identity, _) in sources.items():
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            disk.clone(source, target)
            if receipt.raw_file_identity(source) != identity:
                raise ValueError(f"{name} changed while staging")
        receipt.write(stage / "bundle.json", manifest)
        stage.rename(out)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "guard", "decode", "adducts", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    manifest = stage(**vars(args))
    print(json.dumps({
        "bundle": receipt.file_digest(args.out / "bundle.json"),
        "files": len(manifest["files"]),
        "bytes": sum(digest["bytes"] for digest in manifest["files"].values()),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
