"""Replay a signed H1 prefix with the sealed package and empty cache under python -I."""

import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

ROOT = Path("data/tmp/discovery_v13_portable_geometry_20261212").resolve()
PIN = "812f1702e1e6e02ec3aa97dc936fcba992841f2e0ca77b1372121a4f09391f38"


def run(tmp):
    if not sys.flags.isolated or "casmi" in sys.modules:
        raise ValueError("use isolated Python")
    sys.path.insert(0, str(Path(__file__).parent.parent))
    import v13_portable_ion_verify as verify

    check, data = verify.checked, verify.DATA
    stage = verify.ROOT / "candidate"
    doc = json.loads(check(stage / "release.json", PIN).read_bytes())
    for k, h in doc["files"].items():
        check(stage / "ion" / k, h)
    sys.path[:0] = [str(stage), str(verify.FROZEN)]
    os.environ.update(CASMI_SRC=str(verify.FROZEN), CASMI_CACHE_ROOT=tmp)
    os.environ.pop("CASMI_INVERSE_CATALOGUE", None)
    from casmi import usage

    if not Path(usage.__file__).is_relative_to(verify.FROZEN):
        raise ValueError("shadowed")
    with usage.Scope() as scope:
        import v13_portable_geometry_check as compare
        from ion import geometry

        _, _, _, _, idx, top, original, _ = verify.inputs()
        pos = top[idx].ravel()
        names = original["smiles"].gather(pos).to_list()
        result = geometry.build(names, np.arange(len(names), dtype=np.int64).reshape(-1, 15), device="cpu")

        def load(path, digest):
            with np.load(check(path, digest)) as f:
                return SimpleNamespace(**dict(f))

        def receipt(path, pin):
            return json.loads(check(path, pin).read_bytes())

        base = data / "discovery_atom_literal_20261212"
        files = receipt(
            base / "inputs.json", "a12a1243d2718df763052a1a2df136d12279bb7965727928a2c33852b34d3f5a"
        )["files"]
        graph = load(base / "graphs.npz", files["graphs"])
        ids = load(base / "h1.npz", files["h1"]).index[pos]
        one = data / "discovery_atom_local_20261212"
        two = data / "discovery_atom_literal_two_20261212"
        three = data / "discovery_atom_three_20261212/literal"
        a = receipt(one / "bridges.json", "9c144199ceb3071308ce8efb6d30406c4083b0f6011dc22c7253961ab9047664")
        b = receipt(two / "pairs.json", "f572fd16ca2e0c922fd83669c820be003229e26014d43e4f5f7963de664bfd51")
        c = receipt(
            three / "receipt.json", "1cb3e26deaded7f49c1c48a05c6bc19eaf44717a98948f54f50b5e95291dd944"
        )
        ref = (
            graph,
            load(one / "bridges.npz", a["sha256"]),
            load(two / "pairs.npz", b["sha256"]),
            SimpleNamespace(
                **{
                    k: np.memmap(check(three / k, c["files"][k]), mode="r", dtype=dtype)
                    for k, dtype in (("offsets", "i4"), ("path", "i4"), ("mass", "f4"))
                }
            ),
        )
        compare.compare(names, dict(zip(names, ids, strict=True)), ref, result)
        print(usage.process())
    print(scope.report())


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as directory:
        run(directory)
