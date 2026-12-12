"""Split mounts must select a single authenticated set, including on older Kaggle paths."""

import hashlib
import json

import pytest

from scripts.discovery import observed_upgrade_launcher as module


def put(root, name, payload=None):
    data = payload or name.encode()
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def split(tmp_path, monkeypatch):
    def make(qualified):
        base = tmp_path / "input"
        kernels = base / "notebooks" / "owner" if qualified else base
        datasets = base / "datasets" / "owner" if qualified else base
        competitions = base / "competitions" if qualified else base
        test = competitions / module.COMPETITION
        presence = kernels / "presence-output"
        physical = kernels / "physical-output"
        residual = datasets / "static" / ("residual" if qualified else "")
        reader = datasets / "weights" / ("reader" if qualified else "")
        put(test, "test.parquet")
        put(test, "sample_submission.csv")
        monkeypatch.setattr(module, "RESIDUAL", put(residual, "mount.json"))
        pins = dict(
            presence=put(presence, "presence/receipt.json"),
            graph=put(physical, "graph/identity.json"),
            identity=put(physical, "identity/identity.json"),
            launcher=put(reader, "run.py"),
            source=put(reader, "serve.bin"),
        )
        for name in module.PHYSICAL - {"graph", "identity"}:
            put(physical, name)
        for name in module.WEIGHTS - {"wheels"}:
            put(residual, name)
        put(residual, "wheels/one.whl")
        put(presence, "presence/blocks.zst")
        if qualified:
            pins.update(contract=dict(arm="separated", mode="hierarchy", density="fixed"))
            put(reader, "density/density.npz")
        put(reader, "reader.pt")
        sizes = {
            str(p.relative_to(root)).replace("serve.bin", "serve.zip"): p.stat().st_size
            for root in (presence, physical, residual, reader)
            for p in root.rglob("*")
            if p.is_file() and p.name != "mount.json"
        }
        doc = dict(pins=pins, sizes=sizes)
        monkeypatch.setattr(module, "PIN", put(reader, "manifest.json", json.dumps(doc).encode()))
        return base, reader, physical

    return make


@pytest.mark.parametrize("qualified", (False, True))
def test_split_outputs_by_digest(split, tmp_path, qualified):
    source, reader, _ = split(qualified)
    *mounts, doc, test = module.paths(source)
    launcher = module.assemble(*mounts, doc, tmp_path / "overlay")
    cmd = module.command(launcher, test, tmp_path / "out", doc)
    assert cmd[cmd.index("--arm") + 1] == ("separated" if qualified else "independent")
    assert cmd[cmd.index("--transport") + 1] == ("hierarchy" if qualified else "cross")
    assert (launcher.parent / "serve.zip").resolve() == reader / "serve.bin"
    assert not (launcher.parent / "presence/blocks.zst").is_symlink()


def test_duplicate_and_unmatched_sources(split):
    source, _, physical = split(False)
    put(source / "shadow", "graph/identity.json")
    with pytest.raises(ValueError, match="exactly one"):
        module.paths(source)
    put(source / "shadow", "graph/identity.json", b"old")
    put(physical, "identity/identity.json", b"stale")
    with pytest.raises(ValueError, match="inventory"):
        module.paths(source)


@pytest.mark.parametrize("broken", ("group_off.npy", "serve.bin", "reader.pt"))
def test_invalid_assembly_rejected(split, tmp_path, broken):
    source, reader, _ = split(True)
    *mounts, doc, _ = module.paths(source)
    put(reader, broken, b"bad!" if broken != "serve.bin" else b"x" * len("serve.bin"))
    with pytest.raises(ValueError):
        module.assemble(*mounts, doc, tmp_path / "overlay")


def test_residual_prep_markers_do_not_shadow_kernel_outputs(split):
    source, _, _ = split(False)
    residual = source / "datasets/static"
    residual.parent.mkdir()
    (source / "static").rename(residual)
    for item in ("graph/identity.json", "presence/receipt.json"):
        put(residual / "PREP", item)
    assert module.paths(source)[3] == residual
