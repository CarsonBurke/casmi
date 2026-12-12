"""Check transport invariants without a Kaggle mount or large assets."""

import hashlib
import io
import json
import tarfile

import pytest

from scripts.discovery import observed_physical_delivery as stage
from scripts.discovery import observed_physical_kaggle as mounted


@pytest.mark.parametrize("offset", range(0, 4096, 512))
def test_pax_large_extent(offset):
    size = 18_186_105_604
    hdr = stage.header("presence/blocks.zst", size, offset)
    assert (offset + len(hdr)) % 4096 == 0
    with tarfile.open(fileobj=io.BytesIO(hdr), mode="r:") as archive:
        info = archive.next()
        assert info.size == size and info.name == "presence/blocks.zst" and info.offset_data == len(hdr)


def sha(x):
    return hashlib.sha256(x).hexdigest()


@pytest.mark.parametrize("layout", ["", "datasets/owner/"])
@pytest.mark.parametrize("nested", [False, True])
def test_mount_reject_conflict(tmp_path, monkeypatch, layout, nested):
    root = tmp_path / "mount"
    base = root / layout / "bank" / ("catalogue" if nested else "")
    patch = root / layout / "model" / ("reader" if nested else "")
    (base / "presence").mkdir(parents=True)
    patch.mkdir(parents=True)
    query = root / "competitions" / mounted.COMPETITION / "test.parquet"
    query.parent.mkdir(parents=True)
    query.touch()
    receipt = b"sealed"
    code = b"zip"
    launcher = b"run"
    (base / "presence/receipt.json").write_bytes(receipt)
    (patch / "serve.bin").write_bytes(code)
    (patch / "run.py").write_bytes(launcher)
    doc = dict(
        pins=dict(presence=sha(receipt), launcher=sha(launcher), source=sha(code)),
        sizes={"presence/receipt.json": len(receipt), "serve.zip": len(code), "run.py": len(launcher)},
    )
    marker = json.dumps(doc).encode()
    (patch / "manifest.json").write_bytes(marker)
    monkeypatch.setattr(mounted, "PIN", sha(marker))
    assert mounted.paths(root) == (base, patch, doc, query)
    assembled = tmp_path / "program"
    result = mounted.assemble(base, patch, doc, assembled)
    assert result.read_bytes() == launcher
    assert (assembled / "serve.zip").read_bytes() == code
    assert not (assembled / "presence/receipt.json").is_symlink()
    (base / "run.py").write_bytes(launcher)
    with pytest.raises(ValueError, match="ambiguous"):
        mounted.assemble(base, patch, doc, tmp_path / "duplicate")
    (base / "run.py").unlink()
    (patch / "serve.bin").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Changed release"):
        mounted.assemble(base, patch, doc, tmp_path / "tamper")
    other = root / "other"
    other.mkdir()
    (other / "manifest.json").write_bytes(marker)
    with pytest.raises(ValueError, match="found 2"):
        mounted.paths(root)
