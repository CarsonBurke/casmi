import os
import subprocess
import tempfile
from pathlib import Path

import pytest

from casmi import disk


def _shares(path: Path) -> bool:
    """Whether every extent of `path` is shared with another file (FIEMAP's shared flag, as `filefrag` prints it)."""
    lines = subprocess.run(["filefrag", "-v", str(path)], check=True, capture_output=True, text=True).stdout.splitlines()
    extents = [line for line in lines if line.strip()[:1].isdigit() and ":" in line]
    return bool(extents) and all("shared" in line for line in extents)


def _can_reflink(where: Path) -> bool:
    probe = where / ".probe"
    probe.write_bytes(os.urandom(8192))
    try:
        return subprocess.run(["cp", "--reflink=always", probe, where / ".probe2"], capture_output=True).returncode == 0
    finally:
        for p in (probe, where / ".probe2"):
            p.unlink(missing_ok=True)


@pytest.fixture
def cow_dir(tmp_path):
    """A directory on a filesystem that shares extents: the test's own where it can (not on tmpfs), else one under the
    repository's .pytest_cache (the repository's filesystem); skips where neither can."""
    if _can_reflink(tmp_path):
        yield tmp_path
        return
    cache = Path(__file__).resolve().parents[2] / ".pytest_cache"
    cache.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as d:
        if not _can_reflink(Path(d)):
            pytest.skip("no filesystem here shares extents")
        yield Path(d)


def _tree(root: Path) -> Path:
    (root / "sub").mkdir(parents=True)
    (root / "a.bin").write_bytes(os.urandom(1 << 20))
    (root / "sub" / "b.bin").write_bytes(os.urandom(256 << 10))
    (root / "sub" / "b.bin").chmod(0o640)
    (root / "link").symlink_to("a.bin")
    os.utime(root / "a.bin", (1_000_000_000, 1_000_000_000))
    for f in (root / "a.bin", root / "sub" / "b.bin"):
        with open(f, "rb+") as fh:
            os.fsync(fh.fileno())  # extents allocated (not delayed), so FIEMAP reports them
    return root


def test_a_clone_shares_its_sources_extents_and_keeps_the_tree(cow_dir):
    src = _tree(cow_dir / "src")
    disk.clone(src, cow_dir / "dst")
    dst = cow_dir / "dst"
    for name in ("a.bin", "sub/b.bin"):
        assert (dst / name).read_bytes() == (src / name).read_bytes()
        assert _shares(src / name) and _shares(dst / name), f"{name} was copied, not shared"
    assert (dst / "link").is_symlink() and os.readlink(dst / "link") == "a.bin"
    assert (dst / "sub/b.bin").stat().st_mode & 0o777 == 0o640
    assert (dst / "a.bin").stat().st_mtime != 1_000_000_000  # its own times: a store's generation is its own

    disk.clone(src, cow_dir / "kept", keep_times=True)
    assert (cow_dir / "kept/a.bin").stat().st_mtime == 1_000_000_000  # the source's generation, for a frozen copy

    with pytest.raises(FileExistsError):
        disk.clone(src, dst)

    (cow_dir / "alias").symlink_to(src)
    disk.clone(cow_dir / "alias", cow_dir / "via")  # a tree given as a link: the tree it names
    assert not (cow_dir / "via").is_symlink() and (cow_dir / "via/sub/b.bin").read_bytes() == (src / "sub/b.bin").read_bytes()
    assert (cow_dir / "via/link").is_symlink()


@pytest.fixture
def flat_dir(tmp_path):
    """A directory on a filesystem that can't share extents: the test's own where it can't (a tmpfs /tmp), else one in
    /dev/shm (tmpfs; an mlq job's /tmp may be on disk); skips where neither is."""
    if not _can_reflink(tmp_path):
        yield tmp_path
        return
    shm = Path("/dev/shm")
    if not shm.is_dir():
        pytest.skip("no filesystem here lacks shared extents")
    with tempfile.TemporaryDirectory(dir=shm, prefix="casmi-test-") as d:
        if _can_reflink(Path(d)):
            pytest.skip("no filesystem here lacks shared extents")
        yield Path(d)


def test_a_clone_fails_loudly_where_extents_cannot_be_shared_unless_asked_to_copy(flat_dir):
    tmp_path = flat_dir
    src = _tree(tmp_path / "src")
    with pytest.raises(subprocess.CalledProcessError, match="reflink|clone|support"):
        disk.clone(src, tmp_path / "dst")  # cp's own message shown
    assert not (tmp_path / "dst").exists()  # nothing half-copied is left
    disk.clone(src, tmp_path / "dst", fallback=True)
    assert (tmp_path / "dst/sub/b.bin").read_bytes() == (src / "sub/b.bin").read_bytes()
    assert (tmp_path / "dst/link").is_symlink()  # a link inside a tree stays a link
    disk.clone(src / "link", tmp_path / "file", fallback=True)  # a file given as a link: the file it names
    assert not (tmp_path / "file").is_symlink() and (tmp_path / "file").read_bytes() == (src / "a.bin").read_bytes()
