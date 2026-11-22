"""`casmi.omni.startup`: staged warmup batches round-trip and refuse a changed file or a wrong buffer, and the
warm steps are the first step of each bucket, as `Run.prewarm` chose them before staging."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from casmi.omni import startup


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(startup, "binding", lambda cfg: {"format": 1, "config": {"x": 1}})
    c = startup.Cache(tmp_path, cfg=None)
    c.path.mkdir()
    return c


def test_staged_batches_round_trip(cache):
    bufs = {"train-1-0": torch.arange(16, dtype=torch.uint8), "train-1-7": torch.full((16,), 3, dtype=torch.uint8)}
    cache.save_batches("train-0", lambda: iter(bufs.items()), cfg=None)
    w = cache.open_batches("train-0")
    for name, buf in bufs.items():
        assert torch.equal(w.load(name, 16), buf)
    cache.save_batches("train-0", lambda: pytest.fail("a staged group is not packed again"), cfg=None)


def test_a_changed_or_misshapen_batch_is_refused(cache):
    cache.save_batches("readers", lambda: iter({"reader-0-0": torch.zeros(8, dtype=torch.uint8)}.items()), cfg=None)
    w = cache.open_batches("readers")
    with pytest.raises(ValueError, match="wrong static buffer"):
        w.load("reader-0-0", 9)
    f = cache.path / "readers/reader-0-0.npy"
    np.save(f, np.ones(8, np.uint8))
    os.utime(f, ns=(1, 1))
    with pytest.raises(ValueError, match="changed"):
        w.load("reader-0-0", 8)


def test_a_group_is_bound_to_its_plan(cache, tmp_path, monkeypatch):
    cache.save_batches("train-0", lambda: iter({"a": torch.zeros(4, dtype=torch.uint8)}.items()), cfg=None)
    monkeypatch.setattr(startup, "binding", lambda cfg: {"format": 1, "config": {"x": 2}})
    other = startup.Cache(tmp_path, cfg=None)
    other.path.mkdir()
    (other.path / "train-0").symlink_to(cache.path / "train-0")
    with pytest.raises(ValueError, match="different plan"):
        other.open_batches("train-0")


def test_warm_steps_are_each_buckets_first_step():
    plan = SimpleNamespace(comb_bucket=np.array([2, 0, 2, 1, 0, 1]))
    # Before staging: np.unique over the phase's buckets, each at its first step in the phase.
    for start, stop in ((0, 6), (2, 6), (4, 5)):
        buckets = plan.comb_bucket[start:stop]
        expect = [(b, start + int(np.flatnonzero(buckets == b)[0])) for b in np.unique(buckets).tolist()]
        assert list(startup.warm_steps(plan, start, stop, True)) == expect
    assert list(startup.warm_steps(plan, 3, 6, False)) == [(0, 3)]  # no rank: one shape, the phase's first step


def test_phases_start_at_the_cursor():
    cfg = SimpleNamespace(boundary=10, steps=30, arm="full")
    assert startup.phases(cfg) == [("A", 0, 10, True), ("B", 10, 30, False)]
    assert startup.phases(cfg, 14) == [("A", 14, 10, True), ("B", 14, 30, False)]


def test_a_setting_naming_a_file_binds_its_identity(tmp_path, monkeypatch):
    """A file named by any setting (say a table of members to hold), not only the listed inputs, is bound by its
    identity: rewriting it in place, path unchanged, gives another binding and so another cache. So are the
    acquisition curves (a directory) and its target's file (`FILE:SET`), whose variants the stored steps hold."""
    from dataclasses import dataclass

    monkeypatch.setattr(startup, "CORPUS", tmp_path / "corpus")
    for name in ("groups/a", "sel", "edges", "fwd", "base/prepare.json", "hold.parquet", "acq/curve.npy",
                 "target.json"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("0")

    @dataclass
    class Cfg:
        groups: str = str(tmp_path / "groups")
        sel: str = str(tmp_path / "sel")
        fwd: str = str(tmp_path / "fwd")
        base_dir: str = str(tmp_path / "base")
        hold: str = str(tmp_path / "hold.parquet")
        mined: str = ""
        pin_shapes: str = ""
        acquire: str = ""
        acquire_target: str = ""
        lattice: bool = False
        emission: str = "rung1"

        def edges_path(self):
            return tmp_path / "edges"

        def read_edges(self):
            return []

    before = startup.binding(Cfg())
    assert str((tmp_path / "hold.parquet").resolve()) in before["data"]
    (tmp_path / "hold.parquet").write_text("1")
    assert startup.binding(Cfg())["data"] != before["data"]
    augmented = Cfg(acquire=str(tmp_path / "acq"), acquire_target=f"{tmp_path / 'target.json'}:np")
    for name in ("acq/curve.npy", "target.json"):
        before = startup.binding(augmented)["data"]
        (tmp_path / name).write_text("1")
        assert startup.binding(augmented)["data"] != before, name


def test_the_source_bound_is_the_data_paths():
    """The plan and steps are bound to the modules that make them (`source_closure`: the plan builder and collators
    with every casmi module they import, the packing) and to the trainer's glue by its source (`glue_source`), not to
    the model, the trainer or the evaluation."""
    closure = startup.source_closure()
    for path in ("omni/data.py", "omni/startup.py", "omni/contracts.py", "e2s/kpack.py", "e2s/ktrain.py", "molstore.py",
                 "cache.py", "__init__.py", "omni/__init__.py", "e2s/__init__.py"):
        assert path in closure, path
    for path in ("omni/train.py", "omni/model.py", "omni/query.py", "omni/emission.py", "omni/evaluate.py"):
        assert path not in closure, path
    glue = startup.glue_source()
    assert set(glue) == set(startup.GLUE)
    assert startup.glue_source(("casmi.omni.startup:phases",)) != startup.glue_source(("casmi.omni.startup:read_key",))


def test_a_warmup_group_is_staged_per_source(cache):
    """A group bound to source (the readers': `package_source`) is staged once per source, each its own directory: a
    prepare under edited source leaves the group a live trainer still reads alone."""
    make = lambda v: lambda: iter({"r": torch.full((4,), v, dtype=torch.uint8)}.items())  # noqa: E731
    cache.save_batches("readers", make(1), cfg=None, source={"a.py": "1"})
    first = cache.open_batches("readers", {"a.py": "1"})
    with pytest.raises(FileNotFoundError, match="source"):
        cache.open_batches("readers", {"a.py": "2"})
    cache.save_batches("readers", make(2), cfg=None, source={"a.py": "2"})
    assert torch.equal(first.load("r", 4), torch.full((4,), 1, dtype=torch.uint8))
    assert torch.equal(cache.open_batches("readers", {"a.py": "2"}).load("r", 4), torch.full((4,), 2, dtype=torch.uint8))
    cache.save_batches("readers", make(3), cfg=None, source={"a.py": "1"})  # staged already: kept
    assert torch.equal(cache.open_batches("readers", {"a.py": "1"}).load("r", 4), torch.full((4,), 1, dtype=torch.uint8))
    with pytest.raises(FileNotFoundError):
        cache.open_batches("readers")
