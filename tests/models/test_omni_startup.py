"""`casmi.omni.startup`: staged warmup batches round-trip and refuse a changed file or a wrong buffer, and the
warm steps are the first step of each bucket, as `Run.prewarm` chose them before staging."""

import dataclasses
import os
from pathlib import Path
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
        cull_reads: int = 0

        def edges_path(self):
            return tmp_path / "edges"

        def read_edges(self):
            return []

    before = startup.binding(Cfg())
    assert startup.binding(Cfg(cull_reads=2)) == before  # where the cull reads changes no staged input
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
    for path in ("models/omni/data.py", "models/omni/startup.py", "models/omni/contracts.py", "models/e2s/kpack.py",
                 "models/e2s/ktrain.py", "core/molstore.py", "core/cache.py", "__init__.py", "models/omni/__init__.py",
                 "models/e2s/__init__.py"):
        assert path in closure, path
    for path in ("models/omni/train.py", "models/omni/model.py", "models/omni/query.py", "models/omni/emission.py",
                 "models/omni/evaluate.py"):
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


def _plan(seed: int):
    """A small plan with each kind of payload: an NLL `Stream`, a `UnitStream`, shapes, buckets and negatives."""
    from casmi.e2s import ktrain
    from casmi.omni import data as odata
    from casmi.omni.contracts import OmniShape

    rng = np.random.default_rng(seed)
    ints = lambda n: rng.integers(0, 50, n)  # noqa: E731
    nll = ktrain.Stream(item=ints(6), spec_off=np.arange(7), spec=ints(6), ends=np.array([3, 6]))
    units = odata.UnitStream(group=ints(2), m_off=np.array([0, 2, 4]), member=ints(4), truth=np.array([0, 1]),
                             deleted=np.zeros(4, bool), spec_off=np.arange(5), spec=ints(4),
                             c_off=np.array([0, 3, 5]), col=ints(5), ends=np.array([1, 2]))
    shape = OmniShape(**{f: 64 for f in ("rows", "row_len", "chunks", "chunk_len", "mols", "atoms", "bonds",
                                          "formulas", "frags", "codes", "uspectra", "upeaks", "spectra", "item_rows",
                                          "pairs", "peaks", "edges")}, units=4, cands=8)
    return odata.OmniPlan(nll=nll, rank=units, nll_shape=None, comb_shapes=(shape,), comb_bucket=np.array([0, 0]),
                          steps_per_epoch=2, nll_per_batch=3.0, units_per_batch=1.0, info={"seed": seed},
                          units="group", negatives=ints(4).reshape(2, 2))


def _same_plan(a, b) -> None:
    for name in ("nll", "rank"):
        for f in dataclasses.fields(getattr(a, name)):
            np.testing.assert_array_equal(getattr(getattr(b, name), f.name), getattr(getattr(a, name), f.name))
    np.testing.assert_array_equal(b.comb_bucket, a.comb_bucket)
    np.testing.assert_array_equal(b.negatives, a.negatives)
    assert (b.nll_shape, b.comb_shapes, b.info, b.units) == (a.nll_shape, a.comb_shapes, a.info, a.units)


@dataclasses.dataclass
class _Cfg:
    seed: int = 0
    cands: int = 8
    lr: float = 1.0  # never read by the build below
    groups: str = "g"
    init: str = ""  # a file the build never reads

    def scaled(self) -> int:  # a field read through a method is a read too
        return 2 * self.cands


@pytest.fixture
def plans(tmp_path, monkeypatch):
    data = {"groups": [1, 2]}  # the inputs' identities (`binding`'s "data"): a test rewrites them
    monkeypatch.setattr(startup, "binding", lambda cfg, setting_files=True: {"format": 2, "config": dataclasses.asdict(cfg),
                                                          "data": dict(data), "source": {"omni/data.py": "s"}})
    built = []

    def get(cfg, during=None):
        store = startup.PlanStore(tmp_path / "plans", cfg)

        def build():
            c = store.view
            built.append(c.seed)
            assert c.scaled() > 0 and c.groups
            if during is not None:
                during()
            return _plan(c.seed)
        return store.plan(build)

    return SimpleNamespace(get=get, built=built, data=data)


def test_a_plan_is_built_once_for_every_config_agreeing_on_what_its_build_read(plans):
    """The store keys a plan by its inputs and source (`binding` without the config) and by the values of the
    config fields its build read: a config differing elsewhere (a model field, say) reuses it, round-tripped
    whole; one differing in a field the build read, directly or through a method, builds its own; and so does one
    whose inputs changed."""
    first = plans.get(_Cfg())
    _same_plan(_plan(0), first)
    _same_plan(_plan(0), plans.get(_Cfg(lr=2.0)))
    assert plans.built == [0]
    plans.get(_Cfg(seed=1))
    plans.get(_Cfg(cands=4))
    assert plans.built == [0, 1, 0]
    _same_plan(_plan(1), plans.get(_Cfg(seed=1, lr=3.0)))
    assert plans.built == [0, 1, 0]
    plans.data["groups"] = [1, 3]
    plans.get(_Cfg())
    assert plans.built == [0, 1, 0, 0]


def test_a_stored_plan_whose_payload_changed_is_rebuilt(plans, tmp_path):
    """An entry whose payload no longer matches its manifest is refused, deleted and rebuilt in its place, so one
    damaged entry never fails every later run of its config."""
    plans.get(_Cfg())
    (payload,) = (tmp_path / "plans").glob("*/*/plan.npz")
    np.savez(payload, x=np.zeros(1))
    _same_plan(_plan(0), plans.get(_Cfg()))
    assert plans.built == [0, 0]
    _same_plan(_plan(0), plans.get(_Cfg()))
    assert plans.built == [0, 0]


def test_a_file_a_read_field_names_is_bound_by_its_identity_and_an_unread_ones_is_not(plans, tmp_path):
    """A field the build read that names a file binds the file's identity (rewritten in place: a new plan); a field
    it never read naming a file (`init`, say) binds nothing, so arms differing in it share one plan."""
    groups, a, b = (tmp_path / n for n in ("groups.parquet", "a.pt", "b.pt"))
    for f in (groups, a, b):
        f.write_bytes(b"x")
    plans.get(_Cfg(groups=str(groups), init=str(a)))
    plans.get(_Cfg(groups=str(groups), init=str(b)))
    assert plans.built == [0]
    groups.unlink()
    groups.write_bytes(b"yy")
    plans.get(_Cfg(groups=str(groups), init=str(a)))
    assert plans.built == [0, 0]


def test_a_plan_whose_inputs_changed_while_built_is_served_not_stored(plans, tmp_path):
    """Inputs rewritten during the build: the plan serves the run that built it (as one built without the store
    would) and is not stored, so the next run builds afresh."""
    def rewrite():
        plans.data["groups"] = [9]
    _same_plan(_plan(0), plans.get(_Cfg(), during=rewrite))
    assert not list((tmp_path / "plans").glob("*/*/manifest.json"))
    plans.get(_Cfg())
    plans.get(_Cfg())
    assert plans.built == [0, 0]


def test_recording_sees_each_field_read_however_it_is_read():
    """`recording`'s view reads as its config does, and lists every field read: directly, through a method, and on
    a config `replace` derives from it (which reads every field it copies)."""
    view, seen = startup.recording(_Cfg(seed=3))
    assert view.seed == 3 and seen == {"seed"}
    assert view.scaled() == 16 and seen == {"seed", "cands"}
    assert dataclasses.asdict(view) == dataclasses.asdict(_Cfg(seed=3)) and seen == {"seed", "cands", "lr", "groups", "init"}
    view, seen = startup.recording(_Cfg())
    assert dataclasses.replace(view, lr=5.0).scaled() == 16 and {"seed", "cands", "groups"} <= seen


def test_the_read_precision_switch_binds_no_staged_input(tmp_path, monkeypatch):
    """`fp32_reads` changes what the full reads add, never the plan, the steps or the staged reader batches (staged
    for both precisions): it is not in the binding, so either setting trains from one staged cache."""
    from casmi.omni.train import OConfig

    monkeypatch.setattr(startup, "file_tree", lambda path: [])
    monkeypatch.setattr(Path, "exists", lambda self: True)
    a, b = (startup.binding(OConfig(fp32_reads=v)) for v in (False, True))
    assert "fp32_reads" not in a["config"] and a == b


def test_short_staged_profile_window_keeps_the_full_plan(cache):
    plan = _plan(0)
    cfg = SimpleNamespace(steps=2, boundary=2, arm="full")
    contents = np.asarray([12, 24, 36], np.uint8)
    blob = startup.step_codec().compress(contents)

    def first_step():
        yield 0, 0, len(contents), blob

    staged = cache.save_steps(0, first_step, None, plan, cfg, stop=1)
    assert staged.stop == 1
    assert np.array_equal(staged.load(0, len(contents)).numpy(), contents)
    with pytest.raises(FileNotFoundError):
        cache.open_steps(0)
    with pytest.raises(ValueError, match="does not hold"):
        staged.check(plan, cfg)
