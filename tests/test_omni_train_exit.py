"""A `train` stage exits nonzero only when a kill line stopped its run, so mlq's `--after-success` dependents don't
start on a run that never finished."""

from types import SimpleNamespace

import pytest

from casmi.omni import train as T


def _main_with(monkeypatch, status: str) -> None:
    args = SimpleNamespace(defer_read_warmup=False, time_first_step=False, startup_cache=None)
    monkeypatch.setattr(T, "parse", lambda: ("train", object(), args))
    monkeypatch.setattr(T, "use_expandable_segments", lambda: None)
    monkeypatch.setattr(T, "use_blocking_sync", lambda: None)  # a CUDA call: no device in a CPU job (cpujob)
    monkeypatch.setattr(T, "train", lambda cfg, **kw: {"status": status})
    T.main()


def test_killed_run_exits_with_exit_killed(monkeypatch):
    with pytest.raises(SystemExit) as e:
        _main_with(monkeypatch, "killed")
    assert e.value.code == T.EXIT_KILLED != 0


@pytest.mark.parametrize("status", ["done", "culled", "paused"])
def test_finished_culled_or_paused_run_exits_zero(monkeypatch, status):
    _main_with(monkeypatch, status)


def test_sealed_fit_checks_current_role_files(tmp_path):
    from casmi import receipt

    manifest = tmp_path / "manifest.json"
    members = tmp_path / "members.parquet"
    cands = tmp_path / "cands.parquet"
    mined = tmp_path / "lists.parquet"
    s2 = tmp_path / "s2.parquet"
    (tmp_path / "spectra").mkdir()
    roles = {"members": members, "cands": cands, "mined": mined, "s2": s2,
             "spectra_offsets": tmp_path / "spectra/off.npy"}
    for name, path in roles.items():
        path.write_text(name)
    (tmp_path / "packed").mkdir()
    (tmp_path / "packed" / "packed.json").write_text('{"rows_id": "fixture"}')
    receipt.write(manifest, {"format": "omni-kinetic-fit-v1", "zero_exposure": True, "packed_rows": "fixture",
                             "spectra": {"off.npy": {"identity": T.startup.file_identity(roles["spectra_offsets"])}},
                             "packed_files": {"packed.json": T.startup.file_identity(tmp_path / "packed" / "packed.json")},
                             "training": {role: receipt.file_digest(path) for role, path in roles.items()}})
    cfg = T.OConfig(groups=str(tmp_path), sel=str(tmp_path), mined=str(mined), sealed_fit=str(manifest),
                    exclude="", prior="none", phase_b=0, alphas=(1.0,), steps=100, read_every=10)
    assert cfg.read_steps() == [100]
    assert T.fit_binding(cfg) == receipt.file_digest(manifest)
    members.write_text("different")
    with pytest.raises(ValueError, match="physical fit roles"):
        T.fit_binding(cfg)
