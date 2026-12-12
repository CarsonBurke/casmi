"""Only the tiny two-store fixture, including out-of-role sentinel acquisitions."""

import hashlib
import json
import pickle
from contextlib import suppress
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from test_discovery_panel_spectra import stores as stores

from scripts.discovery import panel_allowlist as allowed
from scripts.discovery import panel_ancestry as ancestry
from scripts.discovery import panel_spectra as spectra
from scripts.discovery import panel_spectra_issue
from scripts.discovery import panel_training as training


@pytest.fixture
def declaration(stores, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("fit.py").write_text("trainer()\n")
    return dict(
        producer=Path("fit.py"),
        roles={"fit": (allowed.ROOT / allowed.PAIRS).relative_to(tmp_path)},
        parents={},
        output=Path("weights.npy"),
        receipt=Path("release.json"),
        schedule=("fit",),
    )


def _assign(role, *rows):
    path = Path(role + ".rows")
    path.write_bytes(np.asarray(rows, dtype="<u4").tobytes())
    return path


def _fit(config, callback, pin=None):
    if pin is None:
        pin = training.plan_sha256(**config)
    return training.fit(train=callback, expected_plan_sha256=pin, **config)


def _mean(steps):
    total, count = 0, 0
    for step in steps:
        total += step.batch.precursor_mz.sum()
        count += len(step.batch)
    return lambda stream: np.save(stream, total / count)


def _empty():
    assert not any(Path(p).exists() for p in ("weights.npy", "release.json", "release.json.training.json"))


def _mixed_block(monkeypatch):
    monkeypatch.setattr(spectra, "OWNERS_PER_BLOCK", 2)
    raw = panel_spectra_issue.proof()
    spectra.RELEASE.write_bytes(raw)
    monkeypatch.setattr(spectra, "RECEIPT_SHA", hashlib.sha256(raw).hexdigest())


def test_real_sampler_mixed_owner_blocks_complete_native_projection(declaration, monkeypatch):
    _mixed_block(monkeypatch)
    fit = _assign("fit", (1, 2), (4, 2))
    selection = _assign("selection", (3, 4))
    declaration.update(
        roles={"fit": fit, "selection": selection, "donor": fit},
        schedule=("donor", "fit", "selection", "fit"),
    )
    calls = []

    def trainer(steps):
        for step in steps:
            b = step.batch
            calls.append((step.role, step.epoch, step.block))
            if step.role == "selection":
                assert b.scan.tolist() == [3] and b.owners.tolist() == [4]
                assert b.mz.tolist() == [6, 7] and b.peak_off.tolist() == [0, 2]
                assert b.ce[:, 0].tolist() == [18]
            else:
                assert b.scan.tolist() == [1, 4] and b.owners.tolist() == [2]
                assert b.mz.tolist() == [2, 3, 8, 9] and b.peak_off.tolist() == [0, 2, 4]
                assert b.ce[:, 0].tolist() == [6, 24]
            for a in (b.mz, b.ce, b.mol_id, b.owner_offsets, b.intensity):
                assert not a.flags.writeable
            native = b.writer(None)
            np.testing.assert_array_equal(native.s_pmz, b.precursor_mz)
            np.testing.assert_array_equal(native.s_ce, b.ce)
            np.testing.assert_array_equal(native.peak_off, b.peak_off)
        return lambda stream: np.save(stream, len(calls))

    parent = _fit(declaration, trainer)
    assert calls == [("donor", 0, 0), ("fit", 0, 0), ("selection", 0, 0), ("fit", 1, 0)]
    assert np.load(parent.artifact, allow_pickle=False) == 4
    receipt = json.loads(parent.receipt.read_bytes())
    assert receipt["producer"]["sha256"] == training.plan_sha256(**declaration)
    assert ancestry.verify({"writer": parent}, **spectra.observed_sources()) == {
        "writer": hashlib.sha256(parent.artifact.read_bytes()).hexdigest()
    }


def test_effective_measurement_identical_after_regrouping(declaration, monkeypatch):
    first = _fit(declaration, _mean)
    _mixed_block(monkeypatch)
    declaration.update(output=Path("merged.npy"), receipt=Path("merged.json"))
    second = _fit(declaration, _mean)
    assert first.artifact.read_bytes() == second.artifact.read_bytes()
    assert np.load(second.artifact, allow_pickle=False) == (200 + 500 + 400) / 3


def test_clean_parent_can_seed_a_fresh_product(declaration):
    teacher = _fit(declaration, _mean)
    declaration.update(parents={"teacher": teacher}, output=Path("student.npy"), receipt=Path("student.json"))

    def student(steps):
        old = np.load(teacher.artifact, allow_pickle=False)
        value = old + sum(step.batch.intensity.sum() for step in steps)
        return lambda stream: np.save(stream, value)

    model = _fit(declaration, student)
    assert np.load(model.artifact, allow_pickle=False) == pytest.approx((1100 / 3) + 38)
    ancestry.verify({"model": model}, **spectra.observed_sources())
    Path("release.json.training.json").write_text("{}")
    with pytest.raises(ValueError):
        ancestry.verify({"model": model}, **spectra.observed_sources())


@pytest.mark.parametrize("case", ["wrong_pin", "removed", "artifact", "recipe"])
def test_reject_parent_changes_before_dispatch(declaration, case):
    parent = _fit(declaration, _mean)
    declaration.update(
        parents={"warm_start": parent}, output=Path("student.npy"), receipt=Path("student.json")
    )
    pin = training.plan_sha256(**declaration)
    if case == "wrong_pin":
        declaration["parents"]["warm_start"] = replace(parent, receipt_sha256="0" * 64)
    elif case == "removed":
        declaration["parents"].clear()
    elif case == "artifact":
        parent.artifact.write_bytes(b"other teacher")
    else:
        Path("release.json.training.json").write_bytes(b"other recipe")
    with pytest.raises(ValueError):
        _fit(declaration, lambda _: pytest.fail("training started"), pin)
    assert not Path("student.npy").exists() and not Path("student.json.training.json").exists()


@pytest.mark.parametrize("case", ["none", "one", "close", "swallow", "pickle", "error", "last"])
def test_partial_or_restored_epoch_cannot_publish(declaration, case):
    declaration["schedule"] = ("fit", "fit")
    captured = []

    def partial(steps):
        captured.append(steps)
        if case != "none":
            next(steps)
        if case == "close":
            steps.close()
        if case == "pickle":
            with pytest.raises(TypeError):
                pickle.dumps(steps)
        if case == "error":
            raise ValueError("trainer stopped")
        if case == "swallow":
            with suppress(RuntimeError):
                steps.throw(RuntimeError("interrupt"))
        if case == "last":
            for _ in range(3):
                next(steps)
        return lambda _: pytest.fail("serialized an incomplete read")

    with pytest.raises(ValueError, match="incomplete training iteration|trainer stopped"):
        _fit(declaration, partial)
    with pytest.raises(StopIteration):
        next(captured[0])
    _empty()


@pytest.mark.parametrize("case", ["split", "cross", "outside", "owner", "unvisited", "restored", "reordered"])
def test_reject_role_and_plan_drift_before_training(declaration, case):
    pin = None
    if case == "split":
        declaration["roles"] = {"fit": _assign("fit", (1, 2))}
    elif case == "cross":
        declaration["roles"]["selection"] = _assign("selection", (3, 4))
        declaration["schedule"] = ("fit", "selection")
    elif case == "outside":
        declaration["roles"] = {"fit": _assign("fit", (0, 2), (4, 2))}
    elif case == "owner":
        declaration["roles"] = {"fit": _assign("fit", (1, 4))}
    elif case == "unvisited":
        declaration["roles"]["selection"] = _assign("selection", (3, 4))
    elif case == "restored":
        pin = training.plan_sha256(**declaration)
        declaration["schedule"] = ("fit", "fit")
    else:
        declaration["roles"]["reference"] = _assign("reference", (3, 4))
        declaration["schedule"] = ("reference", "fit")
        pin = training.plan_sha256(**declaration)
        declaration["schedule"] = ("fit", "reference")
    with pytest.raises(ValueError):
        _fit(declaration, lambda _: pytest.fail("unexpected dispatch"), pin)
    _empty()


@pytest.mark.parametrize("case", ["wrong_block", "reversed", "repeated", "offset"])
def test_independent_orientation_check_after_source_read(declaration, monkeypatch, case):
    original = spectra.TrainingSpectra.__getitem__

    def wrong(self, index):
        batch = original(self, 0)
        if case == "wrong_block":
            return batch
        if case == "reversed":
            return replace(batch, scan=batch.scan[::-1])
        if case == "repeated":
            return replace(batch, scan=np.repeat(batch.scan[0], 2))
        return replace(batch, owner_offsets=np.array([0, 1, 2]))

    monkeypatch.setattr(spectra.TrainingSpectra, "__getitem__", wrong)
    with pytest.raises(ValueError, match="orientation"):
        _fit(declaration, _mean)
    _empty()


@pytest.mark.parametrize("case", ["write_error", "source", "recipe", "empty"])
def test_serializer_and_input_drift_cannot_publish(declaration, case):
    def trainer(steps):
        for _ in steps:
            pass

        def write(stream):
            if case == "empty":
                return
            stream.write(b"candidate")
            if case == "write_error":
                raise ValueError("interrupted")
            if case == "source":
                declaration["producer"].write_text("other trainer")
            if case == "recipe":
                Path("release.json.training.json").write_bytes(b"different recipe")

        return write

    with pytest.raises(ValueError):
        _fit(declaration, trainer)
    _empty()


def test_existing_release_is_never_overwritten(declaration):
    parent = _fit(declaration, _mean)
    with pytest.raises(ValueError, match="fresh"):
        _fit(declaration, lambda _: pytest.fail("refit over existing artifact"))
    ancestry.verify({"writer": parent}, **spectra.observed_sources())


def test_changed_parent_reference_during_fit_cannot_issue(declaration):
    parent = _fit(declaration, _mean)
    declaration.update(parents={"teacher": parent}, output=Path("student.npy"), receipt=Path("student.json"))

    def trainer(steps):
        declaration["parents"].clear()
        seen = sum(len(step.batch) for step in steps)
        return lambda f: np.save(f, seen)

    with pytest.raises(ValueError, match="changed producer inputs"):
        _fit(declaration, trainer)
    assert not Path("student.npy").exists()


def test_each_epoch_must_deliver_every_signed_role_row(declaration, monkeypatch):
    declaration["schedule"] = ("fit", "fit")
    project = training._subset
    calls = 0

    def shortened(batch, keep, counts):
        nonlocal calls
        calls += 1
        projected = project(batch, keep, counts)
        if calls == 3:
            # A valid individual batch is still an invalid second pass.
            return replace(projected, scan=projected.scan[:1], mol_id=projected.mol_id[:1])
        return projected

    monkeypatch.setattr(training, "_subset", shortened)
    with pytest.raises(ValueError, match="incomplete training epoch"):
        _fit(declaration, _mean)
    _empty()


def test_repeated_epoch_revalidates_measured_bytes(declaration):
    declaration["schedule"] = ("fit", "fit")

    def trainer(steps):
        for step in steps:
            if step.epoch == 0 and step.block == 1:
                mz = np.load(spectra.CORPUS / "mz.npy", mmap_mode="r+")
                mz[2] += 1
                mz.flush()
        pytest.fail("stale measurement accepted")

    with pytest.raises(ValueError, match="acquisition content"):
        _fit(declaration, trainer)
    _empty()
