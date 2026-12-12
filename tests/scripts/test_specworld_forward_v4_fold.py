from contextlib import nullcontext
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from casmi import receipt
from casmi.forward.model import ForwardModel
from casmi.training import ema_decay
from scripts.fwd_cascade.train import OptCfg, fit_config
from scripts.specworld import forward_v4_fold as fold


class TinyEpoch(SimpleNamespace):
    def __len__(self):
        return 2


@pytest.fixture
def prepared_fold(tmp_path, monkeypatch):
    prepared = tmp_path / "prepared"
    (prepared / "epoch").mkdir(parents=True)
    proof = prepared / "manifest.json"
    receipt.write(proof, {"held_fold": 0})
    binding = {name: {"sha256": digest} for name, digest in fold.ARCHIVED_INPUTS.items()}
    sidecar = SimpleNamespace(digest=binding["fit_peak_features"])
    parent = SimpleNamespace(source={"kinetic_counts": "original"})
    plan = SimpleNamespace(
        binding=binding, parent=parent, features=tmp_path / "peaks", scans=np.array([1, 4, 9]),
        ancestry=pl.DataFrame({"group": ["g2", "g3"], "family": ["f2", "f3"]}),
    )
    epoch = TinyEpoch(adducts=("[M+H]+",), receipt={"sha256": "fold-tape"}, source=parent.source | {"selection": binding})
    monkeypatch.setattr(fold, "open_prepared", lambda data, path: (plan, epoch, sidecar))
    return proof, plan, epoch, sidecar


def test_archive_and_matching_capacities_must_be_inherited(tmp_path, prepared_fold):
    proof, plan, epoch, sidecar = prepared_fold
    assert fold._open_fold(tmp_path, proof) == (plan, epoch, sidecar)
    epoch.source["kinetic_counts"] = "different counts"
    with pytest.raises(ValueError, match="changed the archived"):
        fold._open_fold(tmp_path, proof)
    epoch.source["kinetic_counts"] = "original"
    plan.binding["full_epoch"] = {"sha256": "different epoch"}
    with pytest.raises(ValueError, match="changed the archived"):
        fold._open_fold(tmp_path, proof)


def test_fit_contract_and_sealed_endpoint(tmp_path, monkeypatch, prepared_fold):
    proof, plan, epoch, sidecar = prepared_fold
    out = tmp_path / "fit"
    opt = OptCfg()

    def native_fit(audit, tape, features, admission, output, workers, **kwargs):
        assert workers == 2
        assert kwargs["epochs"] == 12
        assert kwargs["model_factory"] is ForwardModel
        assert kwargs["matching_law"] == "monoisotopic"
        assert kwargs["throughput"] is not None
        reader = kwargs["admission_reader"]
        assert reader(audit, tape, features, admission) == (epoch, 2, 3, sidecar)
        with pytest.raises(ValueError, match="outside the signed complement"):
            reader(audit, tape, features, admission.with_name("other.json"))

        output.mkdir()
        if kwargs["profile"]:
            return {"profile": True}
        np.save(output / "schedule.npy", np.tile([1, 0], (12, 1)))
        guard = receipt.file_digest(proof)
        config = {
            "format": kwargs["artifact_format"], "epochs": 12, "fixed_steps": 24,
            "fit_scans": 3, "steps_per_epoch": 2, "warmup_steps": 2, "ema_decay": ema_decay(opt, 2),
            "epoch_tape": epoch.receipt, "guard": guard, "endpoint_admission": guard,
            "adducts": list(epoch.adducts), "adduct_ion_modes": None, "matching_law": "monoisotopic",
            "model": asdict(fit_config(epoch.adducts)), "optimizer": asdict(opt),
            "scan_weighting": {"heavy_weight": 1., "minor_weight": 1., "weight_cap": 2.5},
            "seed": 2603, "ce_missing": .35, "peak_features": "native14", "fit_peak_features": sidecar.digest,
        }
        torch.save({"config": config, "step": 24, "weights": {}}, output / "ema_fixed.pt")
        result = {
            "checkpoint": receipt.file_digest(output / "ema_fixed.pt"),
            "schedule": receipt.file_digest(output / "schedule.npy"),
            "format": config["format"], "profile": False, "guard": guard, "epoch_tape": epoch.receipt,
            "step": 24, "distinct_scans": 3, "epoch_draws": [3] * 12, "updates": {"adamw_step": 24, "ema": 24},
        }
        receipt.write(output / "result.json", result)
        return result

    monkeypatch.setattr(fold, "FitThroughput", lambda: nullcontext(object()))
    monkeypatch.setattr(fold, "run", native_fit)
    monkeypatch.delenv("MLQ_JOB_ID", raising=False)
    with pytest.raises(RuntimeError, match="requires mlq"):
        fold.fit(tmp_path, proof.parent, out, 2)
    monkeypatch.setenv("MLQ_JOB_ID", "fixture")
    profile = tmp_path / "profile"
    assert fold.fit(tmp_path, proof.parent, profile, 2, profile=True) == {"profile": True}
    assert not (profile / "ancestry.json").exists()
    result = fold.fit(tmp_path, proof.parent, out, 2)
    _, checked = fold.checked_fold_endpoint(out, proof, tmp_path)
    assert checked == result

    receipt.write(out / "result.json", result | {"epoch_draws": [3] * 11})
    with pytest.raises(ValueError, match="coverage check"):
        fold.checked_fold_endpoint(out, proof, tmp_path)
    receipt.write(out / "result.json", result)

    ancestry = out / "ancestry.parquet"
    pl.read_parquet(ancestry).with_columns(group=pl.lit("held-group")).write_parquet(ancestry)
    receipt.write(out / "ancestry.json", fold._manifest(out, proof, plan, epoch, result))
    with pytest.raises(ValueError, match="signed ancestry"):
        fold.checked_fold_endpoint(out, proof, tmp_path)
