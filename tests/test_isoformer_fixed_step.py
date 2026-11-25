import json
from types import SimpleNamespace as Value

import numpy as np
import torch
from torch import nn

from casmi.isoformer import train, train_s3
from casmi.isoformer.checkpoints import load_checkpoint
from casmi.isoformer.model import IsoFormerConfig


def test_fixed_fit_saves_at_exact_budget_without_internal_selection(tmp_path, monkeypatch):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(1.0))
            self.graph_adapter = None
            self.cfg = IsoFormerConfig()

        def forward(self, *_args, **_kwargs):
            return Value(score=self.weight, ll_weighted=self.weight, w_eff=self.weight,
                         r_iso=self.weight, z_absent=self.weight[None])

    model = Model()
    shape = Value(units=1, members=1, cands=1, layout=lambda: ({}, 0))
    split = Value(store=None, spectra=None, g_train=None, lists_train=None, raw_peaks=None,
                  val_groups=np.array([1]), ct=None)
    pack = Value(rs=Value(ends=np.arange(1, 5)), n_bags=4, n_present=3, n_absent=1,
                 enabled_ev_channels=(), shapes=(shape,))
    meta = Value(cand_formula_id=None, cand_ev=None, cand_ev_valid=None, library_features=None,
                 truth_idx=None, bag_has_truth=None, active=None)
    bag = Value(_replace=lambda **_: bag, hard_cols=None, cand_valid=None)

    def impossible(*_args, **_kwargs):
        raise AssertionError("fixed fit entered an internal validation reader")

    def stage3_split(*_args, require_inherited_val, **_kwargs):
        assert require_inherited_val
        return pack, pack, Value(atom_off=np.zeros(2)), None, None

    patched = {
        "_build_stage3_model": lambda *_: (model, model.cfg, tmp_path, None),
        "load_kmine2_splits": lambda *_a, **_k: split,
        "_make_s2_train_cfg": lambda *_: None,
        "_load_or_pack_plan": lambda *_: ((None, None, None), [(None, (shape,), None)]),
        "load_stage3_splits": stage3_split,
        "hidden_matrices": lambda _: [],
        "make_optimizers": lambda m, *_a, **_k: [
            torch.optim.SGD([{"params": m.parameters(), "lr": torch.tensor(.01), "base_lr": .01}]),
        ],
        "_epoch_batch_order": lambda *_a, **_k: np.arange(4),
        "UnitBatchDataset": lambda *_a, **_k: [(0, None, None)] * 4,
        "Stage3BagDataset": lambda *_a, **_k: [(0, None, None, meta)] * 4,
        "DataLoader": lambda data, **_: data,
        "_S3Prefetcher": lambda loader, _: loader,
        "_BatchPrefetcher": lambda loader, _: loader,
        "views": lambda *_: None,
        "extract_backbone": lambda *_a, **_k: None,
        "build_peak_bag": lambda *_a, **_k: (bag, None),
        "isoformer_loss": lambda *_a, **_k: Value(total=model.weight.square(), ce=model.weight.detach()),
        "stage3_bag_loss": lambda *_a, **_k: Value(total=model.weight.square(), bag_ce=model.weight.detach(),
                                                  absent_bce=torch.zeros(()), top1_present=torch.zeros(()),
                                                  absent_acc=torch.zeros(())),
        "evaluate_val": impossible,
        "evaluate_s3_val": impossible,
    }
    for name, replacement in patched.items():
        monkeypatch.setattr(train_s3, name, replacement)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = train_s3.Stage3TrainConfig(run_dir=str(tmp_path), fixed_steps=2, epochs=1, l2_sp_weight=0., log_every=2)
    train_s3.run_train_s3(config)
    final = load_checkpoint(tmp_path / "ema_fixed.pt")
    assert final["step"] == final["fixed_steps"] == 2
    assert final["val"] == {}
    assert not (tmp_path / "ema_best.pt").exists()
    stats = json.loads((tmp_path / "log.jsonl").read_text())
    assert stats["step"] == 2
    assert stats["s2_ce"] == stats["s3_ce"] == .998
    assert stats["abs_bce"] == stats["top1_p"] == stats["abs_acc"] == 0.
    assert stats["grad_norm"] == 1.998


def test_stage3_replay_validation_retains_carrier_architecture(tmp_path):
    model = train_s3.IsoFormerConfig(use_carrier_product=True)
    cfg = train_s3.Stage3TrainConfig()
    replay = train_s3._make_s2_train_cfg(cfg, model, tmp_path / "omni.pt")
    assert replay.use_carrier_product



def test_dispatch_profile_preserves_carrier_extraction():
    backbone, view, shape, pre = object(), object(), object(), object()
    output, bag, units = Value(edge_overflow=None), object(), object()
    cfg = train.TrainConfig(use_carrier_product=True)

    def extract(model, batch, layout, hits, *, carrier_product):
        assert (model, batch, layout, hits) == (backbone, view, shape, cfg.hits)
        assert carrier_product
        return output

    def pack(batch, extracted, layout, **options):
        assert (batch, extracted, layout, options["pre"]) == (view, output, shape, pre)
        return bag, units

    got = train._batch_inputs(
        backbone, view, shape, cfg, pre, training=True,
        extract=train._dispatch_op("omni-extraction", extract), pack=pack,
    )
    assert got == (output, bag, units)



def test_strict_resume_accepts_previous_disabled_defaults():
    disabled = train._resume_config(train.TrainConfig())
    legacy = {k: v for k, v in disabled.items()
              if k not in {"fit_exclusions", "raw_spectra_store", "use_carrier_product"}}
    signed = {"plan": {"rows": "same signed plan"}, "plan_bytes": {"sha256": "same bytes"}}
    assert train._resume_binding_matches(signed | {"config": legacy}, signed | {"config": disabled})
    assert not train._resume_binding_matches(
        signed | {"config": legacy}, signed | {"config": disabled | {"use_carrier_product": True}},
    )
    assert not train._resume_binding_matches(
        signed | {"config": legacy}, signed | {"config": disabled | {"fit_exclusions": "new parquet"}},
    )
