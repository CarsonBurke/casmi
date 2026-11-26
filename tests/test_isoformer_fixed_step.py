import json
from dataclasses import replace
from types import SimpleNamespace as Value

import numpy as np
import pytest
import torch
from torch import nn

from casmi import receipt
from casmi.isoformer import train, train_s3
from casmi.isoformer.checkpoints import load_checkpoint
from casmi.isoformer.model import IsoFormerConfig


def test_initial_parity_compares_live_candidates_and_rejects_a_real_shift():
    baseline = torch.tensor([[1., 2., float("nan")]])
    live = torch.tensor([[True, True, False]])
    actual = Value(score=torch.tensor([[1., 2.0002, 100.]]), ll_weighted=baseline, r_iso=baseline)
    compare = train_s3._compare_initial_scores
    result = compare(((baseline,) * 3, live), actual, Value(cand_valid=live))
    assert result["live_cells"] == 2 and result["identical_top1"]
    assert not result["score"]["equal_bytes"] and result["score"]["max_abs"] < .001
    actual.score = torch.tensor([[1., 2.25, 100.]])
    with pytest.raises(AssertionError):
        compare(((baseline,) * 3, live), actual, Value(cand_valid=live))


@pytest.mark.parametrize("joint", [False, True])
def test_fixed_fit_saves_at_exact_budget_without_internal_selection(tmp_path, monkeypatch, joint):
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(1.0))
            self.graph_adapter = None
            self.cfg = IsoFormerConfig(use_carrier_product=joint)

        def forward(self, backbone_out, *_args, **_kwargs):
            score = self.weight + backbone_out.kinetic if joint else self.weight
            return Value(score=score, ll_weighted=score, w_eff=self.weight,
                         r_iso=self.weight, z_absent=self.weight[None])

    model = Model()
    kinetic = nn.Parameter(torch.tensor(0.0))
    plan_path, witness_path = tmp_path / "s3-plan.pt", tmp_path / "receipt.json"
    plan_path.write_bytes(b"CPU packing fixture")
    receipt.write(witness_path, {"inputs": {"s3_plan": receipt.file_digest(plan_path)}})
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
        assert _kwargs["plan"] == (plan_path if joint else None)
        return pack, pack, Value(atom_off=np.zeros(2)), None, None

    def optim(m, _backbone, selected, _cfg, **_kwargs):
        params = list(m.parameters()) + list(selected.values())
        return params, [torch.optim.SGD([{"params": params, "lr": torch.tensor(.01), "base_lr": .01}])]

    def extract(*_args, read, carrier_product):
        assert carrier_product == joint
        return Value(kinetic=kinetic, edge_overflow=torch.zeros(1))

    patched = {
        "_build_stage3_model": lambda *_: (model, model.cfg, tmp_path, None),
        "load_kmine2_splits": lambda *_a, **_k: split,
        "_make_s2_train_cfg": lambda *_: None,
        "_load_or_pack_plan": lambda *_a, **_k: ((None, None, None), [(None, (shape,), None)]),
        "load_stage3_splits": stage3_split,
        "_optimizer_parts": optim,
        "_select_backbone": lambda *_: ({"emission.kinetic": kinetic} if joint else {}, ()),
        "_verified_backbone_digest": lambda *_: "b" * 64 if joint else None,
        "_joint_fit_binding": lambda *_: {"format": "fixture"} if joint else None,
        "_epoch_batch_order": lambda *_a, **_k: np.arange(4),
        "UnitBatchDataset": lambda *_a, **_k: [(0, None, None)] * 4,
        "Stage3BagDataset": lambda *_a, **_k: [(0, None, None, meta)] * 4,
        "DataLoader": lambda data, **_: data,
        "_S3Prefetcher": lambda loader, _: loader,
        "_BatchPrefetcher": lambda loader, _: loader,
        "views": lambda *_: None,
        "extract_backbone": extract,
        "build_peak_bag": lambda *_a, **_k: (bag, None),
        "isoformer_loss": lambda ll, *_a, **_k: Value(total=ll.square().sum(), ce=ll.detach().squeeze()),
        "stage3_bag_loss": lambda score, *_a, **_k: Value(total=score.square(), bag_ce=score.detach(),
                                                        absent_bce=torch.zeros(()), top1_present=torch.zeros(()),
                                                        absent_acc=torch.zeros(())),
        "evaluate_val": impossible,
        "evaluate_s3_val": impossible,
    }
    for name, replacement in patched.items():
        monkeypatch.setattr(train_s3, name, replacement)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = train_s3.Stage3TrainConfig(run_dir=str(tmp_path), fixed_steps=2, epochs=1, l2_sp_weight=0., log_every=2,
                                       ema_epochs=0.5,
                                       unfreeze_backbone_mode="top-gnn" if joint else "none",
                                       backbone_sha256="b" * 64 if joint else "", plan_s2_cache="test-plan",
                                       donor_plan_receipt=str(witness_path))
    train_s3.run_train_s3(config)
    final = load_checkpoint(tmp_path / "ema_fixed.pt")
    assert final["step"] == final["fixed_steps"] == 2
    assert final["val"] == {}
    assert not (tmp_path / "ema_best.pt").exists()
    stats = json.loads((tmp_path / "log.jsonl").read_text())
    assert stats["step"] == 2
    assert stats["s2_ce"] == stats["s3_ce"]
    assert stats["abs_bce"] == stats["top1_p"] == stats["abs_acc"] == 0.
    if joint:
        assert final["train_config"]["unfreeze_backbone_mode"] == "top-gnn"
        assert final["fit_binding"] == {"format": "fixture"}
        assert final["backbone_sha256"] == "b" * 64
        assert final["backbone_state"]["emission.kinetic"].item() < 0
        raw = load_checkpoint(tmp_path / "ckpt_last.pt")
        assert raw["backbone_state"]["emission.kinetic"] < final["backbone_state"]["emission.kinetic"]
        assert stats["grad_norm/emission"] > 0.0
    else:
        assert "backbone_state" not in final
        assert stats["s2_ce"] == .998
        assert stats["grad_norm"] == 1.998
    if joint:
        result = tmp_path / "result.json"
        result.unlink()
        train_s3.run_train_s3(replace(config, resume=str(tmp_path / "ckpt_last.pt")))
        assert json.loads(result.read_text())["step"] == 2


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


def test_stage3_receipt_rejects_legacy_r_only_objective_change():
    """Legacy signed receipts with r_only_weight > 0 applied it to S3 too, so resuming at s3_r_only_weight=0 must mismatch."""
    # Disabled defaults (both 0.0) stay compatible with legacy receipts lacking the new keys
    cfg_zero = train_s3.Stage3TrainConfig(r_only_weight=0.0, s3_r_only_weight=0.0, truth_gauge_weight=0.0)
    opt_zero = train_s3._stage3_optimizer_config(cfg_zero)
    assert "s3_r_only_weight" not in opt_zero
    assert "truth_gauge_weight" not in opt_zero

    # Nonzero r_only_weight keeps s3_r_only_weight=0.0 in the receipt so legacy checkpoints (which lacked the key
    # and ran r_only_weight on S3) cannot compare equal and resume silently under a different S3 objective!
    cfg_split = train_s3.Stage3TrainConfig(r_only_weight=0.5, s3_r_only_weight=0.0, truth_gauge_weight=0.0)
    opt_split = train_s3._stage3_optimizer_config(cfg_split)
    assert opt_split["s3_r_only_weight"] == 0.0
    legacy_r_only = {k: v for k, v in opt_split.items() if k != "s3_r_only_weight"}
    assert opt_split != legacy_r_only

    # Nonzero truth_gauge_weight is always recorded in the receipt
    cfg_tg = train_s3.Stage3TrainConfig(r_only_weight=0.5, s3_r_only_weight=0.0, truth_gauge_weight=0.25)
    opt_tg = train_s3._stage3_optimizer_config(cfg_tg)
    assert opt_tg["truth_gauge_weight"] == 0.25
    assert opt_tg != opt_split


def test_stage3_receipt_binds_fast_counted_fit():
    slow = train_s3._stage3_optimizer_config(train_s3.Stage3TrainConfig())
    fast = train_s3._stage3_optimizer_config(train_s3.Stage3TrainConfig(fast_counted_fit=True))
    assert "fast_counted_fit" not in slow
    assert fast == slow | {"fast_counted_fit": True}


def test_counted_native_extents_preserve_graph_indices_and_transport():
    from casmi.omni.contracts import OmniShape

    shape = OmniShape(rows=32, row_len=256, chunks=256, chunk_len=16, mols=64, atoms=8192,
                      bonds=64, formulas=512, frags=512, codes=128, uspectra=1, upeaks=1,
                      spectra=2, item_rows=64, pairs=64, peaks=64, edges=64)
    v = {
        "chunk_row": torch.arange(shape.chunks),
        "formulas": torch.arange(shape.formulas * 2).view(shape.formulas, 2),
        "formula_mass": torch.arange(shape.formulas, dtype=torch.float64),
        "m_tok0": torch.arange(shape.mols) * 128,
        "m_slot0": torch.arange(shape.mols),
        "frag_formula": torch.arange(shape.frags) % shape.formulas,
    }
    compact, live = train_s3._compact_native_extents(v, shape, 74, 91)
    assert live == replace(shape, chunks=96, formulas=128)
    for name, tensor in compact.items():
        assert tensor.data_ptr() == v[name].data_ptr()
    assert torch.equal(compact["chunk_row"], v["chunk_row"][:96])
    assert torch.equal(compact["formulas"], v["formulas"][:128])
    assert torch.equal(compact["formula_mass"], v["formula_mass"][:128])
    assert compact["m_tok0"] is v["m_tok0"]
    assert compact["m_slot0"] is v["m_slot0"]
    assert compact["frag_formula"] is v["frag_formula"]
    with pytest.raises(ValueError, match="live chunks"):
        train_s3._compact_native_extents(v, shape, 257, 91)
