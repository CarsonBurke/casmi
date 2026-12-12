"""Synthetic selected-row and masked-export checks for the bound A1 policy."""

import hashlib
import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch
from test_molstore import _full_store
from test_v33_masked_catalogue import REMOVED, N, _catalogue, _retrieve
from test_v33_masked_runner import _mixed_masked_inputs, invoke
from test_v33_masked_runner import sources as sources
from test_v33_training_slates import served as served

from casmi.cache import CACHE
from casmi.molstore import Heavy3CutMolStore, mol_cache
from casmi.retrieval import a1_context as a1
from casmi.v32.retrieval import WholeDBRetriever
from casmi.v33 import serve_pipeline as serve
from casmi.v33.joint_forward_pairformer import JointForwardPairformerConfig
from scripts.kaggle import run_v33_serve as runner
from scripts.kaggle.score_v33_slates import verify_export
from scripts.v33 import eval_joint_v33_panel as evaluation
from scripts.v33 import train_joint_v33 as trainer
from scripts.v33 import training_slates as train
from scripts.v33.build_joint_bags_from_slates import build_ctx_feat_24 as training_context
from scripts.v33.reach_audit import ReachAudit
from scripts.v33.score_and_pack_v33_bilateral import build_ctx_feat_24 as bilateral_context


def _pin(index, priors, monkeypatch):
    files = {key: priors if key == "a1_priors_u8.npy" else index / key for key in a1._SHA256}
    digest = {name: hashlib.sha256(p.read_bytes()).hexdigest() for name, p in files.items()}
    monkeypatch.setattr(a1, "_SHA256", digest)
    monkeypatch.setattr(a1, "_N_ROWS", len(np.load(priors)))


def _index(path, monkeypatch):
    db = _catalogue()
    priors = path / "a1_priors_u8.npy"
    for name in ("group_mass", "group_off", "group_formula", "smiles_heap", "smiles_off", "ik14"):
        np.save(path / name, getattr(db, name))
    np.save(path / "fp", db.fp_u64)
    np.save(path / "key_rows", db.key_rows)
    np.save(path / "key", db.key_vals)
    # Physical rows 5,11,1,3 survive. Both real source bits can occur with zero organisms.
    flags = np.full(N, 7, dtype=np.uint8)
    flags[[5, 11, 1, 3]] = [2, 4, 1, 7]
    np.save(path / "flags", flags)
    prior = np.tile(np.arange(11, 17, dtype=np.uint8), (N, 1))
    prior[:, 4:] = 0
    prior[3, 4:] = [42, 92]
    np.save(priors, prior)
    npl = np.arange(N, dtype=np.float32) * -0.125
    npl[11] = np.nan
    np.save(path / "np_likeness", npl)
    _pin(path, priors, monkeypatch)
    return priors


def test_both_hypotheses_retain_order_and_recover_six_column_context(tmp_path, monkeypatch):
    priors = _index(tmp_path, monkeypatch)
    legacy = WholeDBRetriever.load(tmp_path, a1_priors_path=priors)
    corrected = WholeDBRetriever.load(tmp_path, a1_priors_path=priors, a1_context=a1.A1_CONTEXT)
    old, old_forms, old_calls = _retrieve(legacy.without_rows(REMOVED))
    rows, forms, calls = _retrieve(corrected.without_rows(REMOVED))
    assert (forms, calls) == (old_forms, old_calls)
    assert [r["metric_key"] for r in old] == [r["metric_key"] for r in rows]
    assert {r["precursor_hyp_type"] for r in rows} == {"declared", "iso_m1", "radical_M"}
    assert all("np_likeness" not in row and "in_pubchem" not in row for row in old)
    assert old[0]["in_coconut"] == old[0]["organism_count"] == 0
    assert all("patents" not in row for row in old if row["is_alt_precursor_hyp"])
    for row, before in zip(rows, old, strict=True):
        for name in ("s_ret", "pc_lit", "synonyms", "n_cids", "n_curated_dbs", "in_coconut_or_lotus"):
            assert row[name] == before[name]
    assert [r["smiles"] for r in rows] == ["s5", "s11", "s3", "s1"]
    generated = dict(rows[2], is_c3=1.0)
    ctx = serve.build_ctx_feat_24_from_cands([*rows, generated])
    np.testing.assert_array_equal(ctx[:, 1], [-0.625, 0, -0.375, -0.125, 0])
    np.testing.assert_array_equal(ctx[:, 2], [1, 0, 1, 0, 0])
    np.testing.assert_array_equal(ctx[:, 3], [0, 1, 1, 0, 0])
    np.testing.assert_array_equal(ctx[:, 6], [0, 0, 1, 1, 0])
    expected = np.log1p(np.expm1(np.array([42, 92]) * 15.0 / 255.0).sum())
    np.testing.assert_allclose(ctx[:, 10], [0, 0, expected, 0, 0], rtol=1e-6)
    np.testing.assert_allclose(ctx[:4, 11], 13 * 15 / 255, rtol=1e-6)
    assert np.all(ctx[-1, 1:12] == 0)
    frame = pl.DataFrame([*rows, generated])
    np.testing.assert_array_equal(training_context(frame)[:, :12], ctx[:, :12])
    np.testing.assert_array_equal(bilateral_context(frame)[:, :12], ctx[:, :12])


@pytest.mark.parametrize("file", [*a1._SHA256, "a1_priors_meta.json"])
def test_wrong_column_contract_or_same_shape_reordering_is_refused(tmp_path, monkeypatch, file):
    priors = _index(tmp_path, monkeypatch)
    path = tmp_path / file
    if file.endswith(".json"):
        path.write_text(
            json.dumps(
                dict(
                    format="casmi_a1_priors_u8_v1",
                    columns=a1._COLUMNS[::-1],
                    log_max=15.0,
                    n_rows=N,
                    zero_pc_sids_verified=True,
                )
            )
        )
    else:
        np.save(path, np.load(path)[::-1])
    with pytest.raises(ValueError, match="schema|order mismatch"):
        WholeDBRetriever.load(tmp_path, a1_priors_path=priors, a1_context=a1.A1_CONTEXT)
    assert WholeDBRetriever.load(tmp_path, a1_priors_path=priors).a1_context is None


def test_checkpoint_activates_decoder_and_only_step_zero_exports_accept_overrides(
    tmp_path,
    monkeypatch,
    sources,  # noqa: F811
):
    options, calls = sources
    index = options["--isomers-index-dir"]
    np.save(index / "np_likeness", np.arange(3, dtype=np.float32))
    _pin(index, options["--a1-priors"], monkeypatch)
    model, _, meta = runner.load_joint_v33_checkpoint()
    model.joint_cfg = JointForwardPairformerConfig(a1_context=a1.A1_CONTEXT)
    monkeypatch.setattr(runner, "load_joint_v33_checkpoint", lambda *_a, **_kw: (model, [], meta))
    assert invoke(options) == 0
    assert calls[-1]["retriever"].a1_context == a1.A1_CONTEXT
    np.testing.assert_array_equal(calls[-1]["retriever"].np_likeness[:], [0, 2])
    assert "a1_context" not in calls[-1]["slate_capture"].provenance["policy"]
    options["--a1-context"] = a1.A1_CONTEXT
    with pytest.raises(ValueError, match="step-zero training exports"):
        invoke(options)
    options.pop("--slate-digests")
    options["--export-slates"] = tmp_path / "out"
    cache = tmp_path / "training"
    cache.mkdir()
    options["--training-export-cache"] = cache
    model.joint_cfg = JointForwardPairformerConfig()
    meta["step"] = 0
    assert invoke(options) == 0
    assert calls[-1]["joint_model"].joint_cfg.a1_context == calls[-1]["retriever"].a1_context == a1.A1_CONTEXT
    with pytest.raises(ValueError, match="Unknown A1"):
        replace(model.joint_cfg, a1_context="bogus")


def test_export_labels_and_reach_use_bound_context_and_reject_manifest_downgrade(
    tmp_path,
    served,  # noqa: F811
):
    panel, split, old, *_ = served
    _full_store(mol_cache().root, ["CCC"])
    args = _mixed_masked_inputs()
    model = args["joint_model"]
    model.joint_cfg = replace(model.joint_cfg, a1_context=a1.A1_CONTEXT)
    root = tmp_path / "training"
    seed = tmp_path / "seed.pt"
    capture = serve.ServeSlateCapture(
        export_dir=root / "export", provenance=old["provenance"], training_cache=CACHE.parent.resolve()
    )
    with pytest.raises(ValueError, match="retriever and checkpoint"):
        serve.run_v33_serving(**args, output_csv=root / "forbidden.csv", slate_capture=capture)
    # Only curated injection candidates here. No unsupported PubChem evidence.
    args["retriever"] = SimpleNamespace(a1_context=a1.A1_CONTEXT, retrieve=lambda *_a, **_kw: [])
    serve.run_v33_serving(**args, output_csv=root / "forbidden.csv", slate_capture=capture)
    receipt = verify_export(root / "export", seed, training_cache=train._binding())
    assert receipt["a1_context"] == a1.A1_CONTEXT and receipt["digests"] != old["digests"]
    split["inputs_sha256"][str(train.FORWARD)] = train._sha(seed)
    dest = root / "packed"
    dest.mkdir()
    summary = train._pack(root, split, panel, receipt, dest)
    assert summary["a1_context"] == a1.A1_CONTEXT
    paths = trainer.list_bag_shards([dest / "train"])
    manifest = dest / "reach_manifest.json"

    def audit():
        return ReachAudit(
            manifest,
            paths,
            4,
            mol_store=Heavy3CutMolStore(mol_cache(), persistent=True),
            spectra_root=root / "export/spectra",
            forward_ckpt=seed,
        )

    valid = audit()
    assert valid.a1_context == a1.A1_CONTEXT
    for path in paths:
        bags = trainer.load_joint_bags(path, reach_audit=valid, audit_training_input=True)
        assert all(np.all(bag.ctx_feat[:, 6] == 0) for bag in bags)
    assert valid.finish()["n_misses"] == 1
    downgraded = json.loads(manifest.read_bytes())
    del downgraded["a1_context"]
    manifest.write_text(json.dumps(downgraded))
    with pytest.raises(ValueError, match="A1 context"):
        trainer.load_joint_bags(paths[0], reach_audit=audit(), audit_training_input=True)


def test_checkpoint_roundtrip_and_forbidden_unlabelled_training(tmp_path, served):  # noqa: F811
    _, _, _, bags, metadata = served
    model = _mixed_masked_inputs()["joint_model"]
    model.joint_cfg = replace(model.joint_cfg, a1_context=a1.A1_CONTEXT)
    ckpt = tmp_path / "versioned.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "forward_cfg": asdict(model.forward_model.cfg),
            "pairformer_cfg": asdict(model.pairformer.cfg),
            "joint_cfg": asdict(model.joint_cfg),
        },
        ckpt,
    )
    restored, _, _ = serve.load_joint_v33_checkpoint(ckpt, device="cpu")
    assert restored.joint_cfg.a1_context == a1.A1_CONTEXT
    with pytest.raises(ValueError, match="Panel A1 context"):
        evaluation.run_joint_inference(restored, bags, metadata, None, None)
    path = tmp_path / "shard.pt"
    for m in metadata:
        m["a1_context"] = a1.A1_CONTEXT
    torch.save(dict(bags=bags, bag_meta=metadata), path)
    with pytest.raises(ValueError, match="reach-manifest"):
        trainer.load_joint_bags(path, audit_training_input=True)
    with pytest.raises(ValueError, match="Validation A1 context"):
        trainer.load_joint_bags(path, validation_input=True)
    aligned = trainer.load_joint_bags(path, validation_input=True, validation_a1_context=a1.A1_CONTEXT)
    assert len(aligned) == len(bags)
