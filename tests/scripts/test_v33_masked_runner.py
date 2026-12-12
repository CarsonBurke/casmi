"""Counterfactual catalogue removal is confined to strict, hash-bound development replay."""

import hashlib
import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch
from test_v33_serve_slates import _tiny_inputs

from casmi.v32.input import CleanQueryBag, cached_metric_key_fn
from casmi.v33 import serve_pipeline
from scripts.kaggle import run_v33_serve as runner
from scripts.kaggle import score_v33_slates as scorer


@pytest.fixture
def sources(tmp_path, monkeypatch):
    index = tmp_path / "isomers"
    library = tmp_path / "library"
    index.mkdir()
    library.mkdir()
    keys = ["A" * 14, "B" * 14, "C" * 14]
    for name, arr in {
        "ik14": np.array(keys, dtype="S14"),
        "group_off": np.array([0, 3]),
        "group_mass": np.array([42.0]),
        "group_formula": np.array([b"C3H6"]),
        "flags": np.zeros(3, dtype=np.uint8),
        "smiles_heap": np.frombuffer(b"abcdef", dtype=np.uint8),
        "smiles_off": np.array([0, 2, 4, 6]),
        "key_rows": np.array([0, 1, 2]),
        "key": np.array(keys, dtype="S14"),
        "fp": np.broadcast_to(np.arange(3, dtype=np.uint64)[:, None], (3, 32)),
    }.items():
        np.save(index / name, arr)
    for name, arr in {
        "mol_ik14": np.array(keys, dtype="S14"),
        "mol_metric_key": np.array(keys, dtype="S14"),
        "spec_mol": np.array([0, 1, 2]),
        "spec_orig_row": np.array([21, 18, 7]),
    }.items():
        np.save(library / name, arr)
    prior = tmp_path / "prior.parquet"
    missing = tmp_path / "missing.parquet"
    pl.DataFrame(
        dict(metric_key=keys, ik14=keys, in_coconut=[True] * 3, in_lotus=[False] * 3, n_curated_dbs=[1, 2, 3])
    ).write_parquet(prior)
    pl.DataFrame(dict(metric_key=keys[::-1], exact_mass=[34.0, 42.0, 21.0])).write_parquet(missing)
    raw = tmp_path / "test.parquet"
    ckpt = tmp_path / "joint.pt"
    raw.write_bytes(b"opaque queries")
    ckpt.write_bytes(b"tiny checkpoint")
    priors = tmp_path / "a1-priors.npy"
    np.save(priors, np.zeros((3, 6), np.uint8))
    ref = tmp_path / "references.json"
    ref.write_text('{"version":1,"roster":["q1","q2"],"global_rows":[0,1]}')
    catalog = tmp_path / "catalogue.json"
    hashes = runner.catalogue_input_hashes(raw, ref, index, prior, missing, library)
    payload = dict(
        version=1, isomer_rows=[1], curated_prior_rows=[1], curated_missing_rows=[1], sha256=hashes
    )
    catalog.write_text(json.dumps(payload))
    bags = [SimpleNamespace(molecule_id=uid) for uid in ("q1", "q2")]
    monkeypatch.setattr(runner, "load_test_bags", lambda *_a, **_kw: bags)
    model = SimpleNamespace(
        pairformer=SimpleNamespace(cfg=SimpleNamespace(use_template_track=True)),
        joint_cfg=SimpleNamespace(max_templates=8),
    )
    monkeypatch.setattr(
        runner,
        "load_joint_v33_checkpoint",
        lambda *_a, **_kw: (model, [], dict(used_ema=True, step=1, effective_k_total=640)),
    )
    monkeypatch.setattr(runner.Spec2FPv4WindowScorer, "from_checkpoint", lambda *_a, **_kw: object())
    monkeypatch.setattr(runner.BRICSSynthonIndex, "load", lambda *_a, **_kw: object())
    monkeypatch.setattr(runner, "_load_isorefine_runner", lambda *_a, **_kw: object())
    monkeypatch.setattr(runner, "ReflibV10SketchStore", lambda _p: SimpleNamespace(n_spectra=3))
    monkeypatch.setattr(runner, "_load_reflib_v2", lambda _p: SimpleNamespace(n_spec=3))
    calls = []

    def issue(**kw):
        calls.append(kw)
        return dict(
            n_queries=2,
            max_slate_size=709,
            n_fallbacks=0,
            n_fp32_fallbacks=0,
            total_wall_s=0,
            peak_rss_mb=0,
            peak_vram_mb=0,
            output_csv=None,
        )

    monkeypatch.setattr(runner, "run_v33_serving", issue)
    options = {
        "--test-parquet": raw,
        "--joint-ckpt": ckpt,
        "--a1-priors": priors,
        "--spec2fp-ckpt": ckpt,
        "--brics-index": ckpt,
        "--isorefine-ckpt": ckpt,
        "--isorefine-trunk-ckpt": ckpt,
        "--templates-store": library,
        "--isomers-index-dir": index,
        "--curated-prior": prior,
        "--curated-missing": missing,
        "--reflib-v2": library,
        "--reference-exclusions": ref,
        "--catalogue-exclusions": catalog,
        "--slate-digests": tmp_path / "digests.json",
        "--device": "cpu",
    }
    return options, calls


def invoke(options):
    cli = [item for key, val in options.items() for item in (key, str(val))]
    return runner.main([*cli, "--strict-no-failsafe", "--pin-ppm-cal"])


@pytest.mark.parametrize("export", [False, True])
def test_both_replay_paths_remove_all_sources_before_retrieval(sources, export):
    options, calls = sources
    if export:
        options["--export-slates"] = options.pop("--slate-digests").parent / "export"
    assert invoke(options) == 0
    (kw,) = calls
    catalogue = kw["curated"]
    assert catalogue.lookup_prior("B" * 14, "B" * 14) == (False, 0)
    assert catalogue.lookup_prior("A" * 14, "A" * 14) == (True, 1)
    assert catalogue.query_missing_by_mass(42.0) == []
    assert catalogue.query_missing_by_mass(21.0)[0]["metric_key"] == "A" * 14
    retriever = kw["retriever"]
    np.testing.assert_array_equal(retriever.ik14[:], np.array(["A" * 14, "C" * 14], dtype="S14"))
    np.testing.assert_array_equal(retriever.fp_u64[:, 0], [0, 2])
    assert retriever._read_smiles(1) == "ef"
    a, b = [kw["reflib_exclude_fn"](bag, []) for bag in kw["bags"]]
    assert a is b and a.tolist() == [0, 1] and not a.flags.writeable
    assert kw["analog_store"] is None
    policy = kw["slate_capture"].provenance
    assert (
        policy["catalogue_exclusions_sha256"]
        == hashlib.sha256(options["--catalogue-exclusions"].read_bytes()).hexdigest()
    )
    assert "catalogue_exclusions" not in policy["policy"]


def test_standard_production_cannot_consume_masks(sources):
    options, calls = sources
    del options["--slate-digests"]
    with pytest.raises(ValueError, match="require full replay"):
        invoke(options)
    assert not calls
    del options["--catalogue-exclusions"], options["--reference-exclusions"]
    assert invoke(options) == 0
    (kw,) = calls
    assert kw["slate_capture"] is kw["reflib_exclude_fn"] is None
    assert kw["curated"].lookup_prior("B" * 14, "B" * 14) == (True, 2)
    assert kw["curated"].query_missing_by_mass(42.0)[0]["metric_key"] == "B" * 14
    assert kw["retriever"]._read_smiles(1) == "cd"


def test_missing_reference_or_partial_or_alternative_input_cannot_issue(sources):
    options, calls = sources
    for key in ("--reference-exclusions", "--curated-missing", "--curated-prior", "--isomers-index-dir"):
        with pytest.raises(ValueError, match="require full replay"):
            invoke({k: v for k, v in options.items() if k != key})
    for extra in ({"--max-queries": 1}, {"--analog-store": "fake"}):
        with pytest.raises(ValueError, match="require full replay"):
            invoke(options | extra)
    assert not calls


@pytest.mark.parametrize(
    "path,file",
    [
        ("--isomers-index-dir", "ik14.npy"),
        ("--isomers-index-dir", "key_rows.npy"),
        ("--isomers-index-dir", "key.npy"),
        ("--isomers-index-dir", "group_off.npy"),
        ("--reflib-v2", "mol_metric_key.npy"),
        ("--reflib-v2", "spec_orig_row.npy"),
        ("--reflib-v2", "spec_mol.npy"),
        ("--curated-prior", None),
        ("--curated-missing", None),
        ("--test-parquet", None),
        ("--reference-exclusions", None),
    ],
)
def test_same_size_input_replacement_is_rejected(sources, path, file):
    options, calls = sources
    target = options[path] / file if file else options[path]
    data = target.read_bytes()
    target.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match="fingerprints differ"):
        invoke(options)
    assert not calls


def test_invalid_or_label_bearing_masks_cannot_reach_runner(sources):
    options, calls = sources
    path = options["--catalogue-exclusions"]
    raw = path.read_text()
    payload = json.loads(raw)
    for update in (
        {"truth_key_by_uid": {}},
        {"version": True},
        {"version": 2},
        {"sha256": {}},
        {"isomer_rows": [True]},
        {"isomer_rows": [0, 0]},
        {"isomer_rows": [1, 0]},
        {"isomer_rows": [-1]},
        {"curated_missing_rows": ["0"]},
        {"curated_prior_rows": [0.0]},
        {"isomer_rows": {"q1": [1], "q2": [2]}},
    ):
        path.write_text(json.dumps(payload | update))
        with pytest.raises(ValueError):
            invoke(options)
    path.write_text('{"isomer_rows": [],' + raw[1:])
    with pytest.raises(ValueError, match="Duplicate"):
        invoke(options)
    assert not calls


def test_reference_mask_cannot_change_between_binding_and_read(tmp_path):
    path = tmp_path / "refs.json"
    path.write_text('{"q": [0]}')
    before = runner.slate_file_sha256(path)
    path.write_text('{"q": [1]}')
    with pytest.raises(ValueError, match="changed during replay"):
        runner._read_exclusions(path, ["q"], 3, expected_sha256=before)
    path.write_text('{"q": [0], "q": [1]}')
    with pytest.raises(ValueError, match="Duplicate"):
        runner._read_exclusions(path, ["q"], 3)


def test_catalogue_replay_refuses_per_query_masks_even_with_matching_digests(sources):
    options, calls = sources
    path = options["--reference-exclusions"]
    path.write_text('{"q1":[1],"q2":[1]}')
    catalogue = options["--catalogue-exclusions"]
    payload = json.loads(catalogue.read_text())
    payload["sha256"]["reference_exclusions"] = runner.slate_file_sha256(path)
    catalogue.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="global reference mask"):
        invoke(options)
    assert not calls


def test_global_reference_mask_checks_order_and_row_space(tmp_path):
    path = tmp_path / "references.json"
    uids = ["q1", "q2"]
    payload = dict(version=1, roster=uids, global_rows=[1])
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="requires catalogue exclusions"):
        runner._read_exclusions(path, uids, 2)
    for bad in (
        {"version": True},
        {"roster": ["q2", "q1"]},
        {"roster": ["q1", "q1"]},
        {"roster": ["q1"]},
        {"global_rows": [1, 0]},
        {"global_rows": [2]},
        {"global_rows": [1, 1]},
        {"global_rows": [True]},
        {"global_rows": ["answer"]},
        {"extra": "answer"},
    ):
        path.write_text(json.dumps(payload | bad))
        with pytest.raises(ValueError):
            runner._read_exclusions(path, uids, 2, require_global=True)


def test_masked_positional_isomer_can_be_regenerated_without_catalogue_credit():
    """Remove p-cresol from the DB and recover it through the actual edit route from o-cresol."""
    mk_fn = cached_metric_key_fn()
    seed, answer = "Cc1ccccc1O", "Cc1ccc(O)cc1"
    seed_key, answer_key = mk_fn(seed), mk_fn(answer)
    assert answer_key and seed_key and answer_key != seed_key
    mass = 108.057515
    formula = np.zeros((1, 16), dtype=np.int16)
    formula[0, :4] = (7, 8, 0, 1)
    source = runner.WholeDBRetriever(
        group_mass=np.array([mass]),
        group_off=np.array([0, 2]),
        group_formula=formula,
        smiles_heap=np.frombuffer((seed + answer).encode(), dtype=np.uint8),
        smiles_off=np.array([0, len(seed), len(seed + answer)]),
        ik14=np.array([seed_key, answer_key], dtype="S14"),
        flags=np.array([0, 6], dtype=np.uint8),
        a1_u8=np.array([[0] * 7, [255] * 7], dtype=np.uint8),
    )
    bag = CleanQueryBag("q", (), mass + 1.007276, mass, "[M+H]+", "timstof")
    curated = runner.CuratedCatalogue.load(None)
    whole = serve_pipeline._assemble_v33_stage1(bag, curated=curated, retriever=source, mk_fn=mk_fn)
    assert whole["seen_mk"] == {seed_key, answer_key}
    masked = source.without_rows([1])
    partial = serve_pipeline._assemble_v33_stage1(bag, curated=curated, retriever=masked, mk_fn=mk_fn)
    assert partial["seen_mk"] == {seed_key}
    proposals, _ = serve_pipeline.run_pass2_c3_for_bag(
        bag,
        cands=partial["cands"],
        seen_mk=partial["seen_mk"],
        adm_mk_to_idx=partial["adm_mk_to_idx"],
        mk_fn=mk_fn,
        pass1_scores=np.zeros(1),
        analog_seeds=partial["analog_seeds"],
        spec2fp_brics_seeds=partial["spec2fp_brics_seeds"],
        top_forms_fallback=partial["top_forms"],
        retriever=masked,
        enable_guided=False,
    )
    (hit,) = [row for row in proposals if row["metric_key"] == answer_key]
    assert hit["is_c3"] == hit["in_move_regio"] == 1
    assert not serve_pipeline.build_ctx_feat_24_from_cands([hit])[0, 1:12].any()


@pytest.mark.parametrize(
    "flag",
    [
        "--a1-priors",
        "--spec2fp-ckpt",
        "--brics-index",
        "--isorefine-ckpt",
        "--isorefine-trunk-ckpt",
        "--templates-store",
        "--isomers-morgan2-dir",
    ],
)
def test_catalogue_missing_assets_abort_instead_of_silent_fallback(sources, tmp_path, flag):
    options, calls = sources
    with pytest.raises(FileNotFoundError, match="Catalogue replay requires"):
        invoke(options | {flag: tmp_path / "absent"})
    assert not calls


def test_catalogue_requires_matching_template_rows_and_ema(sources, monkeypatch, tmp_path):
    options, calls = sources
    with monkeypatch.context() as patch:
        patch.setattr(runner, "ReflibV10SketchStore", lambda _p: SimpleNamespace(n_spectra=2))
        with pytest.raises(ValueError, match="row counts differ"):
            invoke(options)
    loader = runner.load_joint_v33_checkpoint
    model, adducts, meta = loader()
    monkeypatch.setattr(runner, "load_joint_v33_checkpoint", lambda *_a, **_kw: (model, adducts, meta))
    meta.update(used_ema=False)
    with pytest.raises(ValueError, match="EMA"):
        invoke(options)
    meta.update(used_ema=True, step=0)
    with pytest.raises(ValueError, match="trained joint"):
        invoke(options)
    assert not calls
    # A verified OOF Forward can seed a training export wrapped at joint step zero.
    options.pop("--slate-digests")
    report = tmp_path / "report.json"
    assert invoke(options | {"--export-slates": tmp_path / "training", "--report-json": report}) == 0
    assert json.loads(report.read_text())["checkpoint_meta"]["effective_k_total"] == 709


def _mixed_masked_inputs(*, all_empty=False):
    kwargs = _tiny_inputs()
    model = kwargs["joint_model"]
    model.joint_cfg = replace(model.joint_cfg, k_total=2)
    first, second = kwargs["bags"]
    miss = replace(
        first,
        molecule_id="miss",
        precursor_mz=199.0,
        neutral_mass=197.993,
        neutral_mass_clusters=(197.993,),
        scans=(replace(first.scans[0], precursor_mz=199.0),),
    )
    second = replace(
        second,
        scans=(second.scans[0], replace(second.scans[1], precursor_mz=123.044)),
        neutral_mass_clusters=(138.0317, 122.03678),
    )
    # Multi-precursor retrieval adds the second mass group even above the nominal budget.
    extra = "O=C(O)c1ccccc1"
    extra_row = dict(
        smiles=extra,
        metric_key=cached_metric_key_fn()(extra),
        formula="C7H6O2",
        exact_mass=122.03678,
        is_c3=0.0,
    )
    old = kwargs["curated"]
    kwargs.update(
        bags=[miss] if all_empty else [first, miss, second],
        max_candidates=2,
        isorefine_max_candidates=0,
        curated=runner.CuratedCatalogue(
            prior_by_mk={},
            prior_by_ik14={},
            missing_masses=np.r_[122.03678, old.missing_masses],
            missing_rows=[extra_row, *old.missing_rows],
        ),
    )
    return kwargs


@pytest.mark.parametrize("all_empty", [False, True])
def test_masked_miss_and_multi_precursor_union_roundtrip(tmp_path, monkeypatch, all_empty):
    kwargs = _mixed_masked_inputs(all_empty=all_empty)
    model = kwargs["joint_model"]
    cfg = model.joint_cfg
    ckpt = tmp_path / "joint.pt"
    torch.save(
        dict(
            ema_model_state_dict=model.state_dict(),
            forward_cfg=asdict(model.forward_model.cfg),
            pairformer_cfg=asdict(model.pairformer.cfg),
            joint_cfg=asdict(cfg),
            step=1,
        ),
        ckpt,
    )
    provenance = dict(
        checkpoint_sha256=serve_pipeline.slate_file_sha256(ckpt), catalogue_exclusions_sha256="a" * 64
    )
    root = tmp_path / "export"
    signatures = tmp_path / "digests.json"
    csv = tmp_path / "submission.csv"
    for chunk, capture in (
        (1, serve_pipeline.ServeSlateCapture(export_dir=root, provenance=provenance)),
        (3, serve_pipeline.ServeSlateCapture(digest_path=signatures, provenance=provenance)),
    ):
        report = serve_pipeline.run_v33_serving(
            **kwargs,
            output_csv=csv,
            chunk_size=chunk,
            slate_capture=capture,
        )
        assert model.joint_cfg is cfg
        assert report["n_empty_support"] == 1
        assert report["n_cands_total"] == (0 if all_empty else 7)
        assert report["max_slate_size"] == (0 if all_empty else 4)
        assert report["n_fallbacks"] == 0 and report["errors"] == []
    raw = json.loads(signatures.read_text())
    exported = scorer.verify_export(root, ckpt)
    assert raw["digests"] == exported["digests"]
    assert raw["empty_support"] == exported["empty_support"] == ["miss"]
    assert list(raw["digests"]) == [b.molecule_id for b in kwargs["bags"]]
    assert exported["empty_scan_ids"] == {"miss": [0 if all_empty else 1]}
    support = pl.read_parquet(signatures.with_suffix(".support.parquet"))
    assert "miss" not in support["id"]
    assert support.height == (0 if all_empty else 7)
    assert support.schema["is_c3"] == pl.Boolean
    submission = pl.read_csv(csv)
    assert submission["molecule_id"].to_list() == list(raw["digests"])
    assert submission["smiles"].str.split(";").list.len().to_list() == [25] * len(kwargs["bags"])

    # Force the score-only path through a genuinely over-cap shard, too.
    loader = scorer.load_joint_v33_checkpoint
    monkeypatch.setattr(scorer, "load_joint_v33_checkpoint", lambda *a, **kw: loader(*a, **kw, min_k_total=1))
    dst = tmp_path / "offline"
    scorer.main(
        [
            "--export-dir",
            str(root),
            "--joint-ckpt",
            str(ckpt),
            "--output-dir",
            str(dst),
            "--device",
            "cpu",
            "--check-serving",
        ]
    )
    summary = json.loads((dst / "summary.json").read_text())
    assert summary["empty_support"] == ["miss"] and summary["roster"] == list(raw["digests"])
    assert "miss" not in summary["checks"]
    if all_empty:
        assert not list(dst.glob("scores*.parquet"))
    else:
        df = pl.read_parquet(dst / "scores*.parquet")
        assert df.height == 7
        assert df.filter(pl.col("qid") == "q2").height == 4
        assert len(summary["checks"]["q2"]["eval_top25"]) == 4
        exported["empty_scan_ids"]["miss"] = [0]
        with pytest.raises(ValueError, match="empty support digest"):
            scorer._verified_empty_support(exported, scorer.PackedSpectra.load(root / "spectra"))


def test_only_genuine_masked_retrieval_misses_are_certified(tmp_path):
    kwargs = _mixed_masked_inputs(all_empty=True)
    with pytest.raises(ValueError, match="complete query roster"):
        serve_pipeline.run_v33_serving(
            **kwargs,
            output_csv=tmp_path / "out.csv",
            slate_capture=serve_pipeline.ServeSlateCapture(digest_path=tmp_path / "bare.json"),
        )
    kwargs["bags"] = [replace(kwargs["bags"][0], scans=())]
    with pytest.raises(ValueError, match="complete query roster"):
        serve_pipeline.run_v33_serving(
            **kwargs,
            output_csv=tmp_path / "out.csv",
            slate_capture=serve_pipeline.ServeSlateCapture(
                digest_path=tmp_path / "masked.json",
                provenance={"catalogue_exclusions_sha256": "a" * 64},
            ),
        )
    assert not list(tmp_path.glob("*.json"))


def test_one_wide_union_does_not_pad_other_microbatches(monkeypatch):
    model = _tiny_inputs()["joint_model"]
    cfg = model.joint_cfg = replace(model.joint_cfg, k_total=640)
    bags = [SimpleNamespace(cand_mc_rows=np.arange(n)) for n in (732, 3)]
    widths = []

    def forward(batch, *_a, **_kw):
        n = min(len(batch[0].cand_mc_rows), model.joint_cfg.k_total)
        widths.append(n)
        a = torch.arange(n, dtype=torch.float32)[None, :]
        return dict.fromkeys(("ll_total", "ll_phys", "ll_fwd", "delta_ctx"), a) | {"cand_valid": a >= 0}

    monkeypatch.setattr(model, "forward", forward)
    with serve_pipeline.full_slate_inference(model, bags) as cap:
        assert cap == 732
        out, _ = serve_pipeline.score_joint_bags_v33(model, bags, None, None, batch_size=1)
    assert model.joint_cfg is cfg and widths == [732, 3]
    assert out[0]["ll_total"][-1] == 731 and out[1]["ll_total"][-1] == 2
    monkeypatch.setattr(model, "forward", lambda *_a, **_kw: forward([bags[1]]))
    with pytest.raises(ValueError, match="Score shape"), serve_pipeline.full_slate_inference(model, bags):
        serve_pipeline.score_joint_bags_v33(model, bags, None, None)
    assert model.joint_cfg is cfg


@pytest.mark.parametrize("defect", ["no_route", "catalogue_row", "prior", "missing_molecule_row"])
def test_masked_capture_rejects_relabelled_catalogue_rows_and_lost_candidates(tmp_path, monkeypatch, defect):
    kwargs = _tiny_inputs()
    kwargs["bags"] = kwargs["bags"][:1]
    assemble = serve_pipeline._assemble_v33_stage1
    build_context = serve_pipeline.build_ctx_feat_24_from_cands

    def assemble_defective(*args, **kw):
        asm = assemble(*args, **kw)
        row = asm["cands"][0]
        if defect == "missing_molecule_row":
            row["smiles"] = ""
        else:
            row.update(is_c3=1.0, in_move_regio=float(defect != "no_route"))
            if defect == "catalogue_row":
                row["_isomer_row"] = 0
        return asm

    def defective_context(rows):
        ctx = build_context(rows)
        if defect == "prior":
            ctx[0, 7] = 1.0
        return ctx

    monkeypatch.setattr(serve_pipeline, "_assemble_v33_stage1", assemble_defective)
    monkeypatch.setattr(serve_pipeline, "build_ctx_feat_24_from_cands", defective_context)
    export = tmp_path / "slates"
    capture = serve_pipeline.ServeSlateCapture(
        export_dir=export, provenance={"catalogue_exclusions_sha256": "a" * 64}
    )
    with pytest.raises(ValueError, match="missing molecule row|generated candidate provenance"):
        serve_pipeline.run_v33_serving(**kwargs, output_csv=tmp_path / "out.csv", slate_capture=capture)
    assert not (export / "receipt.json").exists()
