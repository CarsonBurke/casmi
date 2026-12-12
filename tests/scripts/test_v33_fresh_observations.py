from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_joint_forward_pairformer_v33 import _make_joint_model
from test_joint_forward_pairformer_v33 import toy_world as toy_world

from casmi.retrieval.a1_context import A1_CONTEXT
from casmi.v33 import observations as obs
from casmi.v33 import serve_pipeline as serve
from casmi.v33.joint_forward_pairformer import JointForwardPairformerV33
from casmi.v33.rule4_trace import trace_model
from scripts.v33 import train_joint_v33 as trainer


def _binding(*, disabled=False):
    return dict(
        profile=obs.PROFILE,
        inputs=sorted(obs.TRAIN_INPUTS)[0],
        spec2fp=obs.TRAIN_SCORER,
        reference=obs.REFERENCE,
        scan_selection=None,
        disable_alt_hyps=disabled,
    )


def _bag(original, *, obs_shift=0):
    n = len(original.cand_mc_rows)
    gen = np.arange(n) % 2 == 1
    ctx = np.zeros((n, 24), np.float32)
    ctx[:, 0] = gen
    ctx[~gen, 1:18] = np.arange(1, 18) / 100
    ctx[0, 12:15] += obs_shift
    ctx[gen, 18:23] = 1.0
    ctx[-1, 23] = -1.5
    extra = np.arange(n * 12, dtype=np.float32).reshape(n, 12) / 100
    extra[:, 2] -= 1
    extra[:, 8] = np.arange(n) + 72
    extra[:, 9] = ctx[:, 15]
    extra[:, 10:12] = ctx[:, 12:14]
    raw = replace(original, target=-1, ctx_feat=ctx, cand_phys_extra=extra, is_gen=gen)
    return replace(obs.seal(raw, _binding()), target=original.target, fold_id=1)


def _network(world, *, fresh=True, source=True):
    base = _make_joint_model(len(world["adducts"]), k_grad=3, dropout=0.0, prior_clear_prob=0.0)
    pc = replace(
        base.pairformer.cfg,
        cand_phys_dim=16,
        ctx_dim=24,
        source_odds=source,
        prior_clear_col_indices=tuple(range(1, 12)),
    )
    jc = replace(base.joint_cfg, observations=obs.PROFILE if fresh else None)
    m = JointForwardPairformerV33(base.forward_model, pc, jc)
    with torch.no_grad():
        m.pairformer.head_out.weight.normal_(std=0.1)
        m.pairformer.stream_b.ctx_fc2.weight.normal_(std=0.1)
        if source:
            m.pairformer.stream_b.source.support[-1].weight.normal_(std=0.1)
    return m


def _trace(model, world, bag):
    captured = {}

    def hook(_, args, kwargs):
        captured["physics"] = kwargs["cand_phys_feat"]
        captured["context"] = kwargs["ctx_feat"].requires_grad_(True)

    h = model.pairformer.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        out = model([bag], world["ms"], world["packed"])
    finally:
        h.remove()
    return out, captured["physics"], captured["context"]


@pytest.mark.parametrize("source", [True, False])
def test_live_gradient_sentinels(toy_world, source):
    bag = _bag(toy_world["bags"][0])
    m = _network(toy_world, source=source).train()
    out, physical, ctx = _trace(m, toy_world, bag)
    assert torch.equal(ctx[0, :, :15], torch.from_numpy(bag.ctx_feat[:, :15]))
    assert torch.equal(ctx[0, :, 19:], torch.from_numpy(bag.ctx_feat[:, 19:]))
    assert not ctx[:, :, 15:19].any() and not physical[:, :, 13:].any()
    assert physical[0, :, 12].unique().numel() == len(bag.cand_mc_rows)
    assert (physical[0, :, 12] <= 0).all()
    p, c = torch.autograd.grad(out["ll_phys"][0, 0], (physical, ctx), retain_graph=True, allow_unused=True)
    assert c is None
    g = p[..., 6:13].abs().sum((0, 1))
    assert torch.isfinite(g).all() and (g > 0).all()
    c, p = torch.autograd.grad(
        out["ll_total_stream_b"][0, 0], (ctx, physical), retain_graph=True, allow_unused=True
    )
    assert p is None
    active = c[..., [12, 13, 14, 23]].abs().sum((0, 1))
    assert torch.isfinite(active).all() and (active > 0).all()
    if source:
        logit = out["ll_total_stream_b"][0]
        gen = torch.from_numpy(bag.is_gen)
        mass = logit[~gen].logsumexp(0) - logit[gen].logsumexp(0)
        (s,) = torch.autograd.grad(mass, ctx)
        assert (s[..., 12:15].abs().sum((0, 1)) > 0).all()
        assert s[..., 1:12].abs().max() < 1e-6
    with torch.no_grad():
        m.eval()
        old = m([bag], toy_world["ms"], toy_world["packed"])
        alt = m([_bag(toy_world["bags"][0], obs_shift=0.5)], toy_world["ms"], toy_world["packed"])
        torch.testing.assert_close(old["ll_phys"], alt["ll_phys"], atol=0, rtol=0)
        assert not torch.equal(old["ll_total"], alt["ll_total"])
    print("absolute gradients", source, "inverse", g.tolist(), "context", active.tolist())


def test_legacy_zero_policy_and_cross_mode_rejection(toy_world):
    m = _network(toy_world, fresh=False).train()
    bag = _bag(toy_world["bags"][0])
    _, p, c = _trace(m, toy_world, bag)
    assert not p[..., 6:].any() and not c[..., 12:19].any() and not c[..., 23].any()
    fresh = _network(toy_world)
    with pytest.raises(RuntimeError, match="fresh_observations"):
        m.load_state_dict(fresh.state_dict(), strict=True)
    with pytest.raises(ValueError, match="unsealed"):
        fresh([toy_world["bags"][0]], toy_world["ms"], toy_world["packed"])
    with pytest.raises(ValueError, match="isolated"):
        JointForwardPairformerV33(
            m.forward_model,
            replace(m.pairformer.cfg, source_odds=False, context_mode="context_in_trunk"),
            fresh.joint_cfg,
        )


def test_input_binding_and_missing_training_channel(toy_world):
    raw = toy_world["bags"][0]
    bag = _bag(raw)
    obs.validate(bag, obs.digest(_binding()))
    for field in ("ctx_feat", "cand_phys_extra", "cand_mc_rows", "is_gen", "formula_ids"):
        changed = replace(bag, **{field: getattr(bag, field)[::-1]})
        with pytest.raises(ValueError, match="changed"):
            obs.validate(changed)
    with pytest.raises(ValueError):
        obs.validate(bag, obs.digest(_binding(disabled=True)))
    with pytest.raises(ValueError, match="anonymous"):
        obs.seal(raw, _binding())
    with pytest.raises(ValueError, match="unsigned"):
        obs.binding({}, training=True, disable_alt_hyps=False, scan_selection=None)
    with pytest.raises(ValueError, match="unsigned"):
        obs.binding(
            {"catalogue_exclusions_sha256": "copied"},
            training=False,
            disable_alt_hyps=False,
            scan_selection=None,
        )
    obs.verify_support([1] * 10 + [0], True)
    for counts in ([1] * 10 + [0], [0] + [1] * 10, [1] * 5):
        with pytest.raises(ValueError, match="support"):
            obs.verify_support(counts, False)


def test_fresh_static_rule4_trace_rejects_changes(toy_world):
    model = _network(toy_world).eval()
    model.joint_cfg = replace(model.joint_cfg, a1_context=A1_CONTEXT)
    bag = _bag(toy_world["bags"][0])
    trace = {}
    args = [bag], toy_world["ms"], toy_world["packed"]
    with trace_model(model, [bag], ["q"], trace):
        model(*args)
    assert trace["q"]["effective_static_physics"] and trace["q"]["effective_context"]

    def perturb(_, args, kw):
        kw["ctx_feat"][..., 12] = 0

    handle = model.pairformer.register_forward_pre_hook(perturb, with_kwargs=True)
    try:
        with pytest.raises(ValueError, match="changed fresh"), trace_model(model, [bag], ["q"], {}):
            model(*args)
    finally:
        handle.remove()


def test_checkpoint_roundtrip_and_proof_tampering(toy_world, tmp_path):
    m = _network(toy_world)
    m.joint_cfg = replace(m.joint_cfg, a1_context=A1_CONTEXT)
    tag = "9" * 64
    proof = dict(binding=_binding(), guard=obs.GUARD, reach_manifest=tag, nonzero=[1] * 11)
    ck = dict(
        ema_model_state_dict=m.state_dict(),
        joint_cfg=asdict(m.joint_cfg),
        forward_cfg=asdict(m.forward_model.cfg),
        pairformer_cfg=asdict(m.pairformer.cfg),
        reach_manifest_sha256=tag,
        observations=proof,
        adducts=toy_world["adducts"],
    )
    torch.save(ck, tmp_path / "ck.pt")
    restored, _, meta = serve.load_joint_v33_checkpoint(tmp_path / "ck.pt", device="cpu")
    assert meta["observations"] == proof and restored.joint_cfg.observations == obs.PROFILE
    assert restored.joint_cfg.a1_context == A1_CONTEXT
    trainer._load_joint_start(m, ck)
    with pytest.raises(ValueError, match="A1"):
        trainer._load_joint_start(m, dict(ck, joint_cfg=dict(ck["joint_cfg"], a1_context=None)))
    for bad in [
        None,
        dict(proof, reach_manifest="0" * 64),
        dict(proof, nonzero=[0] * 11),
        dict(proof, guard="a" * 64),
        dict(proof, binding=dict(_binding(), spec2fp=obs.SERVE_SCORER)),
    ]:
        with pytest.raises(ValueError):
            obs.checkpoint(dict(ck, observations=bad))
        with pytest.raises(ValueError):
            trainer._load_joint_start(m, dict(ck, observations=bad))


def test_complete_injected_logits_and_fail_closed():
    cands = [dict(is_c3=True, s_ret=0), dict(c1_sim_max=0, c1_frag_max=0, c1_n_matched=0)]
    fps = np.ones((2, 256), np.uint8)
    probability = np.full(2048, 0.25)

    def complete(_, rows):
        assert rows.shape == (1, 256)
        return [4.0]

    scorer = SimpleNamespace(score_fp_u8=complete)
    assert obs.complete_retrieval(cands, scorer, object(), fps, probability) == 1
    assert [c["s_ret"] for c in cands] == [0, 4]
    for bad in (None, np.zeros_like(fps), fps[:1]):
        with pytest.raises(ValueError):
            obs.complete_retrieval(cands, scorer, object(), bad, probability)
    del cands[-1]["c1_frag_max"]
    with pytest.raises(ValueError, match="reference"):
        obs.complete_retrieval(cands, scorer, object(), fps, probability)


def test_training_export_only_and_matching_scoring_configuration(monkeypatch):
    args = SimpleNamespace(
        fresh_observations=False,
        pin_ppm_cal=True,
        no_ema=False,
        spec2fp_ckpt=True,
        reflib_v2=True,
        analog_store=None,
        training_export_cache=None,
        disable_alt_hyps=False,
        scan_selection=None,
    )
    meta = {"used_ema": True, "step": 1, "max_scans_per_bag": 4, "observations": {"binding": _binding()}}
    monkeypatch.setattr(obs, "check_assets", lambda *a, **kw: None)
    assert obs.runtime(args, meta, None)["spec2fp"] == obs.SERVE_SCORER
    args.disable_alt_hyps = True
    with pytest.raises(ValueError, match="recipe"):
        obs.runtime(args, meta, None)
    args.fresh_observations = True
    with pytest.raises(ValueError, match="step-zero"):
        obs.runtime(args, meta, None)
    with pytest.raises(ValueError, match="guarded"):
        trainer.main(
            [
                "--forward-ckpt",
                "absent",
                "--spectra-store",
                "absent",
                "--train-bags",
                "absent",
                "--out-dir",
                "absent",
                "--fresh-observations",
            ]
        )


def test_fresh_profile_on_signed_base_and_coverage_variants(tmp_path, monkeypatch):
    from scripts.kaggle import run_v33_gate2_replay as gate
    from scripts.kaggle.run_v33_serve import build_parser
    from scripts.v33 import training_slates as train

    monkeypatch.setattr(gate, "_resolve_templates_store", lambda *_: tmp_path)
    prov = dict(
        test_sha256="8c0b5b8e0527575cb4ea35291b127e22953c3aaf1b2d45fc45e51fb42598d37f",
        exclusions_sha256="16b900a6973613e311204a2fc36aa992dfa45e231055b670dd6adef2932d11d4",
        catalogue_exclusions_sha256="4119f38aba5dd2178bb5f99496c0cd2e2bb03ac43be517e11ad0b59519dead7f",
        checkpoint_sha256="f895c168988a1f635daaf5116ec59113c8dc6713e9fef37832464b411d7257e1",
    )
    for selection in (None, "coverage-v1"):
        for disabled in (False, True):
            cli = train._cli(
                tmp_path,
                tmp_path / "inverse.pt",
                scan_selection=selection,
                disable_alt_hyps=disabled,
                a1_context=A1_CONTEXT,
                fresh_observations=True,
            )
            args = build_parser().parse_args(cli)
            assert args.scan_selection == selection and args.disable_alt_hyps is disabled
            assert args.a1_context == A1_CONTEXT and args.fresh_observations
            proof = obs.binding(prov, training=True, scan_selection=selection, disable_alt_hyps=disabled)
            receipt = dict(
                provenance=dict(prov, policy=vars(args)),
                observations=proof,
                training_cache=True,
                assembly_only=True,
                a1_context=A1_CONTEXT,
            )
            train._check_requested_context(receipt, args.a1_context, True)
            with pytest.raises(ValueError):
                train._check_requested_context(receipt, args.a1_context, False)
            with pytest.raises(ValueError):
                train._check_requested_context(receipt, None, True)
            with pytest.raises(ValueError):
                train._check_requested_context(dict(receipt, observations=_binding()), args.a1_context, True)


def test_sealed_stage6_shared_store_label_and_training_readback(tmp_path, monkeypatch):
    import json

    import polars as pl
    from test_molstore import _full_store
    from test_v33_masked_runner import _mixed_masked_inputs
    from test_v33_training_slates import _panel, _split

    from casmi.cache import CACHE
    from casmi.molstore import Heavy3CutMolStore, mol_cache
    from scripts.kaggle.score_v33_slates import verify_export
    from scripts.v33 import training_slates as train
    from scripts.v33.eval_joint_v33_panel import list_bag_shards, load_bags_and_meta
    from scripts.v33.profile_training_export import PLAN
    from scripts.v33.reach_audit import ReachAudit

    class Library:
        def refs(self, *args, exclude, **kw):
            np.testing.assert_array_equal(exclude, [4])
            return []

        def inject(self, *args, exclude, **kw):
            np.testing.assert_array_equal(exclude, [4])
            return []

        def features(self, scans, mks, masses, *, exclude):
            np.testing.assert_array_equal(exclude, [4])
            return {
                k: np.full(len(mks), v)
                for k, v in (("c1_sim_max", 0.6), ("c1_frag_max", 0.7), ("c1_n_matched", 4), ("c1_log_lr", 2))
            }

    scorer = SimpleNamespace(
        encode_clean_bags=lambda bags: [SimpleNamespace(z_rank=np.ones(2048, np.float32)) for _ in bags],
        score_fp_u64=lambda enc, rows: np.arange(len(rows), dtype=np.float32) + 10,
    )
    seed = tmp_path / "seed.pt"
    seed.write_bytes(b"seed")
    prov = dict(
        test_sha256="r",
        catalogue_exclusions_sha256="m",
        exclusions_sha256="e",
        checkpoint_sha256=train._sha(seed),
    )
    monkeypatch.setattr(obs, "TRAIN_INPUTS", {obs.digest(prov)})
    policy = dict(
        disable_alt_hyps=True, no_ema=False, strict_no_failsafe=True, pin_ppm_cal=True, max_queries=None
    )
    proof = obs.binding(prov, training=True, disable_alt_hyps=True, scan_selection=None)
    _full_store(mol_cache().root, ["CCC"])
    root = tmp_path / "export"
    capture = serve.ServeSlateCapture(
        export_dir=root, provenance=dict(prov, policy=policy), training_cache=CACHE.parent.resolve()
    )
    inputs = _mixed_masked_inputs()
    model = inputs["joint_model"]
    model.joint_cfg = replace(model.joint_cfg, a1_context=A1_CONTEXT)
    inputs["retriever"] = SimpleNamespace(a1_context=A1_CONTEXT, retrieve=lambda *_a, **_kw: [])
    report = serve.run_v33_serving(
        **inputs,
        output_csv=tmp_path / "forbidden.csv",
        slate_capture=capture,
        observation_binding=proof,
        reflib=Library(),
        reflib_exclude_fn=lambda *_: np.array([4]),
        spec2fp_scorer=scorer,
        enable_alt_hypotheses=False,
    )
    train._write(tmp_path / "report.json", report)
    receipt = verify_export(root, seed, training_cache=train._binding())
    assert obs.verify_export(receipt) == proof
    bags, meta = load_bags_and_meta(list_bag_shards([root]))
    assert len(bags) == 2
    for bag in bags:
        obs.validate(bag, obs.digest(proof))
    panel = _panel(inputs["bags"], [meta[0]["issued_keys"][-1], "Y" * 14, "X" * 14])
    split = _split(tmp_path, monkeypatch, "J" * 14)
    split["inputs_sha256"][str(train.FORWARD)] = train._sha(seed)
    out = tmp_path / "packed"
    out.mkdir()
    libs = {b.molecule_id: ["synthetic"] * len(b.scans) for b in inputs["bags"]}
    # Supply the tiny declared-only training plan exercised by this fixture.
    plan = dict(disable_alt_hyps=True, base_plan_sha256=PLAN)
    train._write(tmp_path / "plan.json", plan)
    monkeypatch.setattr(train, "_variant", lambda selection, disabled, physics: plan)
    summary = train._pack(tmp_path, split, panel, receipt, out, scan_libraries=libs)
    assert summary["observations"] == proof and summary["a1_context"] == A1_CONTEXT
    files = list_bag_shards([out / "train"])
    path = out / "reach_manifest.json"
    ms = Heavy3CutMolStore(mol_cache(), persistent=True)

    def check():
        return ReachAudit(
            path,
            files,
            4,
            mol_store=ms,
            spectra_root=root / "spectra",
            forward_ckpt=seed,
            fresh_observations=True,
        )

    with pytest.raises(ValueError, match="guarded"):
        check()
    table = json.loads(path.read_text())
    assert table["observations"] == proof
    train._write(out / "guarded.json", dict(table, guard_sha256=obs.GUARD))
    (out / "guarded.json").replace(path)
    audit = check()
    assert audit.a1_context == A1_CONTEXT
    # Synthetic ledger replaces the real, separately tested acquisition guard.
    audit.fit = {str(v["owner_id"]): v for v in pl.read_parquet(out / "reach.parquet").iter_rows(named=True)}
    for f in files:
        trainer.load_joint_bags(f, reach_audit=audit, audit_training_input=True)
    summary = audit.finish()
    assert summary["n_misses"] == 1 and summary["observations"]["binding"] == proof


def test_raw_fresh_runner_excludes_all_copies_before_any_library_reads(tmp_path):
    from test_v33_serve_slates import _tiny_inputs

    kwargs = _tiny_inputs()
    base = kwargs["joint_model"]
    m = JointForwardPairformerV33(
        base.forward_model,
        replace(base.pairformer.cfg, prior_clear_col_indices=tuple(range(1, 12)), source_odds=True),
        replace(base.joint_cfg, observations=obs.PROFILE),
    ).eval()
    calls = []

    class Library:
        def eval_exclusions(self, scans, truth):
            assert truth == ()
            calls.append("mask")
            return np.array([3, 6])

        def refs(self, *args, exclude, **kw):
            np.testing.assert_array_equal(exclude, [3, 6])
            calls.append("refs")
            return []

        def inject(self, *args, exclude, **kw):
            np.testing.assert_array_equal(exclude, [3, 6])
            calls.append("inject")
            return []

        def features(self, scans, mks, masses, *, exclude):
            np.testing.assert_array_equal(exclude, [3, 6])
            calls.append("features")
            return {
                k: np.full(len(mks), v)
                for k, v in (("c1_sim_max", 0.6), ("c1_frag_max", 0.7), ("c1_n_matched", 4), ("c1_log_lr", 2))
            }

    scorer = SimpleNamespace(
        encode_clean_bags=lambda bags: [SimpleNamespace(z_rank=np.ones(2048, np.float32)) for _ in bags],
        score_fp_u64=lambda enc, rows: np.arange(len(rows), dtype=np.float32) + 10,
    )
    kwargs.update(
        joint_model=m, spec2fp_scorer=scorer, reflib=Library(), output_csv=tmp_path / "submission.csv"
    )
    with pytest.raises(ValueError, match="Missing fresh"):
        serve.run_v33_serving(**kwargs)
    proof = obs.binding({}, training=False, disable_alt_hyps=False, scan_selection=None)
    actual = serve.run_v33_serving(**kwargs, observation_binding=proof)
    assert not actual["n_fallbacks"] and actual["n_queries"] == 2 and kwargs["output_csv"].is_file()
    assert calls == ["mask", "refs", "inject", "features"] * 2
