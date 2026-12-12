"""Rule 4 audit on real CPU assembly, independent panel inference and raw inference."""

import csv
import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch
from test_v33_serve_slates import _tiny_inputs

from casmi.chem import metric_key
from casmi.v33 import serve_pipeline as serve
from casmi.v33.rule4_trace import _template_digest, fingerprint, trace_model
from scripts.kaggle import audit_v33_rule4 as archived
from scripts.kaggle import run_v33_gate2_replay as gate
from scripts.kaggle import score_v33_slates as scorer
from scripts.kaggle.run_v33_serve import main as run


class _References:
    """Require the per-query reference exclusions at all three retrieval calls."""

    def __init__(self):
        self.seen = []

    def refs(self, scans, *, R, exclude):
        self.seen.append(exclude.tolist())
        return []

    def inject(self, scans, hyps, *, ppm, exclude):
        self.seen.append(exclude.tolist())
        return []

    def features(self, scans, keys, masses, *, exclude):
        self.seen.append(exclude.tolist())
        return dict.fromkeys(("c1_sim_max", "c1_n_matched", "c1_log_lr"), np.zeros(len(keys)))


class _Decoder:
    """Only the decoder is stubbed. Pass-1 scoring and seed selection run normally."""

    def __init__(self):
        self.seen = {}

    def decode_bags(self, bags, formulas, seeds, max_proposals):
        proposals = []
        for bag, formula, drawings in zip(bags, formulas, seeds, strict=True):
            assert formula == "C7H6O3" and len(drawings) == 3
            self.seen[bag.molecule_id] = fingerprint(formula, drawings)
            smi = "O=Cc1ccc(O)c(O)c1"
            key = metric_key(smi)
            proposals.append(
                [
                    SimpleNamespace(
                        smiles=smi,
                        metric_key=key,
                        ik14=key,
                        formula=formula,
                        exact_mass=138.031694,
                        n_draws=1,
                        iso_score=0.5,
                    )
                ]
            )
        return proposals


@pytest.mark.slow(reason="Two raw assemblies plus real panel and serving model calls on CPU")
def test_unmasked_rule4_first_difference_on_live_hooks_and_independent_export(tmp_path):
    kwargs = _tiny_inputs()
    model = kwargs["joint_model"]
    model.joint_cfg = replace(model.joint_cfg, fast_eval_kernels=True)
    a, b = kwargs["bags"]
    alternate = replace(b.scans[0], precursor_mz=161.021, adduct="[M+Na]+")
    kwargs["bags"] = [a, replace(b, scans=(alternate, b.scans[1]))]
    masks = {"q1": [2], "q2": [3, 9]}
    refs = _References()
    decoder = _Decoder()
    kwargs.update(
        reflib=refs,
        reflib_exclude_fn=lambda bag, _: np.asarray(masks[bag.molecule_id]),
        isorefine_runner=decoder,
        isorefine_max_candidates=1,
    )
    ckpt = tmp_path / "weights.pt"
    torch.save(
        dict(
            model_state_dict=model.state_dict(),
            forward_cfg=asdict(model.forward_model.cfg),
            pairformer_cfg=asdict(model.pairformer.cfg),
            joint_cfg=asdict(model.joint_cfg),
        ),
        ckpt,
    )
    provenance = {"checkpoint_sha256": serve.slate_file_sha256(ckpt)}
    export, raw_path = tmp_path / "export", tmp_path / "raw.json"
    serve.run_v33_serving(
        **kwargs,
        output_csv=tmp_path / "never.csv",
        chunk_size=1,
        slate_capture=serve.ServeSlateCapture(export_dir=export, provenance=provenance, audit_stages=True),
    )
    assert not (tmp_path / "never.csv").exists()
    receipt = json.loads((export / "receipt.json").read_text())
    assert receipt["trace"]["model"] == {}
    for uid, stages in receipt["trace"]["assembly"].items():
        assert stages["isorefine_seeds"] == decoder.seen[uid]
        assert (stages["n_base"], stages["n_added"]) == (3, 1)
        assert stages["seed_scores"] != fingerprint(None)
    out = tmp_path / "scores"
    scorer.main(
        [
            "--export-dir",
            str(export),
            "--joint-ckpt",
            str(ckpt),
            "--output-dir",
            str(out),
            "--device",
            "cpu",
            "--check-serving",
        ]
    )
    checks = json.loads((out / "summary.json").read_text())["checks"]
    hook_count = len(model.pairformer._forward_hooks)

    def alter_second_occupancy(_module, _args, kw, result):
        # Simulate a changed occupancy field after score computation. Rankings
        # and all other tensors stay fixed. The hook must read the field itself.
        if (kw["peak_scan_pmz"] > 150).any():
            assert (kw["peak_scan_pmz"] < 150).any()
            return dict(result, p_occ=result["p_occ"] + 0.1)
        return None

    with model.pairformer.register_forward_hook(alter_second_occupancy, with_kwargs=True):
        serve.run_v33_serving(
            **kwargs,
            output_csv=tmp_path / "submission.csv",
            chunk_size=2,
            slate_capture=serve.ServeSlateCapture(
                digest_path=raw_path, provenance=provenance, audit_stages=True
            ),
        )
    assert len(model.pairformer._forward_hooks) == hook_count
    assert refs.seen == (3 * [[2]] + 3 * [[3, 9]]) * 2
    raw = json.loads(raw_path.read_text())
    with (tmp_path / "submission.csv").open() as f:
        served = {
            r["molecule_id"]: [metric_key(s) for s in r["smiles"].split(";")] for r in csv.DictReader(f)
        }

    def compare():
        return gate._stage_parity([("q1", "a"), ("q2", "b")], masks, receipt, raw, checks, checks, served)

    result = compare()
    assert result["passed"], result
    for row in result["per_query"]:
        # Different Pass-1 microbatch shapes may perturb sums. Inputs must agree.
        expected = {"p_occ"} if row["uid"] == "q2" else set()
        assert set(row["differences"]) - {"forward_ll", "seed_scores"} == expected
    traces = raw["trace"]
    assert traces["model"]["q1"]["peak_scan_pmz"] != traces["model"]["q2"]["peak_scan_pmz"]
    for area, field, changed, blocking in (
        ("assembly", "reference_rows", "a" * 64, True),
        ("assembly", "base_slots", "b" * 64, True),
        ("assembly", "isorefine_seeds", "c" * 64, True),
        ("assembly", "added_set", "d" * 64, True),
        ("assembly", "added_slots", "e" * 64, True),
        ("model", "precision", "torch.float16", True),
        ("model", "p_occ", "f" * 64, False),
    ):
        # Keep the final digest and every submitted guess identical.
        stages = traces[area]["q1"]
        previous = stages[field]
        stages[field] = changed
        changed_result = compare()
        assert changed_result["passed"] is not blocking
        row = changed_result["per_query"][0]
        assert row["differences"][-1] == field
        if blocking:
            assert row["blocking_differences"] == [field]
        stages[field] = previous
    served["q1"].reverse()
    assert compare()["per_query"][0]["blocking_differences"] == ["ranking_same_scores"]
    served["q1"].reverse()
    # A common mask bug in both runners must still fail against the gate's mask.
    masks["q1"] = [42]
    assert compare()["per_query"][0]["first_difference"] == "expected_reference_rows"
    masks["q1"] = [2]
    traces["model"] = dict(reversed(traces["model"].items()))
    with pytest.raises(ValueError, match="trace roster"):
        compare()
    traces["model"] = dict(reversed(traces["model"].items()))
    del traces["model"]["q1"]["p_occ"]
    with pytest.raises(ValueError, match="incomplete"):
        compare()


def test_template_trace_distinguishes_missing_empty_and_partial_axes():
    cols = ("tmpl_valid", "tmpl_mz", "tmpl_pmz", "tmpl_dpmz")
    assert _template_digest({}) == _template_digest(dict.fromkeys(cols))
    assert _template_digest(dict.fromkeys(cols, torch.empty(0))) != _template_digest({})
    with pytest.raises(ValueError, match="Incomplete template"):
        _template_digest({"tmpl_valid": torch.ones(1)})


def test_hook_never_survives_errors_or_silent_missing_forward():
    model = _tiny_inputs()["joint_model"]
    original = dict(model.pairformer._forward_hooks)
    with pytest.raises(RuntimeError, match="scorer failed"), trace_model(model, [], [], {}):
        raise RuntimeError("scorer failed")
    assert model.pairformer._forward_hooks == original
    with pytest.raises(ValueError, match="Missing Rule 4"), trace_model(model, [object()], ["q"], {}):
        pass
    assert model.pairformer._forward_hooks == original
    with pytest.raises(ValueError, match="single-bag unmasked"):
        run(["--audit-stages"])
    with pytest.raises(ValueError, match="single-bag unmasked"):
        run(
            [
                "--audit-stages",
                "--reference-exclusions",
                "x",
                "--slate-digests",
                "y",
                "--joint-batch-size",
                "2",
            ]
        )


def test_saved_audit_separates_duplicate_input_sanitization_from_packing(tmp_path):
    row = dict(
        molecule_id="a",
        ms2_mzs=[20.0, 45.0],
        ms2_normalized_intensities=[1.0, 0.5],
        precursor_mz=76.0,
        adduct="[M+H]+",
        collision_energy_ev=[20.0],
        instrument_type="timstof",
    )
    extra = dict(row, precursor_mz=98.0, adduct="[M+Na]+")
    complete = archived.scan_contrasts([row, extra])
    assert complete["multi_pmz"] and not complete["end_to_end"]
    path = tmp_path / "test.parquet"
    pl.DataFrame([row, row, extra]).write_parquet(path)
    stats = [dict(uid="a", group="g", top25_overlap=0.6, serve_top25_in_eval_slate=21)]
    report = archived.audit(path, stats)
    assert report["differing_query_counts"] == {
        "sanitization": {"n_scans": 1},
        "packer": {},
        "end_to_end": {"n_scans": 1},
    }
    assert report["total"]["missing_from_eval"] == 4
    assert report["total"]["shared_reordered"] == 6
    with pytest.raises(ValueError, match="roster"):
        archived.audit(path, stats * 2)
    with pytest.raises(ValueError, match="Inconsistent"):
        archived.audit(path, [dict(stats[0], top25_overlap=1.0)])


def test_checkpoint_policy_matches_independent_panel_loader(tmp_path):
    from scripts.v33.eval_joint_v33_panel import load_joint_checkpoint

    model = _tiny_inputs()["joint_model"]
    path = tmp_path / "panel.pt"
    state = model.state_dict()
    torch.save(
        dict(
            train_truth_ik14s=["TEST"],
            model_state_dict={k: torch.zeros_like(v) for k, v in state.items()},
            ema_model_state_dict=state,
            joint_cfg=asdict(replace(model.joint_cfg, identical_numerics=False)),
            forward_cfg=asdict(model.forward_model.cfg),
            pairformer_cfg=asdict(model.pairformer.cfg),
        ),
        path,
    )
    panel, panel_meta, _ = load_joint_checkpoint(path, device=torch.device("cpu"), max_bag_cands=640)
    replay, _, replay_meta = serve.load_joint_v33_checkpoint(path, device="cpu")
    assert panel_meta["used_ema"] and replay_meta["used_ema"]
    with serve.full_slate_inference(replay, [], fast_eval_kernels=False):
        assert replay.joint_cfg == panel.joint_cfg
    assert replay.joint_cfg.fast_eval_kernels
    replay_state = replay.state_dict()
    for k, v in panel.state_dict().items():
        assert torch.equal(v, replay_state[k])


def test_label_free_rank_bound_sees_complete_permutation():
    keys = list(map(str, range(25)))
    assert gate._rr25_bound(keys, keys) == 0
    assert gate._rr25_bound(keys, keys[::-1]) == 0.96
    assert gate._rr25_bound(keys, [*keys[:-1], "new"]) == 0.04
    assert gate._rr25_bound(keys, []) == 1
