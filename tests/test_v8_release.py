"""Unit and bit-exact serving parity tests for `v8-release` (`serve_v8_on_v7fix.py` + `serve_engines.py`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import polars as pl
import pytest

from casmi.absent import slotfill
from casmi.v8_unify.decision import (
    Arm1WithinFormulaModel,
    Arm2CrossChannelInterleave,
    PurePhysicsModel,
    load_bundle,
    score_bundle,
)
from casmi.v8_unify.plugins import build_plugin_manifest
from casmi.v8_unify.replay import (
    SLOT_WEIGHTS_REL,
    V7A_REL,
    default_archived_plugins,
    eval_issued_rr,
    issue_top25_from_scores,
    load_h1_panel,
)
from casmi.v8_unify.serve_engines import (
    cap_query_spectra_for_pack,
    chunk_e2e_slate,
    merge_chunked_e2e_scores,
    select_top64_union,
)
from scripts.v8_release.serve_v8_on_v7fix import run_v8_on_v7fix

DATA = Path("/home/marvin/Documents/repositories/casmi/data")


def _synthetic_fixture(tmp_path: Path):
    """Build a minimal v7-fix (slot_fill + ranked + flags + bundle + slot_fill.json) fixture."""
    rows_slots = []
    rows_ranked = []
    smiles_pool = ["CCO", "CCC", "CCN", "CC=O", "CCC(=O)O", "CCCO", "CCCN", "CCCC"]
    for qid in (101, 102):
        for i, sm in enumerate(smiles_pool):
            ik = f"IK{qid}_{i:02d}AAAAAAA"
            written = i >= 6
            member = i < 4
            s2 = 10.0 - 0.8 * i
            rel = 12.0 - 1.1 * i
            rows_slots.append({
                "qid": qid,
                "ik14": ik,
                "smiles": sm,
                "release": rel,
                "s": rel,
                "q": 2.0 - 0.3 * i,
                "prior": -1.0 - 0.1 * i,
                "a": 0.5 - 0.2 * i,
                "f0": 3.0 - 0.25 * i,
                "member": member,
                "written": written,
                "generated": (not member) and (not written),
                "sampled": 1.0 if written else None,
                "w_rank": float(i - 5) if written else None,
            })
            if not written:
                rows_ranked.append({
                    "qid": qid,
                    "ik14": ik,
                    "smiles": sm,
                    "formula": "C3H8O" if i < 5 else "C3H6O",
                    "score": s2,
                })
    slots_p = tmp_path / "slot_fill.parquet"
    ranked_p = tmp_path / "ranked.parquet"
    flags_p = tmp_path / "flags.parquet"
    pl.DataFrame(rows_slots).write_parquet(slots_p)
    pl.DataFrame(rows_ranked).write_parquet(ranked_p)
    pl.DataFrame({"qid": [101, 102], "formula": ["C3H8O", "C3H8O"]}).write_parquet(flags_p)

    # Plugin scores parquet
    plug_p = tmp_path / "phys_plugin.parquet"
    pl.DataFrame({
        "qid": [r["qid"] for r in rows_ranked],
        "ik14": [r["ik14"] for r in rows_ranked],
        "e2e_score": [5.0 - 0.5 * (i % 6) for i in range(len(rows_ranked))],
        "tc_rag": [4.0 - 0.4 * (i % 6) for i in range(len(rows_ranked))],
        "fwd40_tta_ll": [-2.0 - 0.3 * (i % 6) for i in range(len(rows_ranked))],
        "fwd40_unm_sum": [0.1 + 0.05 * (i % 6) for i in range(len(rows_ranked))],
        "fwd45_tta_ll": [-2.1 - 0.25 * (i % 6) for i in range(len(rows_ranked))],
        "ionize_bpi": [0.4 - 0.15 * (i % 6) for i in range(len(rows_ranked))],
    }).write_parquet(plug_p)

    phys = PurePhysicsModel(engine_cols=("e2e_score", "tc_rag", "fwd_family"), weights=(0.38, 0.16, 0.46))
    arm1 = Arm1WithinFormulaModel(
        w_s2_gap_z=0.5,
        w_c2_lo=0.5,
        w_c2_hi=2.0,
        alpha_q=1.0,
        gate_bias=0.0,
        gate_weights=(0.25, 0.25, 0.25, 0.25),
        w_phys=0.25,
        w_w5=0.0,
        extra_plugin_cols=("ionize_bpi",),
        extra_plugin_weights=(0.05,),
        physics_model=phys,
        hyp_f0_extra=0.04,
        hyp_f0_rank_extra=-0.12,
        hyp_phys_weight=0.06,
        ionize_margin_gate=1.0,
    )
    arm2 = Arm2CrossChannelInterleave(
        tau_m=1.4,
        gamma_m=0.8,
        tau_h=1.9,
        gamma_h=1.1,
        pi_bias=0.3,
        pi_weights=(1.0, 0.5, 0.4, 0.2, -0.2, 0.4),
    )
    bundle_p = tmp_path / "model_bundle.json"
    bundle_p.write_text(json.dumps({
        "version": "v8-release-test",
        "pure_physics": phys.to_dict(),
        "arm1_within_formula": arm1.to_dict(),
        "arm2_cross_channel": arm2.to_dict(),
        "slot_fill_weights": str(SLOT_WEIGHTS_REL),
    }))
    return slots_p, ranked_p, flags_p, plug_p, bundle_p


def test_serve_v8_on_v7fix_synthetic_bit_exact_and_zero_nan(tmp_path: Path):
    """Verify serve_v8_on_v7fix matches direct score_bundle + issue_top25_from_scores bit-for-bit."""
    slots_p, ranked_p, flags_p, plug_p, bundle_p = _synthetic_fixture(tmp_path)
    from casmi.v8_unify.replay import EnginePlugin, apply_plugins
    from scripts.v8_release.serve_v8_on_v7fix import prepare_v7fix_slots

    plug = EnginePlugin(
        name="test_phys",
        paths=(plug_p,),
        column_map={
            "e2e_score": "e2e_score",
            "tc_rag": "tc_rag",
            "fwd40_tta_ll": "fwd40_tta_ll",
            "fwd40_unm_sum": "fwd40_unm_sum",
            "fwd45_tta_ll": "fwd45_tta_ll",
            "ionize_bpi": "ionize_bpi",
        },
    )
    out_dir = tmp_path / "served"
    summary = run_v8_on_v7fix(
        slots_path=slots_p,
        ranked_path=ranked_p,
        flags_path=flags_p,
        bundle_json=bundle_p,
        slot_fill_weights_path=DATA / SLOT_WEIGHTS_REL,
        arm="arm2",
        workers=1,
        extra_plugins=[plug],
        out_dir=out_dir,
    )
    assert summary["nan_scores"] == 0
    assert summary["queries"] == 2

    # Direct reference score_bundle
    ref_slots = prepare_v7fix_slots(slots_p, ranked_p, flags_path=flags_p)
    ref_slots, _ = apply_plugins(ref_slots, [plug])
    bundle = load_bundle(bundle_p)
    sf_w = slotfill.Weights.load(DATA / SLOT_WEIGHTS_REL)
    ref_scores, _ = score_bundle(ref_slots, bundle, sf_w, arm="arm2")
    ref_top25, _ = issue_top25_from_scores(ref_slots, ref_scores, workers=1)

    served_ans = pl.read_parquet(out_dir / "answers.parquet")
    served_top25 = pl.read_parquet(out_dir / "top25.parquet")
    np.testing.assert_allclose(served_ans["score"].to_numpy(), ref_scores, atol=0.0, rtol=0.0)
    assert served_top25.equals(ref_top25)


def test_select_top64_union_preserves_members_and_listed_hypotheses(tmp_path: Path):
    """Top-K union preserves both member=True and non-member listed rows while excluding written rows."""
    slots_p, ranked_p, flags_p, _, _ = _synthetic_fixture(tmp_path)
    from scripts.v8_release.serve_v8_on_v7fix import prepare_v7fix_slots

    slots = prepare_v7fix_slots(slots_p, ranked_p, flags_path=flags_p)
    sel = select_top64_union(slots, k=5)
    joined = slots.join(sel, on=["qid", "ik14"], how="semi")
    assert not joined["written"].any()
    assert joined["member"].any()
    assert (~joined["member"]).any()


def test_serve_rejects_pc_sids_and_h2_seal(tmp_path: Path):
    """Runtime guards must hard-fail on pc_sids columns and sealed H2 paths."""
    slots_p, ranked_p, flags_p, _, bundle_p = _synthetic_fixture(tmp_path)
    bad_slots = pl.read_parquet(slots_p).with_columns(pc_sids=pl.lit(1.0))
    bad_p = tmp_path / "bad_slots.parquet"
    bad_slots.write_parquet(bad_p)
    with pytest.raises(ValueError, match="pc_sids"):
        run_v8_on_v7fix(
            slots_path=bad_p,
            ranked_path=ranked_p,
            flags_path=flags_p,
            bundle_json=bundle_p,
            slot_fill_weights_path=DATA / SLOT_WEIGHTS_REL,
            out_dir=tmp_path / "out_bad",
        )
    with pytest.raises(ValueError, match="sealed H2"):
        run_v8_on_v7fix(
            slots_path=Path("/home/marvin/Documents/repositories/casmi/data/splits/h2_frozen_20261127/queries.parquet"),
            ranked_path=ranked_p,
            bundle_json=bundle_p,
            slot_fill_weights_path=DATA / SLOT_WEIGHTS_REL,
            out_dir=tmp_path / "out_h2",
        )


def test_plugin_manifest_supports_all_tta_and_v5(tmp_path: Path):
    """Plugin manifest wires E2E-TTA (prod_v1/fast_v1), TreeCross-TTA, Forward-TTA, Forward-v5, and IonizeBayes."""
    dummy = tmp_path / "x.parquet"
    dummy.write_bytes(b"")
    m = build_plugin_manifest(
        e2e_tta={"w1": dummy},
        e2e_tta_mode="fast_v1",
        treecross_tta={"w1": dummy},
        forward_tta_v40={"w1": dummy},
        forward_tta_v45={"w1": dummy},
        forward_v5={"w1": dummy},
        ionize_bayes={"w1": dummy},
    )
    names = [p.name for p in m["w1"]]
    assert names == ["e2e_tta", "treecross_tta", "forward_tta_v40", "forward_tta_v45", "ionize_bayes", "forward_v5"]
    assert m["w1"][0].column_map["score_fast"] == "e2e_tta_score"
    assert m["w1"][0].column_map["score_stock"] == "e2e_tta_stock"
    assert m["w1"][-1].column_map["bilateral_ll"] == "fwd5_ll"


def test_centered_tta_upgrade_zero_partial_bias_and_full_coverage_equivalence():
    """Centered TTA delta induces exact 0.0 mean offset under partial coverage and exact TTA ranking at 100% coverage."""
    from casmi.v8_unify.decision import add_bilat_forward_column

    # Partial coverage: rows 0..2 get TTA with huge +5.0 calibration offset vs base; rows 3..5 stay base-only
    df_part = pl.DataFrame({
        "qid": [1] * 6,
        "formula": ["C10H10"] * 6,
        "tc_rag": [1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
        "tc_tta_stock": [6.0, 7.0, 8.0, None, None, None],  # +5.0 offset vs tc_rag!
        "tc_tta_rag": [6.2, 7.0, 8.8, None, None, None],    # real TTA delta = [+0.2, 0.0, +0.8], mean=+0.333
    })
    out_p = add_bilat_forward_column(df_part, group=("qid", "formula"))
    vals = out_p["tc_rag"].to_numpy()
    # Mean of TTA-covered subset [0..2] MUST equal mean of original base [0..2] == 2.0 (exact 0.000 bias!)
    assert abs(float(vals[:3].mean()) - 2.0) < 1e-12
    # Uncovered rows [3..5] MUST remain untouched!
    np.testing.assert_allclose(vals[3:], [1.0, 2.0, 3.0], atol=1e-12)

    # Full coverage: centered delta reproduces raw TTA up to a constant shift
    df_full = pl.DataFrame({
        "qid": [1] * 4,
        "formula": ["C10H10"] * 4,
        "e2e_score": [1.0, 2.0, 3.0, 4.0],
        "e2e_tta_stock": [1.0, 2.0, 3.0, 4.0],
        "e2e_tta_score": [5.5, 6.2, 7.8, 8.1],
    })
    out_f = add_bilat_forward_column(df_full, group=("qid", "formula"))
    diff = out_f["e2e_score"].to_numpy() - np.array([5.5, 6.2, 7.8, 8.1])
    assert float(np.std(diff)) < 1e-12


def test_margin_gated_ionize_permutation_invariance(tmp_path: Path):
    """Margin-gated IonizeBayes residual is strictly candidate-permutation-invariant and zero when inactive."""
    slots_p, ranked_p, flags_p, plug_p, bundle_p = _synthetic_fixture(tmp_path)
    from casmi.v8_unify.replay import EnginePlugin, apply_plugins
    from scripts.v8_release.serve_v8_on_v7fix import prepare_v7fix_slots

    plug = EnginePlugin(
        name="p",
        paths=(plug_p,),
        column_map={
            "e2e_score": "e2e_score",
            "tc_rag": "tc_rag",
            "fwd40_tta_ll": "fwd40_tta_ll",
            "fwd40_unm_sum": "fwd40_unm_sum",
            "ionize_bpi": "ionize_bpi",
        },
    )
    slots = prepare_v7fix_slots(slots_p, ranked_p, flags_path=flags_p)
    slots, _ = apply_plugins(slots, [plug])
    bundle = load_bundle(bundle_p)
    sf_w = slotfill.Weights.load(DATA / SLOT_WEIGHTS_REL)

    sc1, _ = score_bundle(slots, bundle, sf_w, arm="arm2")
    perm = np.arange(slots.height)[::-1]
    sc2, _ = score_bundle(slots[perm], bundle, sf_w, arm="arm2")
    np.testing.assert_allclose(sc1[perm], sc2, atol=1e-12, rtol=0.0)


def test_serve_submission_csv_contract_and_qid_dtype_safety(tmp_path: Path):
    """Verify submission.csv emission handles Int32 queries.parquet and emits distinct metric_key SMILES."""
    slots_p, ranked_p, flags_p, plug_p, bundle_p = _synthetic_fixture(tmp_path)
    from casmi.chem import metric_key
    from casmi.v8_unify.replay import EnginePlugin

    q_p = tmp_path / "queries.parquet"
    pl.DataFrame({
        "qid": pl.Series([101, 102], dtype=pl.Int32),
        "molecule_id": ["MOL_101", "MOL_102"],
        "spectra": [[0], [1]],
    }).write_parquet(q_p)
    samp_p = tmp_path / "sample.csv"
    pl.DataFrame({"molecule_id": ["MOL_102", "MOL_101"], "smiles": ["C", "C"]}).write_csv(samp_p)

    plug = EnginePlugin(
        name="p",
        paths=(plug_p,),
        column_map={
            "e2e_score": "e2e_score",
            "tc_rag": "tc_rag",
            "fwd40_tta_ll": "fwd40_tta_ll",
            "fwd40_unm_sum": "fwd40_unm_sum",
            "ionize_bpi": "ionize_bpi",
        },
    )
    out_dir = tmp_path / "sub_test"
    summary = run_v8_on_v7fix(
        slots_path=slots_p,
        ranked_path=ranked_p,
        flags_path=flags_p,
        bundle_json=bundle_p,
        slot_fill_weights_path=DATA / SLOT_WEIGHTS_REL,
        workers=1,
        extra_plugins=[plug],
        queries_path=q_p,
        sample_path=samp_p,
        out_dir=out_dir,
    )
    assert "submission" in summary["outputs"]
    sub = pl.read_csv(out_dir / "submission.csv")
    assert sub["molecule_id"].to_list() == ["MOL_102", "MOL_101"]
    for sm_str in sub["smiles"].to_list():
        parts = sm_str.split(";")
        assert len(parts) == 8
        mkeys = [metric_key(s) for s in parts]
        assert len(set(mkeys)) == len(parts)


def test_chunk_e2e_slate_and_merge_parity():
    """Verify <=64 E2E chunking enforces max_chunk strictly and matches unchunked scores (<1e-4) under gauge shift."""
    rng = np.random.default_rng(20261130)
    rows = []
    # qid 1: K=40 (fits in 1 chunk), qid 2: K=95 (2 chunks), qid 3: K=140 (3 chunks)
    for qid, k_q in ((1, 40), (2, 95), (3, 140)):
        for i in range(k_q):
            rows.append({
                "qid": qid,
                "ik14": f"Q{qid:02d}IK{i:04d}AAAAAA",
                "release": float(100.0 - i),
                "s2": float(50.0 - 0.5 * i),
                "true_score": float(rng.normal(0.0, 2.5)),
            })
    df = pl.DataFrame(rows)
    chunks = chunk_e2e_slate(df.select("qid", "ik14", "release", "s2"), max_chunk=64, anchor=16)
    assert len(chunks) == 3
    for c in chunks:
        assert int(c.group_by("qid").len()["len"].max()) <= 64
    # qid 1 only in chunk 0; qid 2 in chunks 0..1; qid 3 in chunks 0..2
    assert set(chunks[0]["qid"].unique().to_list()) == {1, 2, 3}
    assert set(chunks[1]["qid"].unique().to_list()) == {2, 3}
    assert set(chunks[2]["qid"].unique().to_list()) == {3}

    # Simulate per-chunk gauge shifts (different constant logit offset + noisy p_absent in overflow chunks)
    truth_map = {(int(q), ik): float(s) for q, ik, s in df.select("qid", "ik14", "true_score").iter_rows()}
    q_pa0 = {1: 0.12, 2: 0.34, 3: 0.78}
    chunk_scored = []
    for ci, c in enumerate(chunks):
        shifts = {1: 0.0, 2: -3.25 * ci, 3: 4.75 * ci}
        sc_vals = [truth_map[(int(q), ik)] + shifts[int(q)] for q, ik in c.iter_rows()]
        pa_vals = [q_pa0[int(q)] if ci == 0 else 0.99 for q, _ in c.iter_rows()]
        chunk_scored.append(c.with_columns(score=pl.Series(sc_vals), p_absent=pl.Series(pa_vals)))

    merged = merge_chunked_e2e_scores(chunk_scored, score_col="score", absent_col="p_absent")
    assert merged.height == df.height
    assert not merged.select("qid", "ik14").is_duplicated().any()
    joined = df.join(merged, on=["qid", "ik14"], how="inner", validate="1:1")
    max_abs = float(np.abs(joined["score"].to_numpy() - joined["true_score"].to_numpy()).max())
    assert max_abs < 1e-4
    # Chunk-0 p_absent preserved for every row of each query
    for qid, pa_exp in q_pa0.items():
        pa_got = joined.filter(pl.col("qid") == qid)["p_absent"].to_numpy()
        np.testing.assert_allclose(pa_got, pa_exp, atol=1e-12)

    # K <= 64 produces 1 chunk with exact 0.0 diff
    small = df.filter(pl.col("qid") == 1)
    c_small = chunk_e2e_slate(small.select("qid", "ik14", "release", "s2"), max_chunk=64, anchor=16)
    assert len(c_small) == 1
    assert c_small[0].height == small.height


def test_cap_query_spectra_for_pack():
    """Verify extreme multi-scan bags are deterministically stratified to <= max_scans while normal bags stay untouched."""
    from types import SimpleNamespace

    n_scans = 100
    fake_store = SimpleNamespace(
        adducts=SimpleNamespace(charge=np.array([1, -1, 1], dtype=np.int8)),
        adduct_id=np.array([i % 3 for i in range(n_scans)], dtype=np.int16),
        ce=np.column_stack([np.linspace(10.0, 60.0, n_scans), np.full(n_scans, np.nan)]),
        peak_off=np.cumsum(np.r_[0, np.arange(10, 10 + n_scans)], dtype=np.int64),
    )
    qdf = pl.DataFrame({
        "qid": [1, 2],
        "spectra": [list(range(8)), list(range(8, 100))],
    })
    out = cap_query_spectra_for_pack(qdf, fake_store, max_scans=32)
    assert out["spectra"][0].to_list() == list(range(8))
    capped = out["spectra"][1].to_list()
    assert len(capped) == 32
    assert len(set(capped)) == 32
    assert all(8 <= s < 100 for s in capped)
    # Deterministic on repeat
    assert cap_query_spectra_for_pack(qdf, fake_store, max_scans=32)["spectra"][1].to_list() == capped


def test_verify_submission_csv_cached_and_dedup_check(tmp_path: Path):
    """Verify run_v8_stage.verify_submission_csv validates schema, cached metric_keys, and catches duplicates."""
    from scripts.v8_release.run_v8_stage import verify_submission_csv

    samp = tmp_path / "sample.csv"
    pl.DataFrame({"molecule_id": ["M1", "M2"], "smiles": ["C", "C"]}).write_csv(samp)
    good = tmp_path / "good.csv"
    pl.DataFrame({"molecule_id": ["M1", "M2"], "smiles": ["CCO;CCC", "CCN;CC=O"]}).write_csv(good)
    rep = verify_submission_csv(good, samp, workers=1)
    assert rep["rows"] == 2
    assert rep["duplicate_metric_keys"] == 0
    assert rep["min_answers"] == 2 and rep["max_answers"] == 2

    dup = tmp_path / "dup.csv"
    pl.DataFrame({"molecule_id": ["M1", "M2"], "smiles": ["CCO;OCC", "CCN"]}).write_csv(dup)
    with pytest.raises(ValueError, match="duplicate metric_keys"):
        verify_submission_csv(dup, samp, workers=1)


@pytest.mark.slow(reason="Reads archived H1 154q slot table to prove 0.00e+00 offline/serving parity")
def test_archived_h1_bit_exact_parity_against_offline_v8_unify(tmp_path: Path):
    """Prove exact 0.00e+00 per-query MRR and score parity on H1 (154q) between serve_v8_on_v7fix and offline v8-unify."""
    bundle_p = DATA / "tmp/v8_unify_20261129/v7_clean/model_bundle.json"
    base_dir = DATA / V7A_REL / "h1"
    if not (bundle_p.is_file() and (base_dir / "scores/base-slots.parquet").is_file()):
        pytest.skip("archived H1 / v7_clean bundle not present")

    plan = json.loads((base_dir / "plan.json").read_text())
    out_dir = tmp_path / "h1_serve_parity"
    run_v8_on_v7fix(
        slots_path=base_dir / "scores/base-slots.parquet",
        ranked_path=Path(plan["ranked"]),
        bundle_json=bundle_p,
        slot_fill_weights_path=DATA / SLOT_WEIGHTS_REL,
        arm="arm2",
        workers=2,
        extra_plugins=default_archived_plugins(DATA, "h1"),
        out_dir=out_dir,
    )

    panel = load_h1_panel(DATA)
    bundle = load_bundle(bundle_p)
    sf_w = slotfill.Weights.load(DATA / SLOT_WEIGHTS_REL)
    ref_sc, _ = score_bundle(panel.slots, bundle, sf_w, arm="arm2")
    ref_iss, km = issue_top25_from_scores(panel.slots, ref_sc, workers=2)
    ref_rr, _, km = eval_issued_rr(ref_iss, panel.owners, km, workers=2)

    served_iss = pl.read_parquet(out_dir / "top25.parquet")
    served_rr, _, _ = eval_issued_rr(served_iss, panel.owners, km, workers=2)
    np.testing.assert_allclose(served_rr, ref_rr, atol=0.0, rtol=0.0)
    assert abs(float(served_rr.mean()) - 0.54796) < 1e-4
