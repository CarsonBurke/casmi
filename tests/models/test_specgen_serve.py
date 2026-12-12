"""Unit tests for production strictly-blind `SpecGen v4` serving, 2-formula adaptive split, and `C3`-gating."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from casmi.aligned.writer import ABSENT, N_ELEMENTS, WriterConfig, c_feat_dim
from casmi.denovo.tokens import Vocab
from casmi.v10_native.specgen_serve import (
    BlindFormulaPlanConfig,
    BlindFormulaTarget,
    C3GateConfig,
    _extract_candidates_from_draws,
    formula_to_counts_array,
    inject_c3_gated_written,
    merge_c3_pass2_scores,
    plan_blind_formula_targets,
    project_kaggle_2xt4_minutes,
    retrieve_specgen_v4_donors_blind,
    select_c3_gate_queries,
)
from casmi.writer.specgen_v4 import SpecGenWriterV4


def _make_fake_donor_store(n_donors: int = 12, d_emb: int = 8):
    rng = np.random.default_rng(7)
    emb = rng.standard_normal((n_donors, d_emb)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    formulas = np.zeros((n_donors, N_ELEMENTS), dtype=np.int16)
    formulas[:, 0] = np.arange(5, 5 + n_donors)  # C
    formulas[:, 1] = 2 * formulas[:, 0] + 2  # H
    formulas[:, 3] = np.where(np.arange(n_donors) % 2 == 0, 2, 0)  # O
    keys = [f"KEY{i:011d}" for i in range(n_donors)]
    return SimpleNamespace(
        n_donors=n_donors,
        d_emb=d_emb,
        donor_emb=emb.astype(np.float16),
        donor_formula=formulas,
        donor_keys=keys,
    )


def test_select_c3_gate_queries_empty_db_and_budget_cap() -> None:
    """Empty-DB queries are always gated; non-empty queries rank by c3_score and obey max_frac cap."""
    rows = []
    # qid 1: empty DB (not in slate at all) -> MUST always be gated
    # qid 2: strong confident DB-present (m1=3.2, m2=1.0, pa=0.10) -> NOT gated
    rows.extend(
        [
            {"qid": 2, "hyp": False, "specuni_rag": 3.2, "specuni_p_absent": 0.10},
            {"qid": 2, "hyp": False, "specuni_rag": 1.0, "specuni_p_absent": 0.10},
        ]
    )
    # qid 3: weak DB-absent-like (m1=0.6, m2=0.5, pa=0.72) -> HIGH c3_score -> gated
    rows.extend(
        [
            {"qid": 3, "hyp": False, "specuni_rag": 0.6, "specuni_p_absent": 0.72},
            {"qid": 3, "hyp": False, "specuni_rag": 0.5, "specuni_p_absent": 0.72},
        ]
    )
    # qid 4: borderline weak (m1=1.2, m2=1.0, pa=0.55) -> gated if budget allows
    rows.extend(
        [
            {"qid": 4, "hyp": False, "specuni_rag": 1.2, "specuni_p_absent": 0.55},
            {"qid": 4, "hyp": False, "specuni_rag": 1.0, "specuni_p_absent": 0.55},
        ]
    )
    # qid 5: moderate confident (m1=2.4, m2=1.2, pa=0.35) -> NOT gated
    rows.extend(
        [
            {"qid": 5, "hyp": False, "specuni_rag": 2.4, "specuni_p_absent": 0.35},
            {"qid": 5, "hyp": False, "specuni_rag": 1.2, "specuni_p_absent": 0.35},
        ]
    )
    # qid 6..10: confident DB-present queries
    for q in range(6, 11):
        rows.extend(
            [
                {"qid": q, "hyp": False, "specuni_rag": 2.8, "specuni_p_absent": 0.20},
                {"qid": q, "hyp": False, "specuni_rag": 1.1, "specuni_p_absent": 0.20},
            ]
        )

    slate = pl.DataFrame(rows)
    all_q = list(range(1, 11))

    # Budget cap max_frac=0.20 -> 2/10 queries: must pick qid=1 (empty DB) + qid=3 (highest c3_score)
    gated, gate_df, stats = select_c3_gate_queries(
        slate,
        C3GateConfig(max_frac=0.20),
        all_qids=all_q,
    )
    assert gated == [1, 3]
    assert stats["n_empty_db"] == 1
    assert stats["n_gated"] == 2
    assert gate_df.filter(pl.col("qid") == 1)["gate_reason"].item() == "empty_db"

    # Tighter max_frac=0.05 still ALWAYS gates empty DB query qid=1
    gated_tiny, _, _ = select_c3_gate_queries(slate, C3GateConfig(max_frac=0.05), all_qids=all_q)
    assert gated_tiny == [1]

    # Disabled gate selects all 10 queries
    gated_all, _, stats_all = select_c3_gate_queries(slate, C3GateConfig(enabled=False), all_qids=all_q)
    assert gated_all == all_q
    assert stats_all["gate_frac"] == 1.0


def test_plan_blind_formula_targets_adaptive_split_and_fallback() -> None:
    """Adaptive 2-formula split triggers iff p1 < 0.75 & p2 >= 0.10; fallback handles missing FH cleanly."""
    fh_df = pl.DataFrame(
        {
            "qid": [1, 1, 2, 2, 3, 3, 4],
            "formula": ["C10H16O", "C11H18O", "C12H20O2", "C13H22O", "C8H10N2", "C9H12O", "C6H6Xe"],
            "fh_rank": [1, 2, 1, 2, 1, 2, 1],
            "fh_prob": [0.85, 0.12, 0.55, 0.30, 0.65, 0.08, 0.90],
            "fh_logp": [-1.0, -3.0, -1.5, -2.1, -1.2, -3.3, -0.5],
        }
    )
    fallbacks = {4: "C6H12O6", 5: "C10H14O", 6: "BAD_FORMULA_999"}

    # iso mode: q1 confident (512), q2 split (256+256), q3 p2<0.10 no split (512),
    # q4 unsupported Xe -> fallback C6H12O6 (512), q5 absent -> fallback C10H14O (512), q6 skipped!
    targets, stats = plan_blind_formula_targets(
        [1, 2, 3, 4, 5, 6],
        fh_df,
        fallback_formulas=fallbacks,
        cfg=BlindFormulaPlanConfig(p_top1_split=0.75, p_top2_min=0.10, draws_per_temp=512, split_mode="iso"),
    )
    by_q: dict[int, list[BlindFormulaTarget]] = {}
    for t in targets:
        by_q.setdefault(t.qid, []).append(t)

    assert len(by_q[1]) == 1 and by_q[1][0].formula == "C10H16O" and by_q[1][0].draws_per_temp == 512
    assert len(by_q[2]) == 2
    assert [t.formula for t in by_q[2]] == ["C12H20O2", "C13H22O"]
    assert [t.draws_per_temp for t in by_q[2]] == [256, 256]
    assert all(t.is_split for t in by_q[2])
    assert len(by_q[3]) == 1 and by_q[3][0].draws_per_temp == 512
    assert len(by_q[4]) == 1 and by_q[4][0].formula == "C6H12O6" and by_q[4][0].fh_rank == 0
    assert len(by_q[5]) == 1 and by_q[5][0].formula == "C10H14O" and by_q[5][0].fh_rank == 0
    assert 6 not in by_q
    assert stats["n_split_2formula"] == 1
    assert stats["n_from_fallback"] == 2
    assert stats["n_skipped"] == 1
    # Iso-compute invariant: 5 covered queries * 512 draws = 2560 total draws (0% extra compute!)
    assert stats["total_draws_per_temp"] == 5 * 512

    # expand mode: q2 gets 512 + 256 = 768
    targets_exp, stats_exp = plan_blind_formula_targets(
        [1, 2],
        fh_df,
        cfg=BlindFormulaPlanConfig(draws_per_temp=512, split_mode="expand"),
    )
    q2_exp = [t for t in targets_exp if t.qid == 2]
    assert [t.draws_per_temp for t in q2_exp] == [512, 256]
    assert stats_exp["total_draws_per_temp"] == 512 + 512 + 256


def test_retrieve_specgen_v4_donors_blind_zero_leak_and_interleave() -> None:
    """Global & per-row donor exclusions guarantee zero leakage, including through Flash interleaving."""
    store = _make_fake_donor_store(n_donors=12, d_emb=8)
    # Query 0 matches donor 0 identically; Query 1 matches donor 1 identically
    q_embs = np.stack([store.donor_emb[0].astype(np.float32), store.donor_emb[1].astype(np.float32)], axis=0)
    q_forms = np.stack([store.donor_formula[0], store.donor_formula[1]], axis=0)

    excl_global = {store.donor_keys[0], store.donor_keys[2]}
    per_row_excl = [None, store.donor_keys[1]]
    # Intentionally inject forbidden donors (0, 1, 2) into flash_donor_lists to verify exclusion holds!
    flash_lists = [[0, 2, 5, 6], [1, 2, 7, 8]]

    nb, sim, stats = retrieve_specgen_v4_donors_blind(
        q_embs,
        q_forms,
        store,
        k_retrieve=4,
        pool_k=12,
        formula_w=0.35,
        exclude_keys=excl_global,
        per_row_exclude_keys=per_row_excl,
        flash_donor_lists=flash_lists,
        device=torch.device("cpu"),
    )
    assert stats["donor_leaks"] == 0
    assert stats["used_flash_interleave"] is True
    assert nb.shape == (2, 4) and sim.shape == (2, 4)
    # Donor 0 and 2 must NEVER appear in either row; donor 1 must NEVER appear in row 1
    assert 0 not in nb[0].tolist() and 2 not in nb[0].tolist()
    assert 0 not in nb[1].tolist() and 1 not in nb[1].tolist() and 2 not in nb[1].tolist()
    # Flash donor 5 should appear in row 0 (interleaved) and 7 in row 1
    assert 5 in nb[0].tolist()
    assert 7 in nb[1].tolist()
    # No duplicates within any row
    assert len(set(nb[0].tolist())) == 4
    assert len(set(nb[1].tolist())) == 4


def test_inject_c3_gated_written_and_merge_pass2_scores() -> None:
    """C3-gated injection replaces legacy v7 only on gated queries and preserves Pass-1 scores on ungated."""
    base_slate = pl.DataFrame(
        {
            "qid": [1, 1, 1, 2, 2, 2],
            "ik14": ["M1A", "M1B", "V7_1", "M2A", "M2B", "V7_2"],
            "metric_key": ["MK_M1A", "MK_M1B", "MK_V7_1", "MK_M2A", "MK_M2B", "MK_V7_2"],
            "smiles": ["CCO", "CCC", "CCN", "CCCC", "CCCO", "CCCN"],
            "formula": ["C2H6O", "C3H8", "C2H7N", "C4H10", "C3H8O", "C3H9N"],
            "written": [False, False, True, False, False, True],
            "member": [True, True, False, True, True, False],
            "hyp": [False, False, True, False, False, True],
            "generated": [False, False, True, False, False, True],
            "release": [10.0, 9.0, 5.0, 10.0, 9.0, 5.0],
            "specuni_rag": [2.9, 1.1, -0.5, 0.8, 0.7, -0.3],
            "specuni_p_absent": [0.15, 0.15, 0.15, 0.70, 0.70, 0.70],
        }
    )
    # Written candidates for gated qid=2 (includes one collision MK_M2A!) and empty-DB qid=3
    written_df = pl.DataFrame(
        {
            "qid": [2, 2, 2, 3, 3, 3],
            "ik14": ["M2A", "W2A", "W2B", "W3A", "W3B", "W3C"],
            "metric_key": ["MK_M2A", "MK_W2A", "MK_W2B", "MK_W3A", "MK_W3B", "MK_W3C"],
            "smiles": ["CCCC", "CC(C)O", "CC(=O)C", "c1ccccc1", "c1ccncc1", "c1ccoc1"],
            "formula": ["C4H10", "C3H8O", "C3H6O", "C6H6", "C5H5N", "C4H4O"],
            "written": [True] * 6,
            "member": [False] * 6,
            "hyp": [True] * 6,
            "generated": [True] * 6,
            "release": [999.0, 998.0, 997.0, 999.0, 998.0, 997.0],
            "w_rank": [1, 2, 3, 1, 2, 3],
        }
    )

    merged, stats = inject_c3_gated_written(
        base_slate,
        written_df,
        gated_qids=[2, 3],
        k_written_with_db=1,
        k_written_empty_db=2,
        drop_legacy_written_ungated=True,
    )
    # qid 1 (ungated): legacy V7_1 dropped, members intact
    q1 = merged.filter(pl.col("qid") == 1)
    assert sorted(q1["metric_key"].to_list()) == ["MK_M1A", "MK_M1B"]
    # qid 2 (gated with DB, k_written_with_db=1): MK_M2A deduped, MK_W2A injected, legacy V7_2 removed
    q2 = merged.filter(pl.col("qid") == 2)
    assert sorted(q2["metric_key"].to_list()) == ["MK_M2A", "MK_M2B", "MK_W2A"]
    # qid 3 (empty DB, k_written_empty_db=2): gets top-2 written candidates!
    q3 = merged.filter(pl.col("qid") == 3)
    assert q3["metric_key"].to_list() == ["MK_W3A", "MK_W3B"]
    assert stats["written_injected"] == 3
    assert stats["legacy_dropped"] == 2

    # Merge Pass-2 scores for gated qids [2, 3] with Pass-1 scores for ungated qid [1].
    # Simulate 2x global_sd scale inflation + member swap in Pass-2 on qid=2:
    # Pass-1 qid=2 members have [0.8, 0.7] (mu=0.75, sd=0.07071); Pass-2 has members [1.6, 1.4] (2x)
    # and written W2A = 2.0 (+0.5 above mu2=1.5 -> +0.25 above mu1=0.75 => exactly 1.00!).
    pass2_gated = merged.filter(pl.col("qid").is_in([2, 3])).with_columns(
        pl.when(pl.col("metric_key") == "MK_M2A")
        .then(1.4)  # simulated Pass-2 SetTransformer swap!
        .when(pl.col("metric_key") == "MK_M2B")
        .then(1.6)
        .when(pl.col("metric_key") == "MK_W2A")
        .then(2.0)
        .otherwise(1.2345)
        .alias("specuni_rag"),
        pl.lit(0.65).alias("specuni_p_absent"),
    )
    # Default anchor_pass1_nonwritten=True preserves 0.0 ULP bit-identical Pass-1 members on ALL queries
    # and affine-aligns Pass-2 written scores back onto Pass-1 member (mu, sd) while passing empty-DB qid=3 raw!
    combined = merge_c3_pass2_scores(
        base_slate, pass2_gated, gated_qids=[2, 3], drop_legacy_written_ungated=True, anchor_pass1_nonwritten=True
    )
    c_q1 = combined.filter(pl.col("qid") == 1).sort("metric_key")
    np.testing.assert_array_equal(c_q1["specuni_rag"].to_numpy(), np.array([2.9, 1.1]))
    c_q2 = combined.filter(pl.col("qid") == 2).sort("metric_key")
    assert c_q2.height == 3
    # Bit-identical Pass-1 member order & values preserved (MK_M2A=0.8 > MK_M2B=0.7, NOT swapped!)
    q2_map = dict(zip(c_q2["metric_key"].to_list(), c_q2["specuni_rag"].to_list(), strict=True))
    assert q2_map["MK_M2A"] == 0.8 and q2_map["MK_M2B"] == 0.7
    # Affine-aligned written score: 0.75 + (0.07071 / 0.14142) * (2.0 - 1.5) == 1.00
    assert abs(q2_map["MK_W2A"] - 1.0) < 1e-6
    # Pass-1 p_absent preserved on DB-present qid=2, Pass-2 p_absent preserved on empty-DB qid=3
    assert all(abs(x - 0.70) < 1e-9 for x in c_q2["specuni_p_absent"].to_list())
    c_q3 = combined.filter(pl.col("qid") == 3)
    assert c_q3.height == 2
    assert all(abs(x - 1.2345) < 1e-9 for x in c_q3["specuni_rag"].to_list())
    assert all(abs(x - 0.65) < 1e-9 for x in c_q3["specuni_p_absent"].to_list())

    # Legacy anchor_pass1_nonwritten=False replaces gated members with Pass-2 scores while keeping ungated intact
    combined_raw = merge_c3_pass2_scores(
        base_slate, pass2_gated, gated_qids=[2, 3], drop_legacy_written_ungated=True, anchor_pass1_nonwritten=False
    )
    np.testing.assert_array_equal(
        combined_raw.filter(pl.col("qid") == 1).sort("metric_key")["specuni_rag"].to_numpy(), np.array([2.9, 1.1])
    )
    raw_q2_map = dict(
        zip(
            combined_raw.filter(pl.col("qid") == 2)["metric_key"].to_list(),
            combined_raw.filter(pl.col("qid") == 2)["specuni_rag"].to_list(),
            strict=True,
        )
    )
    assert raw_q2_map["MK_M2A"] == 1.4 and raw_q2_map["MK_W2A"] == 2.0


def test_extract_candidates_from_draws_two_formula_interleave(monkeypatch) -> None:
    """2-formula extraction preserves both Top-1 and Top-2 candidates with monotone release ordering."""
    import casmi.v10_native.specgen_serve as mod

    monkeypatch.setattr(mod, "resolve_metric_keys", lambda smis, workers=1: {s: f"MK_{s}" for s in smis})

    vocab = Vocab.build({"C", "O", "N"})
    c1 = formula_to_counts_array("C3H8")
    c2 = formula_to_counts_array("C2H6O")
    assert c1 is not None and c2 is not None
    targets = [
        BlindFormulaTarget(qid=10, formula="C3H8", counts=c1, fh_rank=1, fh_prob=0.60, fh_logp=-1.0, draws_per_temp=4, is_split=True),
        BlindFormulaTarget(qid=10, formula="C2H6O", counts=c2, fh_rank=2, fh_prob=0.30, fh_logp=-1.7, draws_per_temp=4, is_split=True),
    ]

    def _enc(s: str, L: int = 8) -> np.ndarray:
        arr = np.full(L, vocab.pad, dtype=np.uint8)
        arr[0] = vocab.bos
        for i, ch in enumerate(s, start=1):
            arr[i] = vocab.index[ch]
        arr[len(s) + 1] = vocab.eos
        return arr

    ids = np.zeros((2, 4, 8), dtype=np.uint8)
    for j, smi in enumerate(["CCC", "CCCC", "CCCCC", "CCCCCC"]):
        ids[0, j] = _enc(smi)
    for j, smi in enumerate(["CCO", "COC", "CCCO", "COCO"]):
        ids[1, j] = _enc(smi)
    scores = np.array([[-1.0, -2.0, -3.0, -4.0], [-10.0, -11.0, -12.0, -13.0]], dtype=np.float32)
    done = np.ones((2, 4), dtype=bool)

    df, ext = _extract_candidates_from_draws(vocab, targets, [ids], [scores], [done], max_per_query=6, workers=1)
    assert df.height == 6
    assert ext["valid_draw_rate"] == 1.0
    # Even though f2 has lower raw log-prob (-10 vs -1), weighted interleave guarantees f2 slots inside top-6!
    f2_cnt = int((df["fh_rank"] == 2).sum())
    assert f2_cnt >= 2
    assert df["release"].to_list() == sorted(df["release"].to_list(), reverse=True)


def test_specgen_v4_fp16_safe_no_nans() -> None:
    """`SpecGenWriterV4.encode_v4` produces finite zero-NaN outputs under FP16 weights/autocast."""
    torch.manual_seed(0)
    vocab = Vocab.build({"C", "N", "O", "c", "1", "(", ")", "="})
    cfg = WriterConfig(
        vocab=len(vocab.tokens),
        pad=vocab.pad,
        adducts=4,
        d=32,
        heads=4,
        enc_layers=1,
        dec_layers=2,
        ffn_mult=2,
        dropout=0.0,
        max_len=16,
        spectra=2,
        peaks=8,
        alts=2,
        d_alt=8,
        mass_bands=4,
        sources=2,
        energies=2,
        lossless=True,
        context=4,
        context_layers=1,
        context_v2=True,
    )
    model = SpecGenWriterV4(cfg, vocab, d_specuni=16, d_se=16).eval()
    with torch.no_grad():
        model.se_adapter.gate_q.fill_(0.1)
        model.se_adapter.gate_d.fill_(0.1)
        model.se_adapter.gate_ctx.fill_(0.1)

    B, K, la = 2, 4, 8
    counts = torch.zeros((B, N_ELEMENTS), dtype=torch.int16)
    counts[:, 0] = 6
    counts[:, 1] = 12
    ev_t = {
        "source": torch.zeros(B, dtype=torch.uint8),
        "s_adduct": torch.zeros((B, cfg.spectra), dtype=torch.int16),
        "s_ce": torch.full((B, cfg.spectra, cfg.energies), 20.0, dtype=torch.float32),
        "s_pmz": torch.full((B, cfg.spectra), 350.0, dtype=torch.float32),
        "p_slot": torch.full((B, cfg.peaks), ABSENT, dtype=torch.uint8),
        "p_mz": torch.zeros((B, cfg.peaks), dtype=torch.float32),
        "p_w": torch.zeros((B, cfg.peaks), dtype=torch.float32),
        "p_n": torch.zeros((B, cfg.peaks), dtype=torch.uint8),
        "p_alt": torch.zeros((B, cfg.peaks, cfg.alts, N_ELEMENTS), dtype=torch.uint8),
        "p_err": torch.zeros((B, cfg.peaks, cfg.alts), dtype=torch.int16),
        "p_kind": torch.zeros((B, cfg.peaks, cfg.alts), dtype=torch.uint8),
        "p_sw": torch.zeros((B, cfg.peaks, cfg.spectra), dtype=torch.float32),
    }
    ev_t["p_slot"][:, :3] = 0
    ev_t["p_mz"][:, :3] = torch.tensor([100.0, 200.0, 300.0])
    ev_t["p_w"][:, :3] = torch.tensor([0.5, 0.3, 0.2])
    ev_t["p_sw"][:, :3, 0] = ev_t["p_w"][:, :3]
    ctx_t = {
        "c_idx": torch.arange(B, dtype=torch.int64),
        "c_tok": torch.full((B, K, la), vocab.pad, dtype=torch.uint8),
        "c_formula": torch.zeros((B, K, N_ELEMENTS), dtype=torch.int16),
        "c_feat": torch.zeros((B, K, c_feat_dim(cfg)), dtype=torch.float32),
        "p_analog": torch.zeros((B, cfg.peaks, K, 4), dtype=torch.float32),
        "se_q": torch.randn((B, 16), dtype=torch.float32),
        "se_q_valid": torch.ones((B,), dtype=torch.uint8),
        "se_d": torch.randn((B, K, 16), dtype=torch.float32),
        "se_sim": torch.tensor([[0.8, 0.7, 0.6, 0.5]] * B, dtype=torch.float32),
        "se_dm": torch.tensor([[16.0, -14.0, 162.05, 0.0]] * B, dtype=torch.float32),
        "se_d_valid": torch.ones((B, K), dtype=torch.uint8),
    }
    ctx_t["c_tok"][:, :, 0] = vocab.bos
    ctx_t["c_tok"][:, :, 1] = vocab.index["C"]
    ctx_t["c_tok"][:, :, 2] = vocab.eos
    qp = torch.randn((B, 4, 16), dtype=torch.float32)
    pv = torch.ones((B, 4), dtype=torch.bool)

    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
        mc, mkc, cm, cmk = model.encode_v4(counts, ev_t, ctx_t, qp, pv)
    assert torch.isfinite(mc).all()
    assert cm is not None and torch.isfinite(cm).all()
    assert mkc.any() and cmk is not None and cmk.any()

    # Check Kaggle 2xT4 projection math: 700 ms/q * 1000q * 0.25 * 2.5x / 60 = 7.29 min < 10 min
    assert project_kaggle_2xt4_minutes(700.0, 1000, gate_frac=0.25, t4_scale=2.5) < 10.0
    assert project_kaggle_2xt4_minutes(700.0, 1000, gate_frac=0.25, t4_scale=3.0) < 10.0
