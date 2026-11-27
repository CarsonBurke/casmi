"""Unit tests for atom-indexed monotonic core decoration (`core_edit.py` + `decorator.py`)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from rdkit import Chem

from casmi.aligned.core_edit import (
    MAX_CORE_ATOMS,
    DecVocab,
    apply_edit_program,
    canonical_core_mol,
    core_graph_arrays,
    encode_core_edit,
    extract_non_oracle_cores,
    extract_two_tier_cores,
    mol_element_counts,
    sample_self_cores,
)
from casmi.aligned.decorator import CoreDecorator, DecoratorConfig
from casmi.aligned.writer import N_ELEMENTS, Writer, WriterConfig, c_feat_dim, evidence_fields
from casmi.chem import ELEMENTS, metric_key
from casmi.denovo.tokens import Vocab


def _small_vocab() -> Vocab:
    toks = {
        "C", "N", "O", "S", "F", "Cl", "Br", "P", "c", "n", "o", "s",
        "(", ")", "=", "#", "-", "1", "2", "3", "4", "[nH]", "[N+]", "[O-]",
    }
    return Vocab.build(toks)


def _tiny_writer(vocab: Vocab, *, context: int = 2, context_v2: bool = True) -> Writer:
    cfg = WriterConfig(
        vocab=len(vocab.tokens),
        pad=vocab.pad,
        d=64,
        heads=4,
        enc_layers=2,
        dec_layers=2,
        ffn_mult=2,
        max_len=64,
        spectra=2,
        peaks=8,
        d_alt=16,
        mass_bands=8,
        sources=2,
        energies=4,
        lossless=True,
        context=context,
        context_layers=1,
        context_v2=context_v2,
    )
    return Writer(cfg, vocab)


def _dummy_evidence(cfg: WriterConfig, B: int, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    ev = {
        "source": torch.zeros(B, dtype=torch.long),
        "s_adduct": torch.ones((B, cfg.spectra), dtype=torch.long),
        "s_ce": torch.full((B, cfg.spectra, cfg.energies), 20.0),
        "s_pmz": torch.full((B, cfg.spectra), 300.0),
        "p_slot": torch.zeros((B, cfg.peaks), dtype=torch.long),
        "p_mz": torch.rand((B, cfg.peaks), generator=g) * 250.0 + 40.0,
        "p_w": torch.rand((B, cfg.peaks), generator=g),
        "p_n": torch.ones((B, cfg.peaks), dtype=torch.long),
        "p_alt": torch.zeros((B, cfg.peaks, cfg.alts, N_ELEMENTS), dtype=torch.long),
        "p_err": torch.zeros((B, cfg.peaks, cfg.alts)),
        "p_kind": torch.zeros((B, cfg.peaks, cfg.alts), dtype=torch.long),
        "p_sw": torch.rand((B, cfg.peaks, cfg.spectra), generator=g),
    }
    if cfg.context > 0:
        ev["c_tok"] = torch.zeros((B, cfg.context, 16), dtype=torch.long)
        ev["c_tok"][:, 0, :4] = torch.tensor([1, 5, 6, 2])
        ev["c_formula"] = torch.zeros((B, cfg.context, N_ELEMENTS), dtype=torch.long)
        ev["c_formula"][:, 0, 0] = 6
        ev["c_feat"] = torch.zeros((B, cfg.context, c_feat_dim(cfg)), dtype=torch.float32)
        ev["c_feat"][:, 0, 0] = 0.7
        ev["p_analog"] = torch.zeros((B, cfg.peaks, cfg.context, 4), dtype=torch.float32)
    return ev


def test_core_edit_roundtrip_diverse_chemistry() -> None:
    vocab = _small_vocab()
    dvoc = DecVocab(vocab, max_core=32)
    cases = [
        # (target_smiles, core_smiles)
        ("COc1ccc(CC(=O)O)cc1", "c1ccccc1"),  # multi-site + carbonyl
        ("O=C1CCCCC1", "C1CCCCC1"),  # double bond `=O` on CH2
        ("c1ccc(-c2ccccc2)cc1", "c1ccccc1"),  # symmetric 2-half biphenyl dimer!
        ("O=[N+]([O-])c1ccc(O)cc1", "c1ccccc1"),  # charged nitro + hydroxyl
        ("Cc1ccc(C(=O)Nc2ccccc2)cc1", "c1ccccc1"),  # amide + methyl
        ("COc1cc2c(cc1O)CCN(C)C2", "c1cc2c(cc1)CCNC2"),  # alkaloid multi-site decoration
        ("Cn1ccc2ccccc21", "c1ccc2[nH]ccc2c1"),  # explicit-H [nH] indole N-methylation!
    ]
    for target_smi, core_smi in cases:
        tmol = Chem.MolFromSmiles(target_smi)
        cmol = canonical_core_mol(Chem.MolFromSmiles(core_smi))
        assert tmol is not None and cmol is not None
        items = encode_core_edit(tmol, cmol)
        assert items is not None, f"failed encode for {target_smi} / {core_smi}"
        # Monotonic anchor indices
        anchors = [a for a, _, _ in items]
        assert anchors == sorted(anchors)
        # Token round-trip
        toks = dvoc.encode_program(items)
        assert toks is not None
        decoded = dvoc.decode_program(toks)
        assert decoded == items
        # Chemical reconstruction round-trip
        recon = apply_edit_program(cmol, decoded)
        assert recon is not None
        assert metric_key(Chem.MolToSmiles(recon, isomericSmiles=False)) == metric_key(target_smi)


def test_core_decorator_equivariance_and_gradients() -> None:
    torch.manual_seed(7)
    vocab = _small_vocab()
    writer = _tiny_writer(vocab, context=2, context_v2=True)
    model = CoreDecorator(writer, vocab, DecoratorConfig(core_layers=2, max_core=16, max_edit_len=32))
    model.eval()

    tmol = Chem.MolFromSmiles("COc1ccc(CC(=O)O)cc1")
    cmol = canonical_core_mol(Chem.MolFromSmiles("c1ccccc1"))
    assert tmol is not None and cmol is not None
    items = encode_core_edit(tmol, cmol)
    assert items is not None
    toks = model.dvoc.encode_program(items)
    assert toks is not None

    cg = core_graph_arrays(cmol, max_atoms=16)
    f_q = torch.as_tensor(mol_element_counts(tmol), dtype=torch.long)[None]
    c_f = torch.as_tensor(cg["core_formula"], dtype=torch.long)[None]
    az = torch.as_tensor(cg["atom_z"], dtype=torch.long)[None]
    af = torch.as_tensor(cg["atom_feat"], dtype=torch.float32)[None]
    adj = torch.as_tensor(cg["adj"], dtype=torch.long)[None]
    ev = _dummy_evidence(writer.config, 1, seed=11)
    edit_in = torch.as_tensor(toks[:-1], dtype=torch.long)[None]
    edit_tgt = torch.as_tensor(toks[1:], dtype=torch.long)[None]

    logits = model(edit_in, f_q, ev, c_f, az, af, adj)
    assert logits.shape == (1, len(toks) - 1, model.total_vocab)
    assert torch.isfinite(logits).all()

    # Exact core-atom permutation equivariance over the 6 real core atoms!
    n_c = cmol.GetNumAtoms()
    perm = torch.tensor([3, 5, 0, 4, 1, 2], dtype=torch.long)
    inv_perm = torch.argsort(perm)
    full_perm = torch.arange(16, dtype=torch.long)
    full_perm[:n_c] = perm

    az_p = az[:, full_perm]
    af_p = af[:, full_perm]
    adj_p = adj[:, full_perm][:, :, full_perm]
    # Remap `<@a>` in edit_in to `<@inv_perm[a]>`
    edit_in_p = edit_in.clone()
    is_anc = edit_in_p >= model.base_vocab_size
    old_a = (edit_in_p[is_anc] - model.base_vocab_size).clamp(0, n_c - 1)
    edit_in_p[is_anc] = model.base_vocab_size + inv_perm[old_a]

    with torch.no_grad():
        logits_p = model(edit_in_p, f_q, ev, c_f, az_p, af_p, adj_p)
    base_diff = (logits[:, :, : model.base_vocab_size] - logits_p[:, :, : model.base_vocab_size]).abs().max().item()
    ptr_orig = logits[:, :, model.base_vocab_size : model.base_vocab_size + n_c]
    ptr_perm = logits_p[:, :, model.base_vocab_size : model.base_vocab_size + n_c]
    ptr_diff = (ptr_orig[:, :, perm] - ptr_perm).abs().max().item()
    assert base_diff < 1e-4, f"base logits not invariant under core permutation: {base_diff}"
    assert ptr_diff < 1e-4, f"pointer logits not equivariant under core permutation: {ptr_diff}"

    # Verify backward produces finite gradients on core_blocks, ptr_q/ptr_k, and writer
    model.train()
    loss = F.cross_entropy(logits.reshape(-1, model.total_vocab), edit_tgt.reshape(-1))
    loss.backward()
    for name in ("ptr_q.weight", "ptr_k.weight", "anchor_in.weight", "core_blocks.0.adj_bias.weight"):
        p = dict(model.named_parameters())[name]
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0.0


def test_sample_batch_parity_and_double_bond_valence() -> None:
    torch.manual_seed(19)
    vocab = _small_vocab()
    writer = _tiny_writer(vocab, context=2, context_v2=True)
    model = CoreDecorator(writer, vocab, DecoratorConfig(core_layers=2, max_core=16, max_edit_len=24))
    model.eval()

    # Core is cyclohexane `C1CCCCC1` (every atom has free_val = 2 -> CAN take `=O`!)
    cmol = canonical_core_mol(Chem.MolFromSmiles("C1CCCCC1"))
    tmol = Chem.MolFromSmiles("O=C1CCCCC1")  # formula C6H10O (delta = +O)
    assert cmol is not None and tmol is not None
    cg = core_graph_arrays(cmol, max_atoms=16)

    B = 2
    f_q = torch.as_tensor(mol_element_counts(tmol), dtype=torch.long)[None].repeat(B, 1)
    c_f = torch.as_tensor(cg["core_formula"], dtype=torch.long)[None].repeat(B, 1)
    az = torch.as_tensor(cg["atom_z"], dtype=torch.long)[None].repeat(B, 1)
    af = torch.as_tensor(cg["atom_feat"], dtype=torch.float32)[None].repeat(B, 1, 1)
    adj = torch.as_tensor(cg["adj"], dtype=torch.long)[None].repeat(B, 1, 1)
    ev = _dummy_evidence(writer.config, B, seed=23)

    # Boost `=` logit strongly to verify CH2 (`free_val=2`) permits `=` (catches free_val off-by-one!)
    with torch.no_grad():
        ids, logp, done = model.sample_batch(f_q, ev, c_f, az, af, adj, draws=16, temperature=10.0, seed=42)

    assert ids.shape == (B, 16, 24)
    assert done.all(), "all simple +O decodes should terminate cleanly"

    # Check exact teacher-forced KV-cache parity on first draw of each batch item!
    dvoc = model.dvoc
    eq_seen = False
    valid_eq_recon = 0
    for b in range(B):
        for w_i in range(16):
            seq = ids[b, w_i]
            eos_pos = int(np.where(seq == dvoc.eos)[0][0])
            items = dvoc.decode_program(seq[: eos_pos + 1])
            assert items is not None
            ancs = [a for a, _, _ in items]
            assert ancs == sorted(ancs)
            if any(bs == "=" for _, bs, _ in items):
                eq_seen = True
            recon = apply_edit_program(cmol, items)
            if recon is not None:
                rc = mol_element_counts(recon)
                assert rc[ELEMENTS.index("C")] == 6 and rc[ELEMENTS.index("O")] == 1
                if any(bs == "=" for _, bs, _ in items):
                    valid_eq_recon += 1
    assert eq_seen and valid_eq_recon >= 1, "CH2 (free_val=2) must permit valid `=O` reconstruction!"

    # Verify KV-cache logits match teacher-forced `forward()` logits to <1e-4 on draw 0!
    seq0 = ids[0, 0]
    eos_pos = int(np.where(seq0 == dvoc.eos)[0][0])
    tok_in = torch.as_tensor(seq0[:eos_pos], dtype=torch.long)[None]
    ev0 = {k: v[:1] for k, v in ev.items()}
    with torch.no_grad():
        tf_logits = model(tok_in, f_q[:1], ev0, c_f[:1], az[:1], af[:1], adj[:1])[0]  # (T, V)
    # Re-run `sample_batch` with single step check? Better: verify `decode_edit` matches cached step by step!
    memory, mask, core_mem, core_mask, ctx_mem, ctx_mask = model.encode_all(
        f_q[:1], ev0, c_f[:1], az[:1], af[:1], adj[:1],
    )
    from casmi.denovo.model import DecodeCache, count_features
    w = model.writer
    L = 24
    heads = w.config.heads
    hd = w.config.d // heads
    cache = DecodeCache(
        keys=[torch.zeros(1, heads, L, hd) for _ in w.decoder],
        values=[torch.zeros(1, heads, L, hd) for _ in w.decoder],
        cross=[blk.project_cached_memory(memory) for blk in w.decoder],
        mask=mask,
        position=torch.tensor(0),
        ctx=[attn.project_context(ctx_mem) for attn in w.ctx_attn],
        ctx_mask=ctx_mask | ~ctx_mask.any(1, keepdim=True),
        ctx_some=ctx_mask.any(1),
        cross_draws=1,
        grouped_cross=True,
    )
    rem = w.heavy(f_q[:1] - c_f[:1]).float()
    max_diff = 0.0
    for t in range(eos_pos):
        cache.position = torch.tensor(t)
        tid = tok_in[:, t : t + 1]
        rem = rem - model.dec_token_atoms[tid[:, 0]]
        x = model.embed_edit_tokens(tid, core_mem) + model.edit_pos.weight[t] + w.remaining(count_features(rem))[:, None]
        for i, blk in enumerate(w.decoder):
            x = blk(x, cache.cross[i], cache.mask, cache, i)
            if i in w.ctx_layer_map:
                j = w.ctx_layer_map[i]
                x = x + w.ctx_attn[j].step(x, cache.ctx[j], cache.ctx_mask, cache.ctx_some, draws=1, grouped=True)
        step_logits = model.project_logits(w.decoder_norm(x), core_mem, core_mask)[0, 0]
        max_diff = max(max_diff, float((step_logits - tf_logits[t]).abs().max().item()))
    assert max_diff < 1e-4, f"KV cache vs teacher-forced mismatch: {max_diff}"


def test_extract_non_oracle_cores_basic() -> None:
    donors = [
        (0, "COc1ccc(CC(=O)O)cc1"),
        (1, "CCc1ccc(O)cc1"),
        (2, "Oc1ccc(CC(=O)N)cc1"),
    ]
    tmol = Chem.MolFromSmiles("COc1ccc(CCC(=O)O)cc1")
    assert tmol is not None
    cores = extract_non_oracle_cores(donors, mol_element_counts(tmol), max_cores=8)
    assert len(cores) >= 1
    assert any(cs == "c1ccccc1" for cs, _, _, _ in cores)


def test_sample_batch_bf16_and_branched_carbonyl() -> None:
    """Regression test: bf16 autocast KV-cache dtype parity AND allowing `(=O)` after `(` in R-groups."""
    torch.manual_seed(31)
    vocab = _small_vocab()
    writer = _tiny_writer(vocab, context=2, context_v2=True)
    model = CoreDecorator(writer, vocab, DecoratorConfig(core_layers=2, max_core=16, max_edit_len=24))
    model.eval()

    cmol = canonical_core_mol(Chem.MolFromSmiles("c1ccccc1"))
    tmol = Chem.MolFromSmiles("O=C(O)c1ccccc1")  # benzoic acid: delta = +C +2O -> needs `C(=O)O`
    assert cmol is not None and tmol is not None
    cg = core_graph_arrays(cmol, max_atoms=16)

    f_q = torch.as_tensor(mol_element_counts(tmol), dtype=torch.long)[None]
    c_f = torch.as_tensor(cg["core_formula"], dtype=torch.long)[None]
    az = torch.as_tensor(cg["atom_z"], dtype=torch.long)[None]
    af = torch.as_tensor(cg["atom_feat"], dtype=torch.float32)[None]
    adj = torch.as_tensor(cg["adj"], dtype=torch.long)[None]
    ev = _dummy_evidence(writer.config, 1, seed=37)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        ids, _, done = model.sample_batch(f_q, ev, c_f, az, af, adj, draws=64, temperature=8.0, seed=7)
    assert done.any()
    # Verify `(` followed immediately by `=` occurs in sampled tokens (was previously masked out!)
    lp = model.dvoc.index["("]
    eq = model.dvoc.eq_id
    seqs = ids[0]
    has_lp_eq = bool(((seqs[:, :-1] == lp) & (seqs[:, 1:] == eq)).any())
    assert has_lp_eq, "sample_batch must allow `=` right after `(` for branched carbonyls `C(=O)O`!"


def test_sample_self_cores_deep_cuts_and_roundtrip() -> None:
    """CoreDecorator-v2: verify `deep_cuts=True` extracts deeper cores (rem >= 10) on a heavy NP glycoside
    and every extracted core round-trips losslessly through `encode_core_edit` -> `apply_edit_program`."""
    # Quercetin-3-rutinoside (rutin, 43 heavy atoms, 610 Da): aglycone + disaccharide!
    rutin = "O=c1c(OC2OC(COC3OC(C)C(O)C(O)C3O)C(O)C(O)C2O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    tmol = Chem.MolFromSmiles(rutin)
    assert tmol is not None
    rng = np.random.default_rng(123)
    cores = sample_self_cores(tmol, rng, max_cores=4, min_frac=0.35, deep_cuts=True)
    assert len(cores) == 4
    rems = [tmol.GetNumHeavyAtoms() - c.GetNumHeavyAtoms() for c in cores]
    assert max(rems) >= 12, f"deep_cuts should extract at least one deep rem>=12 core on rutin, got rems={rems}"
    n_ok = 0
    for cm in cores:
        items = encode_core_edit(tmol, cm)
        if items is not None:
            recon = apply_edit_program(cm, items)
            assert recon is not None
            assert metric_key(Chem.MolToSmiles(recon, isomericSmiles=False)) == metric_key(rutin)
            n_ok += 1
    assert n_ok >= 3, f"expected >=3/4 deep cores to encode cleanly, got {n_ok}/4"

    # Also verify `extract_non_oracle_cores(deep_strip=True, min_frac=0.35)` recovers deeper stripped cores
    donors = [(0, "COc1cc(O)c2c(=O)c(OC3OC(CO)C(O)C(O)C3O)c(-c3ccc(O)c(OC)c3)oc2c1")]
    f_q = mol_element_counts(tmol)
    c_shallow = extract_non_oracle_cores(donors, f_q, max_cores=16, min_frac=0.40, deep_strip=False)
    c_deep = extract_non_oracle_cores(donors, f_q, max_cores=16, min_frac=0.35, deep_strip=True)
    assert len(c_deep) >= len(c_shallow)
    assert len(c_deep) >= 1
    c_tier = extract_two_tier_cores(donors, f_q, max_cores=8, close_frac=0.40, deep_frac=0.35)
    assert len(c_tier) <= 8 and len({x[0] for x in c_tier}) == len(c_tier)
    # Every top-4 close core is preserved in two-tier bank (zero close-core eviction!)
    tier_set = {x[0] for x in c_tier}
    for cs, *_ in c_shallow[:4]:
        assert cs in tier_set


def test_load_writer_for_decorator_strips_formula_head() -> None:
    """CoreDecorator-v2: warm-starting from an `analog_v5` checkpoint (`formula_head=True`) strips
    `formula_head.*`, `formula_unknown`, and `adduct_line` cleanly with zero unused parameters."""
    from dataclasses import asdict
    from scripts.aligned.train_core_decorator import load_writer_for_decorator

    vocab = _small_vocab()
    base_cfg = WriterConfig(
        vocab=len(vocab.tokens),
        pad=vocab.pad,
        d=64,
        heads=4,
        enc_layers=2,
        dec_layers=2,
        ffn_mult=2,
        max_len=64,
        spectra=2,
        peaks=8,
        d_alt=16,
        mass_bands=8,
        sources=2,
        energies=4,
        lossless=True,
        context=2,
        context_layers=1,
        context_v2=True,
        formula_head=True,
    )
    w_v5 = Writer(base_cfg, vocab)
    fake_ckpt = {"config": asdict(base_cfg), "model": w_v5.state_dict()}

    loaded, wcfg = load_writer_for_decorator(fake_ckpt, vocab)
    assert wcfg.formula_head is False
    assert loaded.formula_head is None
    assert loaded.formula_unknown is None
    assert not hasattr(loaded, "adduct_line")
    # Every surviving parameter matches w_v5 bitwise!
    v5_sd = w_v5.state_dict()
    for k, v in loaded.state_dict().items():
        assert torch.equal(v, v5_sd[k]), f"mismatch on parameter {k}"
    # And CoreDecorator builds cleanly on top!
    dec = CoreDecorator(loaded, vocab, DecoratorConfig(core_layers=1, max_core=16, max_edit_len=24))
    assert dec.writer.config.formula_head is False


