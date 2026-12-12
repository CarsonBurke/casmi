"""Unit tests & parity checks for makefast-pipeline-v1 optimizations."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from rdkit import Chem

from casmi.cache import _RANDOM
from casmi.chem import ELEMENT_INDEX, ELEMENTS
from casmi.denovo.tokens import Vocab, tokenize
from casmi.e2s.kpack import PackedSpectra, PackedStore, pack_store
from casmi.molstore import MolStore, mol_cache
from casmi.specuni.config import SpecUniConfig
from casmi.specuni.data import FastBagPacker
from casmi.specuni.eval import score_specuni_panel
from casmi.specuni.model import SpecUni
from casmi.v10_native.serve import score_v10_native_specuni
from casmi.writer.dpo import (
    _compute_grammar_valid_masks_torch,
    compute_grammar_valid_masks,
    grammar_smoothed_nll_loss,
    pad_canonical_sequences,
)


def _tiny_specuni_cfg(*, denoise_mode: str = "raw", use_in_context_library: bool = False) -> SpecUniConfig:
    return SpecUniConfig(
        d_mol=16,
        mol_layers=1,
        mol_heads=2,
        mol_ffn_mult=2,
        d_pair=16,
        frag_layers=1,
        frag_heads=2,
        n_adducts=4,
        adducts=("[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+"),
        noise_dim=16,
        noise_layers=1,
        noise_ffn=2,
        d_ion_phys=16,
        d_ion_trunk=16,
        ion_attn_heads=2,
        d_spec=16,
        spec_layers=1,
        spec_heads=2,
        spec_ffn_mult=2,
        n_fourier=4,
        s_max=4,
        p_max=16,
        a_max=16,
        d_cross=16,
        cross_layers=1,
        cross_heads=2,
        cross_ffn_mult=2,
        d_duel=16,
        d_frag_emb=8,
        d_h_proj=8,
        duel_axial_layers=1,
        duel_heads=2,
        top_ions=4,
        max_absent_channels=4,
        grad_checkpoint_layers=False,
        denoise_mode=denoise_mode,
        use_in_context_library=use_in_context_library,
    )


@pytest.fixture(scope="module")
def tiny_panel(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, pl.DataFrame, pl.DataFrame]:
    from casmi.e2s.kgroups import records

    tmp_path = tmp_path_factory.mktemp("makefast_panel")
    smis = ["CC", "CCC", "CCO", "CC=O"]
    sm_ser = pl.Series(smis, dtype=pl.String)
    rec = records(sm_ser, 1, lambda _m: None)
    located = sm_ser.to_frame("smiles").join(rec, on="smiles", how="left", maintain_order="left")
    mols = MolStore(mol_cache())
    refs = [(mols, int(i)) for i in located["idx"].to_list()]
    packed_dir = tmp_path / "packed"
    pack_store(refs, packed_dir)

    spec_dir = tmp_path / "spectra"
    spec_dir.mkdir(parents=True, exist_ok=True)
    # 4 tiny scans
    mz = np.array([29.039, 43.054, 45.034, 44.026, 27.023, 31.018, 41.039, 43.018], dtype=np.float64)
    w = np.array([0.4, 0.6, 0.5, 0.5, 0.3, 0.7, 0.4, 0.6], dtype=np.float32)
    off = np.array([0, 2, 4, 6, 8], dtype=np.int64)
    np.save(spec_dir / "mz.npy", mz)
    np.save(spec_dir / "w.npy", w)
    np.save(spec_dir / "off.npy", off)
    np.save(spec_dir / "adduct_id.npy", np.zeros(4, dtype=np.int32))
    np.save(spec_dir / "lib_id.npy", np.zeros(4, dtype=np.int32))
    np.save(spec_dir / "domain_id.npy", np.zeros(4, dtype=np.int32))
    ce_arr = np.full((4, 6), np.nan, dtype=np.float32)
    ce_arr[0, 0] = 20.0
    ce_arr[1, 0] = 40.0
    ce_arr[2, 0] = 30.0
    ce_arr[3, :2] = [20.0, 40.0]
    np.save(spec_dir / "ce.npy", ce_arr)
    np.save(spec_dir / "precursor_mz.npy", np.array([45.05, 47.05, 45.03, 31.05], dtype=np.float64))
    np.save(spec_dir / "charge.npy", np.ones(4, dtype=np.int8))
    np.save(spec_dir / "carrier_mass.npy", np.full(4, 1.007276, dtype=np.float64))
    np.save(spec_dir / "carrier_h.npy", np.ones(4, dtype=np.int8))
    np.save(spec_dir / "kept.npy", np.ones(4, dtype=np.bool_))
    (spec_dir / "spectra.json").write_text('{"adducts": ["[M+H]+"]}\n')

    qdf = pl.DataFrame(
        {
            "qid": [10, 20, 30],
            "spectra": [[0, 1], [2], [3]],
        }
    )
    # Varying candidate counts (4, 2, 3) to exercise sort_by_cands bucketing
    cdf = pl.DataFrame(
        {
            "qid": [10, 10, 10, 10, 20, 20, 30, 30, 30],
            "row": [0, 1, 2, 3, 0, 1, 1, 2, 3],
            "ik14": [f"IK{i:012d}" for i in range(9)],
            "formula": ["C2H6O"] * 4 + ["C3H8"] * 2 + ["C2H4O"] * 3,
            "is_true": [True, False, False, False, False, True, True, False, False],
        }
    )
    return packed_dir, spec_dir, qdf, cdf


def test_numba_grammar_valid_masks_bit_exact_parity() -> None:
    """Numba `compute_grammar_valid_masks` matches reference PyTorch bit-for-bit across diverse chemistry."""
    smis = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1",
        "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",
        "C#CC(O)(c1ccccc1)c1ccc([N+](=O)[O-])cc1",
        "O=C([O-])c1ccc([NH3+])cc1",
        "Nc1ncnc2c1ncn2C1OC(COP(=O)(O)O)C(O)C1O",
        "C",
    ]
    vocab = Vocab.build({t for s in smis for t in tokenize(s)})
    seqs = [np.asarray([vocab.index[t] for t in tokenize(s)], dtype=np.int64) for s in smis]
    toks = pad_canonical_sequences(seqs, vocab, 80)
    frm = np.zeros((len(smis), len(ELEMENTS)), dtype=np.int16)
    for i, s in enumerate(smis):
        m = Chem.AddHs(Chem.MolFromSmiles(s))
        for a in m.GetAtoms():
            sym = a.GetSymbol()
            if sym in ELEMENT_INDEX:
                frm[i, ELEMENT_INDEX[sym]] += 1

    tok_t = torch.from_numpy(toks)
    frm_t = torch.from_numpy(frm)
    ref = _compute_grammar_valid_masks_torch(tok_t, frm_t, vocab)
    fast_t = compute_grammar_valid_masks(tok_t, frm_t, vocab)
    fast_np = compute_grammar_valid_masks(toks, frm, vocab)

    assert torch.equal(ref, fast_t)
    assert torch.equal(ref, fast_np)


def test_grammar_smoothed_nll_loss_zero_sync_all_pad() -> None:
    """All-pad batch returns exact 0.0 without `.item()` sync and supports backward."""
    logits = torch.randn((2, 4, 8), requires_grad=True)
    targets = torch.zeros((2, 4), dtype=torch.long)  # all pad_id=0
    valid_mask = torch.zeros((2, 4, 8), dtype=torch.bool)
    loss = grammar_smoothed_nll_loss(logits, targets, valid_mask, pad_id=0, eps=0.01)
    assert float(loss.item()) == 0.0
    loss.backward()
    assert logits.grad is not None
    assert torch.all(logits.grad == 0.0)


def test_fast_bag_packer_registers_random_access(tiny_panel) -> None:
    """`FastBagPacker` registers read-only store/spectra memmaps in `casmi.cache._RANDOM`."""
    packed_dir, spec_dir, _, _ = tiny_panel
    store = PackedStore(packed_dir)
    spectra = PackedSpectra.load(spec_dir)
    _ = FastBagPacker(store, spectra, p_max=16)

    store_mmaps = {
        arr._mmap for arr in store._mapped.values() if isinstance(arr, np.memmap) and getattr(arr, "_mmap", None) is not None
    }
    assert store_mmaps, "expected read-only memmaps in PackedStore"
    assert store_mmaps.issubset(set(_RANDOM))


def test_score_specuni_panel_prepacked_and_sort_parity(tiny_panel) -> None:
    """`score_specuni_panel` with `sort_by_cands` and `prepacked_chunks` matches fresh scoring exactly."""
    packed_dir, spec_dir, qdf, cdf = tiny_panel
    torch.manual_seed(7)
    cfg = _tiny_specuni_cfg()
    model = SpecUni(cfg).eval()
    dev = torch.device("cpu")

    df_unsorted = score_specuni_panel(
        model, qdf, cdf, spec_dir, packed_dir, dev, id_col="qid", batch_queries=2, sort_by_cands=False
    ).sort(["qid", "row"])
    collected: list[tuple] = []
    df_sorted = score_specuni_panel(
        model, qdf, cdf, spec_dir, packed_dir, dev, id_col="qid", batch_queries=2, sort_by_cands=True,
        collect_prepacked=collected,
    ).sort(["qid", "row"])
    df_reused = score_specuni_panel(
        model, qdf, cdf, spec_dir, packed_dir, dev, id_col="qid", batch_queries=2,
        prepacked_chunks=collected,
    ).sort(["qid", "row"])

    assert len(collected) == 2
    for col in ("specuni_score", "specuni_ll_fwd", "specuni_ll_ion", "specuni_r_cross", "specuni_s_duel", "specuni_gate"):
        np.testing.assert_allclose(df_unsorted[col].to_numpy(), df_sorted[col].to_numpy(), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(df_sorted[col].to_numpy(), df_reused[col].to_numpy(), atol=0.0, rtol=0.0)


@pytest.mark.slow(reason="runs 2-model SpecUni ensemble twice on CPU for bit-exact parity")
def test_v10_native_shared_packing_ensemble_parity(tiny_panel, tmp_path: Path) -> None:
    """`score_v10_native_specuni` with `share_packed_inputs=True` matches `False` bit-for-bit across a 2-model ensemble."""
    packed_dir, spec_dir, qdf, cdf = tiny_panel
    dev = torch.device("cpu")
    ckpts: list[Path] = []
    for i, seed in enumerate((11, 22)):
        torch.manual_seed(seed)
        cfg = _tiny_specuni_cfg()
        m = SpecUni(cfg).eval()
        p = tmp_path / f"m{i}.pt"
        torch.save({"config": asdict(cfg), "step": 100, "model": m.state_dict()}, p)
        ckpts.append(p)

    r_sh, nr_sh, fw_sh, pa_sh, _ = score_v10_native_specuni(
        ckpts, packed_dir, spec_dir, cdf, qdf, None, dev,
        id_col="qid", batch_queries=2, share_packed_inputs=True,
    )
    r_no, nr_no, fw_no, pa_no, _ = score_v10_native_specuni(
        ckpts, packed_dir, spec_dir, cdf, qdf, None, dev,
        id_col="qid", batch_queries=2, share_packed_inputs=False,
    )
    for a, b in ((r_sh, r_no), (nr_sh, nr_no), (fw_sh, fw_no), (pa_sh, pa_no)):
        np.testing.assert_allclose(a, b, atol=0.0, rtol=0.0)
