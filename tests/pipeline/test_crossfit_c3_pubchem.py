from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

from casmi.core.chem import formula_vector, parse_formula
from casmi.models.e2s.isomers import formula_keys
from casmi.models.inverse.bag.model import unpack_bits
from casmi.pipeline.crossfit import c3_pubchem_guided


def _pack_smi(smi: str) -> np.ndarray:
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mol = Chem.MolFromSmiles(smi)
    assert mol is not None
    return np.packbits(gen.GetFingerprintAsNumPy(mol).astype(np.uint8)).view(np.uint64)


def test_byte_lut_matches_torch_unpack_bits() -> None:
    rng = np.random.default_rng(7)
    smis = ["CCO", "c1ccccc1", "Cc1ccccc1O", "CC(=O)Oc1ccccc1C(=O)O"]
    fp_u64 = np.vstack([_pack_smi(s) for s in smis]).astype(np.uint64)
    fp_u8 = fp_u64.view(np.uint8).reshape(len(smis), 256)
    flags = np.zeros(len(smis), dtype=np.uint8)
    q_m2 = rng.standard_normal(2048).astype(np.float32)

    lut = c3_pubchem_guided.build_byte_lut(q_m2)
    empty_u64 = np.zeros((0, 32), dtype=np.uint64)
    empty_i32 = np.zeros(0, dtype=np.int32)
    empty_f32 = np.zeros(0, dtype=np.float32)
    idx, _, s_bit, _, _ = c3_pubchem_guided._score_slice_topk(
        fp_u64,
        fp_u8,
        flags,
        0,
        len(smis),
        lut,
        True,
        empty_u64,
        empty_i32,
        empty_f32,
        empty_u64,
        empty_i32,
        empty_f32,
        1.0,
        0.0,
        0.0,
        0.0,
        0.5,
        len(smis),
        False,
    )

    bits_t = unpack_bits(torch.from_numpy(fp_u64.view(np.int64)), dtype=torch.float32)
    qb_t = F.normalize(torch.from_numpy(q_m2), dim=-1)
    nb_t = bits_t.sum(-1).clamp(min=1).rsqrt()
    ref = ((bits_t @ qb_t) * nb_t).numpy()

    got = np.zeros(len(smis), dtype=np.float32)
    for r, val in zip(idx.tolist(), s_bit.tolist(), strict=True):
        got[r] = val
    np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-5)


def test_pubchem_formula_index_selects_parent_and_excludes(tmp_path: Path) -> None:
    smis = ["c1ccccc1", "Cc1ccccc1", "c1ccc(Cl)cc1", "CC(=O)O"]
    iks = [b"UHOVQNZJYSORNB", b"YXFVVABEGXRONW", b"MVPPADPHJFYKOZ", b"QTBSBXVTEAMEQO"]
    vecs = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        assert m is not None
        vecs.append(formula_vector(parse_formula(rdMolDescriptors.CalcMolFormula(m))))
    g_form = np.vstack(vecs).astype(np.int16)
    g_off = np.arange(len(smis) + 1, dtype=np.int64)
    f_keys = formula_keys(g_form)
    order = np.argsort(f_keys)
    fp_u64 = np.vstack([_pack_smi(s) for s in smis]).astype(np.uint64)
    heap_parts = [s.encode("ascii") for s in smis]
    s_off = np.r_[0, np.cumsum([len(p) for p in heap_parts])].astype(np.int64)
    s_heap = np.frombuffer(b"".join(heap_parts), dtype=np.uint8)

    np.save(tmp_path / "group_formula.npy", g_form)
    np.save(tmp_path / "group_off.npy", g_off)
    np.save(tmp_path / "formula_key.npy", f_keys[order])
    np.save(tmp_path / "formula_group.npy", order.astype(np.int32))
    np.save(tmp_path / "fp.npy", fp_u64)
    np.save(tmp_path / "smiles_heap.npy", s_heap)
    np.save(tmp_path / "smiles_off.npy", s_off)
    np.save(tmp_path / "ik14.npy", np.array(iks, dtype="|S14"))
    np.save(tmp_path / "flags.npy", np.array([2, 1, 1, 1], dtype=np.uint8))
    np.save(tmp_path / "np_likeness.npy", np.zeros(len(smis), dtype=np.float32))

    idx = c3_pubchem_guided.PubChemFormulaIndex(tmp_path)
    target_f = formula_vector(parse_formula("C7H7Cl"))[None, :]
    guided = np.vstack([_pack_smi("Cc1ccc(Cl)cc1")])
    hits = idx.select_parents(
        target_f,
        np.array([0.0], dtype=np.float32),
        guided_m2_u64=guided,
        exclude_ik14s={"YXFVVABEGXRONW"},
        top_k=10,
    )
    found = {(h["ik14"], h["edit_name"]) for h in hits}
    assert ("MVPPADPHJFYKOZ", "attach:methyl") in found
    assert all(h["ik14"] != "YXFVVABEGXRONW" for h in hits)


def test_select_retrosynthetic_cores_and_branch_bound(tmp_path: Path) -> None:
    aglycone = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    decoy = "CCCCCCCCCCCCCCC"
    smis = [aglycone, decoy]
    iks = [b"REFJWTPEDVJJIY", b"YCOYWIQAAAAAAA"]
    vecs = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        assert m is not None
        vecs.append(formula_vector(parse_formula(rdMolDescriptors.CalcMolFormula(m))))
    g_form = np.vstack(vecs).astype(np.int16)
    g_off = np.arange(len(smis) + 1, dtype=np.int64)
    f_keys = formula_keys(g_form)
    order = np.argsort(f_keys)
    fp_u64 = np.vstack([_pack_smi(s) for s in smis]).astype(np.uint64)
    heap_parts = [s.encode("ascii") for s in smis]
    s_off = np.r_[0, np.cumsum([len(p) for p in heap_parts])].astype(np.int64)
    s_heap = np.frombuffer(b"".join(heap_parts), dtype=np.uint8)

    np.save(tmp_path / "group_formula.npy", g_form)
    np.save(tmp_path / "group_off.npy", g_off)
    np.save(tmp_path / "formula_key.npy", f_keys[order])
    np.save(tmp_path / "formula_group.npy", order.astype(np.int32))
    np.save(tmp_path / "fp.npy", fp_u64)
    np.save(tmp_path / "smiles_heap.npy", s_heap)
    np.save(tmp_path / "smiles_off.npy", s_off)
    np.save(tmp_path / "ik14.npy", np.array(iks, dtype="|S14"))
    np.save(tmp_path / "flags.npy", np.array([2, 1], dtype=np.uint8))
    np.save(tmp_path / "np_likeness.npy", np.zeros(len(smis), dtype=np.float32))

    idx = c3_pubchem_guided.PubChemFormulaIndex(tmp_path)
    target_f = formula_vector(parse_formula("C21H20O12"))[None, :]
    partner_specs = [("glycosyl", "C6H12O6", formula_vector(parse_formula("C6H12O6")))]
    guided = np.vstack([_pack_smi("O=c1c(OC2OC(CO)C(O)C(O)C2O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12")])
    cores = idx.select_retrosynthetic_cores(
        target_f,
        np.array([0.0], dtype=np.float32),
        partner_specs,
        guided_m2_u64=guided,
        top_k=5,
    )
    assert len(cores) == 1
    assert cores[0]["ik14"] == "REFJWTPEDVJJIY"
    assert cores[0]["partner_role"] == "glycosyl"
    assert cores[0]["partner_formula"] == "C6H12O6"


def test_branch_bound_matches_bruteforce() -> None:
    rng = np.random.default_rng(19)
    n = 128
    fp_u64 = rng.integers(0, np.iinfo(np.uint64).max, size=(n, 32), dtype=np.uint64)
    fp_u8 = fp_u64.view(np.uint8).reshape(n, 256)
    flags = rng.integers(0, 32, size=n, dtype=np.uint8)
    q_m2 = rng.standard_normal(2048).astype(np.float32)
    lut = c3_pubchem_guided.build_byte_lut(q_m2)
    g_u64 = rng.integers(0, np.iinfo(np.uint64).max, size=(5, 32), dtype=np.uint64)
    g_cnt = c3_pubchem_guided.popcount_u64_rows(g_u64)
    g_w = np.array([1.0, 0.85, 0.7, 0.55, 0.4], dtype=np.float32)
    a_u64 = rng.integers(0, np.iinfo(np.uint64).max, size=(4, 32), dtype=np.uint64)
    a_cnt = c3_pubchem_guided.popcount_u64_rows(a_u64)
    a_w = np.array([0.9, 0.6, 0.4, 0.2], dtype=np.float32)
    for alpha in (0.50, 0.85):
        idx_k, tot_k, _, _, _ = c3_pubchem_guided._score_slice_topk(
            fp_u64, fp_u8, flags, 0, n, lut, True, g_u64, g_cnt, g_w, a_u64, a_cnt, a_w, 12.0, 10.0, 12.0, 0.4, alpha, 6, False
        )
        idx_all, tot_all, _, _, _ = c3_pubchem_guided._score_slice_topk(
            fp_u64, fp_u8, flags, 0, n, lut, True, g_u64, g_cnt, g_w, a_u64, a_cnt, a_w, 12.0, 10.0, 12.0, 0.4, alpha, n, False
        )
        ord_all = np.argsort(-tot_all)[:6]
        ord_k = np.argsort(-tot_k)
        np.testing.assert_allclose(tot_k[ord_k], tot_all[ord_all], atol=1e-5, rtol=1e-5)
        assert set(idx_k[ord_k].tolist()) == set(idx_all[ord_all].tolist())


def test_fadvise_default_and_release_page_cache_skips_flags(tmp_path: Path, monkeypatch) -> None:
    assert c3_pubchem_guided.DEFAULT_FADVISE_EVERY == 512

    smis = ["c1ccccc1", "Cc1ccccc1"]
    iks = [b"UHOVQNZJYSORNB", b"YXFVVABEGXRONW"]
    vecs = [formula_vector(parse_formula(rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(s)))) for s in smis]
    g_form = np.vstack(vecs).astype(np.int16)
    g_off = np.arange(len(smis) + 1, dtype=np.int64)
    f_keys = formula_keys(g_form)
    order = np.argsort(f_keys)
    fp_u64 = np.vstack([_pack_smi(s) for s in smis]).astype(np.uint64)
    heap_parts = [s.encode("ascii") for s in smis]
    s_off = np.r_[0, np.cumsum([len(p) for p in heap_parts])].astype(np.int64)
    s_heap = np.frombuffer(b"".join(heap_parts), dtype=np.uint8)

    np.save(tmp_path / "group_formula.npy", g_form)
    np.save(tmp_path / "group_off.npy", g_off)
    np.save(tmp_path / "formula_key.npy", f_keys[order])
    np.save(tmp_path / "formula_group.npy", order.astype(np.int32))
    np.save(tmp_path / "fp.npy", fp_u64)
    np.save(tmp_path / "smiles_heap.npy", s_heap)
    np.save(tmp_path / "smiles_off.npy", s_off)
    np.save(tmp_path / "ik14.npy", np.array(iks, dtype="|S14"))
    np.save(tmp_path / "flags.npy", np.array([2, 1], dtype=np.uint8))
    np.save(tmp_path / "np_likeness.npy", np.zeros(len(smis), dtype=np.float32))

    idx = c3_pubchem_guided.PubChemFormulaIndex(tmp_path)
    advised_ids: list[int] = []

    def _spy_dontneed(arr: np.ndarray) -> bool:
        advised_ids.append(id(arr))
        return True

    monkeypatch.setattr(c3_pubchem_guided, "advise_dontneed", _spy_dontneed)
    n_ok = idx.release_page_cache()
    assert n_ok == 5
    assert id(idx.fp) in advised_ids
    assert id(idx.smiles_heap) in advised_ids
    assert id(idx.flags) not in advised_ids


def test_row_ik_and_smiles_uses_key_rows_without_rdkit_and_falls_back(tmp_path: Path, monkeypatch) -> None:
    taut_smi = "CC/C=C\\C/C=C\\C/C=C\\C/C=C\\CCCCCCCC1C(=O)NC(=O)S1"
    smis = ["c1ccccc1", "Cc1ccccc1", taut_smi, "CC(=O)O"]
    iks = [b"UHOVQNZJYSORNB", b"YXFVVABEGXRONW", b"RLMMBUGWROSUNI", b"QTBSBXVTEAMEQO"]
    vecs = [formula_vector(parse_formula(rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(s)))) for s in smis]
    g_form = np.vstack(vecs).astype(np.int16)
    g_off = np.arange(len(smis) + 1, dtype=np.int64)
    f_keys = formula_keys(g_form)
    order = np.argsort(f_keys)
    fp_u64 = np.vstack([_pack_smi(s) for s in smis]).astype(np.uint64)
    heap_parts = [s.encode("ascii") for s in smis]
    s_off = np.r_[0, np.cumsum([len(p) for p in heap_parts])].astype(np.int64)
    s_heap = np.frombuffer(b"".join(heap_parts), dtype=np.uint8)

    np.save(tmp_path / "group_formula.npy", g_form)
    np.save(tmp_path / "group_off.npy", g_off)
    np.save(tmp_path / "formula_key.npy", f_keys[order])
    np.save(tmp_path / "formula_group.npy", order.astype(np.int32))
    np.save(tmp_path / "fp.npy", fp_u64)
    np.save(tmp_path / "smiles_heap.npy", s_heap)
    np.save(tmp_path / "smiles_off.npy", s_off)
    np.save(tmp_path / "ik14.npy", np.array(iks, dtype="|S14"))
    np.save(tmp_path / "flags.npy", np.array([1, 1, 1, 1], dtype=np.uint8))
    np.save(tmp_path / "np_likeness.npy", np.zeros(len(smis), dtype=np.float32))
    np.save(tmp_path / "key_rows.npy", np.array([0, 1, 3], dtype=np.int64))
    np.save(tmp_path / "key.npy", np.array([b"CANONKEYZERO00", b"YXFVVABEGXRONW", b""], dtype="|S14"))

    idx = c3_pubchem_guided.PubChemFormulaIndex(tmp_path)
    assert idx.key_rows is not None
    assert idx.key is not None

    c3_pubchem_guided._smiles_to_metric_key.cache_clear()
    rdkit_calls: list[str] = []
    orig_mk = c3_pubchem_guided._smiles_to_metric_key

    def _spy_mk(smi: str) -> str:
        rdkit_calls.append(smi)
        return orig_mk(smi)

    monkeypatch.setattr(c3_pubchem_guided, "_smiles_to_metric_key", _spy_mk)

    assert idx._row_ik_and_smiles(0, {"CANONKEYZERO00"}) is None
    assert idx._row_ik_and_smiles(1, {"CANONKEYZERO00"}) == ("YXFVVABEGXRONW", "Cc1ccccc1")
    assert rdkit_calls == []

    taut_mk = orig_mk(taut_smi)
    assert taut_mk != "RLMMBUGWROSUNI"
    assert idx._row_ik_and_smiles(2, {taut_mk}) is None
    assert rdkit_calls == [taut_smi]

    rdkit_calls.clear()
    assert idx._row_ik_and_smiles(3, {"SOMETHINGELSE0"}) == ("QTBSBXVTEAMEQO", "CC(=O)O")
    assert rdkit_calls == ["CC(=O)O"]

    bad_dir = tmp_path / "bad_keys"
    bad_dir.mkdir()
    for name in (
        "group_formula.npy",
        "group_off.npy",
        "formula_key.npy",
        "formula_group.npy",
        "fp.npy",
        "smiles_heap.npy",
        "smiles_off.npy",
        "ik14.npy",
    ):
        np.save(bad_dir / name, np.load(tmp_path / name))
    np.save(bad_dir / "key_rows.npy", np.array([0, 99], dtype=np.int64))
    np.save(bad_dir / "key.npy", np.array([b"AAAAAAAAAAAAAA", b"BBBBBBBBBBBBBB"], dtype="|S14"))
    try:
        c3_pubchem_guided.PubChemFormulaIndex(bad_dir)
    except ValueError as exc:
        assert "bounds" in str(exc)
    else:
        raise AssertionError("expected ValueError for out-of-bounds key_rows.npy")
