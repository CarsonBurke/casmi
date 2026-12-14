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
