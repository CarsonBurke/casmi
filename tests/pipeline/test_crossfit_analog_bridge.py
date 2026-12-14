from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors

from casmi.core.chem import metric_key
from casmi.pipeline.crossfit import analog_bridge as ab


def test_analog_bridge_recovers_unmeasured_1edit_parent(tmp_path: Path) -> None:
    parent_smi = "Cc1ccc(O)cc1C(=O)O"
    analog_smi = "COc1ccc(O)cc1C(=O)O"
    truth_smi = "Cc1ccc(OC)cc1C(=O)O"
    decoy_smi = "CCCCCCCCCC(=O)O"

    p_mol = Chem.MolFromSmiles(parent_smi)
    t_mol = Chem.MolFromSmiles(truth_smi)
    d_mol = Chem.MolFromSmiles(decoy_smi)
    p_mass = Descriptors.ExactMolWt(p_mol)
    t_mass = Descriptors.ExactMolWt(t_mol)
    d_mass = Descriptors.ExactMolWt(d_mol)

    coco_p = tmp_path / "coco.parquet"
    pl.DataFrame(
        {
            "inchikey": ["AAAAAAAAAAAAAA-UHFFFAOYSA-N", "BBBBBBBBBBBBBB-UHFFFAOYSA-N"],
            "canonical_smiles": [parent_smi, decoy_smi],
            "exact_mass": [p_mass, d_mass],
            "annotation_level": [5, 5],
        }
    ).write_parquet(coco_p)

    idx = ab.AnalogBridgeIndex(
        cache_dir=tmp_path / "cache",
        coconut_path=coco_p,
        ext_dir=None,
        struct_path=None,
        workers=1,
        force_rebuild=True,
    )
    ref_fp = ab.compute_m2_packed([analog_smi], workers=1)
    ref_sim = np.array([0.85], dtype=np.float32)

    seeds = idx.select_seeds(
        t_mass,
        ref_fp,
        ref_sim,
        exclude_ik14s=set(),
        top_k=4,
        min_bridge_tanimoto=0.2,
        device=torch.device("cpu"),
    )
    assert len(seeds) >= 1
    assert seeds[0][1] == "AAAAAAAAAAAAAA"

    cands = ab.expand_bridge_seeds(seeds)
    cand_keys = {c[1] for c in cands}
    assert metric_key(truth_smi) in cand_keys

    seeds_excl = idx.select_seeds(
        t_mass,
        ref_fp,
        ref_sim,
        exclude_ik14s={"AAAAAAAAAAAAAA"},
        top_k=4,
        min_bridge_tanimoto=0.2,
        device=torch.device("cpu"),
    )
    assert all(s[1] != "AAAAAAAAAAAAAA" for s in seeds_excl)
