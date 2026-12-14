from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors

from casmi.core.chem import PROTON, metric_key
from casmi.pipeline.crossfit import analog_bridge, analog_serve


def test_discover_analog_assets(tmp_path: Path) -> None:
    gnps = tmp_path / "ds_gnps"
    gnps.mkdir()
    (gnps / "ext_meta.parquet").write_bytes(b"")
    (gnps / "ext_mz.npy").write_bytes(b"")
    (gnps / "ext_in.npy").write_bytes(b"")

    mb = tmp_path / "ds_massbank_harm"
    mb.mkdir()
    (mb / "spectra.parquet").write_bytes(b"")

    bdir = tmp_path / "bridge_idx"
    bdir.mkdir()
    for fn in ("fp_m2.npy", "mass.npy", "seeds.parquet", "meta.json"):
        (bdir / fn).write_bytes(b"")

    g_hit, m_hit, b_hit = analog_serve.discover_analog_assets([tmp_path])
    assert g_hit == gnps
    assert m_hit == mb / "spectra.parquet"
    assert b_hit == bdir

    empty = tmp_path / "empty"
    empty.mkdir()
    assert analog_serve.discover_analog_assets([empty]) == (None, None, None)


def test_run_analog_phase_end_to_end(tmp_path: Path) -> None:
    ref_smi = "Cc1ccc(O)cc1C(=O)O"
    truth_smi = "Cc1ccc(OC)cc1C(=O)O"
    resc_smi = "COc1ccc(C)cc1C(=O)O"
    ref_m = Descriptors.ExactMolWt(Chem.MolFromSmiles(ref_smi))
    truth_m = Descriptors.ExactMolWt(Chem.MolFromSmiles(truth_smi))
    resc_m = Descriptors.ExactMolWt(Chem.MolFromSmiles(resc_smi))
    shift = truth_m - ref_m

    train_p = tmp_path / "train.parquet"
    pl.DataFrame(
        {
            "inchikey14": [metric_key(ref_smi)],
            "normalized_smiles": [ref_smi],
            "adduct": ["[M+H]+"],
            "ionization_mode": ["positive"],
            "instrument_type": ["Orbitrap"],
            "precursor_mz": [ref_m + PROTON],
            "collision_energy_ev": ["20"],
            "ms2_mzs": [[77.039, 95.049, 121.028, 135.044]],
            "ms2_normalized_intensities": [[0.2, 0.3, 0.5, 1.0]],
        }
    ).write_parquet(train_p)

    coco_p = tmp_path / "coco.parquet"
    pl.DataFrame(
        {
            "inchikey": [f"{metric_key(resc_smi)}-UHFFFAOYSA-N"],
            "canonical_smiles": [resc_smi],
            "exact_mass": [resc_m],
            "annotation_level": [5],
        }
    ).write_parquet(coco_p)
    bdir = tmp_path / "bridge"
    analog_bridge.AnalogBridgeIndex(
        cache_dir=bdir,
        coconut_path=coco_p,
        ext_dir=None,
        struct_path=None,
        workers=1,
        force_rebuild=True,
    )

    test_df = pl.DataFrame(
        {
            "molecule_id": ["q_0"],
            "adduct": ["[M+H]+"],
            "ionization_mode": ["positive"],
            "precursor_mz": [truth_m + PROTON],
            "ms2_mzs": [[77.039, 95.049, 121.028 + shift, 135.044 + shift]],
            "ms2_normalized_intensities": [[0.2, 0.3, 0.5, 1.0]],
        }
    )

    cfg = analog_serve.AnalogServeConfig(
        workers=1,
        offload_coo=True,
        hidden_electron_shift=False,
        bridge_min_tani=0.1,
    )
    bundles, stats = analog_serve.run_analog_phase(
        test_df,
        ["q_0"],
        np.array([truth_m], dtype=np.float64),
        [["c1ccccc1"]],
        train_path=train_p,
        device=torch.device("cpu"),
        cfg=cfg,
        bridge_dir=bdir,
    )
    assert len(bundles) == 1
    b = bundles[0]
    assert stats["analog_queries_with_nb"] == 1
    assert stats["analog_has_bridge"] is True
    assert metric_key(resc_smi) in b.resc_keys
    assert metric_key(truth_smi) in b.gen_keys
    assert len(b.a4_an) == 1
