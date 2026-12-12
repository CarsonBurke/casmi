import pyarrow as pa
import pyarrow.parquet as pq

from scripts.discovery import prospective_frame as frame


def _source(path, smi, first):
    table = pa.table(
        dict(
            ingest_lib=["enveda-180", "ignore", "massbank"],
            normalized_smiles=[smi] * 3,
            precursor_error_ppm=[1e8, 0.0, None],
            molecular_formula=["H2O"] * 3,
            precursor_mz=[first, 300.0, 0.0],
            ms2_mzs=[[1.0, 2.0], [], []],
            ms2_normalized_intensities=[[1.0, 2.0], [], [2.0]],
            base_peak_intensity=[2.0, 0.0, 1.0],
            adduct=["[M+H]+", "ignored", None],
            instrument_type=["timsTOF"] * 3,
            ionization_mode=["positive"] * 3,
            collision_energy_ev=[[1.0], [], None],
            collision_energy_orig=["1", "1", None],
            collision_energy_orig_units=["eV", "eV", None],
        )
    )
    pq.write_table(table, path)
    return frame.signature(path, pa.array(["[M+H]+"]))


def test_observation_unchanged_under_label_change(tmp_path):
    before, rows, source = _source(tmp_path / "a", "CCC", 201.0)
    after, _, _ = _source(tmp_path / "b", "NO", 201.0)
    moved, _, _ = _source(tmp_path / "c", "CCC", 201.01)
    assert before == after and before["sha256"] != moved["sha256"]
    assert rows.tolist() == [0, 2] and source.tolist() == [1, 3]
    assert before["counts"]["massbank"]["unsupported_adduct"] == 1
    assert before["counts"]["massbank"]["invalid_precursor"] == 1
    assert before["counts"]["massbank"]["missing_ce"] == 1


def test_physical_projection_no_annotation_columns(tmp_path):
    path = tmp_path / "a"
    _source(path, "C", 1.0)
    for _, batch in frame.projected(path):
        assert set(batch.schema.names) == {"ingest_lib", *frame.OBSERVED}
