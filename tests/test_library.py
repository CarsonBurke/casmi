import json

import numpy as np
import polars as pl
import pytest
from rdkit import Chem
from test_enveda180 import release, row
from test_hmdb import mona, sdf, write_zip, xml
from test_massbank import OPEN, catalog, msp

from casmi.analogs import build_index, search_analogs
from casmi.data import corpus, enveda180, hmdb, library, library_build
from casmi.data.massbank import read_release
from casmi.eval import candidates
from casmi.eval.library import c1_mirrors, eval_library, library_features
from casmi.exclusions import SCHEMA, Exclusions
from casmi.spectra import LIB_ALIASES, LIB_INDEX, LIBS, SpectrumStore, build_spectrum_store

METHYL, ETHYL, PALMITIC = "COC(=O)/C=C/c1ccc(O)cc1", "CCOC(=O)/C=C/c1ccc(O)cc1", "CCCCCCCCCCCCCCCC(=O)O"
FRAGMENTS = [91.054, 119.049, 147.044]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """A two-structure corpus and a release whose records exercise every filter; the library built from them."""
    root = tmp_path_factory.mktemp("library")
    with pytest.MonkeyPatch.context() as patch:  # module scope: the autouse private caches are not yet in place
        patch.setattr(candidates, "KEY_CACHE", root / "cache/metric_keys")
        patch.setattr(corpus, "INFO_CACHE", root / "cache/structure_info")
        return _build(root)


def _build(root):
    spellings = pl.DataFrame({"normalized_smiles": [METHYL, PALMITIC], "inchikey14": ["NITWSHWHQAQBAW", "IPCSVZSSVZVIGE"],
                              "n": [2, 1]}, schema_overrides={"n": pl.UInt32})
    structures = corpus.identities(corpus.build_structures(spellings, 1)).sort("key").with_row_index("mol_id")
    structures = structures.with_columns(n_spectra=pl.col("n_spectra_raw"), libs=pl.lit(["gnps"]))
    mol = dict(zip(structures["smiles"], structures["mol_id"], strict=True))
    (root / "corpus").mkdir()
    structures.write_parquet(root / "corpus/structures.parquet")
    spectra = [  # (mol, mode, adduct, precursor, mz, intensity)
        (METHYL, "positive", "[M+H]+", 179.0703, FRAGMENTS, [0.3, 0.6, 1.0]),
        (METHYL, "positive", "[M+H]+", 179.10, [55.018, 77.039, 133.065], [1.0, 0.5, 0.2]),  # precursor recorded off
        (PALMITIC, "negative", "[M-H]-", 255.2330, [59.013, 211.243, 237.222], [0.1, 1.0, 0.3]),
    ]
    pl.DataFrame({
        "spec_id": [10, 20, 30], "mol_id": [mol[s[0]] for s in spectra], "lib": "gnps", "domain": "qtof",
        "high_res": True, "adduct": [s[2] for s in spectra], "mode": [s[1] for s in spectra],
        "precursor_mz": [s[3] for s in spectra], "ppm": 1.0, "n_peaks": [len(s[4]) for s in spectra],
        "ce": [[20.0]] * len(spectra), "mz": [s[4] for s in spectra], "intensity": [s[5] for s in spectra],
    }, schema_overrides={"mol_id": pl.UInt32, "spec_id": pl.UInt32, "ppm": pl.Float32, "intensity": pl.List(pl.Float32)}
    ).write_parquet(root / "corpus/spectra.parquet")
    build_spectrum_store(root / "corpus/spectra.parquet", root / "corpus/spectra_store", vocab=["[M+H]+", "[M-H]-"])

    def rec(accession, smiles=METHYL, precursor="179.0703", peaks=((65.039, 999), (103.054, 400), (161.060, 100)), **fields):
        return {"Name": "x", "DB#": accession, "SMILES": smiles, "Precursor_type": "[M+H]+", "Spectrum_type": "MS2",
                "PrecursorMZ": precursor, "Instrument_type": "LC-ESI-QTOF", "Ion_mode": "POSITIVE",
                "Collision_energy": "20 eV", "peaks": list(peaks)} | fields

    near = [(mz, 1000 * i) for mz, i in zip(FRAGMENTS, [0.3, 0.6, 1.0], strict=True)]
    ethyl = ((91.054, 200), (119.049, 700), (147.044, 999))
    records = [
        rec("MSBNK-A-0", smiles="COC(=O)C=Cc1ccc(O)cc1"),  # new spectrum of a corpus structure, spelled without stereo
        rec("MSBNK-A-1", peaks=near),  # the corpus spectrum's peaks
        rec("MSBNK-A-2", peaks=[*near, (105.070, 50)]),  # near duplicate: same precursor, cosine >= DUP_COSINE
        rec("MSBNK-A-3", peaks=[(55.018, 999), (77.039, 500), (133.065, 200), (95.049, 20)]),  # mirror only
        rec("MSBNK-B-4", smiles=ETHYL, precursor="193.0859", peaks=ethyl),  # a new structure ...
        rec("MSBNK-B-5", smiles=ETHYL, precursor="193.0859", Collision_energy="40 eV",
            peaks=((65.039, 999), (91.054, 600), (119.049, 100))),  # ... at another energy
        rec("MSBNK-B-6", smiles=ETHYL, precursor="193.0859", peaks=ethyl),  # an earlier record's peaks
        rec("MSBNK-C-7"),  # unlicensed
        rec("MSBNK-A-8", Spectrum_type="MS1"),
        rec("MSBNK-A-9", smiles="CCO.Cl", precursor="47.0491"),
        rec("MSBNK-B-10", smiles=ETHYL, precursor="194.09"),
        # A new identity with no added spectrum takes no mol id (its key sorts before the ethyl ester's).
        rec("MSBNK-B-13", smiles="CCCOC(=O)/C=C/c1ccc(O)cc1", precursor="300.0"),
        rec("MSBNK-A-11", Ion_mode="NEGATIVE"),
        rec("MSBNK-A-12", Name="NIST library spectrum"),
    ]
    (root / "r.msp").write_text(msp(records))
    (root / "c.json").write_text(catalog([(r["DB#"], None if r["DB#"] == "MSBNK-C-7" else OPEN, None) for r in records]))
    release = read_release(root / "r.msp", root / "c.json", ["[M+H]+", "[M-H]-"])
    receipt = library_build.build(release, root / "library", root / "corpus", workers=1)
    return root, receipt, mol


def test_receipt_counts_every_filter(built):
    _, receipt, _ = built
    assert receipt["filters"] == {"records": 14, "admissible": 12, "ms2": 11, "single_structure_mode_consistent": 9,
                                  "corpus_filters": 9, "precursor_consistent": 7, "not_duplicate": 3, "new": 3,
                                  "new_structures": 1}
    assert receipt["first_added_row"] == 3 and receipt["first_new_mol_id"] == 2 and receipt["first_added_spec_id"] == 31
    assert receipt["added"] == {"by_lib": {"massbank_ext": 3}, "spectra": 3, "new_structures": 1, "high_res": 3,
                                "by_mode": {"positive": 3}}
    assert json.loads((built[0] / "library/library.json").read_text()) == receipt


def test_library_extends_the_corpus_at_its_ids(built):
    root, _, mol = built
    old, new = SpectrumStore(root / "corpus/spectra_store"), library.reference_store(root / "library")
    assert len(new) == len(old) + 3
    assert new.meta.head(len(old)).equals(old.meta)
    assert np.array_equal(new.peak_off[:len(old) + 1], old.peak_off)
    assert np.array_equal(new.mz[:len(old.mz)], old.mz) and np.array_equal(new.ce[:len(old)], old.ce, equal_nan=True)
    assert (root / "library/spectra_store/adducts.txt").read_text() == (root / "corpus/spectra_store/adducts.txt").read_text()

    added = new.meta.slice(len(old))
    assert added["spec_id"].to_list() == [31, 32, 33]  # past the corpus's, so spec_id keys stay unambiguous
    assert added["mol_id"].to_list() == [mol[METHYL], 2, 2]  # the stereo-free spelling is the corpus structure
    assert added["lib"].unique().to_list() == ["massbank_ext"]
    assert added["lib_id"].unique().to_list() == [LIBS.index("massbank")]
    assert np.allclose(new.ce[len(old):, 0], [20.0, 20.0, 40.0])
    mz, intensity = new.peaks(len(old) + 1)
    assert mz.tolist() == [91.054, 119.049, 147.044] and intensity.max() == 1.0

    rows = pl.read_parquet(root / "library/spectra.parquet")
    assert rows["store_row"].to_list() == [3, 4, 5] and rows["release_row"].to_list() == [0, 4, 5]
    assert rows["spec_id"].to_list() == [31, 32, 33]
    assert rows["accession"].to_list() == ["MSBNK-A-0", "MSBNK-B-4", "MSBNK-B-5"]
    assert rows["license"].unique().to_list() == [OPEN]


def test_structures_append_new_identities(built):
    root, _, mol = built
    old = pl.read_parquet(root / "corpus/structures.parquet")
    new = library.reference_structures(root=root / "library")
    assert new.schema == old.schema and new["mol_id"].to_list() == [0, 1, 2]
    assert new.head(2).select("mol_id", "key", "smiles", "formula", "mass").equals(
        old.select("mol_id", "key", "smiles", "formula", "mass"))
    methyl = new.row(mol[METHYL], named=True)
    assert methyl["n_spectra"] == 3 and methyl["libs"] == ["gnps", "massbank_ext"]
    assert methyl["train_ik14s"] == ["NITWSHWHQAQBAW"]
    ethyl = new.row(2, named=True)
    assert ethyl["smiles"] == "CCOC(=O)/C=C/c1ccc(O)cc1" and ethyl["formula"] == "C11H12O3"
    assert ethyl["n_spectra"] == 2 and ethyl["libs"] == ["massbank_ext"]
    assert ethyl["train_ik14s"] == [Chem.MolToInchiKey(Chem.MolFromSmiles(ETHYL))[:14]]  # its records' keys


def test_no_added_spectrum_mirrors_a_corpus_spectrum(built):
    """The C1 leave-one-out's precomputed mirrors (`casmi.data.splits`) stay complete on the library."""
    root, _, _ = built
    store = library.reference_store(root / "library")
    every = pl.DataFrame({"cls": "C1", "mol_id": store.mol_id[:3].astype(np.int64), "spectra": [[0], [1], [2]]})
    added = np.arange(len(store)) >= 3
    assert len(c1_mirrors(store, every, added)) == 0
    assert set(c1_mirrors(store, every, ~added)) == {0, 1, 2}  # each corpus spectrum mirrors itself


def test_copies_of_a_reference_spectrum_under_any_structure(tmp_path):
    """An added spectrum is a copy (`casmi.data.mirrors`' rule) of a reference row whatever its structure label."""
    peaks = [61.0284, 89.0597, 117.0910, 145.1223]
    pl.DataFrame({
        "spec_id": [1, 2], "mol_id": [0, 0], "lib": "gnps", "domain": "qtof", "high_res": True, "adduct": "[M+H]+",
        "mode": "positive", "precursor_mz": [200.0, 200.0], "ppm": 0.0, "n_peaks": [4, 2], "ce": [[20.0], [40.0]],
        "mz": [peaks, peaks[:2]], "intensity": [[0.2, 1.0, 0.5, 0.1], [0.3, 1.0]],
    }, schema_overrides={"mol_id": pl.UInt32, "spec_id": pl.UInt32, "ppm": pl.Float32, "intensity": pl.List(pl.Float32)}
    ).write_parquet(tmp_path / "spectra.parquet")
    build_spectrum_store(tmp_path / "spectra.parquet", tmp_path / "store", vocab=["[M+H]+"])
    added = pl.DataFrame({
        "mz": [[m + 3e-4 for m in peaks], peaks, [*peaks[:3], peaks[3] + 3e-3], peaks, [], peaks[:2], peaks[:2]],
        "intensity": [[2.0, 10.0, 5.0, 1.0], [0.2, 1.0, 0.5, 0.1], [0.2, 1.0, 0.5, 0.1], [1.0, 0.1, 0.1, 0.1], [],
                      [0.6, 2.0], [1.0, 0.1]],
        "precursor_mz": [200.0] * 7,
        "mode": ["positive", "negative", "positive", "positive", "positive", "positive", "positive"],
    }, schema_overrides={"intensity": pl.List(pl.Float32)}).to_arrow()
    # a rescaled copy; the other polarity; one m/z 3 mDa off; other intensities; no peaks; a two-peak copy (below
    # the rule's N_MIN, held to the rest of it); two peaks at other intensities
    assert library_build.copies(added, SpectrumStore(tmp_path / "store")).tolist() == [
        True, False, False, False, False, True, False]
    assert library_build.copies(added.slice(4, 1), SpectrumStore(tmp_path / "store")).tolist() == [False]  # no peaks


def test_massbank_ext_reuses_the_trained_massbank_row():
    assert LIB_INDEX["massbank_ext"] == LIB_INDEX["massbank"] == LIBS.index("massbank")
    assert set(LIB_INDEX.values()) == set(range(len(LIBS))) and "massbank_ext" not in LIBS
    assert all(target in LIBS for target in LIB_ALIASES.values())


def test_enveda180_rows_follow_massbank_at_its_ids(built, tmp_path):
    """A second release leaves the first one's rows and ids alone; its ions pass the corpus's filters, not a vocabulary."""
    root, _, mol = built
    sulfoxide, acetanilide = "C[S@](=O)C1=CC=CC=C1", "CC(=O)NC1=CC=CC=C1"
    path = release(tmp_path / "e.parquet", [
        row("enveda_1_01", sulfoxide, "[M+H]+", "20"),
        row("enveda_1_02", sulfoxide, "[M-H2O+H]+", "20,40,60", peaks=((65.039, 5.0), (123.026, 9.0))),  # an ion off the vocabulary
        row("enveda_1_03", sulfoxide, "[2M+Na]+", "40", peaks=((141.037, 9.0),)),  # no dimers, as in the corpus
        row("enveda_1_04", sulfoxide, "[M+H]+", "40"),  # an earlier record's peaks
        row("enveda_2_01", acetanilide, "[M+NH4]+", "60", peaks=((94.065, 7.0), (136.076, 2.0))),
        # A corpus structure the membership filter let through still takes its corpus mol id.
        row("enveda_3_01", "COC(=O)C=CC1=CC=C(O)C=C1", "[M+H]+", "60", peaks=((59.013, 3.0), (121.028, 8.0))),
    ])
    records = pl.concat([read_release(root / "r.msp", root / "c.json", ["[M+H]+", "[M-H]-"]),
                         enveda180.read_release(path, [], ["[M+H]+", "[M-H]-"])], how="diagonal_relaxed")
    receipt = library_build.build(records, tmp_path / "library", root / "corpus", workers=1)
    assert receipt["added"]["by_lib"] == {"massbank_ext": 3, "enveda-180_ext": 4} and receipt["added"]["new_structures"] == 3

    first, rows = pl.read_parquet(root / "library/spectra.parquet"), pl.read_parquet(tmp_path / "library/spectra.parquet")
    assert rows.head(3).equals(first)
    added = rows.slice(3)
    assert added["accession"].to_list() == ["enveda_1_01", "enveda_1_02", "enveda_2_01", "enveda_3_01"]
    assert added["spec_id"].to_list() == [34, 35, 36, 37] and added["store_row"].to_list() == [6, 7, 8, 9]
    assert added["adduct"].to_list() == ["[M+H]+", "[M-H2O+H]+", "[M+NH4]+", "[M+H]+"]
    assert added["domain"].unique().to_list() == ["timstof"] and added["high_res"].all()
    assert added["ppm"].abs().max() < 1 and added["ce"].to_list() == [[20.0], [20.0, 40.0, 60.0], [60.0], [60.0]]

    structures = library.reference_structures(root=tmp_path / "library")
    assert structures.head(3).equals(library.reference_structures(root=root / "library").with_columns(
        structures.head(3).select("train_ik14s", "libs", "n_spectra", "n_spectra_raw")))
    # The release's new identities follow MassBank's, in key order among themselves.
    new = structures.slice(3)
    assert new["smiles"].to_list() == [s for _, s in sorted(zip(new["key"], new["smiles"], strict=True))]
    assert set(new["smiles"]) == {"C[S+]([O-])c1ccccc1", "CC(=O)Nc1ccccc1"} and new["libs"].to_list() == [["enveda-180_ext"]] * 2
    by_smiles = dict(zip(structures["smiles"], structures["mol_id"], strict=True))
    assert added["mol_id"].to_list() == [by_smiles["C[S+]([O-])c1ccccc1"]] * 2 + [by_smiles["CC(=O)Nc1ccccc1"], mol[METHYL]]
    assert structures.row(mol[METHYL], named=True)["libs"] == ["gnps", "massbank_ext", "enveda-180_ext"]

    store = library.reference_store(tmp_path / "library")
    assert store.lib_id[6:].tolist() == [LIBS.index("enveda-180")] * 4
    assert store.adduct_id[6:].tolist() == [0, -1, -1, 0]  # the fixture's vocabulary: [M+H]+, [M-H]-
    held_out = pl.DataFrame({"cls": ["C2"], "mol_id": [mol[METHYL]], "spectra": [[]]},
                            schema_overrides={"spectra": pl.List(pl.Int64)})
    usable = eval_library(store, held_out, np.array([], np.int64), np.array([mol[METHYL]]))
    assert np.flatnonzero(~usable).tolist() == [0, 1, 3, 9]  # the held-out structure's corpus, MassBank and release rows


def test_panel_withheld_covers_its_keys_and_accessions(built):
    """A panel's keys withhold their structures' every row; an accession alone withholds that added row."""
    root, _, mol = built
    lib = root / "library"
    structures = library.reference_structures(["mol_id", "key", "smiles"], lib)
    ethyl = structures.filter(pl.col("smiles") == ETHYL)
    mols, rows = library.panel_withheld(pl.DataFrame({"key": ethyl["key"], "accession": ["MSBNK-B-4"]}), None, lib)
    assert mols.tolist() == ethyl["mol_id"].to_list() and rows.tolist() == [4, 5]
    mols, rows = library.panel_withheld(pl.DataFrame({"key": ["NOTAKEY"], "accession": ["MSBNK-A-0"]}), None, lib)
    assert mols.tolist() == [] and rows.tolist() == [3]
    panel = root / "panel.parquet"
    pl.DataFrame({"key": ["NOTAKEY"], "accession": ["MSBNK-B-5"]}).write_parquet(panel)
    assert library.panel_withheld(panel, None, lib)[1].tolist() == [5]  # a panel file


def test_panel_withheld_finds_copies_of_spectra_the_library_lacks(built, tmp_path):
    """A panel spectrum absent from the library (a relabel the build dropped; the served library) still withholds
    the library rows carrying its peaks under another structure, found from the panel's own store; without that
    store the call refuses rather than withhold less."""
    root, _, _ = built
    lib = root / "library"
    store = library.reference_store(lib)
    mz, intensity = store.peaks(1)
    pl.DataFrame({
        "spec_id": [1, 2], "mol_id": [0, 0], "lib": "gnps", "domain": "orbitrap", "high_res": True,
        "adduct": "[M+H]+", "mode": [store.meta["mode"][1], store.meta["mode"][1]],
        "precursor_mz": [float(store.precursor_mz[1])] * 2, "ppm": 0.0, "n_peaks": [len(mz), 2], "ce": [[20.0]] * 2,
        "mz": [mz.tolist(), [55.5, 66.6]], "intensity": [intensity.tolist(), [1.0, 0.5]],
    }, schema_overrides={"mol_id": pl.UInt32, "spec_id": pl.UInt32, "ppm": pl.Float32,
                         "intensity": pl.List(pl.Float32)}).write_parquet(tmp_path / "panel_spectra.parquet")
    build_spectrum_store(tmp_path / "panel_spectra.parquet", tmp_path / "panel_store", vocab=["[M+H]+"])
    panel = pl.DataFrame({"key": ["NOTAKEY"], "accession": ["CCMSLIB-NOT-BUILT"]})
    mols, rows = library.panel_withheld(panel, SpectrumStore(tmp_path / "panel_store"), lib)
    assert mols.tolist() == [] and rows.tolist() == [1]
    with pytest.raises(ValueError, match="not in"):
        library.panel_withheld(panel, None, lib)


def test_eval_leave_one_out_withholds_added_spectra(built):
    root, _, mol = built
    store = library.reference_store(root / "library")
    queries = pl.DataFrame({"cls": ["C2", "C1"], "mol_id": [2, mol[METHYL]], "spectra": [[], [0]]})
    usable = eval_library(store, queries, np.array([0]), np.array([2]))
    assert usable.tolist() == [False, True, True, True, False, False]


def test_exclusions_remove_added_rows_from_serving_lookups(built, tmp_path):
    """A held-out query's withheld structures and spectra (`casmi.exclusions`) cover the library's added rows: library
    matching, retrieved library records and analog search all lose them."""
    root, _, mol = built
    store = library.reference_store(root / "library")
    index = build_index(store, np.ones(len(store), bool), tmp_path / "index", workers=1)
    queries = pl.DataFrame({"qid": [0, 1], "molecule_id": ["q0", "q1"], "spectra": [[0], [0]]},
                           schema_overrides={"qid": pl.UInt32, "spectra": pl.List(pl.Int64)})
    table = pl.DataFrame({"molecule_id": ["q0", "q1"], "withheld_spectra": [[], [4]], "withheld_mols": [[2], []],
                          "absent": [[], []], "fold": [None, None]}, schema=SCHEMA)
    exclusions = Exclusions.from_table(table, queries)

    # Query 0 withholds the new structure; query 1 the added spectrum with the corpus spectrum's fragments.
    plain = search_analogs(queries.select("qid", "spectra"), store, index, workers=1, rows=True)
    assert plain.filter(pl.col("mol_id") == 2)["lib_row"].to_list() == [4, 4]
    held = search_analogs(exclusions.analog_queries(queries), store, index, workers=1, rows=True)
    assert 2 not in held.filter(pl.col("qid") == 0)["mol_id"].to_list()
    assert held.filter((pl.col("qid") == 1) & (pl.col("mol_id") == 2))["lib_row"].to_list() == [5]

    retrieved = pl.DataFrame({"qid": [0, 0, 1], "ik14": ["E", "M", "E"], "lib_mol_id": [2, mol[METHYL], 2]},
                             schema_overrides={"qid": pl.UInt32, "lib_mol_id": pl.Int64})
    assert exclusions.library(retrieved).rows() == [(0, "M", mol[METHYL]), (1, "E", 2)]
    matched = library_features(retrieved.filter(pl.col("ik14") == "E"), queries, store, store, np.ones(len(store), bool),
                               exclusions.spectra).sort("qid")
    plain = library_features(retrieved.filter(pl.col("ik14") == "E"), queries, store, store, np.ones(len(store), bool))
    assert plain["lib_n"].to_list() == [2, 2] and matched["lib_n"].to_list() == [2, 1]
    assert matched["lib_sim_max"][1] < plain["lib_sim_max"][1]


def test_hmdb_rows_follow_massbank_high_resolution_only(built, tmp_path):
    """HMDB's copies follow MassBank's rows at their ids, labelled by the release they copied; only high-resolution
    spectra of the release are kept, and a copy of a spectrum the library holds is no new spectrum."""
    root, _, mol = built
    near = [(mz, 100 * i) for mz, i in zip(FRAGMENTS, [0.3, 0.6, 1.0], strict=True)]  # the corpus spectrum's peaks
    files = {
        "HMDB1_ms_ms_spectrum_1_experimental.xml": xml("HMDB1", source="MoNA", source_id="M1",
                                                       peaks=((65.039, 90), (103.054, 40), (151.04, 100))),
        "HMDB1_ms_ms_spectrum_2_experimental.xml": xml("HMDB1", source="MoNA", source_id="M2",  # triple quad
                                                       peaks=((63.0, 90), (107.05, 40), (149.02, 100))),
        "HMDB1_ms_ms_spectrum_3_experimental.xml": xml("HMDB1", source="MoNA", source_id="M1", peaks=near),
    }
    key = f"{Chem.MolToInchiKey(Chem.MolFromSmiles(METHYL))}"
    mona_path = write_zip(tmp_path / "mona.zip", {"m.msp": mona([
        {"DB#": "M1", "InChIKey": key, "Precursor_type": "[M+H]+", "Instrument_type": "LC-ESI-QTOF",
         "Comments": '"license=CC BY"'},
        {"DB#": "M2", "InChIKey": key, "Precursor_type": "[M+H]+", "Instrument_type": "LC-ESI-QQ",
         "Comments": '"license=CC BY"'}])})
    release = hmdb.read_release(write_zip(tmp_path / "s.zip", files),
                                write_zip(tmp_path / "st.zip", {"structures.sdf": sdf({"HMDB1": METHYL})}),
                                None, mona_path, ["[M+H]+", "[M-H]-"])
    records = pl.concat([read_release(root / "r.msp", root / "c.json", ["[M+H]+", "[M-H]-"]), release],
                        how="diagonal_relaxed")
    receipt = library_build.build(records, tmp_path / "library", root / "corpus", workers=1)
    assert receipt["filters"]["corpus_filters"] == 12 and receipt["filters"]["high_res_required"] == 11
    assert receipt["added"]["by_lib"] == {"massbank_ext": 3, "hmdb-mona_ext": 1}

    first, rows = pl.read_parquet(root / "library/spectra.parquet"), pl.read_parquet(tmp_path / "library/spectra.parquet")
    assert rows.head(3).equals(first)
    added = rows.slice(3)
    assert added["accession"].to_list() == ["HMDB1_ms_ms_spectrum_1"] and added["mol_id"].to_list() == [mol[METHYL]]
    assert added["license"].to_list() == ["CC BY"] and added["high_res"].all()
    store = library.reference_store(tmp_path / "library")
    assert store.lib_id[6:].tolist() == [LIBS.index("mona")]
