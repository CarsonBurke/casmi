import numpy as np
import polars as pl
import pytest
from rdkit import Chem

from casmi.analogs import FEATURES, AnalogIndex, analog_features, build_index, index_ready, search_analogs
from casmi.chem import MetricKeys, metric_key, morgan_fingerprints, tanimoto
from casmi.data.domains import DOMAINS
from casmi.spectra import LIBS, SpectrumStore, build_spectrum_store

# Library structures: 0 and 2 are analogs of the query (phenylpropanoid esters), 1 is unrelated.
SMILES = {0: "COC(=O)/C=C/c1ccc(O)cc1", 1: "CCCCCCCCCCCCCCCC(=O)O", 2: "CCOC(=O)/C=C/c1ccc(O)cc1"}


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    out = tmp_path_factory.mktemp("analogs")
    frag = [91.054, 119.049, 147.044]
    rows = [  # (mol_id, mode, precursor, mz, intensity)
        (0, "positive", 179.070, frag, [30.0, 60.0, 100.0]),
        (1, "positive", 257.248, [57.07, 71.086, 239.237], [100.0, 80.0, 20.0]),
        (2, "positive", 193.086, frag, [20.0, 70.0, 100.0]),
        (0, "negative", 177.055, [133.066], [100.0]),
        (9, "positive", 207.101, frag, [25.0, 65.0, 100.0]),  # the query: same fragments, another mass
    ]
    pl.DataFrame({
        "spec_id": [f"s{i}" for i in range(len(rows))], "mol_id": [r[0] for r in rows], "lib": LIBS[0],
        "domain": DOMAINS[0], "high_res": True, "adduct": "[M+H]+", "mode": [r[1] for r in rows],
        "precursor_mz": [r[2] for r in rows], "ppm": 5.0, "n_peaks": [len(r[3]) for r in rows],
        "ce": [[20.0]] * len(rows), "mz": [r[3] for r in rows], "intensity": [r[4] for r in rows],
    }).write_parquet(out / "spectra.parquet")
    build_spectrum_store(out / "spectra.parquet", out / "store", vocab=["[M+H]+"])
    s = SpectrumStore(out / "store")
    usable = s.mol_id != 9
    index = build_index(s, usable, out / "index", workers=2)
    assert index_ready(out / "index", usable, s) and not index_ready(out / "index", np.ones(len(s), bool), s)
    return s, index


def test_tanimoto_matches_definition():
    fp = morgan_fingerprints(list(SMILES.values()) + ["not a smiles"])
    t = tanimoto(fp, fp)
    assert np.allclose(np.diag(t)[:3], 1.0)
    assert t[3, 3] == 0.0  # unparsable: empty fingerprint
    assert t[0, 2] > t[0, 1]
    bits = np.unpackbits(fp.view(np.uint8), axis=1).astype(bool)
    assert np.isclose(t[0, 1], (bits[0] & bits[1]).sum() / (bits[0] | bits[1]).sum())


def test_search_finds_analogs_at_other_masses(store):
    s, index = store
    queries = pl.DataFrame({"qid": [0], "spectra": [[4]]}, schema={"qid": pl.UInt32, "spectra": pl.List(pl.Int64)})
    analogs = search_analogs(queries, s, index, workers=2)
    assert set(analogs["mol_id"].to_list()[:2]) == {0, 2}  # same fragments, different precursor masses
    sims = dict(zip(analogs["mol_id"].to_list(), analogs["sim"].to_list(), strict=True))
    assert min(sims[0], sims[2]) > 0.8 and 1 not in sims  # no shared ions: similarity 0, not an analog
    assert 9 not in sims  # unusable spectra are not indexed
    loo = search_analogs(queries.with_columns(exclude_mol=pl.lit(0, pl.Int64)), s, index, workers=2)
    assert loo["mol_id"].to_list() == [2]


def test_search_names_each_analogs_best_spectrum(store):
    s, index = store
    queries = pl.DataFrame({"qid": [0], "spectra": [[4]]}, schema={"qid": pl.UInt32, "spectra": pl.List(pl.Int64)})
    analogs = search_analogs(queries, s, index, workers=2, rows=True)
    assert analogs.columns == ["qid", "mol_id", "sim", "lib_row"]
    assert sorted(analogs["lib_row"].to_list()) == [0, 2]  # the analogs' positive-mode spectra, as rows of the store
    assert s.mol_id[analogs["lib_row"].to_numpy()].tolist() == analogs["mol_id"].to_list()
    assert analogs.drop("lib_row").equals(search_analogs(queries, s, index, workers=2))



def test_search_returns_winning_query_view_and_masks_global_rows_before_cutoff(store):
    s, index = store
    queries = pl.DataFrame({"qid": [0], "spectra": [[4, 0]]})
    hits = search_analogs(queries, s, index, workers=2, rows=True, query_rows=True)
    hit = hits.filter(pl.col("mol_id") == 0).row(0, named=True)
    assert (hit["lib_row"], hit["query_row"]) == (0, 0)
    masked = search_analogs(queries, s, index, workers=2, k_spectra=1, rows=True, query_rows=True,
                            exclude_index_rows=np.array([0]))
    assert masked["lib_row"].to_list() == [2]


def test_search_preferred_groups_are_ranked_before_the_spectrum_cutoff(store):
    s, index = store
    queries = pl.DataFrame({"qid": [11, 20, 30], "spectra": [[0], [0], [0, 4]]})
    groups = np.array([31, 32, 33], dtype=np.int32)
    hits = search_analogs(queries, s, index, workers=2, k_spectra=1, k_analogs=1, rows=True,
                          query_rows=True, molecule_groups=groups,
                          preferred_groups={11: np.array([33, 32, 33]), 30: np.array([31])})
    plain = search_analogs(queries, s, index, workers=2, k_spectra=1, k_analogs=1, rows=True, query_rows=True)
    assert hits.filter(~pl.col("preferred")).drop("preferred").equals(plain)
    assert hits.filter("preferred").select("qid", "mol_id", "lib_row", "query_row").rows() == [
        (11, 2, 2, 0), (30, 0, 0, 0),
    ]


def test_search_preferred_groups_apply_owner_and_acquisition_exclusions(store):
    s, index = store
    queries = pl.DataFrame({
        "qid": [10, 11, 12], "spectra": [[0], [0], [0]],
        "exclude_mols": [[0], [2], []], "exclude_spectra": [[], [], [0]],
    })
    groups = np.array([7, 8, 7], dtype=np.int16)
    preferred = {qid: np.array([7], dtype=np.int16) for qid in queries["qid"]}
    kwargs = {"workers": 2, "k_spectra": 1, "rows": True, "molecule_groups": groups, "preferred_groups": preferred}
    hits = search_analogs(queries, s, index, **kwargs)
    assert hits.filter("preferred").select("qid", "mol_id", "lib_row").rows() == [(10, 2, 2), (11, 0, 0), (12, 2, 2)]
    masked = search_analogs(queries, s, index, exclude_index_rows=np.array([2]), **kwargs)
    assert masked.filter("preferred").select("qid", "mol_id", "lib_row").rows() == [(11, 0, 0)]
    assert masked["lib_row"].to_list() == [0, 0]


def test_features_reward_candidates_like_the_analogs():
    analogs = pl.DataFrame({"qid": [0, 0, 1], "mol_id": [0, 1, 1], "sim": [0.9, 0.2, 0.7]})
    mols = pl.DataFrame({"mol_id": list(SMILES), "smiles": list(SMILES.values())})
    cands = pl.DataFrame({
        "qid": [0, 0, 1, 2], "ik14": ["A", "B", "C", "D"],
        "smiles": [SMILES[2], "CCCCCCCCCCCCCC(=O)O", SMILES[2], SMILES[0]],
    })
    f = analog_features(cands, analogs, mols, workers=2, rows_per_task=2)
    assert f.columns == ["qid", "ik14", *FEATURES]
    a, b = f.row(0, named=True), f.row(1, named=True)
    assert a["ana_max"] > b["ana_max"] and a["ana_t1"] > b["ana_t1"] and a["ana_s1"] == pytest.approx(0.9)
    assert f.filter(pl.col("qid") == 2)["ana_max"].is_null().all()  # no analogs for that query


def test_withholding_own_scores_a_measured_candidate_as_an_unmeasured_one():
    analogs = pl.DataFrame({"qid": [0, 0, 0], "mol_id": [0, 2, 1], "sim": [0.9, 0.6, 0.2]})
    mols = pl.DataFrame({"mol_id": list(SMILES), "smiles": list(SMILES.values()),
                         "key": [metric_key(s) for s in SMILES.values()]})
    # Row 0 is analog 0 as the library draws it. Row 1 is analog 0 drawn as another tautomer: its standard ik14
    # differs, its metric key does not, so it is the same answer and its own reference must be withheld too.
    # Row 2 is no analog.
    tautomer, other = "COC(=O)/C=C/C1=CCC(=O)C=C1", "Oc1ccccc1"
    assert metric_key(tautomer) == metric_key(SMILES[0])
    assert Chem.MolToInchiKey(Chem.MolFromSmiles(tautomer))[:14] != Chem.MolToInchiKey(Chem.MolFromSmiles(SMILES[0]))[:14]
    smiles = [SMILES[0], tautomer, other]
    cands = pl.DataFrame({"qid": [0, 0, 0], "ik14": [Chem.MolToInchiKey(Chem.MolFromSmiles(x))[:14] for x in smiles],
                          "smiles": smiles})
    full = analog_features(cands, analogs, mols, workers=2)
    own = analog_features(cands, analogs, mols, workers=2, withhold_own=True)
    assert full["ana_max"][0] == pytest.approx(0.9) and full["ana_t1"][0] == pytest.approx(1.0)
    # Withheld, both spellings are read against analogs 2 and 1 alone, as a candidate without spectra of its own
    # would be. ana_s1, the query's best analog similarity, is the query's for every row, or it would mark them.
    rest = analog_features(cands.head(2), analogs.filter(pl.col("mol_id") != 0), mols, workers=2)
    for r in (0, 1):
        assert own.drop("ik14", "ana_s1").row(r) == pytest.approx(rest.drop("ik14", "ana_s1").row(r))
        assert own["ana_s1"][r] == pytest.approx(0.9)
    assert own["ana_t1"][0] < 1.0
    assert own.row(2) == full.row(2)  # a row that is no analog is unchanged
    # Keys the caller already has are used as given, not recomputed from the smiles.
    keyed = cands.with_columns(key=pl.Series([metric_key(x) for x in smiles]))
    assert analog_features(keyed, analogs, mols, workers=2, withhold_own=True).equals(own)
    unkeyed = cands.with_columns(key=pl.Series([None, None, None], dtype=pl.String))
    assert analog_features(unkeyed, analogs, mols, workers=2, withhold_own=True).drop("ana_s1").equals(full.drop("ana_s1"))


def test_morgan_fingerprints_are_rdkit_bit_vectors():
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    from casmi.chem import MORGAN_BITS, MORGAN_RADIUS

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_BITS)
    smiles = list(SMILES.values())
    ref = np.stack([np.packbits(gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)).astype(bool)) for s in smiles])
    assert np.array_equal(morgan_fingerprints(smiles).view(np.uint8), ref)


def test_mask_digest_includes_mask_length():
    from casmi.analogs import mask_digest

    assert mask_digest(np.array([True])) != mask_digest(np.array([True, False]))


def test_index_requires_content_and_producer_receipt(store, tmp_path, monkeypatch):
    import os
    import shutil

    import casmi.analogs as module

    source, _ = store
    shutil.copytree(source.path, tmp_path / "store")
    copied = SpectrumStore(tmp_path / "store")
    usable = copied.mol_id != 9
    target = tmp_path / "index"
    build_index(copied, usable, target, workers=2)
    assert index_ready(target, usable, copied)
    # Restoring a file's size and mtime must not conceal changed spectrum content.
    intensity = copied.path / "intensity.npy"
    stat = intensity.stat()
    values = np.load(intensity).copy()
    values[0] *= 0.5
    np.save(intensity, values)
    os.utime(intensity, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert intensity.stat().st_size == stat.st_size
    assert not index_ready(target, usable, copied)
    build_index(SpectrumStore(copied.path), usable, target, workers=2)
    assert index_ready(target, usable, copied)
    monkeypatch.setattr(module, "MAX_TOL_DA", module.MAX_TOL_DA + 0.001)
    assert not index_ready(target, usable, copied)


def test_rebuild_excludes_removed_polarity_and_preserves_old_generation(store, tmp_path):
    import json

    s, _ = store
    target = tmp_path / "index"
    usable = s.mol_id != 9
    index = build_index(s, usable, target, workers=2)
    old = target / "versions" / json.loads((target / "index.json").read_text())["generation"]
    queries = pl.DataFrame({"qid": [0], "spectra": [[3]]},
                           schema={"qid": pl.UInt32, "spectra": pl.List(pl.Int64)})
    assert search_analogs(queries, s, index, workers=2)["mol_id"].to_list() == [0]
    original = index
    usable &= s.meta["mode"].to_numpy() != "negative"
    index = build_index(s, usable, target, workers=2)
    assert index_ready(target, usable, s)
    assert search_analogs(queries, s, index, workers=2).is_empty()
    assert search_analogs(queries, s, original, workers=2)["mol_id"].to_list() == [0]
    assert (old / "negative" / "mols.npy").exists()


def test_failed_build_keeps_published_generation(store, tmp_path, monkeypatch):
    import casmi.analogs as module

    s, _ = store
    target = tmp_path / "index"
    usable = s.mol_id != 9
    build_index(s, usable, target, workers=2)
    previous = (target / "index.json").read_bytes()

    def fail(*args):
        raise RuntimeError("interrupted cleaning")

    with monkeypatch.context() as patch:
        patch.setattr(module, "_cleaned", fail)
        with pytest.raises(RuntimeError, match="interrupted cleaning"):
            build_index(s, np.ones(len(s), bool), target, workers=2)
    assert (target / "index.json").read_bytes() == previous
    assert index_ready(target, usable, s)
    assert not list((target / "versions").glob(".building-*"))


def test_empty_library_and_incomplete_index(store, tmp_path):
    import json

    s, _ = store
    target = tmp_path / "index"
    usable = np.zeros(len(s), bool)
    index = build_index(s, usable, target, workers=2)
    assert index_ready(target, usable, s)
    queries = pl.DataFrame({"qid": [0], "spectra": [[4]]},
                           schema={"qid": pl.UInt32, "spectra": pl.List(pl.Int64)})
    assert search_analogs(queries, s, index, workers=2).is_empty()
    generation = json.loads((target / "index.json").read_text())["generation"]
    (target / "versions" / generation / "complete").write_text("")
    assert not index_ready(target, usable, s)
    with pytest.raises(ValueError, match="incomplete"):
        search_analogs(queries, s, index, workers=2)


def test_an_index_is_checked_against_the_receipt_stored_with_it(store, tmp_path):
    s, _ = store
    target = tmp_path / "index"
    usable = np.ones(len(s), bool)
    build_index(s, usable, target, workers=2)
    index = AnalogIndex.published(target)
    queries = pl.DataFrame({"qid": [0], "spectra": [[4]]}, schema={"qid": pl.UInt32, "spectra": pl.List(pl.Int64)})
    assert not search_analogs(queries, s, index, workers=2).is_empty()
    # A receipt read off the files as they are cannot fail, so it is refused.
    sizes = tuple((str(p.relative_to(index.path)), p.stat().st_size) for p in index.path.rglob("*.npy"))
    with pytest.raises(ValueError, match="no published generation"):
        search_analogs(queries, s, AnalogIndex(index.path, sizes), workers=2)
    payload = next(index.path.rglob("mols.npy"))
    payload.write_bytes(payload.read_bytes()[:-8])
    with pytest.raises(ValueError, match="incomplete"):
        AnalogIndex.published(target)


def test_withheld_spectra_search_as_an_index_built_without_them(store, tmp_path):
    s, index = store
    queries = pl.DataFrame({"qid": [0, 1], "spectra": [[4], [4]]}, schema={"qid": pl.UInt32, "spectra": pl.List(pl.Int64)})
    withheld = queries.with_columns(exclude_spectra=pl.Series([[0], []], dtype=pl.List(pl.Int64)))
    found = search_analogs(withheld, s, index, workers=2, rows=True)
    masked = build_index(s, (s.mol_id != 9) & (np.arange(len(s)) != 0), tmp_path / "masked", workers=2)
    assert found.filter(pl.col("qid") == 0).equals(search_analogs(queries.head(1), s, masked, workers=2, rows=True))
    assert found.filter(pl.col("qid") == 1).equals(search_analogs(queries.tail(1), s, index, workers=2, rows=True))
    # Structure 0's only positive spectrum is withheld, so it is no analog of query 0; lists generalize exclude_mol.
    assert found.filter(pl.col("qid") == 0)["mol_id"].to_list() == [2]
    both = search_analogs(queries.with_columns(exclude_mols=pl.Series([[0, 2], []], dtype=pl.List(pl.Int64))), s, index, 2)
    assert both.filter(pl.col("qid") == 0).is_empty() and both.filter(pl.col("qid") == 1).height == 2
    with pytest.raises(ValueError, match="not both"):
        search_analogs(queries.with_columns(exclude_mol=pl.lit(0), exclude_mols=pl.lit([0])), s, index, 2)


def test_library_matching_skips_each_querys_withheld_spectra(store):
    from casmi.eval.library import library_features

    s, _ = store
    cands = pl.DataFrame({"qid": [0, 1], "ik14": ["A", "A"], "lib_mol_id": [0, 0]}, schema_overrides={"qid": pl.UInt32})
    queries = pl.DataFrame({"qid": [0, 1], "spectra": [[4], [4]]}, schema={"qid": pl.UInt32, "spectra": pl.List(pl.Int64)})
    usable = np.ones(len(s), bool)
    plain = library_features(cands, queries, s, s, usable).sort("qid")
    held = library_features(cands, queries, s, s, usable, pl.DataFrame({"qid": [0], "spectrum": [0]})).sort("qid")
    assert plain["lib_n"].to_list() == [1, 1] and plain["lib_sim_max"].to_list()[0] > 0.8
    assert held.row(1) == plain.row(1)
    assert held.filter(pl.col("qid") == 0).select("lib_n", "lib_sim_max").rows() == [(0, None)]


def test_own_keys_keys_every_row_that_could_share_its_querys_analog_key():
    from casmi.analogs import own_keys

    # Query 0's analog is acetic acid, query 1's is 4-pyridone. The carboxylate and the 13C acid share the acid's
    # metric key with other H counts or isotopes (a formula filter would miss the carboxylate); the hydroxypyridine
    # tautomer shares the pyridone's. Methylamine shares no analog's heavy atoms, and the same pyridine drawn under
    # query 0 has no analog of its composition there.
    a_qid = pl.Series([0, 1])
    a_smiles = pl.Series(["CC(=O)O", "O=c1cc[nH]cc1"])
    qid = pl.Series([0, 0, 0, 0, 1, 1])
    smiles = pl.Series("smiles", ["CC(=O)[O-]", "[13CH3]C(=O)O", "CN", "CCCC", "Oc1ccncc1", "CCO"])
    want = [metric_key(s) for s in smiles]
    analog = {q: metric_key(s) for q, s in zip(a_qid, a_smiles, strict=True)}
    got = own_keys(qid, smiles, a_qid, a_smiles, workers=1)  # an empty key store (conftest): the filter alone
    for q, g, w in zip(qid, got, want, strict=True):
        assert g == w or (g is None and w != analog[q])  # a row left unkeyed could never have matched
    assert got[0] == got[1] == analog[0] and got[4] == analog[1]
    assert got[2] is None and got[3] is None and got[5] is None
    # Keys the store holds are read from it, whether or not the filter would have kept their rows.
    MetricKeys().keys(["CN", "CCO"])
    got = own_keys(qid, smiles, a_qid, a_smiles, workers=1)
    assert got[2] == want[2] and got[5] == want[5] and got[3] is None
    assert got[0] == got[1] == analog[0] and got[4] == analog[1]
    # A null row, and one the store holds with no key (RDKit cannot parse it), withhold nothing.
    MetricKeys().keys(["not a smiles"])
    got = own_keys(pl.Series([0, 0, 1]), pl.Series("smiles", [None, "not a smiles", "Oc1ccncc1"]), a_qid, a_smiles, 1)
    assert got.tolist() == [None, None, analog[1]]


def test_a_spectrum_store_maps_its_arrays_and_reads_string_metadata_on_first_use(store):
    s = SpectrumStore(store[0].path)  # fresh: the module's store has had its meta read by other tests
    assert "meta" not in vars(s)  # numeric columns only until `meta` is asked for
    assert s.mol_id.tolist() == [0, 1, 2, 0, 9] and s.precursor_mz[1] == pytest.approx(257.248)
    assert not s.peak_off.flags.writeable and not s.ce.flags.writeable  # mapped, shared between processes
    assert s.meta["mode"].to_list()[3] == "negative" and s.meta["mol_id"].to_list() == s.mol_id.tolist()
