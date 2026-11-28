"""Formula and adduct parsing."""

import numpy as np
import polars as pl
import pytest

from casmi.chem import adduct_carrier, parse_adduct, parse_formula


@pytest.mark.parametrize(
    ("formula", "expected"),
    [
        ("C6H12O6", {"C": 6, "H": 12, "O": 6}),
        ("C30H60N3O3+3", {"C": 30, "H": 60, "N": 3, "O": 3}),
        ("C5H6N+", {"C": 5, "H": 6, "N": 1}),
        ("C2H3O2-", {"C": 2, "H": 3, "O": 2}),
        ("C10H14N2-2", {"C": 10, "H": 14, "N": 2}),
        ("CHCl3", {"C": 1, "H": 1, "Cl": 3}),
    ],
)
def test_parse_formula(formula, expected):
    assert parse_formula(formula) == expected


def test_parse_formula_rejects_garbage():
    with pytest.raises(ValueError):
        parse_formula("C6H12O6x")


def test_adducts():
    assert parse_adduct("[M+H]+").charge == 1
    assert parse_adduct("[2M+Na]+").n_mol == 2
    assert parse_adduct("foo") is None
    assert adduct_carrier("[M+Na]+") == (0, {"Na": 1})
    assert adduct_carrier("[M-2H2O+H]+") == (2, None)
    assert adduct_carrier("[M+CH2O2-H]-") == (0, {"C": 1, "H": 1, "O": 2})


SMILES = ["CC(=O)C", "CC(C)=O", "OC1=CC=CC=N1", "O=c1cccc[nH]1", "C[C@H](N)C(=O)O", "not a smiles", "",
          "[NH3+]CC(=O)[O-]", "CC(=O)NC(C)C(=O)NC(C)C(=O)O"]


def test_metric_keys_equal_metric_key_computed_or_read(tmp_path, monkeypatch):
    from casmi import chem

    query = [*SMILES, None, SMILES[0], SMILES[3]]
    want = np.array([(chem.metric_key(s) or "") if s is not None else "" for s in query], "S14")
    store = chem.MetricKeys(tmp_path / "keys")
    store.COMMIT_ROWS = 2
    assert (store.keys(query[:4], workers=1) == want[:4]).all()
    assert (store.keys(query, workers=2, chunk=1) == want).all()  # a pool, committing as tasks finish
    assert len(store) == len(SMILES)  # each distinct SMILES once; nulls are not stored

    def unreachable(smiles):
        raise AssertionError(f"recomputed {smiles}")

    monkeypatch.setattr(chem.MetricKeys, "column", staticmethod(unreachable))
    assert (store.keys(query[::-1], workers=2) == want[::-1]).all()  # read from the store
    assert store.keys([], workers=1).shape == (0,)


# Drawings around a few compounds: tautomers, stereoisomers, charge states, an isotope label, a metal bonded and as a
# salt, isomers of one formula on other skeletons, and rows RDKit cannot key.
SHARING = ["OC1=CC=CC=N1", "O=c1cccc[nH]1", "Oc1ccccn1", "Oc1ccncc1", "O=c1cc[nH]cc1", "C[C@H](N)C(=O)O",
           "C[C@@H](N)C(=O)O", "CC(N)C(=O)O", "[NH3+]C(C)C(=O)[O-]", "NCCC(=O)O", "CC(=O)O[Na]", "CC(=O)[O-].[Na+]",
           "CC(=O)O", "[13CH3]C(=O)O", "OCC=O", "CC(C)=O", "CC(O)=C", "CCC=O", "[H]OC(=O)C", "[2H]OC(C)=O",
           "C1.C1", "CC", "C%(10)CC%10", "C1CC1", "not a smiles", "", None]


def _full(smiles):
    from casmi.chem import metric_key

    return [(metric_key(s) or "").encode() if s is not None else b"" for s in smiles]


def test_keys_sharing_compares_with_targets_as_every_key_does():
    from casmi import chem

    full = _full(SHARING)
    for targets in (["Oc1ccccn1", "CC(N)C(=O)O"], ["CC(=O)[O-].[K+]", "CC(=O)[O-].[Na+]", "C=C(C)O"], SHARING):
        want = {k for k in _full(targets) if k}
        got = chem.keys_sharing(SHARING, targets, workers=1)
        for s, g, f in zip(SHARING, got, full, strict=True):
            assert (g in want) == (f in want), s
            assert g in (f, b""), s  # a key given is the key
    # within groups: a row matches only its own group's targets
    groups = np.arange(len(SHARING)) % 2
    targets = ["O=c1cccc[nH]1", "O=c1cccc[nH]1"]
    got = chem.keys_sharing(SHARING, targets, groups=groups, target_groups=[0, 1])
    assert [s for s, g in zip(SHARING, got, strict=True) if g == full[1]] == SHARING[:3]
    with pytest.raises(ValueError):
        chem.keys_sharing(SHARING, targets, groups=groups)


def test_keys_sharing_reads_stored_keys_and_keys_only_what_can_match(monkeypatch):
    from casmi import chem

    chem.metric_keys(["NCCC(=O)O"])  # stored: read back although nothing can match it
    asked = []
    real = chem.MetricKeys.column
    monkeypatch.setattr(chem.MetricKeys, "column", staticmethod(lambda s: asked.extend(s) or real(s)))
    got = chem.keys_sharing(SHARING, ["Oc1ccccn1"])
    assert sorted(asked) == sorted({"OC1=CC=CC=N1", "O=c1cccc[nH]1", "Oc1ccccn1"})  # the rows on the target's skeleton
    assert got[SHARING.index("NCCC(=O)O")] == _full(["NCCC(=O)O"])[0]
    assert got[SHARING.index("Oc1ccncc1")] == b""


def test_keys_sharing_draws_skeletons_only_where_the_text_can_match(monkeypatch):
    from casmi import chem

    drawn = []
    real = chem.Skeletons.column
    monkeypatch.setattr(chem.Skeletons, "column", staticmethod(lambda s: drawn.extend(s) or real(s)))
    chem.keys_sharing(["CCO", "OCC", "c1ccccc1", "CC(=O)O", "C1.C1", "C~C"], ["C(O)C", "[H]C", "CC"])
    # benzene and acetic acid differ in composition; ethane spelled across a dot and unread text pass to the skeleton
    assert "c1ccccc1" not in drawn and "CC(=O)O" not in drawn
    assert {"C1.C1", "C~C", "CCO", "OCC"} <= set(drawn)


def test_a_ring_closure_across_a_dot_is_a_bond():
    """`C1.C1` is ethane (a ring-closure label joins the two dot-separated parts): the text stage must not read it as
    two ring-free carbons apart from ethane, or the gate would miss the key it shares with `CC`."""
    from casmi import chem

    assert chem.metric_key("C1.C1") == chem.metric_key("CC")
    assert chem.keys_sharing(["C1.C1", "C.C"], ["CC"]).tolist() == [_full(["CC"])[0], b""]
    assert chem.key_duplicates(["CC", "C1.C1"], [0, 0]).tolist() == [False, True]


def test_key_duplicates_deduplicates_as_every_key_does():
    from casmi import chem

    full = _full(SHARING)
    for groups in (np.zeros(len(SHARING), int), np.arange(len(SHARING)) % 3):
        seen, want = set(), []
        for g, k in zip(groups, full, strict=True):
            want.append(bool(k) and (g, k) in seen)
            seen.add((g, k))
        assert chem.key_duplicates(SHARING, groups).tolist() == want


def test_a_drawing_is_of_the_structure_whatever_its_spelling():
    from casmi.chem import drawing_smiles, structure_smiles

    assert structure_smiles("OCC") == structure_smiles("C(O)C") == "CCO"
    assert drawing_smiles("Oc1ccccn1") == drawing_smiles("n1c(O)cccc1") == "O=c1cccc[nH]1"  # the canonical tautomer
    assert drawing_smiles("CN(=O)=O") == "C[N+](=O)[O-]" and drawing_smiles("CS(C)=O") == "C[S+](C)[O-]"  # normalised
    assert drawing_smiles("C[C@H](O)CCN") == "C[C@H](O)CCN"  # stereo kept, but where a tautomer moves a hydrogen:
    assert drawing_smiles("C[C@H](N)C(=O)O") == "CC(N)C(=O)O"  # RDKit's enumerator drops it there
    assert drawing_smiles("not a smiles") is None and drawing_smiles("") is None and drawing_smiles(None) is None


def test_canonical_drawings_equal_drawing_smiles_computed_or_read_and_draw_a_structure_once(tmp_path, monkeypatch):
    from casmi import chem

    query = [*SMILES, None, "C(C)(C)=O", "n1c(O)cccc1", SMILES[0]]
    want = [chem.drawing_smiles(s, 256) for s in query]
    store = chem.CanonicalDrawings(256, tmp_path / "drawings")
    store.COMMIT_ROWS = 2
    assert store.drawings(query[:4], workers=1) == want[:4]
    assert store.drawings(query, workers=2, chunk=1) == want  # a pool, committing as tasks finish
    structures = {chem.structure_smiles(s) for s in query} - {None}
    assert len(store) == len(structures) < len(set(query) - {None})  # one row a structure, however it was spelled

    def unreachable(*task):
        raise AssertionError(f"redrew {task}")

    monkeypatch.setattr(chem, "_drawing_task", unreachable)
    assert store.drawings(query[::-1], workers=2) == want[::-1]  # read from the store
    assert store.drawings([], workers=1) == []
    assert chem.CanonicalDrawings(None, tmp_path / "full").root.name == "full"
    assert chem.CanonicalDrawings(256).root.name == "canonical_drawings_t256"
    assert chem.CanonicalDrawings().root.name == "canonical_drawings"


def test_a_cache_adds_rows_of_an_offsets_group_and_skips_those_held(tmp_path):
    from casmi.cache import CSRCache

    store = CSRCache(tmp_path / "c", None, {"off": {"v": (np.dtype(np.uint8), ())}})
    assert store.add(["a", "b"], {"v": np.array([1, 2, 3], np.uint8)}, {"off": np.array([1, 2])}) == 2
    assert store.add(["b", "c", "d"], {"v": np.array([9, 9, 4, 5, 6], np.uint8)}, {"off": np.array([2, 0, 3])}) == 2
    cols = store.columns()
    rows = dict(store.found(pl.Series(["a", "b", "c", "d"])).iter_rows())
    got = {k: cols["v"][cols["off"][r]:cols["off"][r + 1]].tolist() for k, r in rows.items()}
    assert got == {"a": [1], "b": [2, 3], "c": [], "d": [4, 5, 6]}


def test_a_truth_is_matched_by_metric_key_whatever_its_stereo_or_tautomer():
    """A structure is the truth by metric key, never by SMILES: a product written without stereo (as a graph search
    writes every product) is a stereo truth, its enantiomer is the truth, a tautomer is the truth."""
    from casmi.chem import TruthMatch

    stereo = TruthMatch("C[C@H](N)C(=O)O")
    assert stereo("CC(N)C(=O)O") and stereo("C[C@@H](N)C(=O)O") and stereo("OC(=O)[C@@H](C)N")
    assert not stereo("NCCC(=O)O") and not stereo(None) and not stereo("not a smiles")
    pyridone = TruthMatch("Oc1ccccn1")
    assert pyridone("O=c1cccc[nH]1")
    assert not TruthMatch("not a smiles")("not a smiles") and not TruthMatch("")("")


def test_adduct_kind_classifies_test_adducts():
    from casmi.chem import TEST_ADDUCTS, adduct_kind

    kinds = {a: adduct_kind(a) for a in TEST_ADDUCTS}
    assert kinds == {
        "[M+H]+": "protonated", "[M-H]-": "protonated", "[M+Na]+": "sodium", "[M+NH4]+": "ammonium",
        "[M+K]+": "other_carrier", "[M+Cl]-": "other_carrier", "[M+CH2O2-H]-": "other_carrier",
        "[M-H2O+H]+": "water", "[M-2H2O+H]+": "water", "[M-H2O-H]-": "water",
    }
    assert adduct_kind(None) == adduct_kind("[2M+H]+") == adduct_kind("[M+2H]2+") == adduct_kind("junk") == "unknown"


def test_adduct_mix_shares_per_query():
    import polars as pl

    from casmi.chem import ADDUCT_MIX, adduct_mix

    scans = pl.DataFrame({"qid": [0, 0, 0, 0, 1], "adduct": ["[M+H]+", "[M+Na]+", "[M-H]-", None, "[M+Cl]-"]})
    mix = adduct_mix(scans)
    assert mix.columns == ["qid", *ADDUCT_MIX]
    row = mix.row(0, named=True)
    assert (row["ad_protonated"], row["ad_sodium"], row["ad_negative"]) == (0.5, 0.25, 0.25)
    assert mix.row(1, named=True)["ad_other_carrier"] == 1.0 and mix.row(1, named=True)["ad_negative"] == 1.0
