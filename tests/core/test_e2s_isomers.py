import json
import shutil

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import pytest
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi import chem
from casmi.chem import ELEMENT_INDEX, metric_key, morgan_fingerprints, tanimoto
from casmi.e2s import isomers
from casmi.e2s.isomers import IsomerStore, describe
from casmi.holdout import split_binding
from casmi.structure import graph as structure_graph
from casmi.structure.digests import skeletons
from casmi.structure.skeleton import SKELETON, skeleton_digest

# C10H22O: linear ethers, linear and methyl-branched alcohols; a group large enough to rank and to subsample.
DECANOLS = sorted({Chem.CanonSmiles(s) for s in (
    [f"{'C' * a}O{'C' * (10 - a)}" for a in range(1, 6)]
    + [f"{'C' * a}C(O){'C' * (9 - a)}" for a in range(0, 5)]
    + [f"{'C' * a}C(C){'C' * (7 - a - b)}C(O){'C' * b}" for a in range(1, 6) for b in range(0, 8 - a)])})
ABSENT = "CCCCCCC(C)(C)CO"  # a C10H22O the database does not hold
C3H6O = ["CC(C)=O", "CCC=O", "C=CCO", "C1COC1", "COC=C", "OC1CC1", "CC1CO1"]
ENOLS = {"CC(O)=C": "CC(C)=O", "CC=CO": "CCC=O"}  # tautomers of acetone and of propanal: one identity each
KEPT = [*C3H6O, *ENOLS, *DECANOLS, "CCO", "COC", "NCC(=O)O", "[NH3+]CC(=O)[O-]", "CN(C)C", "C[CH2]", "OCC=O", "O=CC=O"]
DROPPED = {"C[N+](C)(C)C": "charged", "CCO.Cl": "fragments", "[13CH3]O": "isotope", "[2H]OC": "isotope",
           "C[Sn](C)(C)C": "element", "C1CC": "unparsable", "C" * 97: "atoms"}
NATURAL = {"CC(O)=C", "CCC=O", "C1COC1", "NCC(=O)O", *DECANOLS[:6]}  # COCONUT
PUBLISHED = {"CC(C)=O", "CCO", "C=CCO", *DECANOLS[6:12]}  # PubChem, with literature



def labelled(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    mol.GetAtomWithIdx(0).SetIsotope(13 if mol.GetAtomWithIdx(0).GetSymbol() == "C" else 18)
    return Chem.MolToSmiles(mol)


# The corpus: mol id -> structure. 1 and 3 are kept from training, 2 is a C1 query (its spectra are held out,
# the structure trains), 4 is a held-out cation whose neutral form the database holds, 9 a held-out isotope-
# labelled standard whose unlabelled structure it holds.
CORPUS = ["CC(C)=O", "CCC=O", "CCO", DECANOLS[3], "C[NH+](C)C", DECANOLS[20], ABSENT, "C[N+](C)(C)C",
          "OC1CC1", labelled(DECANOLS[10])]
EXCLUDED = [1, 3, 4, 9]
QUERIES = {1: "C2", 2: "C1", 4: "C3"}
# By query: the truth and its competitors, one of them a cation of a database structure (glycine).
SHORTLIST = {0: ["CCC=O", "C1COC1", "COC=C"], 1: ["CCO", "[NH3+]CC(=O)O"], 2: ["CN(C)C"]}
HARD = {3: [DECANOLS[4], DECANOLS[5]], 5: [DECANOLS[30]]}  # owner mol id -> its hard decoys
POOLED = ["OC1CC1", DECANOLS[31], "OCC=O"]  # decoys by formula: of a held-out structure's formula, or not


def formula(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    return CalcMolFormula(mol) if mol is not None else "C3H6"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("isomers")
    smiles = [*KEPT, *DROPPED]
    order = np.random.default_rng(0).permutation(len(smiles))
    smiles = [smiles[i] for i in order]
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    db = pl.DataFrame({
        "ik14": [Chem.MolToInchiKey(m)[:14] if m is not None else "X" * 14 for m in mols], "smiles": smiles,
        "formula": ["C2H7O" if s == "COC" else formula(s) for s in smiles],  # one formula the SMILES contradicts
        "in_pubchem": [s not in NATURAL or s == "CCC=O" for s in smiles], "in_coconut": [s in NATURAL for s in smiles],
        "in_lotus": [s == "C1COC1" for s in smiles],
        "pc_literature": [3.0 if s in PUBLISHED else None for s in smiles],
        "pc_patents": [1.0 if s == "COC" else None for s in smiles],
        "np_likeness": [1.5 if s in NATURAL else None for s in smiles],
    })
    pq.write_table(db.to_arrow(), root / "db.parquet", row_group_size=16)
    pl.DataFrame({"mol_id": np.arange(len(CORPUS), dtype=np.uint32), "key": [metric_key(s) for s in CORPUS],
                  "smiles": CORPUS, "formula": [formula(s) for s in CORPUS]}).write_parquet(root / "corpus.parquet")
    splits = root / "splits"
    splits.mkdir()
    np.save(splits / "train_excluded_mols.npy", np.array(EXCLUDED))
    np.save(splits / "train_excluded_spectra.npy", np.zeros(0, np.int64))
    np.save(splits / "val_spectra.npy", np.zeros(0, np.int64))
    pl.DataFrame({"mol_id": list(QUERIES), "pool": "pub", "cls": list(QUERIES.values()),
                  "key": [metric_key(CORPUS[m]) for m in QUERIES], "smiles": [CORPUS[m] for m in QUERIES],
                  "formula": [formula(CORPUS[m]) for m in QUERIES]}).write_parquet(splits / "queries.parquet")
    pl.DataFrame([{"qid": q, "ik14": "", "smiles": s, "formula": formula(s)} for q, rows in SHORTLIST.items() for s in rows],
                 schema_overrides={"qid": pl.UInt32}).write_parquet(root / "shortlist.parquet")
    pl.DataFrame([{"mol_id": m, "smiles": s} for m, rows in HARD.items() for s in rows],
                 schema_overrides={"mol_id": pl.UInt32}).write_parquet(root / "hard.parquet")
    pl.DataFrame({"formula": [formula(s) for s in POOLED], "smiles": POOLED}).write_parquet(root / "pooled.parquet")
    scratch, out = root / "scratch", root / "store"
    isomers.build_map(root / "db.parquet", scratch, workers=2)
    isomers.build_index(root / "db.parquet", scratch)
    isomers.build_keys(root / "db.parquet", scratch, workers=2)
    isomers.build_store(root / "db.parquet", scratch, out)
    isomers.build_anchors(out, root / "corpus.parquet", workers=1, neighbours=8)
    # The masks give listed structures skeletons by id in the drawn-graph store and key them through the key store:
    # private ones (this module-scoped fixture is set up before the per-test `_private_caches`).
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(structure_graph, "CACHE", root / "cache")
        mp.setattr(chem, "CACHE", root / "cache")
        isomers.build_masks(out, splits, root / "corpus.parquet",
                            [root / "shortlist.parquet", root / "hard.parquet", root / "pooled.parquet"], workers=1, neighbours=2)
    return root, db


@pytest.fixture(scope="module")
def store(built):
    return IsomerStore.open(built[0] / "store", unmasked=True)


@pytest.fixture(scope="module")
def masked(built):
    root, _ = built
    return IsomerStore.open(root / "store", root / "splits", root / "corpus.parquet")


def rows_of(store: IsomerStore, *smiles: str) -> np.ndarray:
    """The store rows holding exactly these SMILES."""
    stored = store.smiles(np.arange(len(store)))
    return np.array([stored.index(s) for s in smiles])


def test_describe_filters_and_formulas():
    d = describe([*DROPPED, "[NH3+]CC(=O)[O-]", "C[CH2]", "C[C@H](N)C(=O)O", "OP(=O)(O)OCC(Br)Cl"])
    assert [isomers.REASONS[s] for s in d["status"][:len(DROPPED)]] == list(DROPPED.values())
    assert not d["fp"][:len(DROPPED)].any() and not d["formula"][:len(DROPPED)].any()
    assert (d["status"][len(DROPPED):] == isomers.KEPT).all()  # a zwitterion has no net charge; a radical is kept
    zwitterion, radical, alanine, halide = d["formula"][len(DROPPED):]
    counts = lambda v: {e: int(v[i]) for e, i in ELEMENT_INDEX.items() if v[i]}  # noqa: E731
    assert counts(zwitterion) == {"C": 2, "H": 5, "N": 1, "O": 2}  # hydrogens as the charged atoms carry them
    assert counts(radical) == {"C": 2, "H": 5}
    assert counts(alanine) == {"C": 3, "H": 7, "N": 1, "O": 2}
    assert counts(halide) == {"C": 2, "H": 5, "Br": 1, "Cl": 1, "O": 4, "P": 1}
    assert d["radical"][len(DROPPED):].tolist() == [False, True, False, False]
    assert d["atoms"][len(DROPPED):].tolist() == [5, 2, 6, 9]


def test_describe_fingerprint_and_skeleton():
    smiles = ["CC(C)=O", "CC(O)=C", "C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O", "CCC=O", "C[NH+](C)C", "CN(C)C"]
    d = describe(smiles)
    kept = d["status"] == isomers.KEPT
    assert np.array_equal(d["fp"][kept], morgan_fingerprints(smiles)[kept])  # the repository's Tanimoto fingerprint
    skel = np.array([skeleton_digest(s) for s in smiles], np.uint64)  # the definition reach's products carry
    assert np.array_equal(skel[kept], d["skel"][kept])
    assert skel[0] == skel[1] and skel[2] == skel[3] and skel[0] != skel[4]  # tautomers and stereoisomers share it
    assert skel[5] == skel[6] and not kept[5]  # as do a cation and its neutral form, which the store drops
    assert skeleton_digest("C1CC") == 0
    # An isotope label is not in the metric key, so not in the skeleton: a labelled standard is its structure.
    plain, marked = ["CO", "CO", "CO", DECANOLS[10]], ["[13CH3]O", "[2H]OC", "[2H]C([2H])([2H])O", labelled(DECANOLS[10])]
    assert [skeleton_digest(s) for s in plain] == [skeleton_digest(s) for s in marked]
    assert [metric_key(s) for s in plain] == [metric_key(s) for s in marked]


def test_formula_groups(store, built):
    _, db = built
    assert len(store) == len(KEPT) and store.meta["dropped"] == {
        r: list(DROPPED.values()).count(r) for r in isomers.REASONS[1:]}
    assert (np.diff(store.group_mass) > 0).all()
    for smiles in KEPT:  # every structure is in the row range of the formula of its SMILES, and nowhere else
        group = store.group(formula(smiles))
        stored = store.smiles(np.arange(group.start, group.stop))
        assert smiles in stored and {formula(s) for s in stored} == {formula(smiles)}
        assert store.formula(group.index) == formula(smiles)
    assert store.group("C3H6O").stop - store.group("C3H6O").start == len(C3H6O) + len(ENOLS)
    assert store.group("C10H22O").reps == len(DECANOLS)
    assert store.group("OC3H6") == store.group("C3H6O") == store.group(store.group("C3H6O").index)
    with pytest.raises(KeyError):
        store.group("C3H6S")
    with pytest.raises(KeyError):
        store.group("C3H6Sn")
    rows = np.arange(len(store))
    assert np.array_equal(store.group_of(rows), np.repeat(np.arange(store.meta["groups"]), np.diff(store.group_off)))
    # The rows are the database's: SMILES, key and position map back.
    assert store.smiles(rows) == db["smiles"].gather(store.db_row).to_list()
    assert store.ik14.astype(str).tolist() == db["ik14"].gather(store.db_row).to_list()
    assert np.array_equal(store.db_to_row[store.db_row], rows) and (store.db_to_row >= 0).sum() == len(store)
    assert np.array_equal(store.fp, morgan_fingerprints(store.smiles(rows)))
    assert np.array_equal(store.atoms, [Chem.MolFromSmiles(s).GetNumAtoms() for s in store.smiles(rows)])


def test_flags(store):
    flag = lambda s, bit: bool(store.flags[rows_of(store, s)[0]] & bit)  # noqa: E731
    assert flag("C1COC1", isomers.COCONUT) and flag("C1COC1", isomers.LOTUS) and not flag("C1COC1", isomers.PUBCHEM)
    assert flag("CCO", isomers.PUBCHEM) and flag("CCO", isomers.LITERATURE) and not flag("CCO", isomers.PATENT)
    assert flag("COC", isomers.PATENT) and flag("COC", isomers.DIFFERS) and not flag("CCO", isomers.DIFFERS)
    assert flag("C[CH2]", isomers.RADICAL) and not flag("CCO", isomers.RADICAL)
    assert np.isnan(store.np_likeness[rows_of(store, "CCO")[0]]) and store.np_likeness[rows_of(store, "C1COC1")[0]] == 1.5


def test_identities_follow_the_metric(store):
    rows = np.arange(len(store))
    keys = np.array([metric_key(s) for s in store.smiles(rows)])
    assert np.array_equal(store.metric_keys(rows).astype(str), keys)  # stored or computed, the metric's key
    for g in range(store.meta["groups"]):
        group = store.group(g)
        mine = rows[group.start:group.stop]
        assert len(np.unique(keys[mine])) == group.reps  # one representative per key of the formula
        assert (store.ident[mine[:group.reps]] == mine[:group.reps]).all()  # representatives first
        assert (store.ident[mine[group.reps:]] < group.start + group.reps).all()  # then their duplicates
        assert (keys[store.ident[mine]] == keys[mine]).all()
    for enol, keto in ENOLS.items():
        a, b = rows_of(store, enol, keto)
        assert store.ident[a] == store.ident[b]
    a, b = rows_of(store, "NCC(=O)O", "[NH3+]CC(=O)[O-]")
    assert store.ident[a] == store.ident[b]
    assert store.meta["identities"] == len(set(keys)) == len(KEPT) - 3
    # An identity is in a source if any of its records is: acetone's enol is the COCONUT record.
    representative = store.ident[rows_of(store, "CC(C)=O")[0]]
    assert store.flags[representative] & isomers.COCONUT and store.flags[representative] & isomers.LITERATURE
    assert not store.flags[rows_of(store, "C=CCO")[0]] & isomers.COCONUT
    # Keys are stored only where two rows share formula and skeleton.
    shared = set(rows_of(store, *ENOLS, *ENOLS.values(), "NCC(=O)O", "[NH3+]CC(=O)[O-]").tolist())
    assert shared <= set(store.key_rows.tolist()) and store.meta["keyed_rows"] == len(store.key_rows) < len(store)


def test_matches_are_exact(store):
    smiles = ["CC(O)=C", "CCC=O", "C[NH+](C)C", ABSENT, "C1CC", "[NH3+]CC(=O)[O-]", "C=CC[OH]"]
    own = store.rows_of(smiles)
    assert own[0] == store.ident[rows_of(store, "CC(C)=O")[0]] and own[1] == store.ident[rows_of(store, "CC=CO")[0]]
    assert own[2:5].tolist() == [-1, -1, -1]  # a cation has no row of its own formula; an absent and a bad one
    assert own[5] == store.ident[rows_of(store, "NCC(=O)O")[0]] and own[6] == rows_of(store, "C=CCO")[0]
    i, rows = store.matches(smiles, any_formula=True)
    assert dict(zip(i.tolist(), rows.tolist(), strict=True)) == {
        **{j: int(own[j]) for j in (0, 1, 5, 6)}, 2: int(rows_of(store, "CN(C)C")[0])}


def test_draw_returns_other_identities_of_the_formula(store):
    rng = np.random.default_rng(0)
    group = store.group("C3H6O")
    for anchor in range(group.start, group.stop):
        rows = store.draw(anchor, 20, 0.5, rng)
        assert len(rows) == len(set(rows.tolist())) == group.reps - 1  # all of a small group, once each
        assert ((rows >= group.start) & (rows < group.start + group.reps)).all()
        assert store.ident[anchor] not in rows and (store.ident[rows] == rows).all()
    assert len(store.draw(rows_of(store, "CN(C)C")[0], 4, 0.5, rng)) == 0  # no isomer in the database
    # A structure that is not a row: by fingerprint, with its formula and (if any) its own identity's row.
    d = describe(["CC(O)=C", ABSENT, "CCS"])
    own = store.rows_of(["CC(O)=C"])[0]
    rows = store.draw(d["fp"][0], 20, 1.0, rng, formula="C3H6O", own=own)
    assert len(rows) == group.reps - 1 and own not in rows
    assert len(store.draw(d["fp"][1], 50, 0.0, rng, formula=d["formula"][1])) == len(DECANOLS)
    assert len(store.draw(d["fp"][2], 4, 0.5, rng, formula="C2H6S")) == 0
    with pytest.raises(ValueError, match="formula"):
        store.draw(d["fp"][0], 4, 0.5, rng)


def test_hard_draws_are_the_nearest(store):
    rng = np.random.default_rng(1)
    group = store.group("C10H22O")
    members = np.arange(group.start, group.stop)
    sims = tanimoto(np.array(store.fp[members]), np.array(store.fp[members]))
    for anchor in members[:10]:
        others = members[members != anchor]
        ranked = sims[anchor - group.start][others - group.start]
        rows = store.draw(anchor, 6, 1.0, rng, pool=6)  # pool = k: exactly the six nearest
        assert np.isclose(np.sort(ranked)[::-1][:6], np.sort(sims[anchor - group.start][rows - group.start])[::-1]).all()
        rows = store.draw(anchor, 8, 0.5, rng)  # four of the sixteen nearest first, then uniform ones
        assert len(set(rows.tolist())) == 8
        assert (sims[anchor - group.start][rows[:4] - group.start] >= np.sort(ranked)[::-1][15] - 1e-9).all()
        knn, sim = store.nearest(store.fp[[anchor]], [group.index], [anchor], 5)
        assert np.isclose(sim[0], np.sort(ranked)[::-1][:5]).all() and (np.diff(sim[0]) <= 0).all()
        assert np.isclose(store.tanimoto(store.fp[[anchor]], knn)[0], sim[0]).all()
    # A bounded scan reads a random run of the group: valid rows, and over many draws every row is reachable.
    seen = set()
    for _ in range(200):
        rows = store.draw(int(members[0]), 4, 1.0, rng, scan=8)
        assert len(set(rows.tolist())) == 4 and members[0] not in rows
        seen |= set(rows.tolist())
    assert len(seen) > len(members) // 2


def test_uniform_draws_are_uniform(store):
    rng = np.random.default_rng(2)
    group = store.group("C10H22O")
    anchors = np.full(40_000, group.start)
    for k in (1, 3, 30):  # rejection sampling (k = 1, 3) and the shuffle of a short range (k = 30)
        rows = store.draw_batch(anchors[:40_000 // k], k, 0.0, rng)
        counts = np.bincount(rows.ravel() - group.start, minlength=group.reps)
        assert counts[0] == 0 and (rows >= 0).all()
        expected = rows.size / (group.reps - 1)
        assert np.abs(counts[1:] - expected).max() < 6 * np.sqrt(expected)
        assert all(len(set(r)) == k for r in rows[:500].tolist())


def test_draw_batch_matches_draw(store):
    rng = np.random.default_rng(3)
    anchors = np.concatenate([rows_of(store, "CC(C)=O", "CN(C)C", "CCO"), [store.group("C10H22O").start]])
    rows = store.draw_batch(anchors, 5, 0.4, rng)
    assert rows.shape == (4, 5) and (rows[1] == -1).all() and rows[2].tolist().count(-1) == 4
    for anchor, row in zip(anchors, rows, strict=True):
        drawn = row[row >= 0]
        assert (store.group_of(drawn) == store.group_of(anchor)).all() and store.ident[anchor] not in drawn
    d = describe([CORPUS[6], "CCS"])
    rows = store.draw_batch(d["fp"], 5, 0.4, rng, groups=[store.group("C10H22O").index, -1])
    assert (store.group_of(rows[0]) == store.group("C10H22O").index).all() and (rows[1] == -1).all()


def test_draw_multi_spans_the_mass_window(store):
    rng = np.random.default_rng(4)
    anchor = int(rows_of(store, "C=CCO")[0])
    mine, glyoxal = store.group("C3H6O"), store.group("C2H2O2")  # 58.042 and 58.005: 630 ppm apart
    rows = store.draw_multi(anchor, 8, 0.5, rng, ppm=10.0)
    assert len(rows) == mine.reps - 1 and (store.group_of(rows) == mine.index).all()  # nothing else in 10 ppm
    rows = store.draw_multi(anchor, 6, 0.5, rng, ppm=1000.0, same_frac=0.5)
    assert rows[0] == glyoxal.start and (store.group_of(rows[1:]) == mine.index).all()  # the window's one other row
    assert len(set(rows.tolist())) == 6 and store.ident[anchor] not in rows
    assert store.window(float(store.group_mass[mine.index]), 1000.0) == (glyoxal.index, mine.index + 1)
    # The anchor's formula fills what the window lacks, and other formulas come in proportion to their rows.
    decanol = store.group("C10H22O")
    rows = np.concatenate([store.draw_multi(decanol.start, 10, 0.0, rng, ppm=1e6, same_frac=0.6) for _ in range(300)])
    other = store.group_of(rows) != decanol.index
    assert np.isclose(other.mean(), 0.4) and len(np.unique(rows[other])) == store.group_rep.sum() - decanol.reps


def test_random_weights_strata_and_formulas(store):
    rng = np.random.default_rng(5)
    rows = store.random(60_000, rng)
    assert (store.ident[rows] == rows).all() and not (store.flags[rows] & isomers.RADICAL).any()
    stratum = isomers.stratum_of(store.flags[rows])
    assert np.abs(np.bincount(stratum, minlength=3) / len(rows) - isomers.SHARES).max() < 0.01
    drawable = np.flatnonzero((store.ident == np.arange(len(store))) & ~(store.flags & isomers.RADICAL).astype(bool))
    assert set(rows.tolist()) == set(drawable.tolist())
    for s, name in enumerate(isomers.STRATA):
        only = store.random(30_000, rng, shares=tuple(float(i == s) for i in range(3)))
        members = drawable[isomers.stratum_of(store.flags[drawable]) == s]
        assert set(only.tolist()) == set(members.tolist()), name
        # A formula's chance is its member count to the power alpha; a member's is uniform within it.
        sizes = np.bincount(store.group_of(members), minlength=store.meta["groups"]).astype(float)
        for alpha in (0.0, 0.5, 1.0):
            only = store.random(30_000, rng, shares=tuple(float(i == s) for i in range(3)), alpha=alpha)
            weight = np.where(sizes > 0, sizes ** alpha, 0.0)
            share = np.bincount(store.group_of(only), minlength=len(sizes)) / len(only)
            assert np.abs(share - weight / weight.sum()).max() < 0.015, (name, alpha)
        counts = np.bincount(only, minlength=len(store))[members]  # alpha 1: uniform over the stratum
        assert np.abs(counts - len(only) / len(members)).max() < 6 * np.sqrt(len(only) / len(members))


def test_anchors(store):
    a = store.anchors
    decanol = store.group("C10H22O")
    assert a.group.tolist() == [store.group("C3H6O").index] * 2 + [store.group("C2H6O").index, decanol.index, -1,
                                                                  decanol.index, decanol.index, -1,
                                                                  store.group("C3H6O").index, -1]
    assert [isomers.REASONS[s] for s in a.status[[4, 7, 9]]] == ["charged", "charged", "isotope"]
    assert a.own[[0, 2, 6]].tolist() == [store.ident[rows_of(store, "CC(C)=O")[0]], rows_of(store, "CCO")[0], -1]
    assert a.isomers.tolist() == [6, 6, 1, len(DECANOLS) - 1, 0, len(DECANOLS) - 1, len(DECANOLS), 0, 6, 0]
    assert a.knn.shape == (len(CORPUS), 8) and (a.knn[2] >= 0).sum() == 1 and (a.knn[4] == -1).all()
    members = np.arange(decanol.start, decanol.stop)
    sims = tanimoto(a.fp[[6]], np.array(store.fp[members]))[0]  # a structure the database does not hold
    assert np.isclose(a.sim[6], np.sort(sims)[::-1][:8]).all() and np.isclose(sims[a.knn[6] - decanol.start], a.sim[6]).all()
    rng = np.random.default_rng(6)
    rows = a.draw(np.array([0, 2, 4, 6]), 8, 0.5, rng, pool=4)
    assert (rows[0] >= 0).sum() == 6 and a.own[0] not in rows[0] and (rows[2] == -1).all()
    assert rows[1].tolist() == [int(rows_of(store, "COC")[0])] + [-1] * 7
    assert set(rows[3, :4].tolist()) == set(a.knn[6, :4].tolist()) and len(set(rows[3].tolist())) == 8


def test_masks(masked, store):
    blocked = lambda *s: masked.blocked[rows_of(masked, *s)].tolist()  # noqa: E731
    # Truths, a tautomer, the neutral form of a cation, the unlabelled form of a labelled standard; a C1 truth.
    refused = rows_of(masked, "CCC=O", "CC=CO", DECANOLS[3], "CN(C)C", DECANOLS[10])
    held = np.concatenate([refused, rows_of(masked, "CCO")])
    assert np.array_equal(np.flatnonzero(masked.held_out), np.sort(held))
    assert np.array_equal(np.flatnonzero(masked.refused), np.sort(refused))
    # Their lists: the shortlist (a cation in it is its database structure, with its tautomer), the decoys a
    # held-out structure owns, the pooled decoys of a held-out formula.
    listed = rows_of(masked, "C1COC1", "COC=C", "NCC(=O)O", "[NH3+]CC(=O)[O-]", DECANOLS[4], DECANOLS[5], "OC1CC1", DECANOLS[31])
    assert blocked("C1COC1", "COC=C", "NCC(=O)O", DECANOLS[4], DECANOLS[5], "OC1CC1", DECANOLS[31]) == [True] * 7
    assert blocked("OCC=O") == [False]  # a pooled decoy of no held-out formula
    # The two nearest isomers of each held-out structure and of each identity it is in the database (all there
    # is to go by for the labelled one, and the other tautomer's neighbours where that is the representative).
    mine = np.unique(store.ident[held])
    near = np.concatenate([store.anchors.knn[[1, 2, 3], :2].ravel(),
                           store.nearest(store.fp[mine], store.group_of(mine), mine, 2)[0].ravel()])
    standard = rows_of(masked, DECANOLS[10])
    assert (store.anchors.knn[9] == -1).all()
    assert masked.competitor[store.nearest(store.fp[standard], store.group_of(standard), standard, 2)[0]].all()
    # A listed structure blocks the rows of its skeleton: its identity's and its skeleton's other rows.
    competitors = store.identity_mask(near[near >= 0]) | np.isin(store.skel, store.skel[listed])
    assert store.identity_mask(listed)[competitors | masked.held_out].sum() == store.identity_mask(listed).sum()
    assert np.array_equal(masked.competitor, competitors & ~masked.held_out)  # and nothing else
    # By skeleton, for a rival of no database row: the blocked rows', the held-out structures', the listed ones'.
    skels = masked.blocked_skeletons()
    assert np.array_equal(skels, np.unique(skels)) and 0 not in skels
    assert np.isin(masked.skel[masked.blocked], skels).all()
    assert np.isin(skeletons(["CCC=O", "C1COC1", "[NH3+]CC(=O)[O-]", "CC=CO"], 1), skels).all()
    assert not np.isin(skeletons(["OCC=O"], 1), skels).any()
    assert not blocked(DECANOLS[30])[0] or rows_of(masked, DECANOLS[30])[0] in near  # a training structure's decoy
    assert np.array_equal(masked.blocked, masked.held_out | masked.competitor)
    assert masked.held_mols.tolist() == EXCLUDED and not store.blocked.size and not store.refused.size
    assert masked.anchors.trainable.tolist() == [m not in EXCLUDED for m in range(len(CORPUS))]


def test_held_out_keys_are_never_drawn(masked, built):
    """No training role: not a negative of any list, not a structure-only draw, and (kept from training) not an
    anchor."""
    root, _ = built
    held = {metric_key(CORPUS[m]) for m in {*EXCLUDED, *QUERIES}}
    competitors = {metric_key(s) for rows in (*SHORTLIST.values(), HARD[3], POOLED[:2]) for s in rows}
    a, drawn = masked.anchors, []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        anchors = np.flatnonzero(~masked.refused)  # C1 structures and competitors among them
        for hard_frac in (0.0, 0.5, 1.0):
            drawn.append(masked.draw_batch(anchors, 6, hard_frac, rng).ravel())
            drawn.append(a.draw(np.array([0, 2, 5, 6, 8]), 6, hard_frac, rng).ravel())
            drawn.append(masked.draw_batch(a.fp[[0, 2, 5, 6]], 6, hard_frac, rng, groups=a.group[[0, 2, 5, 6]],
                                           own=a.own[[0, 2, 5, 6]], scan=8).ravel())
            drawn += [masked.draw(int(r), 6, hard_frac, rng) for r in anchors[::3]]
            drawn += [masked.draw_multi(int(r), 6, hard_frac, rng, ppm=1e6, same_frac=0.5) for r in anchors[::3]]
        drawn.append(masked.random(2_000, rng))
    drawn = np.unique(np.concatenate(drawn))
    drawn = drawn[drawn >= 0]
    assert len(drawn) > 20 and not masked.blocked[drawn].any()
    keys = {metric_key(s) for s in masked.smiles(drawn)}
    assert not keys & held and not keys & competitors
    # One anchor rule everywhere: a structure kept from training is refused, by row, by fingerprint with its
    # row, by mol id. A C1 structure and a competitor train, against lists without any blocked row.
    for row in np.flatnonzero(masked.refused).tolist():
        with pytest.raises(ValueError, match="held-out"):
            masked.draw(row, 4, 0.5, np.random.default_rng(0))
        with pytest.raises(ValueError, match="held-out"):
            masked.draw_multi(row, 4, 0.5, np.random.default_rng(0))
        with pytest.raises(ValueError, match="held-out"):
            masked.draw(np.array(masked.fp[row]), 4, 0.5, np.random.default_rng(0), formula=int(masked.group_of(row)), own=row)
        with pytest.raises(ValueError, match="held-out"):
            masked.draw_batch(masked.fp[[row]], 4, 0.5, np.random.default_rng(0), groups=[0], own=[row])
    with pytest.raises(ValueError, match="held-out"):
        masked.draw_batch(np.flatnonzero(masked.refused), 4, 0.5, np.random.default_rng(0))
    for mol in EXCLUDED:
        with pytest.raises(ValueError, match="held-out"):
            a.draw(np.array([0, mol]), 4, 0.5, np.random.default_rng(0))
    assert (a.draw(np.array([2]), 4, 0.5, np.random.default_rng(0)) == -1).all()  # ethanol's one isomer is listed
    competitor = int(rows_of(masked, "C1COC1")[0])
    rows = masked.draw(competitor, 6, 0.5, np.random.default_rng(0))
    assert len(rows) and not masked.blocked[rows].any()
    # Only an explicitly unmasked store serves them: an evaluation ranks a held-out truth against its isomers.
    with pytest.raises(ValueError, match="unmasked"):
        IsomerStore.open(root / "store")
    plain = IsomerStore.open(root / "store", unmasked=True)
    assert plain.blocked.size == 0 and len(plain.draw(int(np.flatnonzero(masked.refused)[0]), 4, 0.5, rng)) > 0


def test_sampling_leaves_a_range_out_by_index(store):
    """`draw_multi` draws a window less the anchor's formula: by index, so a formula that is nearly all of its
    window costs no rejected draws and leaves no slot unfilled."""
    n, skip_lo, skip = 1_000, 400, 1_000_000
    ident = np.arange(n + skip)
    none = np.zeros(0, bool)
    out = np.full(64, -1, np.int64)
    counts = np.zeros(n + skip, np.int64)
    state = np.array([7], np.uint64)
    for _ in range(2_000):
        assert isomers._fill(ident, none, -1, 0, n, skip_lo, skip, state, out, 0) == 64 and len(set(out.tolist())) == 64
        counts[out] += 1
    assert not counts[skip_lo:skip_lo + skip].any()
    kept = np.concatenate([counts[:skip_lo], counts[skip_lo + skip:]])
    assert np.abs(kept - 128).max() < 6 * np.sqrt(128)  # uniform over the rows on both sides
    # The nearest of a subsample: evenly spaced rows of the range, none of the skipped ones, never past its end.
    fp = np.zeros((n + skip, isomers.WORDS), np.uint64)
    fp[:, 0] = 1
    rows, sims = np.empty(n, np.int64), np.empty(n)
    for seed in range(50):
        found = isomers._nearest(fp, ident, none, fp[0], -1, 0, n, skip_lo, skip, 100, False, np.array([seed], np.uint64), rows, sims)
        got = np.sort(rows[:found])
        assert found == 100 and got[-1] < n + skip and not ((got >= skip_lo) & (got < skip_lo + skip)).any()
        assert (np.diff(np.where(got >= skip_lo, got - skip, got)) == 10).all()
    assert [IsomerStore._share(k, f) for k, f in ((5, 0.5), (1, 0.5), (3, 0.5), (8, 0.25), (4, 0.0), (4, 1.0))] == [3, 1, 2, 2, 0, 4]


def test_masks_are_bound_to_the_split(masked, built):
    root, _ = built
    manifest = json.loads(masked.exclusions.read_text())
    binding = split_binding(root / "splits", masked.exclusions, structures=root / "corpus.parquet")
    assert {k: binding[k] for k in ("splits", "held_out", "queries")} == manifest["splits"] and binding["negatives"]
    moved = root / "other" / "splits"
    moved.mkdir(parents=True)
    for file in (root / "splits").iterdir():
        (moved / file.name).write_bytes(file.read_bytes())
    IsomerStore.open(root / "store", moved, root / "corpus.parquet")  # the same contents under another path
    np.save(moved / "train_excluded_mols.npy", np.array([1, 3]))
    with pytest.raises(ValueError, match="rebuild the masks"):
        IsomerStore.open(root / "store", moved, root / "corpus.parquet")


def test_build_resumes_and_is_deterministic(built, tmp_path):
    root, _ = built
    scratch, out = root / "scratch", tmp_path / "store"
    before = {p.name: p.stat().st_mtime_ns for p in (scratch / "map").iterdir()}
    part = sorted((scratch / "map").iterdir())[1]
    kept = isomers._load(part)
    part.rename(tmp_path / "killed")  # as if the run had died before this part
    isomers.build_map(root / "db.parquet", scratch, workers=1)
    after = {p.name: p.stat().st_mtime_ns for p in (scratch / "map").iterdir()}
    assert {n for n in before if before[n] != after[n]} == {part.name}  # only the missing part is redone
    assert all(np.array_equal(a, kept[name]) for name, a in isomers._load(part).items())
    isomers.build_store(root / "db.parquet", scratch, out)
    first = IsomerStore.open(root / "store", unmasked=True)

    def same_as_first() -> bool:
        again = IsomerStore.open(out, unmasked=True)
        return again.meta == first.meta | {"database": again.meta["database"]} and all(
            np.array_equal(getattr(first, file.stem), getattr(again, file.stem), equal_nan=file.stem == "np_likeness")
            for file in sorted((root / "store").glob("*.npy")))

    assert same_as_first() and not (scratch / "write/done.json").exists()
    # A killed write resumes at its part: the parts recorded as placed are not placed again.
    files = [out / f"{name}.npy" for name in ("fp", "ik14", "smiles_heap")]
    whole = [f.read_bytes() for f in files]
    target = {"build": first.meta["build"], "out": str(out.resolve()), "heap": len(first.smiles_heap)}
    parts = len(list((scratch / "map").glob("[0-9]*")))
    marked = np.load(files[0], mmap_mode="r+")
    marked[first.db_to_row[0]] = 7  # database row 0 is of part 0
    marked.flush()
    del marked
    (scratch / "write/done.json").write_text(json.dumps({"target": target, "done": [0]}))
    isomers.build_store(root / "db.parquet", scratch, out)
    assert (np.load(files[0])[first.db_to_row[0]] == 7).all()  # part 0 was taken as done
    # Progress of another build (other rows or order) or of another store is not resumed: every part is placed.
    for other in (target | {"build": "0" * 64}, target | {"out": str(root / "store")}):
        (scratch / "write/done.json").write_text(json.dumps({"target": other, "done": list(range(parts))}))
        files[0].write_bytes(whole[0][:-8] + bytes(8))
        (out / "masks/stale").mkdir(parents=True)
        (out / "anchors").mkdir(exist_ok=True)
        isomers.build_store(root / "db.parquet", scratch, out)
        assert [f.read_bytes() for f in files] == whole and same_as_first()
        assert not (out / "masks").exists() and not (out / "anchors").exists()  # they indexed the old rows
    # Anchors and masks are bound to the build whose rows they index.
    for name in ("anchors", "masks"):
        shutil.copytree(root / "store" / name, out / name)
    args = (out, root / "splits", root / "corpus.parquet")
    assert np.array_equal(IsomerStore.open(*args).anchors.knn, first.anchors.knn)
    for manifest in (out / "anchors/manifest.json", out / "masks/splits/manifest.json"):
        text = manifest.read_text()
        manifest.write_text(text.replace(first.meta["build"], "0" * 64))
        with pytest.raises(ValueError, match="another build"):
            _ = IsomerStore.open(*args).anchors
        manifest.write_text(text)
    # A store, or masks, holding skeletons of another definition do not open: they compare with nothing else.
    for path in (out / "meta.json", out / "masks/splits/manifest.json"):
        text = path.read_text()
        path.write_text(text.replace(f'"skeleton": "{SKELETON}"', '"skeleton": "elementgraph"'))
        with pytest.raises(ValueError, match="rebuild it"):
            IsomerStore.open(*args)
        path.write_text(text)
    np.save(out / "masks/splits/refused.npy", np.zeros(3, bool))
    with pytest.raises(ValueError, match="not a mask over this store"):
        IsomerStore.open(*args)
    # The map parts are bound to the database file they describe.
    manifest = scratch / "map/manifest.json"
    text = manifest.read_text()
    manifest.write_text(text.replace(f'"describe": {isomers.DESCRIBE}', f'"describe": {isomers.DESCRIBE - 1}'))
    with pytest.raises(ValueError, match="another database or by another"):
        isomers.build_index(root / "db.parquet", scratch)
    manifest.write_text(text)
    # The index is bound to the map parts it was made from: its skeletons are their `describe`'s.
    made = scratch / "index/manifest.json"
    index_text = made.read_text()
    made.write_text(index_text.replace(f'"describe": {isomers.DESCRIBE}', f'"describe": {isomers.DESCRIBE - 1}'))
    with pytest.raises(ValueError, match="rerun the index stage"):
        isomers.build_store(root / "db.parquet", scratch, out)
    made.write_text(index_text)
    (out / "meta.json").unlink()  # an unfinished store does not open
    with pytest.raises(FileNotFoundError):
        IsomerStore.open(out, unmasked=True)


def test_stats_and_bench(built, tmp_path, monkeypatch):
    root, _ = built
    decoys = [{"mol_id": m, "formula": formula(s), "smiles": s, "tanimoto": 0.5} for m in (0, 5, 6, 8)
              for s in (DECANOLS[7], "C=CCO")]
    pl.DataFrame(decoys, schema_overrides={"mol_id": pl.UInt32}).write_parquet(tmp_path / "hard.parquet")
    pl.DataFrame(decoys, schema_overrides={"mol_id": pl.UInt32}).drop("tanimoto").write_parquet(tmp_path / "mined.parquet")
    pl.DataFrame(decoys).select("formula", "smiles").unique().write_parquet(tmp_path / "decoys.parquet")
    args = (root / "store", tmp_path, root / "splits", root / "corpus.parquet")
    isomers.build_stats(*args, root / "shortlist.parquet", tmp_path, workers=1)
    report = json.loads((tmp_path / "stats.json").read_text())
    assert report["store"]["rows"] == len(KEPT) and report["store"]["duplicate_rows"] == pytest.approx(3 / len(KEPT))
    assert report["corpus"]["all"]["isomers"][">=1"] == 7 / 10 and report["corpus"]["all"]["isomers"][">=8"] == 3 / 10
    assert report["corpus"]["trainable"]["structures"] == 6 and report["corpus"]["status"]["charged"] == 2
    assert report["corpus"]["status"]["isotope"] == 1
    assert report["queries"]["all"]["in_database"] == 2 / 3 and report["served"]["truth_present"] == 2
    assert report["decoy_tables"]["hard"]["same_formula"] == 0.5 and report["decoy_tables"]["hard"]["stored_column"]["mean"] == 0.5
    assert report["masks"]["drawn_blocked"] == 0 == report["masks"]["drawn_keys_held_out"] < report["masks"]["drawn_rows"]
    isomers.bench(*args, seconds=0.02)
    rates = json.loads((tmp_path / "bench.json").read_text())
    assert rates["masked"] and all(v["per_s"] > 0 for v in rates.values() if isinstance(v, dict) and "per_s" in v)


def test_a_database_key_is_read_as_its_identitys_row(store):
    rows = np.arange(len(store))
    keys = store.ik14.astype(str).tolist()
    formulas = [store.formula(g) for g in store.group_of(rows)]
    assert np.array_equal(store.rows_by_key(keys, formulas), store.ident)  # a duplicate as its representative
    other = formulas[-1:] + formulas[:-1]
    moved = np.array(other) != np.array(formulas)
    assert moved.any() and (store.rows_by_key(keys, other)[moved] == -1).all()  # a key under another formula
    assert store.rows_by_key(["AAAAAAAAAAAAAA", "", keys[0]], [formulas[0], formulas[0], "Xx2"]).tolist() == [-1, -1, -1]
    # Without a formula: every identity holding the key, a duplicate's key read as its representative.
    dup = int(np.flatnonzero(store.ident != rows)[0])
    assert store.idents_by_key([keys[dup], "AAAAAAAAAAAAAA", ""]).tolist() == [int(store.ident[dup])]
    assert np.array_equal(store.idents_by_key(keys), np.unique(store.ident))
    assert len(store.idents_by_key([])) == 0
