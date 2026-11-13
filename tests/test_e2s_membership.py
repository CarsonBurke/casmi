import json
import shutil
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from rdkit import Chem

from casmi.chem import ELECTRON, MONOISOTOPIC, metric_key
from casmi.data.domains import DOMAINS
from casmi.e2s import graphs, membership
from casmi.e2s.membership import (
    ROOT,
    FragmentTable,
    Ion,
    MembershipStore,
    alternatives,
    build,
    fragment_rows,
    graph_mol,
    item_fields,
    match,
    membership_targets,
    training_mask,
)
from casmi.forward.data import MATCH_ABS, MATCH_PPM
from casmi.molstore import process_smiles
from casmi.spectra import LIBS, SpectrumStore, build_spectrum_store

H, C, OX = (MONOISOTOPIC[e] for e in "HCO")
# Ethanol CCO as [M+H]+, atoms (C0, C1, O). Ion masses by hand, from the elements:
PROTONATED = 2 * C + 7 * H + OX - ELECTRON       # 47.0491  C2H7O+: the whole molecule
ETHYL = 2 * C + 5 * H - ELECTRON                # 29.0386  C2H5+: {C0, C1} less a hydrogen, or the molecule less water
HYDROXYMETHYL = C + 3 * H + OX - ELECTRON        # 31.0178  CH3O+: {C1, O} less a hydrogen
ETHANOL_PEAKS = np.array([PROTONATED, ETHYL, HYDROXYMETHYL, 40.0])
CAFFEINE = "Cn1cnc2c1c(=O)n(C)c(=O)n2C"


def test_hand_checked_ethanol():
    assert np.allclose(ETHANOL_PEAKS[:3], [47.0491, 29.0386, 31.0178], atol=1e-4)
    targets, explained = membership_targets(ETHANOL_PEAKS, PROTONATED, "[M+H]+", "CCO")
    assert explained.tolist() == [True, True, True, False]
    assert targets.tolist() == [[1, 1, 1], [1, 1, .5], [0, 1, 1], [0, 0, 0]]  # the unexplained peak is masked
    alts = alternatives(ETHANOL_PEAKS, PROTONATED, "[M+H]+", "CCO")
    assert alts.peak.tolist() == [0, 1, 2] and alts.matches.tolist() == [1, 2, 1] and alts.off.tolist() == [0, 1, 3, 4]
    # The ethyl peak's alternatives, best first: the intact molecule less water (no cut), then the C-O cut less H.
    assert alts.atoms().astype(int).tolist() == [[1, 1, 1], [1, 1, 1], [1, 1, 0], [0, 1, 1]]
    assert alts.cuts.tolist() == [0, 0, 1, 1]
    shift, loss, carrier = item_fields(alts.item)
    assert shift.tolist() == [0, 0, -1, -1] and loss.tolist() == [0, 1, 0, 0] and carrier.tolist() == [0, 0, 0, 0]
    assert alts.penalty().tolist() == [0, 1, 2, 2] and np.abs(alts.error).max() < .05
    # Weights over the alternatives move the soft target: all weight on the cut fragment drops the oxygen.
    assert alts.soft(np.array([1.0, 0.0, 1.0, 1.0]))[1].tolist() == [1, 1, 0]


def test_tolerance_precursor_cap_and_polarity():
    tol = max(MATCH_PPM * 1e-6 * ETHYL, MATCH_ABS)
    inside, outside = (membership_targets(np.array([ETHYL + d]), PROTONATED, "[M+H]+", "CCO")[1][0]
                       for d in (.9 * tol, 1.1 * tol))
    assert inside and not outside
    assert not membership_targets(np.array([ETHYL + .9 * tol]), PROTONATED, "[M+H]+", "CCO", tol_abs=.001)[1][0]
    # A fragment ion is not heavier than its precursor: the +H2 item of the molecule is refused.
    assert not membership_targets(np.array([PROTONATED + 2 * H]), PROTONATED, "[M+H]+", "CCO")[1][0]
    # Negative mode: ethoxide C2H5O- is the molecule less a proton. The ethyl cation's mass is two electrons
    # (1.1 mDa) from the ethyl anion's: inside the 3 mDa floor, outside a 0.5 mDa one.
    ethoxide = 2 * C + 5 * H + OX + ELECTRON
    targets, explained = membership_targets(np.array([ETHYL, ethoxide]), ethoxide, "[M-H]-", "CCO", tol_abs=.0005)
    assert explained.tolist() == [False, True] and targets[1].tolist() == [1, 1, 1]
    alts = alternatives(np.array([ETHYL]), ethoxide, "[M-H]-", "CCO")
    assert np.allclose(alts.error, -2 * ELECTRON / MATCH_ABS, atol=1e-3)
    # The adduct's own carrier: sodiated ethanol is the molecule plus Na+, matched under the carrier item.
    sodiated = 2 * C + 6 * H + OX + MONOISOTOPIC["Na"] - ELECTRON
    alts = alternatives(np.array([sodiated]), sodiated, "[M+Na]+", "CCO")
    assert alts.matches.tolist() == [1] and item_fields(alts.item)[2].tolist() == [1]
    with pytest.raises(ValueError):
        alternatives(ETHANOL_PEAKS, PROTONATED, "[2M+H]+", "CCO")


def _spectrum(table: FragmentTable, ion: Ion, rng, n: int = 24) -> np.ndarray:
    """Peaks at the (de)protonated ions of random fragment formulas, with a few off-grid masses."""
    mass = rng.choice(table.mass, min(n, len(table.mass)), replace=False)
    return np.sort(np.r_[mass + ion.charge * (H - ELECTRON), rng.uniform(40, 150, 4)])


def test_permuting_atoms_permutes_columns():
    rng = np.random.default_rng(0)
    mol = graph_mol(CAFFEINE)
    n = mol.GetNumAtoms()
    ion = Ion.of("[M+H]+")
    mz = _spectrum(FragmentTable.of(mol), ion, rng)
    precursor = float(mz.max()) + 50
    targets, explained = membership_targets(mz, precursor, "[M+H]+", mol)
    assert explained.sum() >= 20 and 0 < targets[explained].mean() < 1
    perm = rng.permutation(n)  # new atom k is old atom perm[k]
    permuted, explained_p = membership_targets(mz, precursor, "[M+H]+", Chem.RenumberAtoms(mol, perm.tolist()))
    assert (explained_p == explained).all() and np.allclose(permuted, targets[:, perm])
    assert not np.allclose(permuted, targets)
    # The alternatives are the same atom sets, whatever the order.
    a, b = (alternatives(mz, precursor, "[M+H]+", m) for m in (mol, Chem.RenumberAtoms(mol, perm.tolist())))
    assert (a.matches == b.matches).all()
    for r in range(len(a.peak)):
        s = slice(a.off[r], a.off[r + 1])
        assert {x.tobytes() for x in a.atoms()[s][:, perm]} == {x.tobytes() for x in b.atoms()[s]}


def test_alternatives_are_connected_fragments_of_the_peak_mass_and_soft_is_their_view():
    rng = np.random.default_rng(1)
    mol = graph_mol(CAFFEINE)
    table, ion = FragmentTable.of(mol), Ion.of("[M+H]+")
    mz = _spectrum(table, ion, rng)
    alts, frag = match(mz, 400.0, ion, table)
    atoms = alts.atoms()
    row = np.repeat(np.arange(len(alts.peak)), np.diff(alts.off))
    shift, loss, carrier = item_fields(alts.item)
    heavy = np.array([MONOISOTOPIC[a.GetSymbol()] for a in mol.GetAtoms()])
    hs = np.array([a.GetTotalNumHs() for a in mol.GetAtoms()])
    water = 2 * H + OX
    for x in range(len(atoms)):  # the mass of the listed atoms and their hydrogens, shifted, is the peak's
        ion_mz = atoms[x] @ (heavy + hs * H) + (shift[x] + 1) * H - loss[x] * water - ELECTRON
        peak = mz[alts.peak[row[x]]]
        tol = max(MATCH_PPM * 1e-6 * peak, MATCH_ABS)
        assert abs(ion_mz - peak) <= tol and np.isclose((peak - ion_mz) / tol, alts.error[x], atol=1e-4)
        assert carrier[x] == 0
        piece = Chem.PathToSubmol(mol, [b.GetIdx() for b in mol.GetBonds()
                                        if atoms[x][b.GetBeginAtomIdx()] and atoms[x][b.GetEndAtomIdx()]])
        assert atoms[x].sum() == 1 or (piece.GetNumAtoms() == atoms[x].sum() and len(Chem.GetMolFrags(piece)) == 1)
    assert (np.diff(alts.off) == alts.matches).all()  # nothing capped here
    for r in range(len(alts.peak)):  # best first, and the soft target is the mean of the alternatives
        s = slice(alts.off[r], alts.off[r + 1])
        assert (np.diff(alts.penalty()[s]) >= 0).all() and len(set(frag[s].tolist())) == alts.matches[r]
        assert np.allclose(alts.soft()[r], atoms[s].mean(0))
    assert not alts.capped.any()


def _atom_sets(alts, perm=None):
    atoms = alts.atoms() if perm is None else alts.atoms()[:, perm]
    return [{x.tobytes() for x in atoms[alts.off[r] : alts.off[r + 1]]} for r in range(len(alts.peak))]


def test_capped_alternatives_do_not_depend_on_atom_or_bond_order():
    rng = np.random.default_rng(3)
    mol = graph_mol(CAFFEINE)
    ion = Ion.of("[M+H]+")
    mz = _spectrum(FragmentTable.of(mol), ion, rng)
    full = alternatives(mz, 400.0, "[M+H]+", mol)
    capped = alternatives(mz, 400.0, "[M+H]+", mol, max_alternatives=2)
    assert capped.capped.any() and not capped.capped.all() and (capped.matches == full.matches).all()
    kept = np.diff(capped.off)
    assert (kept >= np.minimum(2, capped.matches)).all() and (kept > 2).any()  # a class of equals is kept whole
    for r in range(len(capped.peak)):  # the best of the full list, cut between classes
        s, f = slice(capped.off[r], capped.off[r + 1]), slice(full.off[r], full.off[r] + kept[r])
        assert (capped.masks[s] == full.masks[f]).all()
        rest = full.penalty()[full.off[r] + kept[r] : full.off[r + 1]]
        assert not len(rest) or (rest[0], abs(full.error[full.off[r] + kept[r]])) > (
            capped.penalty()[s][-1], abs(capped.error[s][-1]))
    # Another order of the same molecule's atoms and bonds (a random SMILES of it): the same kept atom sets.
    for seed in range(5):
        other = Chem.MolFromSmiles(Chem.MolToSmiles(mol, doRandom=True, canonical=False, rootedAtAtom=seed))
        old_of_new = np.array(other.GetSubstructMatch(mol))  # other's index of mol's atom a
        again = alternatives(mz, 400.0, "[M+H]+", other, max_alternatives=2)
        assert (again.matches == capped.matches).all() and (np.diff(again.off) == kept).all()
        assert _atom_sets(again, old_of_new) == _atom_sets(capped)


def test_fragment_rows_join_another_table_by_mask():
    mol = graph_mol(CAFFEINE)
    table = FragmentTable.of(mol)
    alts, frag = match(_spectrum(table, Ion.of("[M+H]+"), np.random.default_rng(4)), 400.0, Ion.of("[M+H]+"), table)
    shuffle = np.random.default_rng(5).permutation(len(table.masks))
    rows = fragment_rows(alts, table.masks[shuffle, 0], table.masks[shuffle, 1])
    assert (shuffle[rows] == frag).all()
    assert (fragment_rows(alts, table.masks[:0, 0], table.masks[:0, 1]) == -1).all()


CORPUS_MOLSTORE = ROOT / "data/molstore/corpus"


@pytest.mark.skipif(not CORPUS_MOLSTORE.exists(), reason="needs the corpus molecule store")
def test_alternatives_join_the_on_disk_molstore_by_mask():
    from casmi.molstore import MolStore

    store = MolStore(CORPUS_MOLSTORE)
    smiles = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["smiles"])["smiles"]
    rng = np.random.default_rng(6)
    checked = 0
    for i in rng.choice(len(smiles), 40, replace=False).tolist():
        table = FragmentTable.of(graph_mol(smiles[i]))
        if table is None or store.status[i] != table.status:
            continue
        lo, hi, cuts, _, _ = store.fragments(i)
        alts, _ = match(_spectrum(table, Ion.of("[M+H]+"), rng), 2000.0, Ion.of("[M+H]+"), table)
        rows = fragment_rows(alts, lo, hi)
        assert (rows >= 0).all() and (cuts[rows] == alts.cuts).all()  # the same fragments, wherever they are stored
        checked += 1
    assert checked >= 30


@pytest.mark.parametrize("smiles", [CAFFEINE, "CC(=O)Oc1ccccc1C(=O)O", "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O"])
def test_fragment_table_of_the_stored_form_is_molstores(smiles):
    table, record = FragmentTable.of(graph_mol(smiles)), process_smiles(smiles)
    assert table.status == record.status
    assert (table.masks[:, 0] == record.frag_lo).all() and (table.masks[:, 1] == record.frag_hi).all()
    assert (table.cuts == record.frag_cuts).all() and np.allclose(table.mass, record.formula_mass)
    formula = np.empty(len(table.masks), np.int64)
    for u in range(len(table.mass)):
        formula[table.by_formula[table.formula_start[u] : table.formula_start[u + 1]]] = u
    assert (formula == record.frag_formula.ravel()).all()


def test_targets_index_the_drawn_graph():
    enol, keto = "CC(O)=CC(C)=O", "CC(=O)CC(C)=O"  # one key, two drawings: two graphs, each the string's
    table = FragmentTable.of(graph_mol(enol))
    t = graphs.tensors(enol)
    assert (table.element == t.element).all() and (table.hs == t.hs).all()
    other = FragmentTable.of(graph_mol(keto))
    assert (other.element == table.element).all() and (other.hs != table.hs).any()
    assert graph_mol("C" * 200) is None and graph_mol("not a smiles") is None


SMILES = ["CCO", CAFFEINE, "CC(O)=CC(C)=O", "CC(=O)CC(C)=O", "[Fe]", "CCCO"]


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("membership")
    rng = np.random.default_rng(2)
    rows = [(0, "[M+H]+", PROTONATED, ETHANOL_PEAKS.tolist()), (4, "[M+H]+", 56.9, [56.9]),
            (0, "[2M+H]+", 93.09, [47.0491])]  # ethanol; a molecule without a graph; an adduct outside the vocabulary
    for mol_id in (1, 2, 3, 5, 1):
        table = FragmentTable.of(graph_mol(SMILES[mol_id]))
        mz = _spectrum(table, Ion.of("[M+H]+"), rng, 150 if mol_id == 1 else 12)
        rows.append((mol_id, "[M+H]+", float(table.mass.max() + H - ELECTRON), mz.tolist()))
    pl.DataFrame({
        "spec_id": [f"s{i}" for i in range(len(rows))], "mol_id": [r[0] for r in rows], "lib": LIBS[0],
        "domain": DOMAINS[0], "high_res": True, "adduct": [r[1] for r in rows], "mode": "positive",
        "precursor_mz": [r[2] for r in rows], "ppm": 1.0, "n_peaks": [len(r[3]) for r in rows],
        "ce": [[20.0]] * len(rows), "mz": [r[3] for r in rows],
        "intensity": [rng.uniform(1, 100, len(r[3])).tolist() for r in rows],
    }).write_parquet(root / "spectra.parquet")
    build_spectrum_store(root / "spectra.parquet", root / "store", vocab=["[M+H]+", "[M+Na]+"])
    keys = [metric_key(s) if graph_mol(s) is not None else None for s in SMILES]
    pl.DataFrame({"mol_id": np.arange(len(SMILES)), "smiles": SMILES, "key": keys}).write_parquet(root / "structures.parquet")
    args = SimpleNamespace(out=root / "out", spectra=root / "store", structures=root / "structures.parquet", max_peaks=0, tol_ppm=MATCH_PPM, tol_abs=MATCH_ABS, max_alternatives=64, limit=0,
                           chunk_mols=2, workers=2)
    build(args)
    return root, rows, args


def test_store_round_trip(corpus):
    root, rows, args = corpus
    store = MembershipStore.open(root / "out")
    assert len(store) == len(rows) and store.covered.tolist() == [True, False, False, True, True, True, True, True]
    assert store.mol_status.tolist() == [0, 0, 0, 0, 2, 0] and store.get(1) is None and store.alternatives(2) is None
    targets, mask = store.get(0)
    assert targets.tolist() == [[1, 1, 1], [1, 1, .5], [0, 1, 1], [0, 0, 0]] and mask.tolist() == [True, True, True, False]
    assert store.get(0, peaks=np.array([1, 3]))[0].tolist() == [[1, 1, .5], [0, 0, 0]]
    for s, (mol_id, adduct, precursor, mz) in enumerate(rows):
        if not store.covered[s]:
            continue
        direct = alternatives(np.array(mz), precursor, adduct, SMILES[mol_id])
        stored = store.alternatives(s)
        assert stored.n_peaks == len(mz) and stored.n_atoms == direct.n_atoms
        for name in ("peak", "matches", "off", "masks", "cuts", "item"):
            assert (getattr(stored, name) == getattr(direct, name)).all(), name
        assert np.allclose(stored.error, direct.error, atol=1 / 127)
        assert np.allclose(store.get(s)[0], direct.targets()[0])
        element, hs = store.atoms(mol_id)
        t = graphs.tensors(SMILES[mol_id])
        assert (element == t.element).all() and (hs == t.hs).all()
    # Only matched fragments are kept, and a tautomer pair stored under two strings is two graphs.
    assert store.frag_off[-1] < sum(len(FragmentTable.of(graph_mol(s)).masks) for s in SMILES if graph_mol(s) is not None)
    assert sorted(np.stack(store.atoms(2), 1).tolist()) != sorted(np.stack(store.atoms(3), 1).tolist())
    dense = {"element": np.zeros((2, 16), np.int8), "hs": np.zeros((2, 16), np.int8)}
    for k, mol_id in enumerate((1, 2)):
        t = graphs.tensors(SMILES[mol_id])
        dense["element"][k, : len(t)], dense["hs"][k, : len(t)] = t.element, t.hs
    atoms = np.array([len(graphs.tensors(SMILES[m])) for m in (1, 2)])
    store.check_graphs(np.array([1, 2]), dense["element"], dense["hs"], atoms)
    with pytest.raises(ValueError):
        store.check_graphs(np.array([2, 1]), dense["element"], dense["hs"], atoms)


def test_a_store_of_another_reading_is_refused(corpus, tmp_path):
    root, _, _ = corpus
    old = tmp_path / "old"
    shutil.copytree(root / "out", old)
    meta = json.loads((old / "meta.json").read_text())
    assert meta["graph"] == graphs.READING
    del meta["graph"]  # a store built before the record: on canonical tautomers
    (old / "meta.json").write_text(json.dumps(meta | {"tautomer": True}))
    with pytest.raises(ValueError, match="canonical tautomers"):
        MembershipStore.open(old)


def test_build_resumes_and_refuses_another_configuration(corpus):
    root, rows, args = corpus
    chunks = sorted((root / "out/chunks").glob("chunk_*.npz"))
    assert len(chunks) == 3
    before = {p.name: p.read_bytes() for p in (root / "out").glob("*.npy")}
    stamp = chunks[0].stat().st_mtime_ns
    chunks[1].unlink()
    build(args)
    assert chunks[0].stat().st_mtime_ns == stamp and chunks[1].exists()
    assert {p.name: p.read_bytes() for p in (root / "out").glob("*.npy")} == before
    assert json.loads((root / "out/meta.json").read_text())["computed_chunks"] == 1
    with pytest.raises(SystemExit):
        build(SimpleNamespace(**(vars(args) | {"tol_ppm": 10.0})))


def test_training_mask_excludes_held_out_structures_their_keys_and_withheld_spectra(corpus, tmp_path):
    root, rows, _ = corpus
    np.save(tmp_path / "train_excluded_mols.npy", np.array([2]))      # the enol: its keto form (mol 3) shares the key
    np.save(tmp_path / "train_excluded_spectra.npy", np.array([0]))   # a C1 query spectrum of ethanol
    np.save(tmp_path / "val_spectra.npy", np.array([5]))
    pl.DataFrame({"key": [metric_key(SMILES[2])]}).write_parquet(tmp_path / "queries.parquet")
    spec_mol = np.array([r[0] for r in rows])
    mask, binding = training_mask(spec_mol, tmp_path, root / "structures.parquet")
    assert mask.tolist() == [False, True, True, True, False, False, True, True]
    assert binding["negatives"] is None and set(binding["splits"]) >= {"train_excluded_mols.npy", "queries.parquet"}
    store = MembershipStore.open(root / "out")
    stored, _ = store.training_mask(tmp_path)
    assert stored.tolist() == [False, False, False, True, False, False, True, True]


def test_candidate_statistics(corpus, tmp_path):
    root, rows, args = corpus
    cfg = {"graph": graphs.READING, "max_peaks": 128, "tol_ppm": MATCH_PPM, "tol_abs": MATCH_ABS, "max_alternatives": 64}
    membership._init_worker(str(root / "store"), cfg)
    smiles = ["CCO", "COC", "[Fe]", "CC.O"]  # ethanol's spectrum: the truth, its isomer, no graph, two components
    membership._query_candidates((7, [0, 2], smiles, tmp_path / "q.parquet"))  # spectrum 2 has no forward adduct
    t = pl.read_parquet(tmp_path / "q.parquet")
    assert t["qid"].to_list() == [7] * 4 and t["smiles"].to_list() == smiles
    truth, ether, none, salt = t.select(membership.CANDIDATE_STATS).iter_rows(named=True)
    mz, intensity = ETHANOL_PEAKS, SpectrumStore(root / "store").peaks(0)[1].astype(np.float64)
    assert np.isclose(truth["expl_intensity"], intensity[:3].sum() / intensity.sum())
    assert np.isclose(truth["expl_weight"], np.sqrt(intensity[:3]).sum() / np.sqrt(intensity).sum())
    assert truth["expl_peaks"] == .75 and truth["unique_peaks"] == 2 and truth["unique_best_peaks"] == 3
    # Entropy over the three explained peaks: only the ethyl peak's oxygen (1/2) is uncertain, one bit of three atoms.
    assert np.isclose(truth["entropy"], (1 / 3) / 3) and truth["unused_atoms"] == 0
    # Dimethyl ether explains the same peaks: the ethyl cation's mass only as the molecule less water (which the
    # matcher does not localise), and CH3O+ by either of its two C-O cuts, so there each carbon is in half.
    assert ether["expl_peaks"] == .75 and ether["unique_peaks"] == 2 and np.isclose(ether["entropy"], (2 / 3) / 3)
    assert ether["expl_weight"] == truth["expl_weight"] and ether["penalty_score"] == truth["penalty_score"]
    assert all(np.isnan(v) for v in none.values())
    assert 0 <= salt["unused_atoms"] < 1  # a component is a fragment that is not all atoms: its atoms are used
    assert mz[3] == 40.0
