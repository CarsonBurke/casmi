import numpy as np
import pytest
from rdkit import Chem

from casmi.structure.digests import ATOMIC_NUMBER, row_digests
from casmi.structure.graph import drawn_graph
from casmi.structure.pieces import N_BINS, SKEL_BIN, bits_of, capped_smiles, enumerate_pieces, scan


def _graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    atoms, ends, feats = drawn_graph(mol)
    return mol, (atoms[:, 0].copy(), atoms[:, 2].copy(), atoms[:, 3].copy(), ends.copy(), feats[:, 0].copy(), feats[:, 2] != 0)


def _pieces(smiles, max_k=2):
    mol, g = _graph(smiles)
    info, masks, mh, dig, rdig = enumerate_pieces(*g, max_k, ATOMIC_NUMBER)
    rows = []
    for r in range(len(info)):
        caps = [int(c) for c in info[r, 3:5] if c >= 0]
        rows.append((int(info[r, 0]), capped_smiles(mol, (int(masks[r, 0]), int(masks[r, 1])), caps), int(mh[r]), int(dig[r]), int(rdig[r])))
    return rows


def _canon(s):
    return Chem.MolToSmiles(Chem.MolFromSmiles(s))


def test_ester_sides_are_hydrogen_capped():
    sides = {s for k, s, *_ in _pieces("CC(=O)OCC", 1) if k == 1}
    assert sides == {_canon(s) for s in ["C", "O=COCC", "CC=O", "CCO", "CC(=O)O", "CC", "COC(C)=O"]}


def test_ester_cut_at_the_acyl_oxygen():
    sides = [s for k, s, *_ in _pieces("CC(=O)OCC", 1) if k == 1]
    assert _canon("CC=O") in sides and _canon("CCO") in sides  # the C(=O)-O bond
    assert _canon("C") in sides and _canon("CC(=O)OC") in sides  # the terminal O-CH2-CH3 ethyl's C-C bond
    assert len(sides) == 2 * 4  # four eligible bonds: no ring, no double bond counted


def test_ring_and_double_bonds_are_not_cut():
    pieces = _pieces("O=C1CCCC1C=CC", 1)
    sides = {s for k, s, *_ in pieces if k == 1}
    # only the ring-to-chain single bond and the chain's terminal single bond C=C-C
    assert sides == {_canon(s) for s in ["O=C1CCCC1", "C=CC", "O=C1CCCC1C=C", "C"]}


@pytest.mark.parametrize("smiles", ["OCC1OC(Oc2ccc(C(=O)NCc3ccccc3)cc2)C(O)C(O)C1O", "CC(C)(C)c1ccc(-c2ccccc2)cc1",
                                    "CN(C)CCOC(=O)c1ccc[nH]1", "C[N+](C)(C)CC(=O)[O-]"])
def test_digest_equality_is_smiles_equality(smiles):
    pieces = _pieces(smiles)
    by_digest, by_smiles = {}, {}
    for _, s, _, d, _ in pieces:
        assert d != 0
        by_digest.setdefault(d, set()).add(s)
        by_smiles.setdefault(s, set()).add(d)
    assert all(len(v) == 1 for v in by_digest.values())
    assert all(len(v) == 1 for v in by_smiles.values())


def test_multiset_hash_agrees_with_digest():
    pieces = _pieces("OCC1OC(Oc2ccc(C(=O)NCc3ccccc3)cc2)C(O)C(O)C1O")
    by_digest = {}
    for _, _, h, d, _ in pieces:
        by_digest.setdefault(d, set()).add(h)
    assert all(len(v) == 1 for v in by_digest.values())  # one piece, one atom-label multiset


def test_rooted_digest_tells_sites_apart():
    # para- and meta-hydroxyphenyl sides of two ethers: one unrooted piece (phenol) at two different roots
    para = [p for p in _pieces("COc1ccc(O)cc1", 1) if p[0] == 1 and p[1] == _canon("Oc1ccccc1")]
    meta = [p for p in _pieces("COc1cccc(O)c1", 1) if p[0] == 1 and p[1] == _canon("Oc1ccccc1")]
    assert para and meta and para[0][3] == meta[0][3] and para[0][4] != meta[0][4]


def test_whole_digest_is_the_identity_digest():
    smiles = "CN(C)CCOC(=O)c1ccc[nH]1"
    mol, g = _graph(smiles)
    element, hs, charge, ends, kind, _ = g
    _, ident, _ = row_digests(element, hs, charge, ends.astype(np.int64), kind.astype(np.int64), ATOMIC_NUMBER)
    assert _pieces(smiles, 0)[0][3] == int(ident)


def test_middles_cap_both_ends():
    middles = {s for k, s, *_ in _pieces("CC(=O)OCCOC(C)=O", 2) if k == 2}
    assert _canon("OCCO") in middles  # between the two ester C(=O)-O bonds
    assert all("[" not in s for s in middles)


def _store(smiles_list):
    """Graph store columns of a list of SMILES, as `casmi.structure.graph`'s CSR layout."""
    atoms, bonds, feats, a_off, b_off = [], [], [], [0], [0]
    for s in smiles_list:
        a, b, f = drawn_graph(Chem.MolFromSmiles(s))
        atoms.append(a), bonds.append(b), feats.append(f)
        a_off.append(a_off[-1] + len(a)), b_off.append(b_off[-1] + len(b))
    return (np.concatenate(atoms), np.array(a_off, np.int64), np.concatenate(bonds), np.concatenate(feats),
            np.array(b_off, np.int64))


def _targets(owner_pieces):
    """Target tables from [(owner, [digest, ...]), ...] with multiset hashes."""
    pairs = sorted({(d, o) for o, ds in owner_pieces for d, _ in ds})
    mh = np.unique(np.array([h for _, ds in owner_pieces for _, h in ds], np.uint64))
    dig = np.unique(np.array([d for d, _ in pairs], np.uint64))
    poff = np.searchsorted(np.array([d for d, _ in pairs], np.uint64), dig)
    poff = np.append(poff, len(pairs)).astype(np.int64)
    return mh, dig, poff, np.array([o for _, o in pairs], np.int64), pairs


def test_scan_counts_rows_by_similarity_and_skeleton():
    truth = "OCC1OC(Oc2ccc(C(=O)NCc3ccccc3)cc2)C(O)C(O)C1O"
    t_pieces = [(d, h) for k, s, h, d, _ in _pieces(truth) if k == 1]
    vocab = ["OCC1OC(OC)C(O)C(O)C1O",  # the sugar, as a methyl glycoside
             "O=C(NCc1ccccc1)c1ccc(O)cc1",  # the aglycone itself
             "CCCCCCCC",  # nothing
             "OCC1OC(Oc2ccc(C(=O)NCc3ccccc3)cc2)C(O)C(O)C1=O"]  # a near relative (shares much, same skeleton)
    atom, a_off, bond, feat, b_off = _store(vocab)
    from casmi.chem import morgan_fingerprints
    fps = morgan_fingerprints(vocab)
    owner_fp = morgan_fingerprints([truth])
    mh, dig, poff, owner, pairs = _targets([(0, t_pieces)])
    P, D = len(owner), len(dig)
    threads = 64
    hist = np.zeros((threads, P, 2, N_BINS), np.int32)
    total = np.zeros((threads, D), np.int64)
    sat = np.zeros((P, 2), np.bool_)
    witness = np.full(P, -1, np.int64)
    stamp_d, stamp_p = np.zeros((threads, D), np.int64), np.zeros((threads, P), np.int64)
    refused = np.zeros(threads, np.int64)
    skels = np.array([1, 2, 3, 99], np.uint64)
    rows = np.arange(len(vocab), dtype=np.int64)
    scan(atom, a_off, bond, feat, b_off, rows, rows, fps, skels, mh, dig, poff, owner, owner_fp, bits_of(owner_fp),
         np.array([99], np.uint64), hist, total, sat, witness, stamp_d, stamp_p, refused, ATOMIC_NUMBER)
    h = hist.sum(0)
    tot = total.sum(0)
    mol = Chem.MolFromSmiles(truth)
    info, masks, _, d_all, _ = enumerate_pieces(*_graph(truth)[1], 1, ATOMIC_NUMBER)
    smiles_of = {int(d_all[r]): capped_smiles(mol, (int(masks[r, 0]), int(masks[r, 1])), [int(info[r, 3])])
                 for r in range(len(info)) if info[r, 0] == 1}
    held = {smiles_of[int(dig[np.searchsorted(dig, pairs[p][0])])] for p in range(P) if h[p].sum()}
    assert _canon("OCC1OC(O)C(O)C(O)C1O") in held  # glucose: the methyl glycoside's sugar side
    assert _canon("O=C(NCc1ccccc1)c1ccc(O)cc1") in held  # the aglycone, from the whole molecule
    # the relative has the truth's skeleton: whatever it holds is counted in the skeleton bin only
    assert all(h[p, :, SKEL_BIN].sum() <= 1 for p in range(P))
    assert refused.sum() == 0
    assert tot.max() <= len(vocab)


def test_scan_puts_rows_without_a_fingerprint_in_the_series():
    truth = "OCC1OC(Oc2ccc(C(=O)NCc3ccccc3)cc2)C(O)C(O)C1O"
    t_pieces = [(d, h) for k, s, h, d, _ in _pieces(truth) if k == 1]
    vocab = ["OCC1OC(OC)C(O)C(O)C1O"]
    atom, a_off, bond, feat, b_off = _store(vocab)
    from casmi.chem import morgan_fingerprints
    fps = np.zeros((1, 32), np.uint64)  # the fingerprinter failed on this row
    owner_fp = morgan_fingerprints([truth])
    mh, dig, poff, owner, pairs = _targets([(0, t_pieces)])
    P, D, threads = len(owner), len(dig), 64
    hist = np.zeros((threads, P, 2, N_BINS), np.int32)
    rows = np.arange(1, dtype=np.int64)
    scan(atom, a_off, bond, feat, b_off, rows, rows, fps, np.array([1], np.uint64), mh, dig, poff, owner, owner_fp,
         bits_of(owner_fp), np.array([99], np.uint64), hist, np.zeros((threads, D), np.int64), np.zeros((P, 2), np.bool_),
         np.full(P, -1, np.int64), np.zeros((threads, D), np.int64), np.zeros((threads, P), np.int64),
         np.zeros(threads, np.int64), ATOMIC_NUMBER)
    h = hist.sum(0)
    assert h.sum() > 0 and h[:, :, :SKEL_BIN].sum() == 0
