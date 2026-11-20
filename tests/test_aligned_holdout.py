"""A writer hold-out on small fixtures (CPU): no held-out key reaches a training query, a prior row, a synthesised
row, a template or a list; the build's nearest-structure scan; the read's queries and bucket ranks."""

import json
import shutil
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch
from test_aligned_writer import LIST_PRIOR, VOCAB, small_config, write_pack, write_synth

from casmi.aligned.holdout import (
    SCHEMA,
    Holdout,
    bucket_ranks,
    digest,
    hold_out,
    nearest_of,
    queries,
    read_rows,
    relax,
    relaxes,
    sidecar,
    skeleton_matches,
    spectral_matches,
)
from casmi.aligned.pack import ROLE_TRAIN, WriterPack, write_index
from casmi.aligned.wdata import (
    Batches,
    Bucket,
    ListBucket,
    Lists,
    Shape,
    Templates,
    focus_shares,
    train_role_only,
)
from casmi.aligned.wtrain import Recipe, same_holdout, starting_states
from casmi.denovo.tokens import Vocab

# Prior rows of `list_pack`: 0 CO, 1 CCCO, 2 CC(C)O, 3 c1ccccc1O, 4 OCCCCCCCCO, 5 COC, 6 CCO, 7 OCC, 8 NCC=O, 9 CN,
# keyed F..L, then row 7 under molecule 0's metric key (A), then M, N.
PRIOR_KEYS = [c * 14 for c in "FGHIJKL"] + ["A" * 14] + [c * 14 for c in "MN"]
HELD_MOL = 0  # CCO (metric key A), a training molecule of Enveda-180: its spectra 0-2 are templates
HELD_PRIOR = {5, 7}  # a prior variant of a held-out structure (K) and a prior row under its metric key (A)
HELD_SYNTH = HELD_PRIOR | {6}  # and a row near one (L): drawn without its synthesised spectra only


def write_holdout(path, rows: list[dict]) -> None:
    pl.DataFrame(rows, schema=SCHEMA).write_parquet(path)


@pytest.fixture
def held(tmp_path):
    """`list_pack` with molecule 1 also of Enveda-180 (a template remains when molecule 0 is held out) and every
    molecule spelled canonically first (both list populations keep a truth), a
    synthesised store of its prior rows and a hold-out of molecule 0, a variant and a near row."""
    pack = write_pack(tmp_path / "wpack", small_config(), LIST_PRIOR)
    write_index(pack.path, pl.Series(PRIOR_KEYS))
    m = pl.read_parquet(pack.path / "molecules.parquet").with_columns(e180=pl.Series([True, True, False, True, False]),
                                                                       canonical=pl.Series([True, True, True, True, True]))
    m.write_parquet(pack.path / "molecules.parquet")
    write_synth(tmp_path / "synth", WriterPack(pack.path))
    path = tmp_path / "holdout.parquet"
    write_holdout(path, [{"key": "A" * 14, "kind": "structure", "mol_id": 10, "cell": "z", "np_like": True, "lib": "x", "absent": True},
                         {"key": "K" * 14, "kind": "prior_variant"}, {"key": "L" * 14, "kind": "synth_near", "sim": 0.7}])
    return pack.path, tmp_path / "synth", path


def tokens(pack: WriterPack, rows) -> set[bytes]:
    return {bytes(pack.prior_tok[pack.prior_off[r]:pack.prior_off[r + 1]]) for r in rows}


def strip(tok: np.ndarray) -> bytes:
    return bytes(tok[: int((tok != VOCAB.pad).sum())])


def test_the_held_out_pack_drops_the_structures_spectra_molecule_and_prior_rows(held):
    path, _, holdout = held
    plain, pack = WriterPack(path), WriterPack(path, holdout)
    assert not plain.prior_held.any() and not plain.synth_held.any() and plain.holdout is None
    s_mol = np.asarray(pack.s_mol)
    assert ((pack.s_role[s_mol == HELD_MOL] & ROLE_TRAIN) == 0).all()
    np.testing.assert_array_equal(pack.s_role[s_mol != HELD_MOL], np.asarray(plain.s_role)[s_mol != HELD_MOL])
    assert pack.molecules["train"].to_list() == [False, True, True, False, False]
    assert set(np.flatnonzero(pack.prior_held)) == HELD_PRIOR and set(np.flatnonzero(pack.synth_held)) == HELD_SYNTH
    assert pack.holdout["molecules"] == 1 and pack.holdout["prior_rows"] == 2 and pack.holdout["synth_rows"] == 3
    mols, _ = pack.train_spectra()
    assert mols.tolist() == [1, 2] and train_role_only(pack)
    h = Holdout.read(holdout)
    assert len(h.structures) == 1 and len(h.prior) == 2 and len(h.synth) == 3


def test_templates_never_lend_a_held_out_spectrum(held):
    path, _, holdout = held
    from test_aligned_writer import LINES

    assert sorted(Templates(WriterPack(path), LINES).all[0].tolist()) == [0, 1, 2, 3]
    assert sorted(Templates(WriterPack(path, holdout), LINES).all[0].tolist()) == [3]


def test_no_held_out_key_reaches_a_training_batch(held):
    path, synth, holdout = held
    c = small_config(sources=2)
    pack = WriterPack(path, holdout)
    held_spellings = {bytes(pack.sp_tok[pack.sp_off[s]:pack.sp_off[s + 1]]) for s in range(pack.m_sp[HELD_MOL], pack.m_sp[HELD_MOL + 1])}
    never_alone, never_synth = tokens(pack, HELD_PRIOR), tokens(pack, HELD_SYNTH)
    assert b"".join(held_spellings) and never_alone <= never_synth
    prior = {bytes(pack.prior_tok[pack.prior_off[r]:pack.prior_off[r + 1]]): r for r in range(len(pack.prior_off) - 1)}
    buckets = (Bucket(16, 3, 6, 4),)  # one bucket: every prior row can be drawn whatever the queries' lengths
    stream = iter(Batches(path, c, buckets, synth=synth, holdout=holdout))
    alone, synthesised = set(), set()
    for _ in range(60):
        b, buf = next(stream)
        bucket = buckets[b]
        v = Shape(bucket, c).views(buf.numpy())
        for i in range(bucket.queries):
            assert strip(v["tokens"][i]) not in held_spellings
        synthesised |= {prior[strip(v["tokens"][i])] for i in range(bucket.queries, bucket.evidence)}
        alone |= {prior[strip(v["tokens"][i])] for i in range(bucket.evidence, bucket.rows)}
    assert not alone & HELD_PRIOR and not synthesised & HELD_SYNTH
    assert 6 in alone and synthesised  # a near row stays a formula-only row
    # The same stream without the hold-out draws them: the test can see a leak.
    plain = iter(Batches(path, c, buckets, synth=synth))
    seen = set()
    for _ in range(60):
        b, buf = next(plain)
        v = Shape(buckets[b], c).views(buf.numpy())
        seen |= {prior[strip(v["tokens"][i])] for i in range(buckets[b].queries, buckets[b].rows)}
    assert seen & HELD_SYNTH


def test_no_held_out_key_reaches_a_list(held):
    path, synth, holdout = held
    c = small_config(sources=2, board=3)
    pack = WriterPack(path, holdout)
    prior = {bytes(pack.prior_tok[pack.prior_off[r]:pack.prior_off[r + 1]]): r for r in range(len(pack.prior_off) - 1)}
    held_spelling = bytes(pack.sp_tok[pack.sp_off[pack.m_sp[HELD_MOL]]:pack.sp_off[pack.m_sp[HELD_MOL] + 1]])
    buckets = (ListBucket(8, 2, cands=4), ListBucket(16, 2, cands=4))
    stream = iter(Lists(path, c, buckets, synth=synth, synth_share=0.5, holdout=holdout))
    truths, rivals = set(), set()
    for _ in range(40):
        b, buf = next(stream)
        v = Shape(buckets[b], c).views(buf.numpy())
        for li in range(buckets[b].lists):
            t = strip(v["tokens"][li, 0])
            assert t != held_spelling
            truths.add(prior.get(t, -1))
            rivals |= {prior[strip(v["tokens"][li, i])] for i in range(1, buckets[b].cands) if v["tokens"][li, i, 0] != VOCAB.pad}
    assert not (truths | rivals) & HELD_PRIOR and not truths & HELD_SYNTH and rivals
    plain, seen = iter(Lists(path, c, buckets, synth=synth, synth_share=0.5)), set()  # the control sees them
    for _ in range(40):
        b, buf = next(plain)
        v = Shape(buckets[b], c).views(buf.numpy())
        seen |= {prior.get(strip(v["tokens"][li, i]), -1) for li in range(buckets[b].lists) for i in range(buckets[b].cands)}
    assert seen & HELD_PRIOR


def test_nearest_of_is_the_largest_tanimoto_above_the_floor():
    rng = np.random.default_rng(0)
    rows = rng.integers(0, 2**63, (200, 4), dtype=np.uint64) & rng.integers(0, 2**63, (200, 4), dtype=np.uint64)
    held = rows[[3, 50]] | rng.integers(0, 2**63, (2, 4), dtype=np.uint64) & rng.integers(0, 2**63, (2, 4), dtype=np.uint64)
    bits = lambda x: np.unpackbits(x.view(np.uint8), axis=-1).astype(bool)  # noqa: E731
    r, h = bits(rows), bits(held)
    brute = ((r[:, None] & h[None]).sum(-1) / np.maximum((r[:, None] | h[None]).sum(-1), 1)).max(1)
    np.testing.assert_allclose(nearest_of(rows, held, 0.0), brute)
    floor = float(np.median(brute))
    np.testing.assert_allclose(nearest_of(rows, held, floor), np.where(brute > floor, brute, 0.0))


def test_the_read_takes_absent_structures_spectra_of_one_domain(held, tmp_path):
    path, _, _ = held
    np.save(path / "s_domain.npy", np.array([1, 1, 0, 0, 0, 0, 0, 2, 2], np.int8))  # molecule 0: two of domain 1
    holdout = tmp_path / "read.parquet"
    write_holdout(holdout, [
        {"key": "A" * 14, "kind": "structure", "mol_id": 10, "cell": "z", "np_like": False, "lib": "x", "absent": True},
        {"key": "B" * 14, "kind": "structure", "mol_id": 11, "cell": "z_mate", "np_like": True, "lib": "x", "absent": True},
        {"key": "E" * 14, "kind": "structure", "mol_id": 14, "cell": "z", "np_like": True, "lib": "x", "absent": False},
        {"key": "Q" * 14, "kind": "structure", "mol_id": 99, "cell": "z", "np_like": True, "lib": "x", "absent": True}])
    q = queries(WriterPack(path), holdout)
    assert q["qid"].to_list() == [10, 11] and q["pool"].to_list() == ["z_other", "z_mate"]
    assert q["spectra"].to_list() == [[0, 1], [3]] and q["mol"].to_list() == [0, 1] and (q["cls"] == "R").all()


def test_bucket_ranks_count_ties_in_expectation_and_the_catalogue_apart():
    table = pl.DataFrame({"qid": [1, 1, 1, 1, 2, 2, 3], "is_true": [False, True, False, False, True, False, True],
                          "member": [True, False, False, True, False, False, False]})
    scores = pl.DataFrame({"score": [-1.0, -2.0, -2.0, -3.0, -5.0, -4.0, -1.0]})
    r = bucket_ranks(table, scores).sort("qid")
    assert r["better"].to_list() == [1, 1, 0] and r["tied"].to_list() == [1, 0, 0] and r["rivals"].to_list() == [3, 1, 0]
    assert r["bucket_rr"].to_list() == pytest.approx([(1 / 2 + 1 / 3) / 2, 1 / 2, 1.0])
    assert r["bucket_np_rr"].to_list() == pytest.approx([1 / 2, 1.0, 1.0])


def test_a_run_resumes_branches_or_starts_only_from_states_of_its_own_hold_out(tmp_path):
    torch = pytest.importorskip("torch")
    sha = "2800713d" * 8
    torch.save({"step": 4, "holdout": sha}, tmp_path / "last.pt")
    state = torch.load(tmp_path / "last.pt", weights_only=False)
    same_holdout(state, sha, "last.pt")
    same_holdout({"step": 4}, None, "a state saved before hold-outs")  # a plain run's old states stay readable
    for other in (None, "0" * 64):
        with pytest.raises(ValueError, match="hold-out"):
            same_holdout(state, other, "last.pt")
    with pytest.raises(ValueError, match="hold-out"):  # weights that saw the held-out structures
        same_holdout({"step": 4}, sha, "best.pt")


def test_a_twin_is_held_out_of_training_but_never_read(held, tmp_path):
    path, _, _ = held
    holdout = tmp_path / "twin.parquet"
    write_holdout(holdout, [
        {"key": "A" * 14, "kind": "structure", "mol_id": 10, "cell": "z", "np_like": True, "lib": "x", "absent": True, "db_skel": 0},
        {"key": "B" * 14, "kind": "twin", "mol_id": 11, "of": "A" * 14, "why": "spectrum"}])
    pack = WriterPack(path, holdout)
    s_mol = np.asarray(pack.s_mol)
    assert ((pack.s_role[np.isin(s_mol, [0, 1])] & ROLE_TRAIN) == 0).all()
    assert pack.molecules["train"].to_list() == [False, False, True, False, False]
    assert set(np.flatnonzero(pack.prior_held)) == {7}  # the prior row under A; B keys none
    assert queries(WriterPack(path), holdout)["qid"].to_list() == [10]


def test_a_spectral_twin_is_the_nearest_training_spectrum_of_its_precursor_and_peak_count():
    off = np.array([0, 3, 6, 9, 13, 16])
    mz = np.array([50, 60, 70, 50.004, 60.003, 70, 50, 61, 75, 50, 60, 70, 80, 50, 60, 70], np.float32)
    w = np.array([1, 0.5, 0.2, 1, 0.5, 0.21, 1, 0.5, 0.2, 1, 0.5, 0.2, 0.1, 1, 0.5, 0.2], np.float32)
    pmz = np.array([100.0, 100.004, 100.002, 100.0, 100.02])
    train = np.array([1, 2, 3, 4])  # by precursor: 4 is outside the window, 3 has a peak more
    cos, row = spectral_matches(np.array([0]), train[np.argsort(pmz[train])], off, mz, w, pmz, 0.01, 0.01)
    assert row.tolist() == [1] and cos[0] > 0.999
    cos, row = spectral_matches(np.array([0]), np.array([2]), off, mz, w, pmz, 0.01, 0.01)
    assert row.tolist() == [2] and cos[0] == pytest.approx(1 / 1.29)  # only 50 matches: 1 / (1 + .25 + .04)
    _, row = spectral_matches(np.array([0]), np.array([3, 4]), off, mz, w, pmz, 0.01, 0.01)
    assert row.tolist() == [-1]


def test_skeleton_matches_take_the_formula_and_heavy_atom_graph_alike():
    from casmi.structure.skeleton import skeleton_digest

    rows = pl.DataFrame({"smiles": ["C=C(C)O", "CCC=O", "COC=C", "CC(C)=O", "CC(C)N"], "formula": ["C3H6O"] * 4 + ["C3H9N"]})
    targets = pl.DataFrame({"key": ["X" * 14], "formula": ["C3H6O"], "skel": pl.Series([skeleton_digest("CC(C)=O")], dtype=pl.UInt64)})
    m = skeleton_matches(rows, targets, 1)
    assert m["i"].to_list() == [0, 3] and m["of"].to_list() == ["X" * 14] * 2

    many = pl.DataFrame({"key": ["X" * 14, "Y" * 14], "formula": ["C3H6O"] * 2, "skel": pl.Series([skeleton_digest("CC(C)=O")] * 2, dtype=pl.UInt64)})
    m = skeleton_matches(rows, many, 1)  # every pair: a row of two structures' skeleton twins both
    assert m["i"].to_list() == [0, 0, 3, 3] and m["of"].to_list() == ["X" * 14, "Y" * 14] * 2
    m = skeleton_matches(pl.DataFrame({"smiles": ["CC(C)O", "CC(C)N", "CCCO"], "formula": ["C3H8O", "C3H9N", "C3H8O"]}), targets, 1, heavy=True)
    assert m["i"].to_list() == [0]  # the alcohol of the ketone: one heavy formula and skeleton, hydrogens apart


def bits(*ranges) -> np.ndarray:
    x = np.uint64(0)
    for a, b in ranges:
        for i in range(a, b):
            x |= np.uint64(1) << np.uint64(i)
    return np.array([x], np.uint64)


def test_hold_out_finds_twins_training_neighbours_variants_and_near_rows():
    """Structures A (acetone, mol 0) and B (benzene, mol 5); training: an enol drawing of A (a skeleton twin), a
    molecule whose spectrum repeats A's (a spectral twin, B's fingerprint), A's alcohol (A's fingerprint: a series
    member) and a molecule at Tanimoto .5 to B."""
    from casmi.structure.skeleton import skeleton_digest

    smiles = ["CC(C)=O", "C=C(C)O", "CCN", "CC(C)O", "OCCO", "c1ccccc1"]
    formulas = ["C3H6O", "C3H6O", "C2H7N", "C3H8O", "C2H6O2", "C6H6"]
    corpus = pl.DataFrame({"mol_id": range(6), "smiles": smiles, "formula": formulas})
    fp_a, fp_b = bits((0, 10)), bits((20, 30))
    anchor = np.stack([fp_a, bits((40, 50)), fp_b, fp_a, bits((20, 25)), fp_b])
    off = np.array([0, 3, 6, 9, 13, 14])
    mz = np.array([50, 60, 70, 50.002, 60.001, 70, 50, 61, 75, 50, 60, 70, 80, 78], np.float32)
    pack = SimpleNamespace(
        molecules=pl.DataFrame({"mol_id": range(6), "key": [c * 14 for c in "ABCDEF"], "train": [True] * 5 + [False]}),
        s_mol=np.array([0, 2, 4, 3, 5]), s_role=np.array([ROLE_TRAIN] * 4 + [0], np.uint8), peak_off=off, p_mz=mz,
        p_w=np.array([1, 0.5, 0.2, 1, 0.5, 0.21, 1, 0.5, 0.2, 1, 0.5, 0.2, 0.1, 1], np.float32),
        s_pmz=np.array([100.0, 100.004, 100.002, 100.0, 79.0]))
    s = pl.DataFrame({"key": ["A" * 14, "F" * 14], "mol_id": [0, 5], "cell": ["z", "z"], "np_like": [True, False], "lib": ["x", "x"],
                      "smiles": [smiles[0], smiles[5]], "formula": [formulas[0], formulas[5]],
                      "skel": pl.Series([skeleton_digest(smiles[0]), skeleton_digest(smiles[5])], dtype=pl.UInt64),
                      "absent": [True, True], "db_skel": [0, 0], "acyclic": [True, False], "nn_prior": [0.3, 0.2]})
    prior = pl.DataFrame({"key": [c * 14 for c in "PQRS"], "smiles": ["C=C(C)O", "CC", "CCC", "CCCC"], "formula": ["C3H6O", "C2H6", "C3H8", "C4H10"]})
    prior_fps = np.stack([bits((50, 56)), bits((20, 26), (30, 31)), bits((0, 6), (10, 11)), bits((40, 49))])
    table, counts = hold_out(s, pack, corpus, prior, lambda lo, hi: prior_fps[lo:hi], anchor, 1, log=lambda m: None)
    st = table.filter(kind="structure").sort("key")
    assert st["nn_train"].to_list() == pytest.approx([1.0, 0.5])  # B's fingerprint twin trains no more
    assert st["train_skel"].to_list() == [True, False] and st["series_train"].to_list() == [True, False]
    twins = table.filter(kind="twin").sort("key")
    assert twins.select("key", "of", "why").rows() == [("B" * 14, "A" * 14, "skeleton"), ("C" * 14, "A" * 14, "spectrum")]
    assert table.filter(kind="prior_variant").select("key", "of").rows() == [("P" * 14, "A" * 14)]
    near = table.filter(kind="synth_near").sort("key")
    # Q: .545 to B, above its nn_train .5; R: .545 to A, under SYNTH_NEAR; S: .9 to the skeleton twin
    assert near["key"].to_list() == ["Q" * 14, "S" * 14] and near["sim"].to_list() == pytest.approx([6 / 11, 0.9])
    assert counts["synth_near_rows"] == 2 and counts["synth_near_rows_fixed"] == 1 and counts["spectral_twin_spectra"] == 1
    assert table.columns == list(SCHEMA)


def test_bucket_ranks_count_an_unspellable_rival_level_with_the_truth_and_an_unspellable_truth_as_missed():
    table = pl.DataFrame({"qid": [1, 1, 1, 2, 2], "is_true": [True, False, False, True, False], "member": [False] * 5})
    scores = pl.DataFrame({"score": [-2.0, None, -3.0, None, -1.0]})
    r = bucket_ranks(table, scores).sort("qid")
    assert r["better"].to_list() == [0, 0] and r["tied"].to_list() == [1, 0] and r["unscored"].to_list() == [1, 0]
    assert r["bucket_rr"].to_list() == pytest.approx([(1 + 1 / 2) / 2, 0.0])


# a phosphite the canonical drawing turns into its H-phosphonate tautomer, [PH](=O): a token the vocabulary lacks
PHOSPHITE = "CCOP(O)OC"
P_VOCAB = Vocab.build({"C", "O", "P", "(", ")", "="})


def test_a_structure_whose_drawing_the_vocabulary_cannot_spell_is_spelled_as_given():
    from rdkit import Chem

    from casmi.aligned.pack import _init_spell, _spell
    from casmi.chem import canonical_drawing

    assert "[PH]" in Chem.MolToSmiles(canonical_drawing(Chem.MolFromSmiles(PHOSPHITE)))
    _init_spell(P_VOCAB.tokens, drawing=True)
    _, ids, canonical, _ = _spell((0, PHOSPHITE, 0))
    assert canonical and [P_VOCAB.decode(x) for x in ids] == [Chem.MolToSmiles(Chem.MolFromSmiles(PHOSPHITE))]
    _, ids, _, _ = _spell((1, "CC(=O)C", 0))  # a drawing the vocabulary spells is the one spelled
    assert [P_VOCAB.decode(x) for x in ids] == ["CC(C)=O"]


def test_a_charge_separated_drawing_is_spelled_in_a_form_of_its_metric_key_the_vocabulary_holds():
    from rdkit import Chem

    from casmi.aligned.pack import _init_spell, _spell
    from casmi.chem import metric_key, neutral_drawings

    zwitterion = "CN(C)CC1=CC=C([O-])C(C(C)(C)C)=[NH+]1"  # a pyridinium phenolate: [nH+] and [O-] in every drawing
    vocab = Vocab.build({"C", "N", "O", "(", ")", "c", "n", "1"})
    _init_spell(vocab.tokens, drawing=True)
    _, ids, canonical, _ = _spell((0, zwitterion, 0))
    assert canonical and [vocab.decode(x) for x in ids] == ["CN(C)Cc1ccc(O)c(C(C)(C)C)n1"]
    assert metric_key(vocab.decode(ids[0])) == metric_key(zwitterion)
    assert list(neutral_drawings(Chem.MolFromSmiles("CCO"))) == []  # an uncharged structure has no other form
    _, ids, _, _ = _spell((1, "C[N+](C)(C)C", 0))  # a cation's every form is charged: no spelling
    assert ids == []


def test_respell_spells_only_the_unspelled_candidates_and_leaves_the_rest_byte_for_byte(tmp_path):
    from casmi.aligned.score import respell, write_candidates

    smiles = {"A": "CCO", "B": PHOSPHITE, "C": "OCCCO", "D": "OCCOP(O)OC"}
    whole, old = tmp_path / "whole", tmp_path / "old"
    rows = pl.DataFrame({"ik14": list(smiles), "smiles": list(smiles.values())})
    built = write_candidates(whole, rows, P_VOCAB.tokens, 2, 1, drawing=True) | {"lists": "x"}
    (whole / "build.json").write_text(json.dumps(built))
    c = pl.read_parquet(whole / "cands.parquet")
    tok, off, sp = (np.load(whole / f"{n}.npy") for n in ("sp_tok", "sp_off", "c_sp"))
    assert (c["spellings"].to_numpy() > 0).all() and c["spellings"][1] > 1  # random spellings: several to splice
    # the store as a build before the fallback wrote it: B and D (the last) without spellings
    drop = np.isin(np.repeat(np.arange(c.height), np.diff(sp)), [1, 3])
    keep = np.repeat(~drop, np.diff(off))
    old.mkdir()
    np.save(old / "sp_tok.npy", tok[keep])
    np.save(old / "sp_off.npy", np.r_[0, np.cumsum(np.diff(off)[~drop])].astype(np.int64))
    counts = np.where(np.isin(np.arange(c.height), [1, 3]), 0, np.diff(sp))
    np.save(old / "c_sp.npy", np.r_[0, np.cumsum(counts)].astype(np.int64))
    c.with_columns(spellings=pl.Series(counts.astype(np.int32)), canonical=pl.Series([True, False, True, False])).write_parquet(
        old / "cands.parquet")
    (old / "vocab.json").write_text((whole / "vocab.json").read_text())
    (old / "build.json").write_text(json.dumps(built | {"spelled": 2, "spellings": int(counts.sum()), "canonical": 2}))
    report = respell(old, {"B": PHOSPHITE, "D": smiles["D"]})
    assert report["unspelled"] == 2 and report["respelled"] == 2 and report["still_unspelled"] == []
    for n in ("sp_tok", "sp_off", "c_sp"):
        np.testing.assert_array_equal(np.load(old / f"{n}.npy"), np.load(whole / f"{n}.npy"))
    assert pl.read_parquet(old / "cands.parquet").equals(c)
    after = json.loads((old / "build.json").read_text())
    assert {k: after[k] for k in ("spelled", "spellings", "canonical")} == {k: built[k] for k in ("spelled", "spellings", "canonical")}
    assert after["respells"][0]["respelled"] == 2 and sorted(f.name for f in old.iterdir()) == sorted(f.name for f in whole.iterdir())
    from casmi.aligned.score import Candidates

    assert Candidates(old).sp[-1] == built["spellings"]
    (old / "build.json").write_text(json.dumps(built | {"spellings": 1}))  # files of one build, build.json of another
    with pytest.raises(AssertionError, match="two builds"):
        Candidates(old)


def test_a_fill_writes_only_the_null_rows_and_counts_them(tmp_path):
    from casmi.aligned.score import fill

    for name in ("writer_canon", "writer_prior"):
        pl.DataFrame({"qid": [1, 1, 2], "ik14": list("abc"), "score": [-1.0, None, None]}).write_parquet(tmp_path / f"{name}.parquet")
    (tmp_path / "writer.json").write_text(json.dumps({"step": 9, "scored_rows": {"writer_canon": 1, "writer_prior": 1}}))
    fill(tmp_path, np.array([1]), {"writer_canon": np.array([-5.0]), "writer_prior": np.array([-7.0])}, {"rows": 1}, "respelled")
    assert pl.read_parquet(tmp_path / "writer_canon.parquet")["score"].to_list() == [-1.0, -5.0, None]
    report = json.loads((tmp_path / "writer.json").read_text())
    assert report["scored_rows"] == {"writer_canon": 2, "writer_prior": 2} and report["fills"][0]["rows"] == 1
    assert report["cands_sha256"] == "respelled"
    with pytest.raises(AssertionError, match="scored rows"):
        fill(tmp_path, np.array([1]), {"writer_canon": np.array([-5.0])}, {"rows": 1}, "respelled")
    fill(tmp_path, np.zeros(0, np.int64), {"writer_canon": np.zeros(0)}, {"rows": 0}, "again")  # nothing to fill: a stamp
    report = json.loads((tmp_path / "writer.json").read_text())
    assert report["cands_sha256"] == "again" and report["scored_rows"]["writer_canon"] == 2 and len(report["fills"]) == 2


def test_the_truth_joins_its_formula_bucket_where_the_store_lacks_it():
    from casmi.aligned.score import bucket_table
    from casmi.e2s.isomers import COCONUT

    class Store:  # two formula groups: C3H6O (rows 0-2, two identities) and C2H6O (row 3)
        ik14 = np.array(["P" * 14, "Q" * 14, "Q" * 14, "R" * 14])
        flags = np.array([COCONUT, 0, 0, 0])
        group_off, group_rep = np.array([0, 3, 4]), np.array([2, 1])

        def rows_of(self, smiles, workers):
            return np.array([-1 if s == "CC(C)=O" else 3 for s in smiles])

        def groups_of(self, vector):
            return np.array([0 if vector[0] == 3 else 1])

        def smiles(self, rows):
            return [["C=C(C)O", "CCC=O", "CCC=O", "CCO"][r] for r in rows]

    q = pl.DataFrame({"qid": [7, 8], "key": ["A" * 14 + "-X", "R" * 14 + "-Y"], "smiles": ["CC(C)=O", "OCC"], "formula": ["C3H6O", "C2H6O"]})
    none = pl.DataFrame(schema={"qid": pl.UInt32, "ik14": pl.String, "is_true": pl.Boolean, "smiles": pl.String})
    t = bucket_table(q, Store(), none)
    assert t.filter(qid=7).select("ik14", "is_true", "row", "member").rows() == [
        ("P" * 14, False, 0, True), ("Q" * 14, False, 1, False), ("A" * 14, True, -1, False)]
    assert t.filter(qid=8).select("ik14", "is_true", "row").rows() == [("R" * 14, True, 3)]


def test_one_compound_drawn_two_ways_is_spelled_once():
    from rdkit import Chem

    from casmi.chem import canonical_drawing

    one = lambda s: Chem.MolToSmiles(canonical_drawing(Chem.MolFromSmiles(s)))  # noqa: E731
    assert one("CC(O)=CC(C)=O") == one("CC(=O)CC(C)=O")  # a tautomer
    assert one("C[N+](=O)[O-]") == one("CN(=O)=O")  # a charge-separated group
    assert one("Oc1ccccn1") == one("O=c1cccc[nH]1")


def test_a_held_out_molecule_s_s1_query_is_not_read(held, tmp_path):
    path, _, _ = held
    holdout = tmp_path / "s1.parquet"
    write_holdout(holdout, [{"key": "D" * 14, "kind": "structure", "mol_id": 13, "cell": "z", "absent": True},
                            {"key": "E" * 14, "kind": "structure", "mol_id": 14, "cell": "z", "absent": True}])
    pack = WriterPack(path, holdout)
    assert pack.queries["set"].to_list() == ["eval"] and pack.holdout["queries"] == 1  # the evaluation query stays
    assert WriterPack(path).queries.height == 2


TABLE = pl.DataFrame({"qid": [10, 10, 11, 11], "is_true": [True, False, True, False], "member": [False] * 4})


def fake_run(root, name: str, step: int, trained: str | None, sha: str, ranks: dict, scores: list | None) -> None:
    run = root / name
    (run / "holdout_reach").mkdir(parents=True)
    (run / "holdout_reach/report.json").write_text(json.dumps({"step": step, "trained_holdout": trained, "holdout_sha256": sha}))
    pl.DataFrame({"qid": list(ranks), "rank": list(ranks.values())}, schema={"qid": pl.Int64, "rank": pl.Int64}).write_parquet(
        run / "holdout_reach/rows.parquet")
    if scores is None:  # a reach-only run
        return
    (run / "holdout_bucket/scores").mkdir(parents=True)
    (run / "holdout_bucket/scores/writer.json").write_text(json.dumps({"step": step, "trained_holdout": trained, "holdout_sha256": sha,
                                                                      "cands_sha256": "spelled"}))
    TABLE.write_parquet(run / "holdout_bucket/table.parquet")
    pl.DataFrame({"score": scores}).write_parquet(run / "holdout_bucket/scores/writer_canon.parquet")


def test_the_read_pairs_runs_by_query_and_refuses_reads_of_another_checkpoint_or_hold_out(held, tmp_path):
    path, _, _ = held
    holdout = tmp_path / "read.parquet"
    write_holdout(holdout, [
        {"key": "A" * 14, "kind": "structure", "mol_id": 10, "cell": "z", "np_like": True, "lib": "x", "absent": True,
         "db_skel": 0, "series_train": False, "nn_train": 0.4},
        {"key": "B" * 14, "kind": "structure", "mol_id": 11, "cell": "z", "np_like": True, "lib": "x", "absent": True,
         "db_skel": 2, "series_train": True, "nn_train": 0.95}])
    sha, pack = digest(holdout), WriterPack(path)
    fake_run(tmp_path, "a", 100, sha, sha, {10: 2}, [-1.0, -2.0, -3.0, -1.0])
    fake_run(tmp_path, "b", 200, None, sha, {10: 1, 11: 30}, [-2.0, -1.0, -1.0, -3.0])
    rows = read_rows([tmp_path / "a", tmp_path / "b"], holdout, pack, TABLE).sort("run", "qid")
    assert rows["pool"].to_list() == ["z_np", "z_series"] * 2 and rows["clean"].to_list() == [True, False] * 2
    assert rows["reach_at1"].to_list() == [False, False, True, False] and rows["reach_at5"].to_list() == [True, False, True, False]
    assert rows["reach_rr"].to_list() == pytest.approx([0.5, 0.0, 1.0, 0.0]) and rows["written"].to_list() == [True, False, True, True]
    assert rows["bucket_rr"].to_list() == pytest.approx([1.0, 0.5, 0.5, 1.0])
    from casmi.aligned.holdout import paired

    d = paired(rows, ["pool"]).sort("pool")
    assert d["reach_rr"].to_list() == pytest.approx([-0.5, 0.0]) and d["bucket_rr"].to_list() == pytest.approx([0.5, -0.5])
    with pytest.raises(AssertionError, match="first run"):
        read_rows([tmp_path / "b", tmp_path / "a"], holdout, pack, TABLE)
    fake_run(tmp_path, "c", 100, sha, sha, {10: 2}, [-1.0] * 4)
    report = tmp_path / "c/holdout_bucket/scores/writer.json"
    report.write_text(json.dumps({"step": 90, "trained_holdout": sha, "holdout_sha256": sha}))
    with pytest.raises(AssertionError, match="two checkpoints"):
        read_rows([tmp_path / "c"], holdout, pack, TABLE)
    report.write_text(json.dumps({"step": 100, "trained_holdout": sha, "holdout_sha256": "0" * 64}))
    with pytest.raises(AssertionError, match="another hold-out"):
        read_rows([tmp_path / "c"], holdout, pack, TABLE)
    assert read_rows([tmp_path / "a"], holdout, pack, TABLE, "spelled").height == 2
    with pytest.raises(AssertionError, match="--fill"):  # a read before a respell of the candidates
        read_rows([tmp_path / "a"], holdout, pack, TABLE, "respelled")


def test_a_run_starts_only_from_states_of_its_own_hold_out(tmp_path):
    torch = pytest.importorskip("torch")
    sha = "2800713d" * 8
    plain, held = tmp_path / "plain.pt", tmp_path / "held.pt"
    torch.save({"step": 4}, plain)
    torch.save({"step": 4, "holdout": sha}, held)
    last = tmp_path / "run/last.pt"
    init, branch, state = starting_states(Recipe(init=str(held)), last, sha, "cpu")
    assert init["step"] == 4 and branch is None and state is None
    assert starting_states(Recipe(init=str(held)), last, None, "cpu")[0]  # held-out weights may start a plain run
    with pytest.raises(ValueError, match="initial checkpoint"):  # weights that saw the held-out structures
        starting_states(Recipe(init=str(plain)), last, sha, "cpu")
    with pytest.raises(ValueError, match="trunk"):
        starting_states(Recipe(branch=str(plain)), last, sha, "cpu")
    assert starting_states(Recipe(branch=str(held)), last, sha, "cpu")[1]["step"] == 4
    last.parent.mkdir()
    torch.save({"step": 9, "holdout": sha}, last)
    assert starting_states(Recipe(init=str(plain)), last, sha, "cpu")[2]["step"] == 9  # a resume reads only last.pt
    with pytest.raises(ValueError, match="last.pt"):
        starting_states(Recipe(), last, None, "cpu")


def test_a_reach_only_run_reads_and_pairs_on_reach_with_the_same_clean_population(held, tmp_path):
    path, _, _ = held
    holdout = tmp_path / "read.parquet"
    write_holdout(holdout, [
        {"key": "A" * 14, "kind": "structure", "mol_id": 10, "cell": "z", "np_like": True, "lib": "x", "absent": True, "db_skel": 0},
        {"key": "B" * 14, "kind": "structure", "mol_id": 11, "cell": "z", "np_like": False, "lib": "x", "absent": True, "db_skel": 0}])
    sha, pack = digest(holdout), WriterPack(path)
    fake_run(tmp_path, "graph", 50, sha, sha, {10: 1}, None)
    fake_run(tmp_path, "smiles", 100, sha, sha, {10: 4, 11: 2}, [-1.0, -2.0, -3.0, -1.0])
    rows = read_rows([tmp_path / "graph", tmp_path / "smiles"], holdout, pack, TABLE).sort("run", "qid")
    graph = rows.filter(run="graph")
    assert graph["bucket_rr"].null_count() == 2 and graph["bucket_top1"].null_count() == 2
    assert rows["clean"].to_list() == [True] * 4 and rows["rivals"].to_list() == [1] * 4  # from the shared table
    from casmi.aligned.holdout import paired

    d = paired(rows, ["pool"]).sort("pool")
    assert d["reach_rr"].to_list() == pytest.approx([0.75, -0.5]) and d["bucket_rr"].null_count() == 2


def test_a_sharded_read_merges_into_the_unsharded_files_once_every_shard_is_written(tmp_path):
    from casmi.aligned.score import merge_shards

    table = pl.DataFrame({"qid": [1, 1, 2, 3, 3], "ik14": list("abcde")}).with_row_index("row")
    head = {"run": "r", "step": 9, "lists": "holdout", "trained_holdout": "x", "holdout_sha256": "x", "cands_sha256": "c",
            "queries_unscored": 0}
    for k, qids in enumerate(([1, 3], [2])):
        part = table.filter(pl.col("qid").is_in(qids))
        for name in ("writer_canon", "writer_prior"):
            part.with_columns(score=-pl.col("row").cast(pl.Float64)).write_parquet(tmp_path / f"{name}.shard{k}of2.parquet")
        if k == 0:
            assert not merge_shards(tmp_path, ("writer_canon", "writer_prior"), 2)  # shard 1 has not written its record
        (tmp_path / f"writer.shard{k}of2.json").write_text(json.dumps(head | {
            "rows": part.height, "queries": len(qids), "batches": 1, "scored_rows": {"writer_canon": part.height}, "gpu_s": 2.0,
            "seconds": 3.0}))
    assert merge_shards(tmp_path, ("writer_canon", "writer_prior"), 2)
    merged = pl.read_parquet(tmp_path / "writer_canon.parquet")
    assert merged.columns == ["qid", "ik14", "score"] and merged["score"].to_list() == [0.0, -1.0, -2.0, -3.0, -4.0]
    report = json.loads((tmp_path / "writer.json").read_text())
    assert report["step"] == 9 and report["rows"] == 5 and report["gpu_s"] == 4.0 and report["scored_rows"] == {"writer_canon": 5}
    assert sorted(f.name for f in tmp_path.iterdir()) == ["writer.json", "writer_canon.parquet", "writer_prior.parquet"]


def test_a_relaxed_hold_out_restores_only_its_near_rows_and_admits_its_parent_s_states(held, tmp_path):
    path, _, parent = held
    child = tmp_path / "relaxed.parquet"
    record = relax(parent, child, ["L" * 14], "test", tmp_path / "store")
    assert record["synth"] == str((tmp_path / "store").resolve())
    assert record["restored"] == 1 and record["relaxes"] == digest(parent) and record["sha256"] == digest(child)
    pack = WriterPack(path, child)
    assert set(np.flatnonzero(pack.prior_held)) == HELD_PRIOR and set(np.flatnonzero(pack.synth_held)) == HELD_PRIOR
    assert pack.molecules["train"].to_list() == WriterPack(path, parent).molecules["train"].to_list()
    assert relaxes(child, digest(parent)) and not relaxes(parent, digest(child)) and not relaxes(child, "0" * 64)
    both = tmp_path / "both.parquet"  # a variant's row is near its structure too: held whatever its nearness
    pl.concat([pl.read_parquet(parent), pl.DataFrame([{"key": "K" * 14, "kind": "synth_near", "sim": 0.95}], schema=SCHEMA)]).write_parquet(both)
    with pytest.raises(AssertionError, match="prior variant"):
        relax(both, tmp_path / "bad.parquet", ["K" * 14], "test", tmp_path / "store")
    with pytest.raises(AssertionError, match="synth_near"):
        relax(parent, tmp_path / "bad.parquet", ["Z" * 14], "test", tmp_path / "store")

    trunk, last = tmp_path / "trunk.pt", tmp_path / "run/last.pt"
    torch.save({"step": 4, "holdout": digest(parent)}, trunk)
    assert starting_states(Recipe(branch=str(trunk)), last, digest(child), "cpu", child)[1]["step"] == 4
    assert starting_states(Recipe(init=str(trunk)), last, digest(child), "cpu", child)[0]["step"] == 4
    with pytest.raises(ValueError, match="trunk"):  # the relaxation is checked, not assumed from the path
        starting_states(Recipe(branch=str(trunk)), last, digest(child), "cpu")
    reverse = tmp_path / "reverse.pt"  # a state that drew the restored rows cannot start a run that holds them
    torch.save({"step": 4, "holdout": digest(child)}, reverse)
    with pytest.raises(ValueError, match="trunk"):
        starting_states(Recipe(branch=str(reverse)), last, digest(parent), "cpu", parent)
    last.parent.mkdir()
    torch.save({"step": 9, "holdout": digest(parent)}, last)
    with pytest.raises(ValueError, match="last.pt"):  # a run's own states are of its one file
        starting_states(Recipe(), last, digest(child), "cpu", child)

    t = pl.read_parquet(child)  # a relaxed file that holds anything else apart from its parent is no relaxation
    for other in (t.head(t.height - 1), pl.concat([t, t.head(1).with_columns(key=pl.lit("Z" * 14))])):
        other.write_parquet(child)
        record["sha256"] = digest(child)
        sidecar(child).write_text(json.dumps(record))
        assert not relaxes(child, digest(parent))


def test_a_focus_draws_its_share_of_the_synthesised_rows_and_leaves_the_rest_of_the_stream(held, tmp_path):
    path, synth, parent = held
    child = tmp_path / "relaxed.parquet"
    relax(parent, child, ["L" * 14], "test", synth)
    focus = tmp_path / "focus.npy"
    np.save(focus, np.array([6]))
    c = small_config(sources=2)
    pack = WriterPack(path, child)
    prior = {bytes(pack.prior_tok[pack.prior_off[r]:pack.prior_off[r + 1]]): r for r in range(len(pack.prior_off) - 1)}
    buckets = (Bucket(16, 3, 6, 4),)

    def synthesised(stream, n=40):
        out = []
        for _ in range(n):
            b, buf = next(stream)
            v = Shape(buckets[b], c).views(buf.numpy())
            out.append([prior[strip(v["tokens"][i])] for i in range(buckets[b].queries, buckets[b].evidence)])
        return np.array(out)

    plain = synthesised(iter(Batches(path, c, buckets, synth=synth, holdout=child)))
    every = synthesised(iter(Batches(path, c, buckets, synth=synth, holdout=child, focus=focus, focus_share=1.0)))
    half = synthesised(iter(Batches(path, c, buckets, synth=synth, holdout=child, focus=focus, focus_share=0.5)))
    assert (every == 6).all() and (plain != 6).mean() > 0.5
    swapped = half != plain
    assert 0.3 < swapped.mean() < 0.7 and (half[swapped] == 6).all()  # the rest are the plain stream's rows
    with pytest.raises(AssertionError, match="focus row"):  # under the parent the row has no synthesised spectra
        next(iter(Batches(path, c, buckets, synth=synth, holdout=parent, focus=focus, focus_share=0.5)))
    with pytest.raises(ValueError, match="focus"):
        Batches(path, c, buckets, synth=synth, holdout=child, focus=focus)
    other = tmp_path / "other_store"  # the relaxation is for its own store: another's rows of it are not clean
    shutil.copytree(synth, other)
    with pytest.raises(ValueError, match="relaxes its parent for the synthesised store"):
        Batches(path, c, buckets, synth=other, holdout=child)
    with pytest.raises(ValueError, match="relaxes its parent for the synthesised store"):
        Lists(path, c, synth=other, holdout=child)


def test_focus_shares_give_every_focus_row_the_same_expected_draws():
    bucket_p, synth = np.array([0.8, 0.15, 0.05]), np.array([192, 120, 64])
    n_focus = np.array([15765, 21565, 2115])
    s = focus_shares(0.85, bucket_p, synth, n_focus)
    draws = bucket_p * synth * s / n_focus
    assert np.allclose(draws, draws[0]) and s.max() == pytest.approx(0.85) and s.argmax() == 1
    s = focus_shares(0.5, bucket_p, synth, np.array([10, 0, 5]))  # a bucket without focus rows replaces none
    assert s[1] == 0 and s.max() == pytest.approx(0.5) and np.isclose(bucket_p[0] * synth[0] * s[0] / 10, bucket_p[2] * synth[2] * s[2] / 5)
    assert not focus_shares(0.5, bucket_p, synth, np.zeros(3, np.int64)).any()
