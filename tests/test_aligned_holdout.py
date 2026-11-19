"""A writer hold-out on small fixtures (CPU): no held-out key reaches a training query, a prior row, a synthesised
row, a template or a list; the build's nearest-structure scan; the read's queries and bucket ranks."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from test_aligned_writer import LIST_PRIOR, VOCAB, small_config, write_pack, write_synth

from casmi.aligned.holdout import (
    SCHEMA,
    Holdout,
    bucket_ranks,
    identical,
    nearest_of,
    queries,
    skeleton_matches,
    spectrum_hashes,
)
from casmi.aligned.pack import ROLE_TRAIN, WriterPack, write_index
from casmi.aligned.wdata import Batches, Bucket, ListBucket, Lists, Shape, Templates, train_role_only
from casmi.aligned.wtrain import same_holdout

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


def test_one_measurement_is_its_precursor_and_peak_positions_bit_for_bit():
    off = np.array([0, 2, 4, 6, 7])
    mz = np.array([50.0, 60.0, 50.0, 60.0, 50.0, 60.0, 50.0], np.float32)
    w = np.array([1.0, 0.5, 1.0, 0.5, 1.0, 0.25, 1.0], np.float32)
    pmz = np.array([100.0, 100.0, 100.0, 100.0])
    h = spectrum_hashes(off, mz.view(np.uint32), pmz.view(np.uint64))
    assert h[0] == h[1] == h[2] and h[3] != h[0]  # 2 differs in a weight, 3 in its peaks
    pack = SimpleNamespace(peak_off=off, p_mz=mz, p_w=w, s_pmz=pmz)
    assert identical(pack, 0, 1) and identical(pack, 0, 2) and not identical(pack, 0, 3)  # weights: one measurement
    pack.s_pmz = np.array([100.0, 100.5, 100.0, 100.0])
    assert not identical(pack, 0, 1)


def test_skeleton_matches_take_the_formula_and_heavy_atom_graph_alike():
    from casmi.structure.skeleton import skeleton_digest

    rows = pl.DataFrame({"smiles": ["C=C(C)O", "CCC=O", "COC=C", "CC(C)=O", "CC(C)N"], "formula": ["C3H6O"] * 4 + ["C3H9N"]})
    targets = pl.DataFrame({"key": ["X" * 14], "formula": ["C3H6O"], "skel": pl.Series([skeleton_digest("CC(C)=O")], dtype=pl.UInt64)})
    m = skeleton_matches(rows, targets, 1)
    assert m["i"].to_list() == [0, 3] and m["of"].to_list() == ["X" * 14] * 2
