import polars as pl

from casmi.studies.holders import (
    ELEMENTS,
    cell_transfer,
    element_counts,
    neighbourhood,
    one_exchange,
    pack,
    transfer_weights,
    weighted,
)

H = "[H]*"


def hashed(frame: pl.DataFrame, cols: tuple[str, ...]) -> pl.DataFrame:
    return frame.with_columns(pl.col(c).hash(seed=0).alias(f"{c}_h") for c in cols)


def test_element_counts_reads_two_letter_elements_and_implicit_ones():
    t = pl.DataFrame({"f": ["C6H12O6", "CH3Cl", "C2H5Br", "ClH"]}).select(element_counts(pl.col("f")))
    assert t.row(0, named=True)["_C"] == 6 and t.row(0, named=True)["_O"] == 6
    assert t.row(1, named=True) == {"_C": 1, "_H": 3, "_N": 0, "_O": 0, "_P": 0, "_S": 0, "_F": 0, "_Cl": 1, "_Br": 0, "_I": 0}
    assert t.row(2, named=True)["_Br"] == 1 and t.row(2, named=True)["_C"] == 2
    assert t.row(3, named=True)["_C"] == 0 and t.row(3, named=True)["_Cl"] == 1


def test_pack_is_null_for_negative_counts():
    cols = [pl.lit(v) for v in (1, -1, 0, 0, 0, 0, 0, 0, 0, 0)]
    assert len(cols) == len(ELEMENTS)
    assert pl.select(pack(cols)).item() is None


def test_one_exchange_kinds_and_the_truths_own_key():
    # Truth T = core A carrying substituent "*O" (and core B carrying H). World: seed 0 carries A with "*C"
    # (exchanged), seed 1 carries A with H (truth's group removed in the seed: "added"), seed 2 has T's own key,
    # seed 3 carries core B with "*X" where T has H on B ("removed"), seed 4 shares A with the same group (shared only).
    truth = hashed(pl.DataFrame({"tid": [7, 7], "key": ["T", "T"], "core": ["A", "B"], "sub": ["*O", H],
                                 "free": ["Af", None], "n_core": [10, 11], "n_sub": [1, 0]}), ("key", "core", "sub", "free"))
    tc = truth.select("tid", "key_h", "core_h", "sub_h", "free_h", "n_core", "n_sub")
    world = hashed(pl.DataFrame({"seed": [0, 1, 2, 3, 4], "core": ["A", "A", "A", "B", "A"],
                                 "sub": ["*C", H, "*O", "*C", "*O"], "free": ["Af", None, "Af", "Bf", "Af"]}),
                   ("core", "sub", "free")).select("seed", "core_h", "sub_h", "free_h")
    mols = hashed(pl.DataFrame({"seed": [0, 1, 2, 3, 4], "key": ["a", "b", "T", "c", "d"]}), ("key",)).select("seed", "key_h")
    vocab = hashed(pl.DataFrame({"sub": ["*O", "*C", H]}), ("sub",)).select("sub_h")
    got = one_exchange(tc, world, mols, vocab)
    kinds = {(r["seed"], r["kind"]) for r in got.iter_rows(named=True)}
    assert (0, "exchanged") in kinds and (1, "added") in kinds and (3, "removed") in kinds
    assert (4, "shared") in kinds and not any(k[1] != "shared" for k in kinds if k[0] == 4)
    assert not any(seed == 2 for seed, _ in kinds)


def test_neighbourhood_counts_vocabulary_substituents_completing_the_formula():
    # Truth C3H8O. Holder 0 has two cuts: core C3H7 (needs H1O1: one vocabulary entry) and core C2H5 (needs
    # C1H3O1: two vocabulary entries of that formula).
    code = lambda f: pl.select(pack(element_counts(pl.lit(f)))).item()  # noqa: E731
    holders = pl.DataFrame({"tid": [1], "seed": [0], "kind": ["exchanged"]})
    world = pl.DataFrame({"seed": [0, 0], "core_h": [11, 12], "core_code": [code("C3H7"), code("C2H5")]},
                         schema_overrides={"core_code": pl.UInt64, "core_h": pl.UInt64})
    vocab = pl.DataFrame({"sub_code": [code("HO"), code("CH3O"), code("CH3O"), code("CH3")]}, schema_overrides={"sub_code": pl.UInt64})
    truth = pl.DataFrame({"tid": [1], "f": ["C3H8O"]}).select("tid", *element_counts(pl.col("f")))
    nb = neighbourhood(holders, world, vocab, truth)
    assert nb.row(0, named=True)["pairs"] == 3 and nb.row(0, named=True)["cores"] == 2


def test_transfer_weights_match_the_m4_stratum_mix_and_weighted_medians_put_misses_last(tmp_path):
    # M4: three truths in stratum (one holder, tc .5), one in (2-4 holders, tc .95). S: one truth in the first stratum,
    # two in the second. Each S truth's weight is its stratum's M4 share split over the stratum's S truths.
    pl.DataFrame({"tid": [0, 1, 2, 3, 3], "seed": [0, 1, 2, 3, 4], "tc": [.5, .5, .5, .95, .2]}).write_parquet(tmp_path / "m4_h1_tanimoto.parquet")
    pl.DataFrame({"tid": [10, 11, 11, 12, 12], "seed": [0, 1, 2, 3, 4], "tc": [.5, .95, .1, .9, .95]}).write_parquet(tmp_path / "s_h1_tanimoto.parquet")
    w = transfer_weights(tmp_path, pl.Series([10, 11, 12])).sort("tid")
    assert w["w"].to_list() == [0.75, 0.125, 0.125]
    best = w.with_columns(rank=pl.Series([None, 3.0, 1.0]))
    got = weighted(best)
    assert got["hit@1"] == 0.125 and got["hit@10"] == 0.25 and got["median"] is None


def test_cell_transfer_weighs_s_cell_rates_by_m4_mass_and_pools_empty_cells_by_indexed_bin():
    # S: cell (a, 0) has ranks 1 and 50 (hit@1 .5); cell (a, 5+) rank 1; cell (b, 0) rank 30. M4 cell (b, 5+) has no
    # S truth and takes the pooled 5+ rate (hit@1 1).
    best = pl.DataFrame({"stratum": ["a", "a", "a", "b"], "indexed": ["0", "0", "5+", "0"], "rank": [1.0, 50.0, 1.0, 30.0]})
    m4 = pl.DataFrame({"stratum": ["a", "a", "b", "b"], "indexed": ["0", "5+", "0", "5+"], "mass": [.4, .1, .3, .2]})
    rates, empty = cell_transfer(best, m4)
    assert abs(rates["hit@1"] - (.4 * .5 + .1 * 1 + .3 * 0 + .2 * 1)) < 1e-9
    assert abs(rates["hit@100"] - 1.0) < 1e-9 and abs(empty - .2) < 1e-9
