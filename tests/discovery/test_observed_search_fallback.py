import numpy as np
import polars as pl
import pytest

from casmi import chem
from scripts.discovery import observed_search as obs
from scripts.discovery import observed_search_chemistry as arms
from scripts.discovery import observed_search_fallback as fb
from scripts.discovery import refit_spectra_features as fe
from scripts.discovery import rel_ions_encode as rel


def fixture(names, mzs):
    raw = pl.DataFrame(
        [
            dict(
                molecule_id=str(i),
                spectrum_id=str(i),
                precursor_mz=chem.parse_adduct(a).ion_mz(255.0),
                adduct=a,
                collision_energy_ev=[10.0, 30.0],
                ms2_mzs=list(mzs),
                ms2_normalized_intensities=(np.arange(len(mzs)) % 5 + 1.0).tolist(),
            )
            for i, a in enumerate(names)
        ]
    )
    vocab = arms.vocabularies(raw)
    batch = arms.acquisitions(raw, raw["molecule_id"].to_numpy(), vocab["all"])
    return batch, obs.inverse_live.adducts()


def test_ordinary_input_is_bitwise_identical_including_overflow_and_ties():
    b, vocab = fixture(["[M+Na]+", "[M-H]-"], np.arange(10.0, 311.0))
    intact, partition, ions = fb.projections(b, vocab)
    expected = fe.encode(b)
    for a, c, d in zip(intact, partition, expected, strict=True):
        assert np.array_equal(a, d) and np.array_equal(c, d)
    assert np.array_equal(ions, rel.encode(b).values)


@pytest.mark.parametrize(
    "name, unit",
    [("[2M+Na]+", "[M+Na]+"), ("[2M-H]-", "[M-H]-"), ("[M+2H]2+", "[M+H]+"), ("[M-H2]2-", "[M-H]-")],
)
def test_two_loss_references_do_not_replace_observations(name, unit):
    b, vocab = fixture([name], [84.0])
    intact, partition, ions = fb.projections(b, vocab)
    precursor = b.precursor_mz[0]
    a = fb.carrier(name, vocab)
    assert a.unit.name == unit
    assert ions[0, 0, 2] == np.float32(precursor)
    assert ions[0, 0, 1] == np.float32(precursor - 84.0)
    assert ions[0, 0, 6] == vocab.index(unit)
    assert ions[0, 0, 9] == 1
    parent = fe.BASE[3] + round(abs(a.parent.charge) * (precursor - 84))
    split = fe.BASE[3] + round(a.unit.ion_mz(255.0) - 84)
    assert parent in intact[1] and split not in intact[1]
    assert split in partition[1] and parent in partition[1]

    def direct(x):
        return [t for t in x[1] if np.searchsorted(fe.BASE, t, side="right") - 1 not in (1, 3)]

    assert direct(intact) == direct(partition)
    assert fe.BASE[4] + 2550 in direct(intact)


def test_unbalanced_charge_cannot_be_rounded():
    with pytest.raises(ValueError, match="partition"):
        fb.carrier("[M+Na+H]2+", obs.inverse_live.adducts())


def test_slice_and_parallel_layout_keep_an_empty_owner():
    from scripts.discovery import observed_bank
    from scripts.discovery import observed_search_fallback_inputs as inputs
    from scripts.discovery import observed_search_fallback_score as score

    batch, vocab = fixture(["[M-H]-", "[2M-H]-", "[M+2H]2+"], [112.2, 182.1])
    grid = obs.search.Inventory(
        np.array([255.0, 255.001]),
        np.ones((2, 16), np.int16),
        np.array([0, 3, 5]),
        np.array([3, 2]),
    )
    full = obs.search.enumerate_routes(batch, grid, np.empty(0, np.int64))
    live = full.owner < 2
    rows = obs.search.Routes(
        **{
            name: np.array([False, False, True]) if name == "unknown" else getattr(full, name)[live]
            for name in arms.FIELDS
        }
    )
    chosen, keep = inputs.slice_routes(rows, np.array([1, 2]))
    assert chosen.owner.tolist() == [0, 0]
    assert chosen.unknown.tolist() == [False, True]
    assert np.array_equal(keep, rows.owner == 1)
    b, _ = fixture(["[2M-H]-", "[M+2H]2+"], [112.2, 182.1])
    a, c, ions = fb.projections(b, vocab)
    panel = obs.Projection(
        np.array(["a", "b"]),
        np.ones(2),
        np.zeros(2),
        c,
        obs.arrays_as_ions(ions),
        chosen,
        np.empty(0, np.int64),
    ).validate()
    bank = observed_bank.Bank(panel, np.arange(2), grid.off, np.arange(5), chosen.active, np.arange(5), "")
    layout, sparse = score.variant_layout(bank, a)
    assert layout.offsets.tolist() == [0, 5, 5, 10, 10]
    assert np.array_equal(np.diff(sparse[0]), np.r_[np.diff(a[0]), np.diff(c[0])])
    assert layout.rows == 5
    with pytest.raises(ValueError):
        inputs.slice_routes(rows, np.array([1, 0]))
