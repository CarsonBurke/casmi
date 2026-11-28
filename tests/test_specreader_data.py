import numpy as np

from casmi.chem import formula_vector, parse_adduct, parse_formula
from casmi.specworld import specreader_data as sd


def _ion(formula, adduct="[M+H]+"):
    return sd.ion_formula(formula_vector(parse_formula(formula)), parse_adduct(adduct))


def _mass(counts, charge=1):
    return float(np.dot(counts, sd.MASSES)) - charge * sd.ELECTRON


def _store(peaks):
    off = np.r_[0, np.cumsum([len(p) for p in peaks])].astype(np.int64)
    mz = np.concatenate([np.asarray([m for m, _ in p]) for p in peaks]).astype(np.float64)
    it = np.concatenate([np.asarray([i for _, i in p]) for p in peaks]).astype(np.float32)
    return off, mz, it


def _build(peaks, ion, charge=1, high_res=True):
    off, mz, it = _store(peaks)
    pmz = _mass(ion, charge)
    return sd.build_units(off, mz, it, np.array([0, len(peaks)]), np.arange(len(peaks)), np.array([pmz]),
                          ion[None].astype(np.int16), np.array([charge]), np.array([high_res]),
                          np.zeros(1, np.int64), np.array([0, 1]), np.array([7]))


def test_annotation_decodes_to_the_exact_fragment_and_merges_acquisitions():
    ion = _ion("C9H10N2O")  # [M+H]+ = C9H11N2O+
    frag = formula_vector(parse_formula("C7H7O"))
    peaks = [[(_mass(frag), 100.0), (_mass(ion), 40.0)], [(_mass(frag) + 1e-4, 10.0)]]
    mz, inten, aidx, aerr, an, dmz, didx, npk = _build(peaks, ion)
    assert npk[0] == 2
    p = int(np.argmin(np.abs(mz[0, :2] - _mass(frag))))
    assert inten[0, p, 0] == 1.0 and abs(inten[0, p, 1] - 1.0) < 1e-6  # each acquisition normalised to its top
    counts = sd.decode(aidx[0, p], ion)
    assert (counts[0] == frag).all() and abs(aerr[0, p, 0]) < 1.0
    assert an[0, p] >= 1
    whole = sd.decode(aidx[0, 1 - p], ion)[0]
    assert (whole == ion).all()


def test_decoys_avoid_observed_peaks_and_stay_in_lattice():
    ion = _ion("C15H24O5")
    frag = formula_vector(parse_formula("C10H13O2"))
    _, _, _, _, _, dmz, didx, _ = _build([[(_mass(frag), 5.0), (_mass(ion), 9.0)]], ion)
    live = didx[0] >= 0
    assert live.sum() == sd.DECOYS
    counts = sd.decode(didx[0, live], ion)
    assert (counts <= ion).all()
    masses = counts.astype(np.float64) @ sd.MASSES - sd.ELECTRON
    assert np.allclose(masses, dmz[0, live])
    assert np.abs(dmz[0, live] - _mass(frag)).min() > 0.002


def test_split_acquisitions_spans_energy_range():
    units = sd.split_acquisitions(np.arange(10), np.arange(10, dtype=float) * 10)
    assert [len(u) for u in units] == [4, 3, 3]
    assert sorted(np.concatenate(units)) == list(range(10))
    assert units[0].tolist() == [0, 3, 6, 9]


def test_negative_mode_electron_sign():
    ion = _ion("C6H12O6", "[M-H]-")
    frag = formula_vector(parse_formula("C3H5O3"))
    mz, _, aidx, _, _, _, _, _ = _build([[(_mass(frag, -1), 10.0)]], ion, charge=-1)
    assert (sd.decode(aidx[0, 0, :1], ion)[0] == frag).all()


def test_ion_mass_exact_under_autocast():
    """Regression: a matmul under bf16 autocast rounded precursor m/z to 2 Da steps above 256 Da."""
    import torch

    from casmi.specworld.specreader_batch import ion_mass

    counts = torch.as_tensor(np.stack([formula_vector(parse_formula(f)) for f in ("C22H25N2O8", "C40H57O20")]))
    charge = torch.tensor([1, 1])  # [M+H]+ ions of 444 and 872 Da
    exact = (counts.double() * torch.as_tensor(np.asarray(sd.MASSES, np.float64))).sum(-1) - sd.ELECTRON
    with torch.autocast("cpu", dtype=torch.bfloat16):
        got = ion_mass(counts, charge)
    assert got.dtype == torch.float32
    assert torch.allclose(got.double(), exact, atol=1e-4)


def test_deployment_view_keeps_one_acquisition_in_slot_zero():
    import math

    import torch

    from casmi.specworld.specreader_batch import deployment_view

    inten = torch.tensor([[[1., .5, 0, 0], [0, .2, 0, 0], [.3, 0, 0, 0]]])
    ce = torch.tensor([[[20., 20, 1], [40, 40, 1], [math.nan] * 3, [math.nan] * 3]])
    u = {"intensity": inten, "slot_ce": ce, "n_slots": torch.tensor([2], dtype=torch.int8),
         "valid": torch.ones(1, 3, dtype=torch.bool)}
    seen = set()
    for seed in range(20):
        v = deployment_view(u, 1., 0., torch.Generator().manual_seed(seed))
        assert v["n_slots"].item() == 1 and v["intensity"][..., 1:].abs().sum() == 0
        assert torch.equal(v["valid"], v["intensity"][..., 0] > 0)
        assert torch.isnan(v["slot_ce"][0, 1:]).all()
        seen.add(v["slot_ce"][0, 0, 0].item())
    assert seen == {20., 40.}
    same = deployment_view(u, 0., 0.)
    assert torch.equal(same["intensity"], inten) and torch.equal(same["valid"], u["valid"])
    assert torch.isnan(deployment_view(u, 0., 1.)["slot_ce"]).all()
