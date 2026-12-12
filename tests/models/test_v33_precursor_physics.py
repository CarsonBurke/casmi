"""Observed precursor geometry and opt-in scoring, including signed catalogue witnesses."""

from dataclasses import replace

import numpy as np
import pytest

from casmi.chem import parse_adduct
from casmi.physics.precursor_iso_ppm import log_p_ppm, student_t_logpdf
from casmi.retrieval.precursor_hypotheses import (
    ISO_C13_SHIFT,
    OBSERVED_ION_POLICY,
    PrecursorHypConfig,
    generate_precursor_hypotheses,
)
from casmi.v32.c3 import compute_bag_iso_ppm_scores
from casmi.v32.input import CleanQueryBag, CleanScan
from casmi.v32.retrieval import CuratedCatalogue, WholeDBRetriever
from casmi.v33.precursor_policy import check_precursor_policy

ION = PrecursorHypConfig(precursor_physics=OBSERVED_ION_POLICY)


def _bag(pmz, ad, *other_scans):
    x = np.empty(0)
    scans = tuple(CleanScan(x, x, x, x, p, a, (), "timstof") for p, a in ((pmz, ad), *other_scans))
    nm = parse_adduct(ad).neutral_mass(pmz)
    return CleanQueryBag("q", scans, pmz, nm, ad, "timstof", (nm,))


def _hypotheses(bag, cfg):
    return {
        h.hyp_type: h
        for h in generate_precursor_hypotheses(
            neutral_mass=bag.neutral_mass,
            precursor_mz=bag.precursor_mz,
            adduct=bag.adduct,
            neutral_mass_clusters=bag.neutral_mass_clusters,
            cfg=cfg,
        )
    }


def _candidate(hyp, mass=None):
    return dict(
        exact_mass=hyp.neutral_mass if mass is None else mass,
        hyp_neutral_mass=hyp.neutral_mass,
        hyp_adduct=hyp.adduct,
        precursor_hyp_type=hyp.hyp_type,
        is_alt_precursor_hyp=int(hyp.is_alt),
    )


@pytest.mark.parametrize("sigma", [0.5, 2.0, 5.0])
def test_same_observation_has_same_peak_likelihood_for_both_adducts(sigma):
    bag = _bag(164.0342, "[M+H]+")
    hyps = _hypotheses(bag, ION)
    cands = [_candidate(hyps["declared"]), _candidate(hyps["radical_M"])]
    _, old = compute_bag_iso_ppm_scores(bag, cands, None, sigma_ppm=sigma)
    _, ion = compute_bag_iso_ppm_scores(bag, cands, None, sigma_ppm=sigma, precursor_hyp_cfg=ION)
    peak = student_t_logpdf(0.0, scale=sigma)
    np.testing.assert_allclose(old, [peak, 0.0], atol=1.0e-12)
    np.testing.assert_allclose(ion, [peak, peak], atol=1.0e-12)


def test_charge_adjustment_tracks_the_selected_alternative_instead_of_primary():
    bag = _bag(164.0342, "[M+H]+")
    candidate = _candidate(_hypotheses(bag, ION)["radical_M"])
    candidate["charge_adj_mass"] = bag.neutral_mass
    _, ion = compute_bag_iso_ppm_scores(bag, [candidate], None, precursor_hyp_cfg=ION)
    assert ion[0] == pytest.approx(student_t_logpdf(0.0, scale=2.0))


def test_measured_swap_in_ion_space_retains_the_second_carrier():
    # Literal signed DB row from 36577. The second carrier confirms the primary.
    observed = 164.0342
    primary_mass = parse_adduct("[M+H]+").neutral_mass(observed)
    second = parse_adduct("[M+CH2O2-H]-")
    bag = _bag(observed, "[M+H]+", (second.ion_mz(primary_mass), second.name))
    candidate = _candidate(_hypotheses(bag, ION)["na_h_swap"], 141.04259308875)
    candidate["smiles"] = "O=CC1=C(O)CCNC1=O"
    _, q = compute_bag_iso_ppm_scores(
        bag, [candidate], None, ppm_offset=-1.2, sigma_ppm=1.5, precursor_hyp_cfg=ION
    )
    expected = np.mean(
        [
            log_p_ppm(
                scan.precursor_mz,
                parse_adduct(ad).ion_mz(candidate["exact_mass"]),
                delta_ppm_offset=-1.2,
                sigma_ppm=1.5,
            )
            for scan, ad in zip(bag.scans, ("[M+Na]+", second.name), strict=True)
        ]
    )
    assert q[0] == pytest.approx(expected)
    _, primary_only = compute_bag_iso_ppm_scores(
        _bag(observed, "[M+H]+"), [candidate], None, ppm_offset=-1.2, sigma_ppm=1.5, precursor_hyp_cfg=ION
    )
    assert q[0] < primary_only[0] - 10.0


def test_secondary_carrier_is_not_assigned_the_primary_isotope_pick():
    nm = 330.1
    h, na = parse_adduct("[M+H]+"), parse_adduct("[M+Na]+")
    bag = _bag(h.ion_mz(nm) + ISO_C13_SHIFT, h.name, (na.ion_mz(nm), na.name))
    c = _candidate(_hypotheses(bag, ION)["iso_m1"])
    _, q = compute_bag_iso_ppm_scores(bag, [c], None, precursor_hyp_cfg=ION)
    assert q[0] == pytest.approx(student_t_logpdf(0.0, scale=2.0))


def test_multimer_shift_applies_once_per_ion():
    ion = parse_adduct("[2M+Na]+")
    bag = _bag(ion.ion_mz(320.0) + ISO_C13_SHIFT, ion.name)
    hyp = _hypotheses(bag, ION)["iso_m1"]
    assert hyp.neutral_mass == pytest.approx(320.0)
    _, p = compute_bag_iso_ppm_scores(bag, [_candidate(hyp)], None, precursor_hyp_cfg=ION)
    assert p[0] == pytest.approx(student_t_logpdf(0.0, scale=2.0))


def test_overlapping_alt_windows_preserve_non_halogenated_db_candidate():
    # Signed training input and literal isomer-store witness from 36600. No truth labels.
    bag = _bag(727.218, "[M-H]-")
    smiles = b"CC(C)CC(=O)OC1C(C(C(OC1OC2CC(C3CCC45CC(CCC4C3(C2)C)C(=C)C5O)C(=O)O)CO)OS(=O)(=O)O)OS(=O)(=O)O"
    elem = np.zeros((1, 16), dtype=np.int16)
    elem[0, [0, 1, 3, 5]] = [30, 46, 16, 2]
    db = WholeDBRetriever(
        group_mass=np.array([726.2227277444999]),
        group_formula=elem,
        group_off=np.array([0, 1]),
        smiles_heap=np.frombuffer(smiles, np.uint8),
        smiles_off=np.array([0, len(smiles)]),
        ik14=np.array([b"fixture"], "S14"),
        flags=np.zeros(1, np.uint8),
    )
    catalogue = CuratedCatalogue.load(None)
    before = _hypotheses(bag, None)
    after = _hypotheses(bag, ION)
    assert {"radical_M", "iso_m2_hal"} <= before.keys()
    assert set(after) - set(before) == {"iso_m1", "iso_m2_c13"}
    assert db.retrieve(bag, curated=catalogue) == []
    arm = db.retrieve(bag, curated=catalogue, precursor_hyp_cfg=ION)
    assert [(c["smiles"], c["precursor_hyp_type"], c["formula"]) for c in arm] == [
        (smiles.decode(), "iso_m2_c13", "C30H46O16S2")
    ]
    off = replace(ION, enable_alt_hypotheses=False)
    assert db.retrieve(bag, curated=catalogue, precursor_hyp_cfg=off) == []
    with pytest.raises(ValueError, match="declared-only"):
        compute_bag_iso_ppm_scores(bag, arm, None, precursor_hyp_cfg=off)


def test_opt_in_must_be_explicit_in_replay_and_report():
    new = {"precursor_physics": OBSERVED_ION_POLICY, "n_alt_pass1": 1}
    check_precursor_policy(False, {}, {})
    check_precursor_policy(False, new, new, precursor_physics=OBSERVED_ION_POLICY)
    for policy, report, expected in [
        (new, new, None),
        (new, {}, OBSERVED_ION_POLICY),
        ({}, new, OBSERVED_ION_POLICY),
    ]:
        with pytest.raises(ValueError, match="physics"):
            check_precursor_policy(False, policy, report, precursor_physics=expected)
    with pytest.raises(ValueError, match="physics"):
        PrecursorHypConfig(precursor_physics="invalid")
