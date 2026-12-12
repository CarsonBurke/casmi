"""Synthetic scans through the actual serving reader, filters and ion likelihood."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from casmi.chem import formula_mass, formula_vector, parse_adduct, parse_formula
from casmi.physics.precursor_iso_ppm import DM_CL37, student_t_logpdf
from casmi.retrieval.precursor_hypotheses import (
    ISO_C13_SHIFT,
    OBSERVED_ION_POLICY,
    PrecursorHypConfig,
    generate_precursor_hypotheses,
    observed_ion_log_ppm,
)
from casmi.v32.input import group_rows_to_bags
from scripts.discovery.precursor_contract import hypotheses
from scripts.v33.precursor_support import db_spans

ATOMS = parse_formula("C20H32O8")
MASS = formula_mass(ATOMS)
ION = PrecursorHypConfig(precursor_physics=OBSERVED_ION_POLICY)


def bag(*scans):
    rows = [
        dict(molecule_id="synthetic", adduct=ad, precursor_mz=mz, collision_energy_ev=10 + i)
        for i, (ad, mz) in enumerate(scans)
    ]
    return group_rows_to_bags(rows)[0]


def original(b):
    return generate_precursor_hypotheses(
        neutral_mass=b.neutral_mass,
        precursor_mz=b.precursor_mz,
        adduct=b.adduct,
        neutral_mass_clusters=b.neutral_mass_clusters,
        cfg=ION,
    )


def spans(h):
    store = SimpleNamespace(
        group_mass=np.array([MASS]),
        group_formula=formula_vector(ATOMS)[None, :],
        group_off=np.array([0, 1]),
    )
    return db_spans(store, np.empty(0, dtype=np.int64), h)


def test_primary_isotope_does_not_inherit_the_dominant_secondary_cluster():
    h = parse_adduct("[M+H]+")
    primary = h.ion_mz(MASS) + ISO_C13_SHIFT
    secondary = MASS + 0.05
    b = bag(
        (h.name, primary),
        ("[M+Na]+", parse_adduct("[M+Na]+").ion_mz(secondary)),
        ("[M+FA-H]-", parse_adduct("[M+CH2O2-H]-").ion_mz(secondary)),
    )
    assert b.adduct == h.name
    assert b.neutral_mass_clusters[0] == pytest.approx(secondary)
    old, new = original(b), hypotheses(b)
    assert [q for q in old if not q.is_alt] == [q for q in new if not q.is_alt]
    before = next(q for q in old if q.hyp_type == "iso_m1")
    after = next(q for q in new if q.hyp_type == "iso_m1")
    assert not spans(before)
    assert spans(after) == ((0, 1),)
    assert after.neutral_mass == pytest.approx(MASS, abs=1e-12)
    # Check just the primary residual. The two conflicting secondary scans
    # remain independent evidence if the complete bag is scored.
    scores = observed_ion_log_ppm(
        replace(b, scans=b.scans[:1]),
        np.array([before.neutral_mass, after.neutral_mass]),
        after.hyp_type,
        after.adduct,
        ppm_offset=0.0,
        sigma_ppm=2.0,
    )
    assert scores[0] < scores[1] == pytest.approx(student_t_logpdf(0.0, scale=2.0))


@pytest.mark.parametrize("ad", ["[M+Cl]-", "[M-H]-", "[M+FA-H]-"])
def test_halogen_can_come_from_the_carrier_only_when_present(ad):
    carrier = parse_adduct("[M+CH2O2-H]-" if ad == "[M+FA-H]-" else ad)
    b = bag((ad, carrier.ion_mz(MASS) + DM_CL37))
    before = next(q for q in original(b) if q.hyp_type == "iso_m2_hal")
    after = next(q for q in hypotheses(b) if q.hyp_type == "iso_m2_hal")
    assert not spans(before)
    assert bool(spans(after)) == (ad == "[M+Cl]-")
    assert replace(after, elem_filter="hal") == before


@pytest.mark.parametrize("ad", ["[M+H]+", "[M+Na]+", "[M+FA-H]-", "[2M+Na]+", "[M+2H]2+"])
def test_one_measured_carrier_preserves_original_channels_and_shift_units(ad):
    carrier = parse_adduct("[M+CH2O2-H]-" if ad == "[M+FA-H]-" else ad)
    b = bag((ad, carrier.ion_mz(MASS) + ISO_C13_SHIFT / abs(carrier.charge)))
    assert hypotheses(b) == original(b)
    carbon = next(q for q in hypotheses(b) if q.hyp_type == "iso_m1")
    assert carbon.neutral_mass == pytest.approx(MASS, abs=1e-12)


def test_missing_primary_never_borrows_secondary_mz():
    b = bag(("[M+H]+", None), ("[M+FA-H]-", parse_adduct("[M+CH2O2-H]-").ion_mz(MASS)))
    assert b.adduct == "[M+H]+" and b.precursor_mz is not None
    assert any(q.hyp_type == "na_h_swap" for q in original(b))
    assert hypotheses(b) == [q for q in original(b) if not q.is_alt]


def test_inferred_polarity_fallback_cannot_trigger_alternates():
    b = bag(("unknown", 410.0))
    assert b.adduct == "[M+H]+" and not b.scans[0].adduct_parseable
    assert any(q.hyp_type == "na_h_swap" for q in original(b))
    assert hypotheses(b) == [q for q in original(b) if not q.is_alt]


def test_secondary_declared_coverage_and_disabled_policy_are_respected():
    b = bag(
        ("[M+H]+", parse_adduct("[M+H]+").ion_mz(MASS) + ISO_C13_SHIFT),
        ("[M+Na]+", parse_adduct("[M+Na]+").ion_mz(MASS)),
    )
    assert any(not q.is_alt and spans(q) for q in hypotheses(b))
    assert all(q.hyp_type != "iso_m1" for q in hypotheses(b))
    disabled = PrecursorHypConfig(enable_alt_hypotheses=False)
    assert hypotheses(b, cfg=disabled) == [q for q in original(b) if not q.is_alt]
    with pytest.raises(ValueError, match="observed-ion"):
        hypotheses(b, cfg=PrecursorHypConfig())
