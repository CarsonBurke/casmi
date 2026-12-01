"""Unit tests for stoichiometric gating and exact mass accuracy in Phase 0 RichLosses audit."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from casmi.chem import ELECTRON, MONOISOTOPIC
from casmi.e2s.gpumatch import SCALE
from casmi.forward.data import M_H, M_H2O
from scripts.forward_v6.phase0_audit import CANDIDATE_LOSSES, NeutralLossSpec, _match_column_mask


def _run_single(
    *,
    c: int,
    h: int,
    n: int,
    o: int,
    loss: NeutralLossSpec,
    h_shift: int = 0,
    carrier_k: int = 0,
    charge: int = 1,
    carrier_mass: float = float("nan"),
    carrier_h: int = 0,
    dmz_err: float = 0.0,
) -> tuple[bool, int]:
    mass = c * MONOISOTOPIC["C"] + h * MONOISOTOPIC["H"] + n * MONOISOTOPIC["N"] + o * MONOISOTOPIC["O"]
    delta = (1.0 if charge > 0 else -1.0) * M_H if carrier_k == 0 else carrier_mass
    expected_mz = mass + h_shift * M_H - loss.mass + delta - charge * ELECTRON
    pmz = mass + delta - charge * ELECTRON + 50.0  # safely above fragment

    row_spec = torch.tensor([0, 1], dtype=torch.int64)
    row_mass = torch.tensor([mass, 0.0], dtype=torch.float64)
    row_key = row_spec.to(torch.float64) * SCALE + row_mass
    row_c = torch.tensor([c, 0], dtype=torch.int32)
    row_h = torch.tensor([h, 0], dtype=torch.int32)
    row_n = torch.tensor([n, 0], dtype=torch.int32)
    row_o = torch.tensor([o, 0], dtype=torch.int32)
    row_p = torch.zeros(2, dtype=torch.int32)
    row_s = torch.zeros(2, dtype=torch.int32)

    peak_spec = torch.tensor([0], dtype=torch.int64)
    peak_mz = torch.tensor([expected_mz + dmz_err], dtype=torch.float64)
    peak_tol = torch.tensor([max(30e-6 * expected_mz, 0.003)], dtype=torch.float64)
    spec_charge = torch.tensor([charge, 0], dtype=torch.int64)
    spec_carrier_mass = torch.tensor([carrier_mass, float("nan")], dtype=torch.float64)
    spec_carrier_h = torch.tensor([carrier_h, 0], dtype=torch.int64)
    spec_pmz = torch.tensor([pmz, 0.0], dtype=torch.float64)
    spec_valid = torch.tensor([True, False], dtype=torch.bool)

    hit, n_edges = _match_column_mask(
        row_key,
        row_mass,
        row_c,
        row_h,
        row_n,
        row_o,
        row_p,
        row_s,
        peak_spec,
        peak_mz,
        peak_tol,
        spec_charge,
        spec_carrier_mass,
        spec_carrier_h,
        spec_pmz,
        spec_valid,
        h_shift=h_shift,
        loss_mass=loss.mass,
        dc=loss.c,
        dh_loss=loss.h,
        dn=loss.n,
        do=loss.o,
        dp=loss.p,
        ds=loss.s,
        carrier_k=carrier_k,
    )
    return bool(hit[0].item()), int(n_edges.item())


def test_stoichiometric_gating_oxygen_and_nitrogen():
    by_name = {s.name: s for s in CANDIDATE_LOSSES}
    co = by_name["CO"]
    co2 = by_name["CO2"]
    nh3 = by_name["NH3"]
    h2o = NeutralLossSpec("H2O", h=2, o=1)

    # Pure hydrocarbon C10H16 (0 O, 0 N): MUST reject CO, CO2, H2O, NH3
    for loss in (co, co2, h2o, nh3):
        hit, n = _run_single(c=10, h=16, n=0, o=0, loss=loss)
        assert not hit and n == 0, f"Hydrocarbon must not lose {loss.name}"

    # C10H16O1 (1 O, 0 N): allows CO & H2O, MUST reject CO2 & NH3
    assert _run_single(c=10, h=16, n=0, o=1, loss=co) == (True, 1)
    assert _run_single(c=10, h=16, n=0, o=1, loss=h2o) == (True, 1)
    assert _run_single(c=10, h=16, n=0, o=1, loss=co2) == (False, 0)
    assert _run_single(c=10, h=16, n=0, o=1, loss=nh3) == (False, 0)

    # C10H16O2 (2 O, 0 N): allows CO2, still rejects NH3
    assert _run_single(c=10, h=16, n=0, o=2, loss=co2) == (True, 1)
    assert _run_single(c=10, h=16, n=0, o=2, loss=nh3) == (False, 0)

    # C10H15N1O2 (1 N, 2 O): allows NH3 and CO2
    assert _run_single(c=10, h=15, n=1, o=2, loss=nh3) == (True, 1)
    assert _run_single(c=10, h=15, n=1, o=2, loss=co2) == (True, 1)


def test_carrier_gating_and_mass_tolerance():
    co = next(s for s in CANDIDATE_LOSSES if s.name == "CO")
    na_mass = MONOISOTOPIC["Na"]

    # Carrier channel k=1 with NaN carrier_mass MUST be invalid
    assert _run_single(c=10, h=16, n=0, o=2, loss=co, carrier_k=1, carrier_mass=float("nan")) == (False, 0)
    # Carrier channel k=1 with Na+ carrier_mass MUST match exact [F - CO + Na]+
    assert _run_single(c=10, h=16, n=0, o=2, loss=co, carrier_k=1, carrier_mass=na_mass, carrier_h=0) == (True, 1)
    # Out-of-tolerance peak (+0.02 Da > 30 ppm) MUST be rejected
    assert _run_single(c=10, h=16, n=0, o=2, loss=co, carrier_k=1, carrier_mass=na_mass, dmz_err=0.02) == (False, 0)


def test_exact_neutral_loss_masses():
    by_name = {s.name: s for s in CANDIDATE_LOSSES}
    assert abs(by_name["CO"].mass - 27.9949146) < 1e-5
    assert abs(by_name["CO2"].mass - 43.9898292) < 1e-5
    assert abs(by_name["NH3"].mass - 17.0265491) < 1e-5
    assert abs(by_name["CH3OH"].mass - 32.0262147) < 1e-5
    assert abs(by_name["HCOOH"].mass - 46.0054793) < 1e-5
    assert abs(by_name["C2H4O2"].mass - 60.0211294) < 1e-5
    assert abs(by_name["3H2O"].mass - 3.0 * M_H2O) < 1e-9
