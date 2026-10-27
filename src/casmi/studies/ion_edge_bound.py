"""Conservative forward ion-match counts using only masses and raw peak m/z.

For a source-pinned ion law, every actual retained peak is a raw-array entry and
its valid item column occurs in the superset below. Invalid H/O, water-loss and
precursor cases are deliberately retained. Equal formula masses, item-column deltas and raw peaks retain their
multiplicity; equal carrier values across alternative vocabulary slots may merge. This is an input-validity-conditional cost bound, not permission,
packed-graph equivalence, model readiness or a tightness guarantee.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from casmi.chem import ELECTRON, MONOISOTOPIC, adduct_carrier, formula_mass, parse_adduct

MAX_ABS = 1e6
EPSILON = 1e-6
TOL_PPM = 30.0
TOL_ABS = 0.003
M_H = MONOISOTOPIC["H"]
M_WATER = 2 * M_H + MONOISOTOPIC["O"]
# At most 64 FP64 operations, all intermediate magnitudes below 3e6, cover
# item construction, delta construction, tolerance and both search endpoints.
# gamma_64*3e6 < 2.14e-8: EPSILON is larger by over 46x. Source admission must
# retain this arithmetic and defaults; fast-math or a changed law needs review.
_U = np.finfo(np.float64).eps / 2
ROUNDING_CEILING = 64 * _U / (1 - 64 * _U) * 3e6
assert ROUNDING_CEILING < EPSILON


@dataclass(frozen=True, slots=True, init=False)
class IonSuperset:
    """Factory-only immutable column multiset derived from pinned vocabulary bytes."""

    deltas: tuple[float, ...]
    vocabulary_sha256: str
    vocabulary_names: tuple[str, ...]
    finite_carriers: tuple[float, ...]
    vocabulary_carriers: tuple[float | None, ...]
    vocabulary_charges: tuple[int, ...]
    proton_deltas: tuple[tuple[float, ...], ...]
    carrier_deltas: tuple[tuple[tuple[float, ...], ...], ...]

    def __new__(cls):
        raise TypeError("use IonSuperset.from_vocabulary with a pinned byte seal")

    @classmethod
    def from_vocabulary(cls, data: bytes, expected_sha256: str, *, expected_count: int = 22):
        if type(data) is not bytes or hashlib.sha256(data).hexdigest() != expected_sha256:
            raise ValueError("adduct vocabulary byte seal mismatch")
        if not (0 < M_H < 2 and 0 < M_WATER < 20 and abs(ELECTRON) < 0.001):
            raise ValueError("ion-law constants outside rounding proof domain")
        names = tuple(data.decode("utf-8").splitlines())
        if (
            type(expected_count) is not int
            or expected_count < 1
            or len(names) != expected_count
            or any(not name or name != name.strip() for name in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("exact nonempty unique adduct vocabulary required")
        carrier_slots, charges = [], []
        for name in names:
            adduct = parse_adduct(name)
            if adduct is None:
                raise ValueError("unrecognized adduct in source vocabulary")
            charges.append(adduct.charge)
            _, carrier = adduct_carrier(name)
            if carrier is not None:
                value = formula_mass(carrier)
                if not np.isfinite(value) or abs(value) > MAX_ABS:
                    raise ValueError("carrier outside finite FP64 proof domain")
                carrier_slots.append(value)
            else:
                carrier_slots.append(None)
        # Vocabulary slots are alternatives across acquisitions. ONE actual
        # spectrum has one fixed carrier c, so duplicate equal c values may
        # share an alternative. Within that spectrum each (charge,h,loss,k)
        # column maps injectively to a separate row: never deduplicate deltas.
        carriers = tuple(dict.fromkeys(c for c in carrier_slots if c is not None))

        def states(charge, carrier):
            values = tuple(
                float(h * M_H - loss * M_WATER + carrier - charge * ELECTRON)
                for h in range(-3, 4)
                for loss in range(3)
            )
            if any(not np.isfinite(d) or abs(d) > MAX_ABS for d in values):
                raise ValueError("ion delta outside finite FP64 proof domain")
            return values

        proton = tuple(states(q, q * M_H) for q in (-1, 1))
        alternatives = tuple(tuple(states(q, c) for c in carriers) for q in (-1, 1))
        deltas = tuple(d for i in range(2) for group in (proton[i], *alternatives[i]) for d in group)
        result = object.__new__(cls)
        for field, value in (
            ("deltas", tuple(deltas)),
            ("vocabulary_sha256", expected_sha256),
            ("vocabulary_names", names),
            ("finite_carriers", tuple(carriers)),
            ("vocabulary_carriers", tuple(carrier_slots)),
            ("vocabulary_charges", tuple(charges)),
            ("proton_deltas", proton),
            ("carrier_deltas", alternatives),
        ):
            object.__setattr__(result, field, value)
        return result


def _domain(values, name):
    array = np.asarray(values)
    if array.dtype != np.float64 or array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional original FP64 array")
    if not np.isfinite(array).all() or np.any(np.abs(array) > MAX_ABS):
        raise ValueError(f"{name} outside finite abs<=1e6 proof domain")
    return array


def _family_total(base, peaks, deltas, peak_chunk, delta_chunk):
    """Count one fixed (charge,carrier-slot) state family across ALL raw peaks."""
    deltas = np.asarray(deltas, np.float64)
    total = 0
    for start in range(0, len(peaks), peak_chunk):
        p = peaks[start : start + peak_chunk, None]
        w = np.maximum(TOL_PPM * 1e-6 * p, TOL_ABS)
        for column in range(0, len(deltas), delta_chunk):
            d = deltas[None, column : column + delta_chunk]
            lower = np.nextafter(p - w - d - EPSILON, -np.inf)
            upper = np.nextafter(p + w - d + EPSILON, np.inf)
            n = np.searchsorted(base, upper, side="right") - np.searchsorted(base, lower, side="left")
            total += int(n.sum(dtype=np.int64))
    return total


def ion_edge_bound_detail(base_masses, raw_mz, law: IonSuperset, *, peak_chunk=128, delta_chunk=64):
    """Maximum fixed-adduct bound, AFTER summing every raw peak and item state.

    For actual fixed charge q/carrier c, each h/loss/k column injects into
    P_q + C_qc. Invalid chemistry/precursor cases only remove edges; intensity
    selection only removes raw-array entries. Thus actual_count <= this SUM for
    its ONE actual alternative <= max_q,c SUM. Alternatives across vocabulary
    slots are never added or chosen independently per peak.

    Under the pinned source/FP64/domain contract, item construction, b+delta,
    tolerance and endpoint errors total less than EPSILON. Outward nextafter
    adds a conservative endpoint step. No formulas/deltas/raw peaks are deduped.
    """
    if not isinstance(law, IonSuperset):
        raise ValueError("a source-pinned IonSuperset is required")
    if (
        type(peak_chunk) is not int
        or type(delta_chunk) is not int
        or min(peak_chunk, delta_chunk) < 1
        or peak_chunk * delta_chunk > 1048576
    ):
        raise ValueError("positive integer chunks with at most1048576 interval cells required")
    base = _domain(base_masses, "formula masses")
    peaks = _domain(raw_mz, "raw m/z")
    if len(base) * len(peaks) * len(law.deltas) > np.iinfo(np.int64).max:
        raise ValueError("edge-count sum exceeds int64 proof domain")
    base = np.sort(base)  # Duplicate/isobaric formula rows remain distinct.
    alternatives = []
    for i, charge in enumerate((-1, 1)):
        proton = _family_total(base, peaks, law.proton_deltas[i], peak_chunk, delta_chunk)
        alternatives.append(
            {"charge": charge, "carrier": None, "proton_total": proton, "carrier_total": 0, "total": proton}
        )
        for c, states in zip(law.finite_carriers, law.carrier_deltas[i], strict=True):
            carrier = _family_total(base, peaks, states, peak_chunk, delta_chunk)
            alternatives.append(
                {
                    "charge": charge,
                    "carrier": c,
                    "proton_total": proton,
                    "carrier_total": carrier,
                    "total": proton + carrier,
                }
            )
    winner = max(alternatives, key=lambda x: x["total"])
    return {
        "total": winner["total"],
        "maximizing_alternative": winner,
        "alternative_totals": alternatives,
        "raw_peaks": len(peaks),
        "formula_rows": len(base),
        "vocabulary_sha256": law.vocabulary_sha256,
    }


def ion_edge_upper_bound(base_masses, raw_mz, law: IonSuperset, *, peak_chunk=128, delta_chunk=64):
    return ion_edge_bound_detail(base_masses, raw_mz, law, peak_chunk=peak_chunk, delta_chunk=delta_chunk)[
        "total"
    ]
