"""Post-release formula contacts, physical calibration error, and rival chemistry."""

from __future__ import annotations

import numpy as np

from casmi import chem
from scripts.discovery import observed_search_anatomy as anatomy
from scripts.discovery import observed_search_assess as old
from scripts.discovery import prospective_history_masks, rel_bank_issue
from scripts.discovery.refit_model_data import require


def key(v):
    return np.ascontiguousarray(v, dtype=np.int32).view("V64").reshape(-1)


def masks(role, labels, x, grid, panel):
    out = old.collect_masks(role, labels, panel)
    truth = labels.known
    valid = truth >= 0
    _, donors = rel_bank_issue._fit_formula()
    require(donors.shape == (70902, 16), "wrong FIT role")
    overlap = np.zeros(len(truth), bool)
    overlap[valid] = np.isin(key(grid.formula[truth[valid]]), key(donors))
    out["formula_contact"] = overlap
    out["formula_novel"] = valid & ~overlap
    out["formula_absent"] = ~valid
    if role == "history":
        out["heavy"] = out["heavy550_notwin"]
        out.update(prospective_history_masks.masks(x.ids, prospective_history_masks.PIN))
        clear = out["fit_family_clear"]
    else:
        from scripts.discovery import prospective_judge

        out["heavy"] = prospective_judge.attach(x.ids, prospective_judge.PIN)["mass"].to_numpy() > 550
        clear = out["fit_clear"]
    out["tims_heavy"] = out["tims"] & out["heavy"]
    for name in ("tims", "all", "heavy", "tims_heavy"):
        selector = out[name]
        out[name + "_clear_novel"] = selector & clear & out["formula_novel"]
        out[name + "_clear_seen"] = selector & clear & overlap
        out[name + "_formula_contact"] = selector & overlap
        out[name + "_clear"] = selector & clear
    return out


def diagnostics(x, batch, grid, known, diag, selectors):
    """Keep all physically admissible declarations. Never filter by observed error."""
    owner = np.repeat(np.arange(len(known)), x.observed)
    pmz = diag[:, 8]
    require(np.array_equal(pmz, batch.precursor_mz), "different physical scans")
    predicted = np.zeros(len(pmz))
    for a in np.unique(batch.adduct_id):
        ion = chem.parse_adduct(batch._vocab[a])
        where = np.flatnonzero((batch.adduct_id == a) & (known[owner] >= 0))
        rows = known[owner[where]]
        valid = (
            grid.formula[rows].astype(np.int32) * ion.n_mol + chem.formula_vector(dict(ion.delta)) >= 0
        ).all(1)
        predicted[where[valid]] = ion.ion_mz(grid.mass[rows[valid]])
    available = (predicted > 0) & np.isfinite(predicted)

    def measure(selected):
        if not selected.any():
            return {}
        observed = pmz[selected]
        truth = predicted[selected]
        correction = diag[selected, 0]
        plain = diag[selected, 4]
        peak = diag[selected, 9]
        residual = observed - truth

        def precision(err):
            ppm = 1e6 * np.abs(err) / truth
            return dict(
                abs_ppm=anatomy.quantiles(ppm),
                abs_mda=anatomy.quantiles(np.abs(err) * 1e3),
                sub_ppm=int((ppm < 1).sum()),
                sub_mda=int((np.abs(err) < 0.001).sum()),
                outside_20=int((ppm > 20).sum()),
            )

        return dict(
            scans=len(observed),
            owners=int(len(np.unique(owner[selected]))),
            peak=int((peak > 0).sum()),
            shift_mda=anatomy.quantiles(correction * 1000),
            uncertainty_mda=anatomy.quantiles(diag[selected, 1] * 1000),
            chno_uncertainty_mda=anatomy.quantiles(diag[selected, 5] * 1000),
            anchors=anatomy.quantiles(diag[selected, 2]),
            support=anatomy.quantiles(diag[selected, 3]),
            raw=precision(residual),
            corrected=precision(residual - correction),
            reverse=precision(residual + correction),
            chno=precision(residual - plain),
        )

    return {
        k: dict(
            declared=measure(v[owner] & available),
            four=measure(v[owner] & available & (diag[:, 2] >= 4)),
            four_common=measure(v[owner] & available & (diag[:, 2] >= 4) & (diag[:, 6] >= 4)),
        )
        for k, v in selectors.items()
    }


def confusions(r, known, grid):
    top = anatomy.leaders(r)[0]
    target = anatomy.positions(r, known)
    bad = (target >= 0) & (target != top)
    group = r.group[top[bad]]
    truth = known[bad]
    delta = grid.formula[group].astype(np.int32) - grid.formula[truth]
    pattern = np.zeros(16, np.int32)
    pattern[:4] = (1, -4, 4, -4)
    number = delta.sum(1) - delta[:, 1]
    gap = grid.mass[group] - grid.mass[truth]
    return dict(
        wrong=int(bad.sum()),
        one_mda=int((np.abs(gap) < 0.001).sum()),
        two_mda=int((np.abs(gap) < 0.002).sum()),
        ten_mda=int((np.abs(gap) < 0.01).sum()),
        swap=int((delta == pattern).all(1).sum()),
        inverse=int((delta == -pattern).all(1).sum()),
        extra_heavy=int((number > 0).sum()),
        more_heavy=float(number.mean()) if len(number) else None,
    )
