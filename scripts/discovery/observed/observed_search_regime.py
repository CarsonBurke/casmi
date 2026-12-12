"""Measure acquisition precision and feasible declarations without a label ppm cut."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from casmi import chem, usage
from casmi.inverse import observed_search as search
from scripts.discovery import fit_routes, inverse_live, prospective_history_masks, rel_bank_issue
from scripts.discovery import observed_search as obs
from scripts.discovery import observed_search_calibration_complete as response
from scripts.discovery import observed_search_chemistry as chemistry
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_acquisition_regime_20261212")
CAL = "f3dfdd0c2b3d02e1d871eff4594282577204f78eb2d0aba5804c53fe209f073f"
PIN = {
    "history": "bf01986cca6c1db7375e547115cc16c9a3ab8e9bc95df60a198642bd6ed61d4d",
    "prospective": "0c988db4eece1a0a58c23b1f6c65d2f8e66cb5bcfd7e4f092d44e3847b20ce0e",
}


def quantized(value, precision):
    rounded = np.round(value, precision)
    return (np.abs(value - rounded) < 1e-8) | (value == rounded.astype(np.float32).astype(np.float64))


def metadata(role):
    _, diag, doc = response.load(CAL, role)
    if role == "fit":
        counts = response.pilot.control.columns().context[:, 0].astype(np.int32)
        ad = np.empty(len(diag), np.int16)
        pos = 0
        for sl, batch in fit_routes.blocks(np.arange(fit_routes.N, dtype=np.int32)):
            end = pos + len(batch)
            require(
                np.array_equal(counts[sl], np.diff(batch.owner_offsets))
                and np.array_equal(diag[pos:end, 8], batch.precursor_mz),
                "wrong FIT scan order",
            )
            ad[pos:end] = batch.adduct_id
            pos = end
        require(pos == len(diag), "missing measured scans")
        raw = None
    else:
        raw = obs.load(role, chemistry.PINS[role])
        counts = raw.observed
        batch = raw.batch
        ad = batch.adduct_id
        require(np.array_equal(batch.precursor_mz, diag[:, 8]), "wrong raw precursor axis")
    require(data.sha(counts) == doc["axes"]["scans"], "changed support counts")
    q = np.repeat(np.arange(len(counts), dtype=np.int32), counts)
    return raw, q, counts, ad, diag


def resolve(mz, ad, q, vocab, truth, valid):
    """The closest chemical hypothesis diagnoses feasibility, never a training target."""
    declared = np.zeros(len(mz))
    nearest = np.full(len(mz), np.inf)
    channel = np.full(len(mz), -1, np.int8)
    neutral = truth.astype(np.float64) @ chem.ELEMENT_MASSES
    for a in np.unique(ad):
        row = np.flatnonzero((ad == a) & valid[q])
        x = truth[q[row]]
        m = neutral[q[row]]
        for j, h in enumerate(search.channels(vocab[a])):
            ion = chem.parse_adduct(h.adduct)
            atoms = x * ion.n_mol + chem.formula_vector(dict(ion.delta))
            ok = h.allowed(x) & (atoms >= 0).all(1)
            predicted = ion.ion_mz(m) + h.shift / abs(ion.charge)
            if j == 0:
                declared[row[ok]] = predicted[ok]
            error = np.abs(mz[row] - predicted)
            good = ok & (error < nearest[row])
            channel[row[good]] = 0 if j == 0 else 2 if h.required else 1
            nearest[row[good]] = error[good]
    return neutral, declared, nearest, channel


def evidence(mz, ad, diag, q):
    present = diag[:, 9] > 0
    difference = np.abs(diag[:, 9] - mz)
    keys = np.rec.fromarrays((q, ad, mz))
    _, index, repeat = np.unique(keys, return_index=True, return_counts=True)
    repeated = np.bincount(q[index], weights=repeat > 1, minlength=int(np.max(q)) + 1) > 0
    return dict(
        all=np.ones(len(mz), bool),
        positive=diag[:, 12] > 0,
        negative=diag[:, 12] < 0,
        four=quantized(mz, 4),
        coarse=quantized(mz, 2),
        cast=(mz.astype(np.float32).astype(float) == mz),
        fine=~quantized(mz, 4),
        has_peak=present,
        peak_equal=present & (difference < 0.00005),
        peak_apart=present & (difference >= 0.00005),
        no_peak=~present,
        anchor=diag[:, 2] >= 4,
        shared=repeated[q],
        mass_gt550=mz > 550,
        drift_large=(np.abs(diag[:, 0]) > mz * 1.5e-6),
        precise=(diag[:, 1] < mz * 1.0e-6),
    )


def quantiles(x):
    return np.quantile(x, [0.1, 0.5, 0.9]).tolist() if len(x) else []


def stats(mask, q, diag):
    mz = diag[mask, 8]
    return dict(
        scans=int(mask.sum()),
        owners=int(len(np.unique(q[mask]))),
        parent=quantiles(mz),
        ppm_shift=quantiles(diag[mask, 0] * 1e6 / mz),
        ppm_chno=quantiles(diag[mask, 4] * 1e6 / mz),
        anchors=quantiles(diag[mask, 2]),
    )


def grade(mask, q, diag, declared, nearest, channel):
    ok = mask & (declared > 0)
    mass = declared[ok]
    pmz = diag[ok, 8]
    residual = pmz - mass
    near = nearest[ok] <= np.maximum(0.004, pmz * 20e-6)
    native = np.abs(residual) <= np.maximum(0.004, pmz * 20e-6)

    def precision(x):
        ppm = x * 1e6 / mass
        return dict(
            signed=quantiles(ppm),
            absolute=quantiles(np.abs(ppm)),
            sub01=int((np.abs(ppm) < 0.1).sum()),
            sub1=int((np.abs(ppm) < 1).sum()),
            within20=int((np.abs(ppm) <= 20).sum()),
            within50uda=int((np.abs(x) <= 0.00005).sum()),
        )

    def owners(z):
        return int(len(np.unique(q[ok][z])))

    return dict(
        available=int(ok.sum()),
        measurable=int(len(np.unique(q[ok]))),
        nominal=precision(residual),
        drift=precision(residual - diag[ok, 0]),
        chno=precision(residual - diag[ok, 4]),
        windows=[int(native.sum()), int(near.sum())],
        exposed=[owners(native), owners(near)],
        carrier_only=int((~native & near & (channel[ok] == 1)).sum()),
        isotope_only=int((~native & near & (channel[ok] == 2)).sum()),
        nearest_c13_or_other=int((near & (channel[ok] == 2)).sum()),
    )


def table(role, raw, grid, known_fit):
    from scripts.discovery import observed_issue_grade as judge
    from scripts.discovery import observed_search_calibration_rank as rank

    f = rank.ROOT.parent / (role + "-grade.json")
    require(data.digest(f) == PIN[role], "not an already released development role")
    record = json.loads(f.read_bytes())
    require(data.sha(raw.ids) == record["owners"], "wrong release axis")
    family, cells, _, _, group = (judge.history if role == "history" else judge.prospective)(raw)
    require(data.sha(family) == record["family"], "changed family assignment")
    valid = group >= 0
    formula = np.zeros((len(group), 16), np.int32)
    formula[valid] = grid.formula[group[valid]]
    selected = {
        k: cells[k]
        for k in (
            "tims",
            "v13_C1",
            "v13_C2",
            "c3",
            "heavy550_notwin",
            "enveda-np-examples",
            "enveda-180",
            "massbank",
            "gnps",
        )
        if k in cells
    }
    if role == "history":
        n = prospective_history_masks
        clear = n.masks(raw.ids, n.PIN)["fit_family_clear"]
    else:
        clear = cells["fit_clear"]

    def key(v):
        return np.ascontiguousarray(v, dtype=np.int32).view("V64").ravel()

    covered = valid & np.isin(key(formula), key(known_fit))
    selected.update(clear=clear, seen=covered, novel=valid & ~covered, novel_clear=valid & ~covered & clear)
    return selected, valid, formula


def audit(role, grid, fit):
    raw, q, counts, ad, diag = metadata(role)
    mz = diag[:, 8]
    base = evidence(mz, ad, diag, q)
    physical = {k: stats(m, q, diag) for k, m in base.items()}
    result = dict(n=len(counts), observed=int(np.count_nonzero(counts)), raw=physical)
    if role == "test":
        return result
    if role == "fit":
        cells = {}
        valid = np.ones(len(counts), bool)
        truth = fit
    else:
        cells, valid, truth = table(role, raw, grid, fit)
    neutral, declared, nearest, channel = resolve(mz, ad, q, inverse_live.adducts(), truth, valid)
    cells["heavy"] = valid & (neutral > 550)
    if "tims" in cells:
        cells["tims_heavy"] = cells["tims"] & cells["heavy"]
        cells["tims_novel_clear"] = cells["tims"] & cells["novel_clear"]
        cells["tims_heavy_novel_clear"] = cells["tims_heavy"] & cells["novel_clear"]
    selections = dict(base)
    for k, mask in cells.items():
        selections[k] = mask[q]
        if k in ("heavy", "tims", "tims_heavy", "heavy550_notwin"):
            for j in ("four", "peak_equal", "peak_apart", "no_peak", "shared", "anchor", "drift_large"):
                selections[k + "_" + j] = mask[q] & base[j]
    result["metrics"] = {
        k: {**stats(m, q, diag), **grade(m, q, diag, declared, nearest, channel)}
        for k, m in selections.items()
        if m.any()
    }
    return result


def main(scope):
    code = data.digest(__file__)
    fit = rel_bank_issue._fit_formula()[1].astype(np.int32)
    grid = obs.catalogue()
    reports = {}
    for role in ("fit", "test", "history", "prospective"):
        reports[role] = audit(role, grid, fit)
        print(role, reports[role]["raw"]["all"], flush=True)
    require(data.digest(__file__) == code, "changed code")
    ROOT.mkdir(exist_ok=True, parents=True)
    path = ROOT / "audit.json"
    doc = dict(
        roles=reports, calibration=CAL, pins=PIN, code=code, usage=usage.process(), scope=scope.report()
    )
    with path.open("x") as f:
        json.dump(doc, f, allow_nan=False, indent=2)
    print(data.digest(path), doc["usage"], doc["scope"], flush=True)


if __name__ == "__main__":
    with usage.Scope() as job:
        main(job)
