"""Calibrate the acquisition null on owners excluded from both reference fits."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from casmi import usage
from scripts.discovery import reference_null_fit as fit
from scripts.discovery import reference_portable_runtime as live
from scripts.discovery import reference_portable_stage as stage
from scripts.discovery.refit_model_data import digest, require, sha

ROOT = stage.mask.ROOT / "calibration"
INDEX = "1dd46269d2e889512abf504240fe96e6b1cd1331b0070bf0f57e1eeb6b53e2be"
FIT = "cc384748d87d287e4bdcbdbdaa6dfbdfd70654cfe933cc2e76770db9b9a6e699"
LIMIT = 16384


def binding():
    return dict(
        schema="reference.null.tims.1",
        fit=FIT,
        model=fit.binding(),
        stage=stage.binding(),
        index=INDEX,
        driver=digest(__file__),
        runtime=digest(live.__file__),
        sampling=LIMIT,
    )


def assemble(index, profile):
    frame = fit.inputs.metadata("fit")
    physical = frame["scan"].to_numpy().astype(np.int64)
    approved, fold = fit.inputs.groups()
    owners, owner = np.unique(frame["mol_id"].to_numpy(), return_inverse=True)
    names, src = np.unique(frame["lib"].to_numpy(), return_inverse=True)
    require(np.array_equal(approved, owners), "wrong calibration split")
    old, held, many, _ = fit.first.queries(owner, src)
    _, reverse, _, _ = fit.reverse(owner, src, False)
    used = np.union1d(old, reverse)
    tims = names[held] == "enveda-180"
    remaining = np.setdiff1d(np.flatnonzero(tims), used, assume_unique=True)
    chosen = remaining[np.linspace(0, len(remaining) - 1, min(LIMIT, len(remaining)), dtype=int)]
    pos = np.flatnonzero(tims & many)
    require(not many[chosen].any() and not np.isin(chosen, used).any(), "overlap with frozen positive fits")
    n = np.bincount(owner, weights=frame["n_peaks"].to_numpy(), minlength=len(owners))
    cut = int(np.median(n[used[(~many[used]) & tims[used]]]))
    if profile:
        chosen = chosen[::64]
        pos = pos[::8]
    peaks = SimpleNamespace(
        **{
            k: fit.panel_spectra._array(fit.panel_spectra.CORPUS, k, d)
            for k, d in (("mz", "<f8"), ("intensity", "<f4"), ("peak_off", "<i8"))
        }
    )
    keep = np.isin(index.provenance, physical)
    at = np.argsort(physical)
    ids = at[np.searchsorted(physical[at], index.provenance[keep])]
    require(np.array_equal(physical[ids], index.provenance[keep]), "unexpected measurement outside FIT")
    donor = np.full(len(index.key), -1, np.int64)
    donor[index.identity[keep]] = owner[ids]
    require(np.array_equal(donor[index.identity[keep]], owner[ids]), "nonunique donor map")
    print("roster", len(chosen), len(pos), len(remaining), cut, int(keep.sum()), usage.process(), flush=True)

    def query(rows):
        selected = np.flatnonzero(np.isin(owner, rows) & (src == held[owner]))
        group = np.searchsorted(rows, owner[selected])
        count = np.bincount(group, minlength=len(rows))
        require((count > 0).all() and (names[src[selected]] == "enveda-180").all(), "wrong instrument")
        native = fit.first.compact(peaks, physical[selected])
        return SimpleNamespace(
            ids=owners[rows],
            owner=group,
            starts=np.r_[np.int64(0), count.cumsum()],
            adduct=frame["adduct"].to_numpy()[selected],
            pmz=frame["precursor_mz"].to_numpy()[selected],
            mode=fit.match.modes(frame["mode"])[selected],
            native=native,
            clean=native,
        )

    return SimpleNamespace(
        cut=cut,
        chosen=chosen,
        route=fold[chosen],
        eligible=keep,
        donor=donor,
        controls=query(chosen),
        probe=query(pos),
        multi=pos,
    )


def calibration(values, peaks, cut):
    order = peaks > cut
    x = np.concatenate([np.sort(values[~order]), np.sort(values[order])])
    return SimpleNamespace(
        values=x, cuts=np.array([cut], np.int64), off=np.array([0, int((~order).sum()), len(x)], np.int64)
    )


def results(t, weight, reference, truth):
    raw = live.scores(t, weight)
    safe = live.constrained(t, raw, reference)
    result = {}
    for k, response in (("raw", raw), ("safe", safe)):
        m = response.total + live.model.logit(0.04) >= 0
        result[k] = dict(
            n=len(m),
            accepted=int(m.sum()),
            positive=int(truth.sum()),
            correct=int((truth & m).sum()),
            false=int((~truth & m).sum()),
        )
    return result


def run(profile):
    require(profile or not ROOT.exists(), "existing calibration")
    index = live.load_index(stage.ROOT, INDEX)
    weight = fit.load(FIT)["all_sources"]
    data = assemble(index, profile)
    t = live.measure(index, data.controls, data.eligible)
    match = data.donor[t.key]
    require((match >= 0).all() and not np.any(match == data.chosen[t.owner]), "supported null control")
    r = live.scores(t, weight)
    reference = calibration(r.total, t.peaks, data.cut)
    print("null", reference.off, len(t.key), int(t.pairs.sum()), usage.process(), flush=True)
    # Remove the entire acquisition source from all hypotheses for the positive
    # probe. Reverse measurement orientation was present in FIT, so diagnostic only.
    elsewhere = data.eligible & (index.names[index.source] != "enveda-180")
    q = live.measure(index, data.probe, elsewhere)
    true = np.zeros(len(q.ids), bool)
    true[q.owner[data.donor[q.key] == data.multi[q.owner]]] = True
    checks = {}
    for i in np.unique(data.route):
        excluded = data.route == i
        ref = calibration(r.total[~excluded], t.peaks[~excluded], data.cut)
        sub = SimpleNamespace(total=r.total[excluded], link=np.empty(0))
        sub_group = SimpleNamespace(owner=np.empty(0, int), peaks=t.peaks[excluded])
        guarded = live.constrained(sub_group, sub, ref)
        checks[str(i)] = dict(
            n=int(excluded.sum()),
            raw=int((sub.total + live.model.logit(0.04) >= 0).sum()),
            safe=int((guarded.total + live.model.logit(0.04) >= 0).sum()),
        )
    info = dict(
        groups=checks,
        probe=results(q, weight, reference, true),
        cut=data.cut,
        measurements=int(data.eligible.sum()),
        queries=len(t.ids),
        axis=sha(t.ids),
        probing=sha(q.ids),
    )
    print("read", info, usage.process(), flush=True)
    if profile:
        return
    require(np.diff(reference.off).min() > 1000, "insufficient calibration support")
    with TemporaryDirectory(dir=ROOT.parent) as tmp:
        path = Path(tmp)
        datafile = path / "law.npz"
        np.savez(datafile, **vars(reference), weight=weight)
        doc = dict(binding=binding(), sha256=digest(datafile), read=info)
        (path / "receipt.json").write_text(json.dumps(doc, indent=2, sort_keys=True))
        path.rename(ROOT)
    print("calibrated", digest(ROOT / "receipt.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("profile", "fit"))
    with usage.Scope() as scope:
        run(p.parse_args().mode == "profile")
    print(scope.report())
