"""Owner-local diagnostics of observed grades. Answers are visible in this module."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from scipy.stats import hypergeom

from casmi import metric, usage
from scripts.discovery import observed_issue as issue
from scripts.discovery import observed_issue_grade as grade
from scripts.discovery import observed_issue_rank as rank
from scripts.discovery import observed_issue_release as release
from scripts.discovery import panel_nested, refit_spectra, refit_spectra_features
from scripts.discovery import refit_model_data as data
from scripts.discovery.refit_model_data import require

ROOT = Path("data/tmp/discovery_observed_anatomy_20261212")
PINS = dict(
    history="e1f3ac96ca7918710a2ff3e006b4e673944c21d7bd5e9efd385edcf9fa947d7d",
    prospective="aff406f97b0dde4fc3bb5de16c51ed3a06800c7847565c2ee7e668adc0543547",
)
SOURCES = {
    "prospective": ("enveda-np-examples", "enveda-180", "gnps", "massbank"),
    "history": ("np250", "e180", "v13_C1", "v13_C2", "v13_C2_np", "v13_C2_nonnp", "tims", "other"),
}
WIDTHS = (25, 128, 1024)


def sample_rr(width, higher, tied, draw):
    """Average over tie order, then integrate the rank of uniform rival subsets exactly."""
    require(
        width.shape == higher.shape == tied.shape
        and (width >= 1).all()
        and (higher >= 0).all()
        and (tied >= 0).all()
        and (higher + tied < width).all()
        and draw >= 0,
        "invalid competitor counts",
    )
    owner = np.repeat(np.arange(len(width)), tied + 1)
    more = higher[owner] + np.arange(len(owner)) - np.repeat((tied + 1).cumsum() - tied - 1, tied + 1)
    rivals = width[owner] - 1
    chosen = np.minimum(draw, rivals)
    fixed = (chosen == rivals) | (chosen == 0)
    reward = np.where(chosen == 0, 1.0, np.where(more < metric.MAX_RANK, 1.0 / (more + 1), 0.0))
    k = np.arange(metric.MAX_RANK)[:, None]
    if (~fixed).any():
        prob = hypergeom.pmf(k, rivals[~fixed], more[~fixed], chosen[~fixed])
        reward[~fixed] = (prob / (k + 1)).sum(axis=0)
    return np.bincount(owner, weights=reward, minlength=len(width)) / (tied + 1)


def acquisition(search):
    """All scan and token summaries in observation space, independent of outcomes."""
    panel = search.batch
    n = len(search.ids)
    active = np.flatnonzero(search.observed > 0)
    ptr, idx, values = search.sparse
    channel = np.searchsorted(refit_spectra_features.BASE, idx, side="right") - 1
    fit = refit_spectra.load().for_fit(panel_nested.Plan().fit_rows(data.TEACHER))
    require(len(fit.owners) == 70902, "wrong training support")
    freq = np.bincount(fit.indices, minlength=refit_spectra_features.WIDTH)
    owners = np.repeat(np.arange(n), np.diff(ptr))

    def mass(mask):
        return np.bincount(owners, weights=mask * (values.astype(float) ** 2), minlength=n)

    counts = np.bincount(8 * owners + channel, minlength=8 * n).reshape(n, 8)
    out = dict(
        scans=search.observed,
        unsupported=search.unsupported,
        tokens=np.diff(ptr),
        fine_count=counts[:, 0],
        loss_count=counts[:, 1],
        both_full=(counts[:, 0] == 128) & (counts[:, 1] == 128),
        rare_power=mass(freq[idx] < 10),
        unseen_power=mass(freq[idx] == 0),
        fine_power=mass(channel < 2),
        context_power=mass(channel == 7),
    )
    for k in ("ions", "species", "polarity", "energy", "intact", "peaks", "nonintact", "effective", "pmz"):
        out[k] = np.zeros(n)
    protocol = np.full(n, "", dtype="U512")
    d = panel.owner_offsets
    for j, i in enumerate(active):
        a, b = d[j : j + 2]
        names = [panel._vocab[x] for x in panel.adduct_id[a:b]]
        adduct = set(names)
        out["species"][i] = len(adduct)
        out["polarity"][i] = len({k[-1] for k in adduct})
        out["pmz"][i] = np.median(panel.precursor_mz[a:b])
        ce = panel.ce[a:b]
        levels = ce[np.isfinite(ce) & (ce > 0)]
        out["energy"][i] = np.median(levels) if len(levels) else 0
        signature = []
        for s in range(a, b):
            local = panel.ce[s]
            signature.append(
                panel._vocab[panel.adduct_id[s]] + "@" + ",".join(f"{x:g}" for x in local if np.isfinite(x))
            )
            lo, hi = panel.peak_off[s : s + 2]
            z = panel.intensity[lo:hi].astype(float)
            z /= z.sum()
            fragments = panel.mz[lo:hi] < panel.precursor_mz[s] - 0.55
            out["intact"][i] += z[~fragments].sum() / (b - a)
            out["peaks"][i] += len(z) / (b - a)
            out["nonintact"][i] += fragments.sum() / (b - a)
            out["effective"][i] += 1.0 / np.square(z).sum() / (b - a)
            out["ions"][i] += fragments.sum()
        protocol[i] = " ".join(sorted(signature))
    out["protocol"] = protocol
    return out


def rows(role):
    root = issue.ROOT / role
    require(data.digest(root / "grade.json") == PINS[role], "wrong exposure")
    proof = json.loads((root / "grade.json").read_bytes())
    bank, layout, z, menus = rank.open_all(role, *release.PINS[role])
    target = grade.labels(bank, layout, menus)
    require(
        data.sha(target.truth_key) == proof["truth"] and data.sha(target.family) == proof["families"],
        "different outcomes",
    )
    rr, det, _, _, _ = grade.compute(layout, z, menus, target)
    present = target.cells["offered"]
    n = len(present)
    metadata = acquisition(bank.search)
    out = dict(
        owner=np.arange(n),
        family=target.family,
        offered=present,
        raw_rr=rr["evidence"],
        within_rr=rr["within"],
        raw_rank=det["evidence"],
        within_rank=det["within"],
        **metadata,
        **{k: target.cells[k] for k in SOURCES[role]},
    )
    width = np.zeros(n, np.int64)
    arrays = {
        k: np.full(n, -1, np.int64)
        for k in ("address", "start", "finish", "sid", "winner", "native_slot", "end_slot", "target_slot")
    }
    names = issue.CHANNELS
    diag = {
        f"{name}_{k}": np.zeros(n, float)
        for name in names
        for k in ("power", "higher", "tied", "loss", "margin", "znorm", "rr")
    }
    for i in np.flatnonzero(present):
        require(len(target.positions[i]) == 1, "multi-formula answer")
        position = target.positions[i][0]
        j = np.searchsorted(layout.slot, position, side="right") - 1
        a, b = layout.slot[j : j + 2]
        own = position - a
        sid = bank.sid[layout.starts[j] : layout.ends[j]]
        winner = z[0, a:b].argmax()
        require(sid[own] == target.offered[i][0], "wrong score address")
        width[i] = b - a
        slots = [position, a, b, sid[own], sid[winner], layout.starts[j], layout.ends[j], own]
        for v, x in zip(arrays.values(), slots, strict=True):
            v[i] = x
        for c, name in enumerate(names):
            x = z[c, a:b]
            score = float(x[own])
            rc, _, higher, tied = grade.reciprocal(x, own)
            loss = (higher + 0.5 * tied) / max(1, len(x) - 1)
            margin = score - float(x[winner])
            sigma = x.std(dtype=float)
            stats = dict(
                power=score,
                higher=higher,
                tied=tied,
                loss=loss,
                margin=margin,
                znorm=(score - x.mean(dtype=float)) / sigma if sigma else 0.0,
                rr=rc,
            )
            for k, value in stats.items():
                diag[f"{name}_{k}"][i] = value
    out.update(width=width, **arrays, **diag)
    for w in WIDTHS:
        expected = np.zeros(n)
        expected[present] = sample_rr(
            width[present],
            diag["native_higher"][present].astype(int),
            diag["native_tied"][present].astype(int),
            w,
        )
        out[f"sample_{w}"] = expected
    require(
        np.allclose(out["native_rr"], out["within_rr"])
        and abs(
            rr["evidence"].mean() - proof["report"]["details"]["all"]["orders"]["evidence"]["expected_rr"]
        )
        < 1e-12,
        "changed outcomes",
    )
    return pl.DataFrame(out)


def prices(t):
    def mean(*keys):
        return {k: round(float(t[k].mean()), 6) for k in keys}

    def median(*keys):
        return {k: round(float(t[k].median()), 5) for k in keys}

    return dict(
        n=len(t),
        families=t["family"].n_unique(),
        **mean(
            "raw_rr",
            "within_rr",
            "fingerprint_rr",
            "learned_rr",
            "sample_25",
            "sample_128",
            "sample_1024",
            "both_full",
            "unseen_power",
            "rare_power",
            "native_loss",
            "fingerprint_loss",
            "learned_loss",
        ),
        **median(
            "scans",
            "pmz",
            "energy",
            "width",
            "tokens",
            "fine_count",
            "loss_count",
            "peaks",
            "effective",
            "intact",
            "native_znorm",
            "fingerprint_znorm",
            "learned_znorm",
            "native_higher",
            "native_power",
            "learned_power",
            "fingerprint_power",
        ),
        winner_gaps={k: int((t[k + "_margin"] < 0).sum()) for k in issue.CHANNELS},
        protocols=t.group_by("protocol").len().sort("len", descending=True).head(3).to_dicts(),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=PINS)
    role = p.parse_args().role
    root = ROOT / role
    require(not root.exists() and not root.is_symlink(), "duplicate result")
    ROOT.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        frame = rows(role)
        counts = frame.filter(pl.col("offered"))
        summary = {k: prices(counts.filter(pl.col(k))) for k in SOURCES[role]}
        stage = Path(tmp) / role
        stage.mkdir()
        path = stage / "owners.parquet"
        frame.write_parquet(path)
        doc = dict(
            role=role,
            source=PINS[role],
            issuer=data.digest(__file__),
            owners=data.digest(path),
            summary=summary,
            comparisons=int(counts["width"].sum()),
            scope=scope.report(),
            usage=usage.process(),
            allow_promotion=False,
        )
        (stage / "summary.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(root)
        print("Diagnostic", data.digest(root / "summary.json"), doc["comparisons"], flush=True)
    print(usage.process(), scope.report())


if __name__ == "__main__":
    main()
