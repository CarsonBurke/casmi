"""Build the offline CASMI loss atlas from the two frozen aggregate reports.

Run from the repository root with python -m scripts.discovery.render_atlas.
No labels, per-query scores, client libraries or remote assets are used.
"""

from __future__ import annotations

import hashlib
import json
from math import isclose
from pathlib import Path

ROOT = Path("data/tmp/loss_atlas_20261211")
OUTPUT = Path("docs/reports/loss-atlas-2026-12-11.html")
TEMPLATE = Path(__file__).parents[1].joinpath("loss/loss_atlas.html")
SOURCES = {
    "report.json": "7e93f64686147e72fd059518a17b8e8bd734f8cb4740568b8cf57f677cf467fd",
    "report_slices.json": "fc160f5acf377ef7a786efe5b82c829fab4791a8ddf6aceeffa6c9ef1e6e6cb9",
}
MODELS = ("v32", "direct", "transfer_direct", "global")
CONTROLS = ("v13_raw_window", "v13_oracle")
PARTS = (
    "missing",
    "filtered",
    "shortlist",
    "same_formula_within",
    "same_formula_cross",
    "different_formula_within",
    "different_formula_cross",
)
MAIN = [
    "exact",
    "v13_C1C2",
    "within_10ppm_members",
    "abs_ppm_gt10",
    "c3",
    "pool/np/c3",
    "pool/e180/c3",
]
LABELS = {
    "exact": ("Overview", "Weighted panel"),
    "all": ("Overview", "All molecules, equal weight"),
    "v13_C1C2": ("Catalogue", "All members"),
    "v13_C1": ("Catalogue", "Reference available · C1"),
    "v13_C2": ("Catalogue", "Catalogue only · C2"),
    "v13_C2_np": ("Catalogue", "C2 in a natural product database"),
    "v13_C2_nonnp": ("Catalogue", "C2 outside natural product databases"),
    "np_highlit": ("Catalogue", "Natural products with literature"),
    "np_lowlit": ("Catalogue", "Natural products without literature"),
    "c3": ("Masked answers", "All masked · C3"),
    "masked_writer/analogue": ("Masked answers", "Writer saw an analogue"),
    "masked_writer/unseen": ("Masked answers", "Unseen by writer"),
    "shared_with_writer": ("Candidate sources", "Answer in search and writer"),
    "writer_add": ("Candidate sources", "Answer only in writer"),
    "no_strict_copy_flag": ("Candidate sources", "Excluding flagged copy families"),
    "pub": ("Candidate sources", "Public subset unseen by writer"),
    "within_10ppm": ("Mass", "Within 10 ppm"),
    "within_10ppm_members": ("Mass", "Members within 10 ppm"),
    "abs_ppm_gt10": ("Mass", "Mass error above 10 ppm"),
    "mass_lt300": ("Mass", "Below 300 Da"),
    "mass_300_550": ("Mass", "300 to <550 Da"),
    "mass_ge550": ("Mass", "550 Da and above"),
    "heavy550_notwin": ("Mass", "Heavy / non-standard ion, no close match"),
    "pool/np": ("Sample sources", "Enveda natural products"),
    "pool/e180": ("Sample sources", "Enveda-180"),
    "pool/pub": ("Sample sources", "Public libraries"),
    "polarity/negative": ("Polarity", "Negative"),
    "polarity/positive": ("Polarity", "Positive"),
    "polarity/negative+positive": ("Polarity", "Both polarities"),
    "scans/multiple": ("Scan count", "Multiple scans"),
    "scans/single": ("Scan count", "Single scan"),
    "instrument/orbitrap": ("Instrument", "Orbitrap"),
    "instrument/other": ("Instrument", "Other instruments"),
    "instrument/qtof": ("Instrument", "QTOF"),
    "instrument/timstof": ("Instrument", "timsTOF"),
    "library/gnps": ("Public libraries", "GNPS"),
    "library/mona": ("Public libraries", "MoNA"),
    "library/other": ("Public libraries", "Other public libraries"),
    "library/pluskal_ms2": ("Public libraries", "Pluskal MS2"),
    "library/riken": ("Public libraries", "RIKEN"),
    "library/spectraverse": ("Public libraries", "SpectraVerse"),
}


def read(name):
    raw = (ROOT / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCES[name]:
        raise ValueError(f"Changed loss atlas source {name}")
    return json.loads(raw)


def verify(condition, label):
    if not condition:
        raise ValueError(f"Invalid aggregate for {label}")


def equal(a, b, label):
    verify(isclose(a, b, abs_tol=1e-10), label)


def compact(report, key):
    """Expose only the values needed for displayed comparisons. Check identities before rounding."""
    view = report["views"][key]
    scores = view["scores"]
    row = dict(n=view["n"], union=view["union"], ref=[scores[ref] for ref in CONTROLS])
    for model in MODELS:
        base = view[model]
        parts = [base["parts"][k] for k in PARTS]
        equal(scores[model] + sum(parts), 1, key)
        equal(scores[model] + base["inside_cost"], base["top25"], key)
        arm = {
            "score": scores[model],
            "parts": parts,
            "kept": base["retained"],
            "top1": base["top1"],
            "top25": base["top25"],
            "vs": [],
        }
        for ref in CONTROLS:
            v = base[ref]
            equal(v["gross"] + v["shared_unresolved"] + scores[model], 1, key)
            equal(v["gross"], v["missing"] + v["common"], key)
            equal(v["credit"] - v["gross"], scores[model] - scores[ref], key)
            verify(v["missing_count"] + v["common_count"] == v["behind"], key)
            test = report["paired"]["contrasts"][model + " - " + ref].get(key)
            if test:
                equal(test["delta"], scores[model] - scores[ref], key)
            arm["vs"].append(
                {
                    "lost": v["gross"],
                    "won": v["credit"],
                    "common": v["common"],
                    "missing": v["missing"],
                    "both": v["shared_unresolved"],
                    "ahead": v["ahead"],
                    "behind": v["behind"],
                    "absent": v["missing_count"],
                    "ci": test["simultaneous95" if key == "exact" else "ci95"] if test else None,
                }
            )
        row[model] = arm
    return row


def payload():
    first, report = (read(name) for name in SOURCES)
    views = report["views"]
    verify(report["allow_promotion"] is False and first["inputs"] == report["inputs"], "sources")
    verify(all(views[k] == v for k, v in first["views"].items()), "matching original views")
    n = {k: v["n"] for k, v in views.items()}
    verify(
        (n["exact"], n["v13_C1C2"], n["c3"], report["paired"]["n_families"]) == (845, 607, 238, 581), "panel"
    )
    verify(n["pool/np/c3"] + n["pool/e180/c3"] == n["c3"], "masked sources")
    for model in (*MODELS, *CONTROLS):
        a = {k: v["scores"][model] for k, v in views.items()}
        masked = sum(a[k] * n[k] for k in ("pool/np/c3", "pool/e180/c3")) / n["c3"]
        equal(masked, a["c3"], model)
        equal(0.85 * a["v13_C1C2"] + 0.15 * masked, a["exact"], model)

    # Several historical names denote the same set, e.g. Enveda-180 as a pool and as a library.
    labels, rows = {}, {}
    for key, (group, label) in LABELS.items():
        for suffix, tail in (("", ""), ("/v13_C1C2", " · members"), ("/c3", " · masked")):
            name = key + suffix
            if name in views and (not tail or views[name] != views[key]):
                labels[name] = (group, label + tail)
                rows[name] = compact(report, name)
    for key, view in views.items():
        verify(key in rows or any(view == views[k] for k in rows), f"unmapped slice {key}")
    return dict(
        rows=rows,
        labels=labels,
        main=MAIN,
        models=MODELS,
        sources=SOURCES,
        extra=report["extra_167"],
        perfect=report["three_way_perfect_choice"],
        tests=len(report["paired"]["contrasts"]),
    )


def rounded(x):
    if isinstance(x, float):
        return round(x, 9)
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [rounded(v) for v in x]
    return x


def main():
    data = payload()
    raw = json.dumps(rounded(data), allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    template = TEMPLATE.read_text(encoding="utf-8")
    verify(template.count("{{AGGREGATES}}") == 1, "template marker")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(template.replace("{{AGGREGATES}}", raw.replace("<", r"\u003c")), encoding="utf-8")
    print(OUTPUT, len(data["rows"]), "views", OUTPUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
