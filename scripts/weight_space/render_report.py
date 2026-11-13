"""Render reports/weight-space-2026-11-08.html: synthesis + per-model findings + embedded figures, self-contained.

The narrative is docs/history/weight-space-2026-11-08.md; per-model detail is each findings.md. Both are rendered
from markdown so the report cannot drift from the written record. Figures are embedded as base64 PNG.

    uv run --with markdown python -m scripts.weight_space.render_report
"""
import base64
import hashlib
import html
import json
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[2]
WS = ROOT / "data/tmp/weight_space_20261108"
DOC = ROOT / "docs/history/weight-space-2026-11-08.md"
TARGET = ROOT / "reports/weight-space-2026-11-08.html"

FIGURES = {
    "poe": [
        ("poe/fig/poe_families.png", "Per-family within-query SD and truth minus top rival (LB mix). Blue served full "
         "PoE, orange route-free. Truth-minus-rival carries winner's-curse bias."),
        ("poe/fig/poe_functions.png", "Learned PoE functions (fold mean, band = fold range) over training-row density. "
         "abs_ppm shown on the physical 0-12 ppm window, where it is flat."),
        ("poe/fig/poe_route_push.png", "Route-family contribution minus query median, truths vs rivals, by class."),
    ],
    "forward": [
        ("forward/figures/arms_delta.png", "Frozen-weight interventions on forward v2: MRR@25 delta, 90% CI."),
        ("forward/figures/readout_pdp.png", "Readout partial dependence."),
        ("forward/figures/readout_attribution.png", "Readout attribution: within- vs between-formula."),
        ("forward/figures/spd_bias.png", "Shared distance-bias table vs init, per head."),
        ("forward/figures/update_norms.png", "Relative parameter movement from init by module."),
    ],
    "inverse": [],  # filled from whatever the inverse study wrote
}


def png(rel, caption):
    b = base64.b64encode((WS / rel).read_bytes()).decode()
    return (f'<figure><img alt="{html.escape(caption)}" src="data:image/png;base64,{b}">'
            f"<figcaption>{html.escape(caption)}</figcaption></figure>")


def md(text):
    return markdown.markdown(text, extensions=["tables", "fenced_code"])


def table(headers, rows):
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def poe_tables():
    """Table views of the PoE figures' data (families, flags) straight from poe_read.json."""
    r = json.loads((WS / "poe/poe_read.json").read_text())
    fams = sorted(r["full"]["families"], key=lambda f: -r["full"]["families"][f]["within_query_sd_lb"])
    rows = []
    for f in fams:
        a, b = r["full"]["families"][f], r["route_free"]["families"].get(f, {})
        rows.append([f, f"{a['within_query_sd_lb']:.2f}", f"{a['truth_minus_rival_lb']:+.2f}",
                     f"{a['top1_flip_rate_lb']:.0%}",
                     f"{b['within_query_sd_lb']:.2f}" if b else "-",
                     f"{b['truth_minus_rival_lb']:+.2f}" if b else "-"])
    return table(["family", "full: within-query SD", "full: truth - top rival", "full: top-1 flips without",
                  "route-free: SD",
                  "route-free: truth - top rival"], rows)


def section(key, title, figs):
    path = WS / key / "findings.md"
    text = path.read_text() if path.exists() else "_findings pending_"
    extra = poe_tables() if key == "poe" else ""
    return (f'<section id="{key}"><h2>{title}</h2>' + "".join(png(*f) for f in figs) + extra
            + f'<details><summary>Full {key} findings ({path.relative_to(ROOT)})</summary>{md(text)}</details>'
            + "</section>")


def main():
    inv = WS / "inverse"
    FIGURES["inverse"] = [(str(p.relative_to(WS)), p.stem.removeprefix("fig_").replace("_", " "))
                          for p in sorted(inv.glob("fig_*.png"))]
    body = (f'<header><p class="eyebrow">CASMI · weight-space reading · 2026-11-08</p>{md(DOC.read_text())}</header>'
            '<nav><a href="#poe">Stage-2 PoE</a><a href="#forward">Forward v2</a><a href="#inverse">Inverse</a></nav>'
            + '<section id="domain"><h2>Cross-model: the timstof domain row</h2>'
            + png("fig_domain_swap.png", "Frozen-weight replacement of the timstof domain row on test-instrument "
                  "spectra. Inverse metric is within-formula isomer MRR (npx, 95% CI); forward is np macro MRR@25 on "
                  "the dev lists (90% CI). Not comparable in scale; opposite in sign.")
            + "</section>"
            + section("poe", "Stage-2 PoE: figures and full findings", FIGURES["poe"])
            + section("forward", "Forward v2 and readouts: figures and full findings", FIGURES["forward"])
            + section("inverse", "Inverse A3 / W1: figures and full findings", FIGURES["inverse"]))
    TARGET.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
        'content="width=device-width,initial-scale=1"><title>CASMI weight-space reading · 2026-11-08</title><style>'
        ":root{--ink:#0b0b0b;--muted:#52514e;--line:#e2e1dc;--accent:#2a78d6}"
        "*{box-sizing:border-box}body{margin:0;background:#f6f5f1;color:var(--ink);font:15px/1.6 system-ui,sans-serif}"
        "main{max-width:1120px;margin:auto;background:#fff;padding:40px 56px}"
        "header{border-bottom:3px solid var(--accent);padding-bottom:16px}"
        ".eyebrow{color:var(--accent);text-transform:uppercase;letter-spacing:.12em;font-size:12px;font-weight:700}"
        "h1{font-size:34px;line-height:1.2;margin:8px 0 16px}h2{font-size:24px;margin-top:28px}h3{font-size:19px}"
        "nav{display:flex;gap:22px;padding:16px 0;font-size:14px}a{color:var(--accent)}"
        "section{padding:24px 0;border-bottom:1px solid var(--line)}"
        "figure{margin:22px 0}figure img{max-width:100%;height:auto}figcaption{font-size:13px;color:var(--muted)}"
        "table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:7px 10px;border-bottom:1px solid "
        "var(--line);text-align:left;vertical-align:top}th{background:#f1f0ec}.scroll{overflow:auto;margin:16px 0}"
        "code{font-size:12.5px;background:#f1f0ec;padding:1px 4px;border-radius:3px;overflow-wrap:anywhere}"
        "details{margin-top:18px;border-top:1px solid var(--line)}summary{cursor:pointer;padding:10px 0;"
        "font-weight:600}@media(max-width:700px){main{padding:24px 18px}}"
        f"</style><main>{body}</main></html>")
    print(f"wrote {TARGET} ({TARGET.stat().st_size:,} bytes) sha256 {hashlib.sha256(TARGET.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
