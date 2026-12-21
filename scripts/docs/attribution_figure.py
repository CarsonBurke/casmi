"""Render the v13 component-gains and leaderboard-progression figures.

Reads assets/data/v13_attribution.json and writes assets/feature_importance.png
and assets/lb_progression.png through headless Chromium, matching the exact
Catppuccin Mocha 2x design system of scripts/docs/model_figures.py.

    python scripts/docs/attribution_figure.py [--html-only]
"""

from __future__ import annotations

import argparse
import html
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "assets" / "data" / "v13_attribution.json"
ASSETS = ROOT / "assets"

WIDTH = 1200

BLUE = "#89b4fa"
GREEN = "#a6e3a1"
MAUVE = "#cba6f7"

CSS = """
:root {
  --bg: #1e1e2e; --panel: #24243a; --panel-edge: #3b3b55; --grid: #313147;
  --text: #cdd6f4; --sub: #a6adc8; --muted: #7f849c; --mono-ink: #bac2de;
}
* { box-sizing: border-box; margin: 0; }
body { width: %(w)dpx; background: var(--bg); color: var(--text);
  font-family: "Fira Sans", "Inter", sans-serif; padding: 26px 28px 24px; }
.mono { font-family: "JetBrains Mono", monospace; }
header { display: flex; justify-content: space-between; align-items: flex-start; }
h1 { font-size: 25px; font-weight: 600; letter-spacing: -0.2px; }
.subtitle { color: var(--sub); font-size: 14px; margin-top: 4px; }
.badge { font-family: "JetBrains Mono", monospace; font-size: 12.5px; color: #a6e3a1;
  border: 1px solid #40624a; background: #1f2e27; border-radius: 9px; padding: 7px 14px;
  white-space: nowrap; }
.tiles { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-top: 16px; }
.tile { background: var(--panel); border: 1px solid var(--panel-edge); border-radius: 12px;
  padding: 8px 14px 9px; }
.tile .v { font-size: 22px; font-weight: 600; }
.tile .v small { font-size: 15px; color: var(--sub); font-weight: 500; margin-left: 3px; }
.tile .l { color: var(--sub); font-size: 12.5px; margin-top: 2px; }
.keys { margin-top: 12px; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 22px; font-size: 12.5px; color: var(--sub);
  align-items: center; }
.legend span { display: inline-flex; align-items: center; gap: 7px; }
.legend i.sq { width: 11px; height: 11px; border-radius: 3px; display: inline-block; }
.legend i.dash { width: 16px; height: 0; border-top: 2px dashed #f9e2af; display: inline-block; }
.panel { background: var(--panel); border: 1px solid var(--panel-edge); border-radius: 14px;
  padding: 13px 18px 11px; margin-top: 10px; }
.panel h2 { font-size: 15.5px; margin-bottom: 4px; font-weight: 600; }
.panel .meta { color: var(--muted); font-size: 12px; float: right; margin-top: 3px; }

.outerbar { display: grid; grid-template-columns: 914px 1fr; align-items: end;
  margin-top: 12px; padding: 0 19px; }
.outerbar .cols2 { display: grid; grid-template-columns: 1fr 1fr; padding-left: 16px;
  font-family: "JetBrains Mono", monospace; font-size: 11px; color: var(--muted);
  text-align: right; }
.totrow { display: grid; grid-template-columns: 914px 1fr; align-items: baseline;
  padding-bottom: 8px; margin-bottom: 5px; border-bottom: 1px solid var(--grid); }
.totrow .tleft { font-size: 14.5px; font-weight: 600; color: var(--text); }
.totrow .pvals { font-size: 13px; }
.totrow .pvals .priv { color: #a6e3a1; font-weight: 600; }
.totrow .pvals .pub { color: #89b4fa; font-weight: 500; }
.prow { display: grid; grid-template-columns: 234px 680px 1fr; align-items: center; height: 35px; }
.pname { font-size: 13px; text-align: right; padding-right: 14px; line-height: 1.12; white-space: nowrap; }
.pname .tag { display: block; color: var(--muted); font-size: 10px;
  font-family: "JetBrains Mono", monospace; margin-top: 1px; white-space: nowrap; }
.ptrack { position: relative; height: 35px; width: 680px; }
.ptrack svg { display: block; width: 680px; height: 100%%; overflow: visible; }
.pvals { display: grid; grid-template-columns: 1fr 1fr; padding-left: 16px;
  font-family: "JetBrains Mono", monospace; font-size: 11.5px; text-align: right;
  white-space: nowrap; }
.pvals .priv { color: #a6e3a1; font-weight: 500; }
.pvals .pub { color: #89b4fa; }
.pvals .neg { color: #f38ba8; }
.paxis { display: grid; grid-template-columns: 234px 680px 1fr; height: 18px; margin-top: 4px; }
.paxis .ticks { position: relative; }
.paxis .ticks span { position: absolute; transform: translateX(-50%%); font-size: 10.5px;
  color: var(--muted); font-family: "JetBrains Mono", monospace; white-space: nowrap; }
.foot { margin-top: 12px; padding: 8px 14px; border: 1px solid var(--panel-edge);
  border-radius: 10px; background: #1b1b2a; color: var(--sub); font-size: 12.5px;
  line-height: 1.45; }
.foot .mono { color: var(--text); font-size: 11.5px; }

.lhead { display: grid; grid-template-columns: 248px 1fr; height: 18px; margin-bottom: 2px; }
.lhead .rtrack { position: relative; }
.lhead .refcap { position: absolute; top: 1px; transform: translateX(-50%%);
  font-family: "JetBrains Mono", monospace; font-size: 10.5px; color: #f9e2af;
  white-space: nowrap; }
.lrow { display: grid; grid-template-columns: 248px 1fr; align-items: center; height: 42px; }
.lrow.hl { background: rgba(166, 227, 161, 0.055); border-radius: 7px; }
.lrow.sep { border-top: 1px solid var(--grid); padding-top: 6px; height: 48px; }
.lname { font-size: 13.5px; text-align: right; padding-right: 14px; line-height: 1.15; white-space: nowrap; }
.lrow.hl .lname { color: #ffffff; font-weight: 600; }
.lname .tag { display: block; color: var(--muted); font-size: 10px;
  font-family: "JetBrains Mono", monospace; margin-top: 1px; white-space: nowrap; }
.ltrack { position: relative; height: 100%%; }
.gridline { position: absolute; top: 0; bottom: 0; width: 1px; background: var(--grid); }
.baseline { position: absolute; top: 0; bottom: 0; left: 0; width: 1px; background: #585b70; }
.refline { position: absolute; top: 0; bottom: 0; width: 0;
  border-left: 1.5px dashed rgba(249, 226, 175, 0.65); z-index: 1; }
.bar { position: absolute; border-radius: 0 4px 4px 0; z-index: 2; }
.lval { position: absolute; font-family: "JetBrains Mono", monospace; font-size: 11.5px;
  color: var(--mono-ink); white-space: nowrap; z-index: 3;
  background: var(--panel); padding: 0 4px; border-radius: 3px; }
.lrow.hl .lval { background: #292e3d; color: #cdd6f4; }
.lval .d { color: var(--muted); margin-left: 5px; font-size: 10.5px; }
.lval .d.priv { color: #a6e3a1; }
.lval .d.neg { color: #f38ba8; }
.laxis { display: grid; grid-template-columns: 248px 1fr; height: 18px; margin-top: 4px; }
.laxis .ticks { position: relative; }
.laxis .ticks span { position: absolute; transform: translateX(-50%%); font-size: 10.5px;
  color: var(--muted); font-family: "JetBrains Mono", monospace; white-space: nowrap; }
"""


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def page(body: str) -> str:
    return (
        "<!doctype html><html><head><meta charset='utf-8'><style>"
        + CSS % {"w": WIDTH}
        + "</style></head><body>"
        + body
        + "</body></html>"
    )


def tiles_html(tiles: list[dict]) -> str:
    items = []
    for t in tiles:
        unit = f"<small>{esc(t['unit'])}</small>" if t.get("unit") else ""
        items.append(
            f"<div class='tile'><div class='v'>{esc(t['value'])}{unit}</div>"
            f"<div class='l'>{esc(t['label'])}</div></div>"
        )
    return f"<div class='tiles'>{''.join(items)}</div>"


def fmt_delta_span(delta: float | None, positive_cls: str) -> str:
    if delta is None:
        return ""
    cls = "d neg" if delta < 0 else positive_cls
    sign = "+" if delta >= 0 else "−"
    return f"<span class='{cls}'>{sign}{abs(delta):.3f}</span>"


def paired_lb_panel(panel: dict) -> str:
    vmin, vmax = -0.032, 0.340
    span = vmax - vmin
    ticks = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    vb_w = 680.0
    vb_h = 35.0

    rows = panel["rows"]
    priv_sum = round(sum(r["priv"] for r in rows), 6)
    pub_sum = round(sum(r["pub"] for r in rows), 6)
    assert f"{priv_sum:.3f}" == panel["total_priv"], (priv_sum, panel["total_priv"])
    assert f"{pub_sum:.3f}" == panel["total_pub"], (pub_sum, panel["total_pub"])
    assert [r["priv"] for r in rows] == sorted((r["priv"] for r in rows), reverse=True)
    for r in rows:
        for key in ("priv", "pub"):
            v = r[key]
            assert vmin <= v <= vmax, (r["label"], key, v)
            parsed = float(r[f"{key}_txt"].replace("−", "-"))
            assert abs(parsed - v) < 1e-9, (r["label"], key, v, r[f"{key}_txt"])

    def sx(v: float) -> float:
        return (v - vmin) / span * vb_w

    zero_x = sx(0.0)
    neg_rect = f"<rect x='0' y='0' width='{zero_x:.2f}' height='{vb_h:.0f}' fill='rgba(243,139,168,0.055)'/>"
    grid_svg = "".join(
        f"<line x1='{sx(t):.2f}' y1='0' x2='{sx(t):.2f}' y2='{vb_h:.0f}' "
        f"stroke='{'#585b70' if abs(t) < 1e-9 else '#313147'}' "
        f"stroke-width='{'1.25' if abs(t) < 1e-9 else '1'}'/>"
        for t in ticks
    )

    def bar_rect(v: float, y: float, h: float, fill: str) -> str:
        x0 = min(zero_x, sx(v))
        w = max(abs(sx(v) - zero_x), 2.5) if abs(v) > 1e-6 else 2.0
        return f"<rect x='{x0:.2f}' y='{y:.1f}' width='{w:.2f}' height='{h:.1f}' rx='2.5' fill='{fill}'/>"

    out = []
    for r in rows:
        bh = 11.0
        y1 = 5.0
        y2 = y1 + bh + 2.5
        elems = [
            neg_rect,
            grid_svg,
            bar_rect(r["priv"], y1, bh, GREEN),
            bar_rect(r["pub"], y2, bh, BLUE),
        ]
        svg = (
            f"<svg width='{vb_w:.0f}' height='{vb_h:.0f}' viewBox='0 0 {vb_w:.0f} {vb_h:.0f}'>"
            + "".join(elems)
            + "</svg>"
        )
        tag = f"<span class='tag'>{esc(r['tag'])}</span>" if r.get("tag") else ""
        priv_cls = "neg" if r["priv"] < 0 else "priv"
        pub_cls = "neg" if r["pub"] < 0 else "pub"
        out.append(
            "<div class='prow'>"
            f"<div class='pname'>{esc(r['label'])}{tag}</div>"
            f"<div class='ptrack'>{svg}</div>"
            f"<div class='pvals'>"
            f"<span class='{priv_cls}'>{esc(r['priv_txt'])}</span>"
            f"<span class='{pub_cls}'>{esc(r['pub_txt'])}</span>"
            "</div></div>"
        )

    tick_spans = "".join(
        f"<span style='left:{100 * (t - vmin) / span:.3f}%'>"
        f"{'0' if abs(t) < 1e-9 else f'{t:.2f}'}"
        "</span>"
        for t in ticks
    )
    outer = (
        "<div class='outerbar'>"
        "<div class='legend'>"
        f"<span><i class='sq' style='background:{GREEN}'></i>Private LB</span>"
        f"<span><i class='sq' style='background:{BLUE}'></i>Public LB</span>"
        "</div>"
        "<div class='cols2'><span>Private</span><span>Public</span></div>"
        "</div>"
    )
    tot = (
        "<div class='totrow'>"
        f"<div class='tleft'>{esc(panel['total_label'])}</div>"
        "<div class='pvals'>"
        f"<span class='priv'>{esc(panel['total_priv'])}</span>"
        f"<span class='pub'>{esc(panel['total_pub'])}</span>"
        "</div></div>"
    )
    return (
        f"{outer}"
        "<div class='panel' style='margin-top:6px'>"
        f"{tot}"
        + "".join(out)
        + f"<div class='paxis'><div></div><div class='ticks'>{tick_spans}</div><div></div></div>"
        + "</div>"
    )


def gains_figure(data: dict) -> str:
    f = data["gains_figure"]
    body = f"""
<header>
  <div>
    <h1>{esc(f["title"])}</h1>
    <div class="subtitle">{esc(f["subtitle"])}</div>
  </div>
</header>
{paired_lb_panel(f["paired_lb"])}
"""
    return page(body)


def lb_figure(data: dict) -> str:
    f = data["lb_figure"]
    vmin, vmax = 0.30, 0.56
    span = vmax - vmin
    ticks = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55]

    def pct(v: float) -> float:
        return 100.0 * (v - vmin) / span

    ref_val = f["second_place_priv"]
    assert vmin <= ref_val <= vmax, ref_val
    ref_pct = pct(ref_val)
    grid = "".join(
        f"<div class='gridline' style='left:{pct(t):.3f}%'></div>"
        for t in ticks
        if t > vmin + 1e-6
    )
    ref = f"<div class='refline' style='left:{ref_pct:.3f}%'></div>"

    rows_html = []
    for r in f["rows"]:
        assert vmin <= r["priv"] <= vmax and vmin <= r["pub"] <= vmax, r["label"]
        classes = ["lrow"]
        if r.get("highlight"):
            classes.append("hl")
        if r.get("divider_before"):
            classes.append("sep")

        priv_p = pct(r["priv"])
        pub_p = pct(r["pub"])
        priv_col = MAUVE if r.get("unselected") else GREEN
        priv_d = fmt_delta_span(r.get("priv_delta"), "d priv")
        pub_d = fmt_delta_span(r.get("pub_delta"), "d")
        segs = [
            f"<div class='bar' style='left:0;top:6px;height:13px;width:{priv_p:.3f}%;background:{priv_col}'></div>",
            f"<div class='lval' style='top:4px;left:calc({priv_p:.3f}% + 7px)'>{r['priv']:.3f}{priv_d}</div>",
            f"<div class='bar' style='left:0;top:22px;height:13px;width:{pub_p:.3f}%;background:{BLUE}'></div>",
            f"<div class='lval' style='top:20px;left:calc({pub_p:.3f}% + 7px)'>{r['pub']:.3f}{pub_d}</div>",
        ]

        tag = f"<span class='tag'>{esc(r['tag'])}</span>" if r.get("tag") else ""
        rows_html.append(
            f"<div class='{' '.join(classes)}'>"
            f"<div class='lname'>{esc(r['label'])}{tag}</div>"
            f"<div class='ltrack'>{grid}<div class='baseline'></div>{ref}{''.join(segs)}</div>"
            "</div>"
        )

    tick_spans = "".join(
        f"<span style='left:{pct(t):.3f}%'>{t:.2f}</span>" for t in ticks
    )
    key_html = (
        "<div class='keys'><div class='legend'>"
        f"<span><i class='sq' style='background:{GREEN}'></i>Private LB</span>"
        f"<span><i class='sq' style='background:{BLUE}'></i>Public LB</span>"
        f"<span><i class='sq' style='background:{MAUVE}'></i>Unselected Private (v12-Grand)</span>"
        f"<span><i class='dash'></i>2nd place Private ({ref_val:.3f})</span>"
        "</div></div>"
    )
    body = f"""
<header>
  <div>
    <h1>{esc(f["title"])}</h1>
    <div class="subtitle">{esc(f["subtitle"])}</div>
  </div>
  <div class="badge">{esc(f["badge"])}</div>
</header>
{tiles_html(f["tiles"])}
{key_html}
<div class="panel">
  <span class="meta mono">MRR@25 · axis starts at 0.30</span>
  <h2>Stage-by-stage Kaggle build-up</h2>
  <div class="lhead"><div></div><div class="rtrack">
    <span class="refcap" style="left:{ref_pct:.3f}%">#2 Private · {ref_val:.3f}</span>
  </div></div>
  {"".join(rows_html)}
  <div class="laxis"><div></div><div class="ticks">{tick_spans}</div></div>
</div>
<div class="foot">{f["footnote"]}</div>
"""
    return page(body)


def render(html_text: str, out: Path, workdir: Path) -> None:
    chrome = shutil.which("chromium") or shutil.which("google-chrome") or shutil.which("chrome")
    if chrome is None:
        raise SystemExit("needs chromium on PATH")
    env = {**os.environ, "XDG_CONFIG_HOME": str(workdir / "config")}
    src = workdir / f"{out.stem}.html"
    src.write_text(html_text)
    measure = workdir / f"measure_{out.stem}.html"
    measure.write_text(
        html_text.replace(
            "</body>",
            "<script>document.title=String(Math.ceil(document.documentElement"
            ".getBoundingClientRect().height))</script></body>",
        )
    )
    dom = subprocess.run(
        [
            chrome,
            "--headless=new",
            "--disable-gpu",
            f"--user-data-dir={workdir / 'profile'}",
            "--dump-dom",
            measure.as_uri(),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    ).stdout
    height = int(dom.split("<title>")[1].split("</title>")[0])
    subprocess.run(
        [
            chrome,
            "--headless=new",
            "--disable-gpu",
            f"--user-data-dir={workdir / 'profile'}",
            "--hide-scrollbars",
            "--force-device-scale-factor=2",
            f"--window-size={WIDTH},{height}",
            f"--screenshot={out}",
            src.as_uri(),
        ],
        check=True,
        env=env,
    )
    print(f"{out} ({WIDTH * 2}x{height * 2})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--html-only", action="store_true", help="write HTML into .worktrees/ and skip Chromium")
    args = ap.parse_args()

    data = json.loads(DATA.read_text())
    figs = [
        ("feature_importance", gains_figure(data)),
        ("lb_progression", lb_figure(data)),
    ]

    worktrees = ROOT / ".worktrees"
    worktrees.mkdir(exist_ok=True)
    if args.html_only:
        for name, doc in figs:
            p = worktrees / f"{name}.html"
            p.write_text(doc)
            print(p)
        return

    with tempfile.TemporaryDirectory(prefix="casmi_attr_", dir=worktrees) as tmp:
        for name, doc in figs:
            render(doc, ASSETS / f"{name}.png", Path(tmp))


if __name__ == "__main__":
    main()
