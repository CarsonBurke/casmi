"""Render the v13 shift-attribution and leaderboard-progression figures.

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

WIDTH = 1200  # CSS px; rendered at 2x

BLUE = "#89b4fa"
GREEN = "#a6e3a1"
CORAL = "#f38ba8"
MAUVE = "#cba6f7"
YELLOW = "#f9e2af"
MUTED = "#7f849c"
PANEL_BG = "#24243a"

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
.legend i.hatch { width: 11px; height: 11px; border-radius: 3px; display: inline-block;
  border: 1px solid #a6e3a1;
  background: repeating-linear-gradient(45deg, rgba(166,227,161,0.55) 0 2px, rgba(166,227,161,0.12) 2px 4px); }
.legend i.diamond { width: 8px; height: 8px; background: #f9e2af; display: inline-block;
  transform: rotate(45deg); margin: 0 2px; }
.legend i.ring { width: 10px; height: 10px; border-radius: 50%%; display: inline-block;
  border: 2px solid #89b4fa; background: var(--bg); }
.legend i.dot { width: 10px; height: 10px; border-radius: 50%%; display: inline-block; }
.legend i.dash { width: 16px; height: 0; border-top: 2px dashed #f9e2af; display: inline-block; }
.cols { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 10px; }
.panel { background: var(--panel); border: 1px solid var(--panel-edge); border-radius: 14px;
  padding: 13px 18px 11px; margin-top: 10px; }
.cols .panel { margin-top: 0; }
.panel h2 { font-size: 15.5px; margin-bottom: 4px; font-weight: 600; }
.panel .meta { color: var(--muted); font-size: 12px; float: right; margin-top: 3px; }
.subleg { display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: 11.5px; color: var(--sub);
  align-items: center; margin-bottom: 8px; }
.subleg span { display: inline-flex; align-items: center; gap: 6px; }
.subleg i.sq { width: 10px; height: 10px; border-radius: 2.5px; display: inline-block; }
.subleg i.hatch { width: 10px; height: 10px; border-radius: 2.5px; display: inline-block;
  border: 1px solid #a6e3a1;
  background: repeating-linear-gradient(45deg, rgba(166,227,161,0.55) 0 2px, rgba(166,227,161,0.12) 2px 4px); }
.subleg i.ring { width: 9px; height: 9px; border-radius: 50%%; display: inline-block;
  border: 2px solid #89b4fa; background: var(--panel); }
.subleg i.dot { width: 9px; height: 9px; border-radius: 50%%; display: inline-block; }
.subleg i.diamond { width: 8px; height: 8px; background: #f9e2af; display: inline-block;
  transform: rotate(45deg); margin: 0 2px; }

/* Card 1: Component gains (Offline vs. Private & Public LB) */
.outerbar { display: grid; grid-template-columns: 792px 1fr; align-items: end;
  margin-top: 12px; padding: 0 19px; }
.outerbar .cols3 { display: grid; grid-template-columns: 1fr 1fr 1fr; padding-left: 18px;
  font-family: "JetBrains Mono", monospace; font-size: 11px; color: var(--muted);
  text-align: right; }
.totrow { display: grid; grid-template-columns: 774px 1fr; align-items: baseline;
  padding-bottom: 8px; margin-bottom: 5px; border-bottom: 1px solid var(--grid); }
.totrow .tleft { font-size: 14.5px; font-weight: 600; color: var(--text); }
.totrow .tsub { color: var(--muted); font-size: 12.5px; font-weight: 400; margin-left: 9px; }
.totrow .pvals { font-size: 13px; }
.totrow .pvals .priv { color: #a6e3a1; font-weight: 600; }
.totrow .pvals .pub { color: #f9e2af; font-weight: 500; }
.prow { display: grid; grid-template-columns: 234px 540px 1fr; align-items: center; height: 35px; }
.prow.sub { height: 32px; }
.pname { font-size: 13px; text-align: right; padding-right: 14px; line-height: 1.12; white-space: nowrap; }
.prow.sub .pname { font-size: 12px; color: var(--sub); }
.pname .tag { display: block; color: var(--muted); font-size: 10px;
  font-family: "JetBrains Mono", monospace; margin-top: 1px; white-space: nowrap; }
.ptrack { position: relative; height: 35px; width: 540px; }
.prow.sub .ptrack { height: 32px; }
.ptrack svg { display: block; width: 540px; height: 100%%; overflow: visible; }
.pvals { display: grid; grid-template-columns: 1fr 1fr 1fr; padding-left: 18px;
  font-family: "JetBrains Mono", monospace; font-size: 11.5px; text-align: right;
  white-space: nowrap; }
.pvals .off { color: #89b4fa; }
.pvals .priv { color: #a6e3a1; font-weight: 500; }
.pvals .pub { color: #f9e2af; }
.pvals .neg { color: #f38ba8; }
.pvals .dash { color: var(--muted); }
.paxis { display: grid; grid-template-columns: 234px 540px 1fr; height: 18px; margin-top: 4px; }
.paxis .ticks { position: relative; }
.paxis .ticks span { position: absolute; transform: translateX(-50%%); font-size: 10.5px;
  color: var(--muted); font-family: "JetBrains Mono", monospace; white-space: nowrap; }
.extra { margin-top: 12px; padding-top: 10px; border-top: 1px solid var(--grid);
  color: var(--sub); font-size: 12.5px; line-height: 1.5; }
.extra .mono { color: var(--text); font-size: 11.5px; }
.foot { margin-top: 12px; padding: 8px 14px; border: 1px solid var(--panel-edge);
  border-radius: 10px; background: #1b1b2a; color: var(--sub); font-size: 12.5px;
  line-height: 1.45; }
.foot .mono { color: var(--text); font-size: 11.5px; }

/* Shift dumbbell chart */
.srow { display: grid; grid-template-columns: 162px 251px 114px; align-items: center; height: 35px; }
.sname { font-size: 13px; text-align: right; padding-right: 12px; line-height: 1.15; }
.sname .tag { display: block; color: var(--muted); font-size: 10px;
  font-family: "JetBrains Mono", monospace; margin-top: 1px; white-space: nowrap; }
.strack { position: relative; height: 100%%; width: 251px; }
.strack svg { display: block; width: 251px; height: 35px; overflow: visible; }
.spair { font-family: "JetBrains Mono", monospace; font-size: 11px; text-align: right;
  padding-left: 6px; white-space: nowrap; color: var(--mono-ink); }
.spair .dim { color: var(--muted); }
.spair .arr { color: #585b70; margin: 0 2px; }
.spair .neg { color: #f38ba8; font-weight: 500; }
.spair .pos { color: #cdd6f4; font-weight: 500; }
.saxis { display: grid; grid-template-columns: 162px 251px 114px; height: 18px; margin-top: 3px; }
.saxis .ticks { position: relative; }
.saxis .ticks span { position: absolute; transform: translateX(-50%%); font-size: 10.5px;
  color: var(--muted); font-family: "JetBrains Mono", monospace; white-space: nowrap; }
.saxis .hint { font-size: 10px; color: var(--muted); text-align: right;
  font-family: "JetBrains Mono", monospace; }

/* Stage B forest plot with 95 pct CIs */
.frow { display: grid; grid-template-columns: 204px 540px 1fr; align-items: center; height: 31px; }
.fname { font-size: 13px; text-align: right; padding-right: 14px; line-height: 1.15; }
.fname .tag { display: block; color: var(--muted); font-size: 10px;
  font-family: "JetBrains Mono", monospace; margin-top: 1px; white-space: nowrap; }
.ftrack { position: relative; height: 31px; width: 540px; }
.ftrack svg { display: block; width: 540px; height: 31px; overflow: visible; }
.fci { font-family: "JetBrains Mono", monospace; font-size: 11px; padding-left: 16px;
  white-space: nowrap; color: var(--mono-ink); display: flex; align-items: center; gap: 8px; }
.fci .sig { color: #a6e3a1; font-weight: 500; }
.fci .dim { color: var(--muted); }
.fci .warn { color: #f38ba8; font-size: 10.5px; }
.faxis { display: grid; grid-template-columns: 204px 540px 1fr; height: 18px; margin-top: 3px; }
.faxis .ticks { position: relative; }
.faxis .ticks span { position: absolute; transform: translateX(-50%%); font-size: 10.5px;
  color: var(--muted); font-family: "JetBrains Mono", monospace; white-space: nowrap; }
.faxis .hint { font-size: 10px; color: var(--muted); padding-left: 16px;
  font-family: "JetBrains Mono", monospace; }
.cols.compact { margin-top: 12px; }
.panel.bottom { margin-top: 14px; }

/* Leaderboard progression chart */
.lhead { display: grid; grid-template-columns: 224px 1fr; height: 18px; margin-bottom: 2px; }
.lhead .rtrack { position: relative; }
.lhead .refcap { position: absolute; top: 1px; transform: translateX(-50%%);
  font-family: "JetBrains Mono", monospace; font-size: 10.5px; color: #f9e2af;
  white-space: nowrap; }
.lrow { display: grid; grid-template-columns: 224px 1fr; align-items: center; height: 34px; }
.lrow.dual { height: 42px; }
.lrow.hl { background: rgba(166, 227, 161, 0.055); border-radius: 7px; }
.lrow.sep { border-top: 1px solid var(--grid); padding-top: 6px; height: 48px; }
.lname { font-size: 13.5px; text-align: right; padding-right: 14px; line-height: 1.15; }
.lrow.hl .lname { color: #ffffff; font-weight: 600; }
.lname .tag { display: block; color: var(--muted); font-size: 10.5px;
  font-family: "JetBrains Mono", monospace; margin-top: 1px; }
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
.laxis { display: grid; grid-template-columns: 224px 1fr; height: 18px; margin-top: 4px; }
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


def fmt_signed(v: float) -> str:
    if abs(v) < 0.0005:
        return " 0.000"
    sign = "+" if v > 0 else "−"
    return f"{sign}{abs(v):.3f}"


def paired_lb_panel(panel: dict) -> str:
    vmin, vmax = -0.024, 0.092
    span = vmax - vmin
    ticks = [-0.02, 0.0, 0.02, 0.04, 0.06, 0.08]
    vb_w = 540.0

    def sx(v: float) -> float:
        return (v - vmin) / span * vb_w

    zero_x = sx(0.0)
    hatch_def = (
        "<defs><pattern id='ghatch' width='6' height='6' patternUnits='userSpaceOnUse' "
        "patternTransform='rotate(45)'>"
        "<rect width='6' height='6' fill='rgba(166,227,161,0.14)'/>"
        "<line x1='0' y1='0' x2='0' y2='6' stroke='rgba(166,227,161,0.75)' stroke-width='2.4'/>"
        "</pattern></defs>"
    )

    def bar_rect(v: float, y: float, h: float, fill: str, stroke: str = "") -> str:
        x0 = min(zero_x, sx(v))
        w = max(abs(sx(v) - zero_x), 2.5) if abs(v) > 1e-6 else 2.0
        st = f" stroke='{stroke}' stroke-width='1.1'" if stroke else ""
        return f"<rect x='{x0:.2f}' y='{y:.1f}' width='{w:.2f}' height='{h:.1f}' rx='2.5' fill='{fill}'{st}/>"

    out = []
    for idx, r in enumerate(panel["rows"]):
        is_sub = bool(r.get("sub"))
        vb_h = 32.0 if is_sub else 35.0
        neg_rect = f"<rect x='0' y='0' width='{zero_x:.2f}' height='{vb_h:.0f}' fill='rgba(243,139,168,0.055)'/>"
        grid_svg = "".join(
            f"<line x1='{sx(t):.2f}' y1='0' x2='{sx(t):.2f}' y2='{vb_h:.0f}' "
            f"stroke='{'#585b70' if abs(t) < 1e-9 else '#313147'}' "
            f"stroke-width='{'1.25' if abs(t) < 1e-9 else '1'}'/>"
            for t in ticks
        )
        elems = [hatch_def if idx == 0 else "", neg_rect, grid_svg]
        has_off = r["offline"] is not None
        has_priv = r["priv"] is not None
        if has_off and has_priv:
            bh = 10.0 if is_sub else 11.0
            y1 = 4.5 if is_sub else 5.0
            y2 = y1 + bh + 2.5
            elems.append(bar_rect(r["offline"], y1, bh, BLUE))
            if r.get("gross"):
                elems.append(bar_rect(r["priv"], y2, bh, "url(#ghatch)", stroke=GREEN))
            else:
                elems.append(bar_rect(r["priv"], y2, bh, GREEN))
        elif has_off:
            bh = 10.5 if is_sub else 12.0
            elems.append(bar_rect(r["offline"], (vb_h - bh) / 2.0, bh, BLUE))
        elif has_priv:
            bh = 10.5 if is_sub else 12.0
            if r.get("gross"):
                elems.append(bar_rect(r["priv"], (vb_h - bh) / 2.0, bh, "url(#ghatch)", stroke=GREEN))
            else:
                elems.append(bar_rect(r["priv"], (vb_h - bh) / 2.0, bh, GREEN))

        if r["pub"] is not None:
            px = sx(r["pub"])
            py = vb_h / 2.0
            d = 4.4 if is_sub else 4.8
            elems.append(
                f"<polygon points='{px:.2f},{py - d:.1f} {px + d:.2f},{py:.1f} "
                f"{px:.2f},{py + d:.1f} {px - d:.2f},{py:.1f}' "
                f"fill='{YELLOW}' stroke='{PANEL_BG}' stroke-width='1.3'/>"
            )

        svg = (
            f"<svg width='{vb_w:.0f}' height='{vb_h:.0f}' viewBox='0 0 {vb_w:.0f} {vb_h:.0f}'>"
            + "".join(elems)
            + "</svg>"
        )
        prefix = "↳ " if is_sub else ""
        tag = f"<span class='tag'>{esc(r['tag'])}</span>" if r.get("tag") else ""
        off_cls = "dash" if not has_off else "off"
        priv_cls = "neg" if (has_priv and r["priv"] < 0) else ("dash" if not has_priv else "priv")
        pub_cls = "neg" if (r["pub"] is not None and r["pub"] < 0) else ("dash" if r["pub"] is None else "pub")
        cls = "prow sub" if is_sub else "prow"
        out.append(
            f"<div class='{cls}'>"
            f"<div class='pname'>{prefix}{esc(r['label'])}{tag}</div>"
            f"<div class='ptrack'>{svg}</div>"
            f"<div class='pvals'>"
            f"<span class='{off_cls}'>{esc(r['offline_txt'])}</span>"
            f"<span class='{priv_cls}'>{esc(r['priv_txt'])}</span>"
            f"<span class='{pub_cls}'>{esc(r['pub_txt'])}</span>"
            "</div></div>"
        )

    tick_spans = "".join(
        f"<span style='left:{100 * (t - vmin) / span:.3f}%'>"
        f"{'0' if abs(t) < 1e-9 else ('+' if t > 0 else '−') + f'{abs(t):.2f}'}"
        "</span>"
        for t in ticks
    )
    outer = (
        "<div class='outerbar'>"
        "<div class='legend'>"
        f"<span><i class='sq' style='background:{BLUE}'></i>Predicted</span>"
        f"<span><i class='sq' style='background:{GREEN}'></i>Private LB</span>"
        "<span><i class='hatch'></i>Gross Private</span>"
        "<span><i class='diamond'></i>Public LB</span>"
        "</div>"
        "<div class='cols3'><span>Predicted</span><span>Private</span><span>Public</span></div>"
        "</div>"
    )
    tot = (
        "<div class='totrow'>"
        f"<div class='tleft'>{esc(panel['total_label'])}"
        f"<span class='tsub'>{esc(panel['total_sub'])}</span></div>"
        "<div class='pvals'>"
        "<span class='dash'>—</span>"
        f"<span class='priv'>{esc(panel['total_priv'])}</span>"
        f"<span class='pub'>{esc(panel['total_pub'])}</span>"
        "</div></div>"
    )
    extra = f"<div class='extra'>{panel['extra']}</div>" if panel.get("extra") else ""
    return (
        f"{outer}"
        "<div class='panel' style='margin-top:6px'>"
        f"{tot}"
        + "".join(out)
        + f"<div class='paxis'><div></div><div class='ticks'>{tick_spans}</div><div></div></div>"
        + extra
        + "</div>"
    )


def shift_panel(panel: dict, vmin: float, vmax: float, ticks: list[float], subleg: str = "", hint: str = "base → shift") -> str:
    span = vmax - vmin
    vb_w = 251.0
    vb_h = 35.0
    cy = vb_h / 2.0

    def sx(v: float) -> float:
        return (v - vmin) / span * vb_w

    zero_x = sx(0.0)
    neg_rect = f"<rect x='0' y='0' width='{zero_x:.2f}' height='{vb_h:.0f}' fill='rgba(243,139,168,0.06)'/>"
    grid_svg = "".join(
        f"<line x1='{sx(t):.2f}' y1='0' x2='{sx(t):.2f}' y2='{vb_h:.0f}' "
        f"stroke='{'#585b70' if abs(t) < 1e-9 else '#313147'}' "
        f"stroke-width='{'1.25' if abs(t) < 1e-9 else '1'}'/>"
        for t in ticks
    )

    rows_html = []
    for r in panel["rows"]:
        x0 = sx(r["base"])
        x1 = sx(r["shifted"])
        hurts = r["shifted"] < 0
        end_col = CORAL if hurts else GREEN
        line_col = CORAL if hurts else (GREEN if r["shifted"] >= r["base"] else "#6c7086")

        dx = x1 - x0
        dist = abs(dx)
        elems = [neg_rect, grid_svg]
        if dist > 4.0:
            sign = 1.0 if dx > 0 else -1.0
            sx0 = x0 + sign * 4.5
            sx1 = x1 - sign * 5.2
            if sign * (sx1 - sx0) > 1.0:
                elems.append(
                    f"<line x1='{sx0:.2f}' y1='{cy:.1f}' x2='{sx1:.2f}' y2='{cy:.1f}' "
                    f"stroke='{line_col}' stroke-width='2.2' stroke-linecap='round'/>"
                )
            if dist >= 18.0:
                tip = x1 - sign * 4.8
                base_a = tip - sign * 5.0
                elems.append(
                    f"<polygon points='{tip:.2f},{cy:.1f} {base_a:.2f},{cy - 3.0:.1f} "
                    f"{base_a:.2f},{cy + 3.0:.1f}' fill='{line_col}'/>"
                )
        # Start (in-dist / in-catalogue) hollow blue dot, end (shifted / novel) filled dot.
        elems.append(
            f"<circle cx='{x0:.2f}' cy='{cy:.1f}' r='3.8' fill='{PANEL_BG}' stroke='{BLUE}' stroke-width='2.0'/>"
        )
        elems.append(f"<circle cx='{x1:.2f}' cy='{cy:.1f}' r='4.2' fill='{end_col}'/>")

        svg = (
            f"<svg width='{vb_w:.0f}' height='{vb_h:.0f}' viewBox='0 0 {vb_w:.0f} {vb_h:.0f}'>"
            + "".join(elems)
            + "</svg>"
        )
        end_cls = "neg" if hurts else "pos"
        pair = (
            f"<span class='dim'>{esc(fmt_signed(r['base']))}</span>"
            f"<span class='arr'>→</span>"
            f"<span class='{end_cls}'>{esc(fmt_signed(r['shifted']))}</span>"
        )
        tag = f"<span class='tag'>{esc(r['tag'])}</span>" if r.get("tag") else ""
        rows_html.append(
            f"<div class='srow'><div class='sname'>{esc(r['label'])}{tag}</div>"
            f"<div class='strack'>{svg}</div>"
            f"<div class='spair'>{pair}</div></div>"
        )

    tick_spans = "".join(
        f"<span style='left:{100 * (t - vmin) / span:.3f}%'>"
        f"{'0' if abs(t) < 1e-9 else ('+' if t > 0 else '−') + f'{abs(t):.2f}'}"
        "</span>"
        for t in ticks
    )
    extra = f"<div class='extra'>{panel['extra']}</div>" if panel.get("extra") else ""
    return (
        f"<div class='panel'><span class='meta mono'>{esc(panel['meta'])}</span>"
        f"<h2>{esc(panel['title'])}</h2>{subleg}"
        + "".join(rows_html)
        + f"<div class='saxis'><div></div><div class='ticks'>{tick_spans}</div>"
        f"<div class='hint'>{esc(hint)}</div></div>"
        + extra
        + "</div>"
    )


def fmt_ci4(v: float) -> str:
    if abs(v) < 0.00005:
        return " 0.0000"
    sign = "+" if v > 0 else "−"
    return f"{sign}{abs(v) + 1e-12:.4f}"


def forest_panel(panel: dict) -> str:
    vmin, vmax = -0.0022, 0.0074
    span = vmax - vmin
    ticks = [-0.002, 0.0, 0.002, 0.004, 0.006]
    vb_w = 540.0
    vb_h = 31.0
    cy = vb_h / 2.0

    def sx(v: float) -> float:
        return (v - vmin) / span * vb_w

    zero_x = sx(0.0)
    neg_rect = f"<rect x='0' y='0' width='{zero_x:.2f}' height='{vb_h:.0f}' fill='rgba(243,139,168,0.06)'/>"
    grid_svg = "".join(
        f"<line x1='{sx(t):.2f}' y1='0' x2='{sx(t):.2f}' y2='{vb_h:.0f}' "
        f"stroke='{'#585b70' if abs(t) < 1e-9 else '#313147'}' "
        f"stroke-width='{'1.25' if abs(t) < 1e-9 else '1'}'/>"
        for t in ticks
    )

    rows_html = []
    for r in panel["rows"]:
        xm = sx(r["mean"])
        xl = sx(r["lo"])
        xh = sx(r["hi"])
        sig = r["lo"] > 0
        col = GREEN if sig else "#9399b2"
        elems = [
            neg_rect,
            grid_svg,
            f"<line x1='{xl:.2f}' y1='{cy:.1f}' x2='{xh:.2f}' y2='{cy:.1f}' stroke='{col}' stroke-width='2.0' stroke-linecap='round'/>",
            f"<line x1='{xl:.2f}' y1='{cy - 4.0:.1f}' x2='{xl:.2f}' y2='{cy + 4.0:.1f}' stroke='{col}' stroke-width='1.5'/>",
            f"<line x1='{xh:.2f}' y1='{cy - 4.0:.1f}' x2='{xh:.2f}' y2='{cy + 4.0:.1f}' stroke='{col}' stroke-width='1.5'/>",
            f"<circle cx='{xm:.2f}' cy='{cy:.1f}' r='4.0' fill='{col}'/>",
        ]
        svg = (
            f"<svg width='{vb_w:.0f}' height='{vb_h:.0f}' viewBox='0 0 {vb_w:.0f} {vb_h:.0f}'>"
            + "".join(elems)
            + "</svg>"
        )
        m_cls = "sig" if sig else ""
        ci_txt = (
            f"<span class='{m_cls}'>{esc(fmt_ci4(r['mean']))}</span>"
            f"<span class='dim'>[{esc(fmt_ci4(r['lo']))}, {esc(fmt_ci4(r['hi']))}]</span>"
        )
        if r.get("note"):
            ci_txt += f"<span class='warn'>{esc(r['note'])}</span>"
        tag = f"<span class='tag'>{esc(r['tag'])}</span>" if r.get("tag") else ""
        rows_html.append(
            f"<div class='frow'><div class='fname'>{esc(r['label'])}{tag}</div>"
            f"<div class='ftrack'>{svg}</div>"
            f"<div class='fci'>{ci_txt}</div></div>"
        )

    tick_spans = "".join(
        f"<span style='left:{100 * (t - vmin) / span:.3f}%'>"
        f"{'0' if abs(t) < 1e-9 else ('+' if t > 0 else '−') + f'{abs(t):.3f}'}"
        "</span>"
        for t in ticks
    )
    extra = f"<div class='extra'>{panel['extra']}</div>" if panel.get("extra") else ""
    return (
        f"<div class='panel bottom'><span class='meta mono'>{esc(panel['meta'])}</span>"
        f"<h2>{esc(panel['title'])}</h2>"
        + "".join(rows_html)
        + f"<div class='faxis'><div></div><div class='ticks'>{tick_spans}</div>"
        "<div class='hint'>kept contribution [95% CI]</div></div>"
        + extra
        + "</div>"
    )


def shift_figure(data: dict) -> str:
    f = data["shift_figure"]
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

    ref_pct = pct(f["second_place_priv"])
    grid = "".join(
        f"<div class='gridline' style='left:{pct(t):.3f}%'></div>"
        for t in ticks
        if t > vmin + 1e-6
    )
    ref = f"<div class='refline' style='left:{ref_pct:.3f}%'></div>"

    rows_html = []
    for r in f["rows"]:
        dual = r["priv"] is not None
        classes = ["lrow"]
        if dual:
            classes.append("dual")
        if r.get("highlight"):
            classes.append("hl")
        if r.get("divider_before"):
            classes.append("sep")

        pub_p = pct(r["pub"])
        pub_d = f"<span class='d'>+{r['pub_delta']:.3f}</span>" if r.get("pub_delta") else ""
        segs = []
        if not dual:
            segs.append(
                f"<div class='bar' style='left:0;top:10px;height:14px;width:{pub_p:.3f}%;background:{BLUE}'></div>"
            )
            segs.append(
                f"<div class='lval' style='top:9px;left:calc({pub_p:.3f}% + 7px)'>{r['pub']:.3f}{pub_d}</div>"
            )
        else:
            priv_p = pct(r["priv"])
            priv_col = MAUVE if r.get("unselected") else GREEN
            priv_d = ""
            if r.get("priv_delta") is not None:
                pd = r["priv_delta"]
                pcls = "d priv" if pd >= 0 else "d"
                psign = "+" if pd >= 0 else "−"
                priv_d = f"<span class='{pcls}'>{psign}{abs(pd):.3f}</span>"
            segs.append(
                f"<div class='bar' style='left:0;top:6px;height:13px;width:{pub_p:.3f}%;background:{BLUE}'></div>"
            )
            segs.append(
                f"<div class='lval' style='top:4px;left:calc({pub_p:.3f}% + 7px)'>{r['pub']:.3f}{pub_d}</div>"
            )
            segs.append(
                f"<div class='bar' style='left:0;top:22px;height:13px;width:{priv_p:.3f}%;background:{priv_col}'></div>"
            )
            segs.append(
                f"<div class='lval' style='top:20px;left:calc({priv_p:.3f}% + 7px)'>{r['priv']:.3f}{priv_d}</div>"
            )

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
        f"<span><i class='sq' style='background:{BLUE}'></i>Public LB</span>"
        f"<span><i class='sq' style='background:{GREEN}'></i>Private LB</span>"
        f"<span><i class='sq' style='background:{MAUVE}'></i>Unselected Private (v12-Grand)</span>"
        "<span><i class='dash'></i>2nd place Private (0.486)</span>"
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
    <span class="refcap" style="left:{ref_pct:.3f}%">#2 Private · 0.486</span>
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
        ("feature_importance", shift_figure(data)),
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
