"""Render the v13 held-out attribution & ablations figure for the README.

Reads assets/data/v13_attribution.json and writes assets/feature_importance.png
through headless Chromium using the same Catppuccin Mocha design system as
scripts/docs/model_figures.py.

    python scripts/docs/attribution_figure.py [--html-only DIR]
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
OUT = ROOT / "assets" / "feature_importance.png"

WIDTH = 1200  # CSS px; rendered at 2x (2400 px)

CSS = """
:root {
  --bg: #1e1e2e; --panel: #24243a; --panel-edge: #3b3b55; --grid: #313147;
  --text: #cdd6f4; --sub: #a6adc8; --muted: #7f849c; --mono-ink: #bac2de;
  --blue: #89b4fa; --peach: #fab387; --pink: #f38ba8; --green: #a6e3a1;
  --mauve: #cba6f7; --teal: #94e2d5; --yellow: #f9e2af; --surface: #1b1b2a;
}
* { box-sizing: border-box; margin: 0; }
body { width: %(w)dpx; background: var(--bg); color: var(--text);
  font-family: "Fira Sans", "Inter", sans-serif; padding: 24px 28px 22px; }
.mono { font-family: "JetBrains Mono", monospace; }
header { display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; }
h1 { font-size: 25px; font-weight: 600; letter-spacing: -0.2px; }
.subtitle { color: var(--sub); font-size: 13.5px; margin-top: 4px; }
.badge { font-family: "JetBrains Mono", monospace; font-size: 12px; color: var(--green);
  border: 1px solid #40624a; background: #1f2e27; border-radius: 9px; padding: 7px 13px;
  white-space: nowrap; }
.tiles { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-top: 14px; }
.tile { background: var(--panel); border: 1px solid var(--panel-edge); border-radius: 12px;
  padding: 8px 14px 9px; }
.tile .v { font-size: 22px; font-weight: 600; }
.tile .v small { font-size: 14px; color: var(--sub); font-weight: 500; margin-left: 3px; }
.tile .l { color: var(--sub); font-size: 12px; margin-top: 2px; }
.grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 12px; }
.panel { background: var(--panel); border: 1px solid var(--panel-edge); border-radius: 14px;
  padding: 13px 16px 11px; display: flex; flex-direction: column; }
.phead { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; }
.panel h2 { font-size: 15px; font-weight: 600; }
.pill { font-family: "JetBrains Mono", monospace; font-size: 10.5px; color: var(--sub);
  background: var(--surface); border: 1px solid var(--panel-edge); border-radius: 6px;
  padding: 2px 7px; white-space: nowrap; }
.psub { color: var(--muted); font-size: 11.5px; margin-top: 3px; line-height: 1.35; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 16px; margin: 8px 0 6px; font-size: 11.5px;
  color: var(--sub); }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.legend i { width: 10px; height: 10px; border-radius: 2.5px; display: inline-block; }
.sec-label { font-family: "JetBrains Mono", monospace; font-size: 10.5px; color: var(--muted);
  text-transform: uppercase; letter-spacing: 0.4px; margin: 9px 0 4px;
  padding-bottom: 3px; border-bottom: 1px solid var(--grid); display: flex;
  justify-content: space-between; }

/* Diverging / grouped bar rows */
.g-row { display: grid; grid-template-columns: 168px 1fr; align-items: center; padding: 4px 0; }
.g-row.tight { padding: 2.5px 0; }
.g-row.wide-l { grid-template-columns: 184px 1fr; }
.g-name { font-size: 12.5px; text-align: right; padding-right: 11px; line-height: 1.15; }
.g-name .tag { display: block; color: var(--muted); font-size: 10px;
  font-family: "JetBrains Mono", monospace; margin-top: 1px; }
.g-name.hl { color: var(--green); font-weight: 600; }
.g-name.un { color: var(--mauve); }
.g-track { position: relative; }
.gridline { position: absolute; top: 0; bottom: 0; width: 1px; background: var(--grid); }
.zero { position: absolute; top: 0; bottom: 0; width: 1.25px; background: #6c7086; z-index: 2; }
.refline { position: absolute; top: -2px; bottom: -2px; width: 0;
  border-left: 1.5px dashed var(--yellow); z-index: 1; opacity: 0.78; }
.bar-line { position: relative; height: 11px; margin: 2px 0; }
.bar-line.m { height: 12px; margin: 2.5px 0; }
.bar-line.single { height: 15px; margin: 3px 0; }
.bar { position: absolute; top: 0; bottom: 0; border-radius: 3px; z-index: 2; }
.bval { position: absolute; top: -1px; font-family: "JetBrains Mono", monospace; font-size: 10.5px;
  color: var(--mono-ink); white-space: nowrap; z-index: 4; line-height: 12px;
  background: rgba(36, 36, 58, 0.88); padding: 0 3px; border-radius: 3px; }
.bval.single { top: 1px; font-size: 11px; }
.bval.pos { color: var(--green); }
.bval.neg { color: var(--pink); }
.bval.dim { color: var(--sub); }
.sg-fail { display: inline-block; font-family: "JetBrains Mono", monospace; font-size: 9.8px;
  color: var(--pink); background: #36202c; border: 1px solid #72364a; border-radius: 5px;
  padding: 1px 6px; margin-left: 6px; vertical-align: middle; }

.axis { display: grid; grid-template-columns: 168px 1fr; height: 17px; margin-top: 2px; }
.axis.wide-l { grid-template-columns: 184px 1fr; }
.axis .ticks { position: relative; }
.axis .ticks span { position: absolute; transform: translateX(-50%%); font-size: 10px;
  color: var(--muted); font-family: "JetBrains Mono", monospace; white-space: nowrap; }

.pnote { margin-top: auto; padding-top: 8px; }
.pnote-box { background: var(--surface); border: 1px solid var(--grid); border-radius: 8px;
  padding: 7px 10px; color: var(--sub); font-size: 11.5px; line-height: 1.4; }
.pnote-box b { color: var(--text); font-weight: 600; }
.probes { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 8px; }
.probe { background: var(--surface); border: 1px solid var(--grid); border-radius: 8px;
  padding: 7px 10px; }
.probe .pv { font-family: "JetBrains Mono", monospace; font-size: 12px; font-weight: 600;
  color: var(--text); }
.probe .pl { font-size: 11px; color: var(--sub); margin-top: 2px; line-height: 1.3; }
.probe .ps { font-family: "JetBrains Mono", monospace; font-size: 10px; color: var(--muted);
  margin-top: 2px; }

.foot { margin-top: 12px; padding: 8px 14px; border: 1px solid var(--panel-edge);
  border-radius: 10px; background: var(--surface); color: var(--sub); font-size: 12px;
  line-height: 1.4; }
"""


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def pct(val: float, vmin: float, vmax: float) -> float:
    return 100.0 * (val - vmin) / (vmax - vmin)


def grid_html(ticks: list[tuple[float, str]], vmin: float, vmax: float, *, zero: bool = True) -> str:
    out = []
    for t, _ in ticks:
        if zero and abs(t) < 1e-12:
            continue
        out.append(f"<div class='gridline' style='left:{pct(t, vmin, vmax):.3f}%'></div>")
    if zero and vmin < 0 < vmax:
        out.append(f"<div class='zero' style='left:{pct(0.0, vmin, vmax):.3f}%'></div>")
    return "".join(out)


def axis_html(ticks: list[tuple[float, str]], vmin: float, vmax: float, *, wide_l: bool = False) -> str:
    spans = "".join(
        f"<span style='left:{pct(t, vmin, vmax):.3f}%'>{esc(lbl)}</span>"
        for t, lbl in ticks
    )
    cls = "axis wide-l" if wide_l else "axis"
    return f"<div class='{cls}'><div></div><div class='ticks'>{spans}</div></div>"


def diverging_bar(
    val: float,
    vmin: float,
    vmax: float,
    color: str,
    fmt: str = "{:+.3f}",
    *,
    line_cls: str = "bar-line",
    val_cls: str = "bval",
    extra_html: str = "",
    force_right: bool = False,
) -> str:
    z = pct(0.0, vmin, vmax)
    p = pct(val, vmin, vmax)
    left = min(z, p)
    width = max(abs(p - z), 0.35 if abs(val) >= 0.0005 else 0.18)
    txt = fmt.format(val)
    if val >= 0 or force_right:
        anchor = max(p, z)
        lbl = f"<div class='{val_cls}' style='left:calc({anchor:.3f}% + 5px)'>{esc(txt)}{extra_html}</div>"
    else:
        lbl = f"<div class='{val_cls}' style='right:calc({100.0 - left:.3f}% + 5px)'>{esc(txt)}{extra_html}</div>"
    return (
        f"<div class='{line_cls}'>"
        f"<div class='bar' style='left:{left:.3f}%;width:{width:.3f}%;background:{color}'></div>"
        f"{lbl}</div>"
    )


def render_panel_loo(d: dict) -> str:
    vmin, vmax = -0.278, 0.118
    ticks = [(-0.20, "-0.20"), (-0.10, "-0.10"), (0.0, "0"), (0.05, "+0.05")]
    grid = grid_html(ticks, vmin, vmax)
    leg = (
        "<div class='legend'>"
        "<span><i style='background:var(--blue)'></i>W1 C2 (in-dist)</span>"
        "<span><i style='background:var(--peach)'></i>NP500 (nat. prod.)</span>"
        "<span><i style='background:var(--pink)'></i>H1 (zero-shot 0%-CE)</span>"
        "</div>"
    )
    rows = []
    for r in d["rows"]:
        b1 = diverging_bar(r["w1_c2"], vmin, vmax, "var(--blue)")
        b2 = diverging_bar(r["np500"], vmin, vmax, "var(--peach)")
        b3 = diverging_bar(r["h1"], vmin, vmax, "var(--pink)")
        rows.append(
            f"<div class='g-row'><div class='g-name'>{esc(r['label'])}"
            f"<span class='tag'>{esc(r['tag'])}</span></div>"
            f"<div class='g-track'>{grid}{b1}{b2}{b3}</div></div>"
        )
    return (
        "<div class='panel'>"
        f"<div class='phead'><h2>{esc(d['title'])}</h2><span class='pill'>{esc(d['meta'])}</span></div>"
        f"<div class='psub'>{esc(d['subtitle'])}</div>"
        f"{leg}{''.join(rows)}{axis_html(ticks, vmin, vmax)}"
        f"<div class='pnote'><div class='pnote-box'>{esc(d['note'])}</div></div>"
        "</div>"
    )


def render_panel_shapley(d: dict) -> str:
    vmin, vmax = -0.145, 0.345
    ticks = [(-0.10, "-0.10"), (0.0, "0"), (0.10, "+0.10"), (0.20, "+0.20"), (0.30, "+0.30")]
    grid = grid_html(ticks, vmin, vmax)
    leg = (
        "<div class='legend'>"
        "<span><i style='background:var(--green)'></i>np/C2 (in-DB, 0.940)</span>"
        "<span><i style='background:var(--pink)'></i>np/C3 (novel / absent, 0.729)</span>"
        "</div>"
    )
    rows = []
    for r in d["rows"]:
        b1 = diverging_bar(r["np_c2"], vmin, vmax, "var(--green)")
        b2 = diverging_bar(r["np_c3"], vmin, vmax, "var(--pink)")
        rows.append(
            f"<div class='g-row tight'><div class='g-name'>{esc(r['label'])}</div>"
            f"<div class='g-track'>{grid}{b1}{b2}</div></div>"
        )
    return (
        "<div class='panel'>"
        f"<div class='phead'><h2>{esc(d['title'])}</h2><span class='pill'>{esc(d['meta'])}</span></div>"
        f"<div class='psub'>{esc(d['subtitle'])}</div>"
        f"{leg}{''.join(rows)}{axis_html(ticks, vmin, vmax)}"
        f"<div class='pnote'><div class='pnote-box'>{esc(d['note'])}</div></div>"
        "</div>"
    )


def render_panel_v13(d: dict) -> str:
    # Block 1: full-stack frozen v13 removals (range -0.105 to +0.005)
    fs_min, fs_max = -0.105, 0.005
    fs_ticks = [(-0.08, "-0.08"), (-0.04, "-0.04"), (0.0, "0")]
    fs_grid = grid_html(fs_ticks, fs_min, fs_max)
    fs_rows = []
    for r in d["fullstack"]:
        z = pct(0.0, fs_min, fs_max)
        p = pct(r["delta"], fs_min, fs_max)
        w = max(z - p, 0.5)
        bar = (
            f"<div class='bar-line single'>"
            f"<div class='bar' style='left:{p:.3f}%;width:{w:.3f}%;background:var(--mauve)'></div>"
            f"<div class='bval single' style='right:calc({100.0 - p:.3f}% + 6px)'>{r['delta']:+.3f}</div>"
            f"</div>"
        )
        fs_rows.append(
            f"<div class='g-row wide-l tight'><div class='g-name'>{esc(r['label'])}"
            f"<span class='tag'>{esc(r['tag'])}</span></div>"
            f"<div class='g-track'>{fs_grid}{bar}</div></div>"
        )

    # Block 2: Stage B BMG knockouts (range -0.0118 to +0.0135 so labels & badges have generous breathing room)
    sb_min, sb_max = -0.0118, 0.0135
    sb_ticks = [(-0.008, "-0.008"), (-0.004, "-0.004"), (0.0, "0")]
    sb_grid = grid_html(sb_ticks, sb_min, sb_max)
    sb_rows = []
    for r in d["stageb"]:
        z = pct(0.0, sb_min, sb_max)
        p = pct(r["delta"], sb_min, sb_max)
        w = max(z - p, 0.5)
        color = "var(--pink)" if r["badge"] else "var(--teal)"
        badge_html = (
            f"<div class='bval single' style='left:calc({z:.3f}% + 6px)'>"
            f"<span class='sg-fail'>{esc(r['badge'])}</span></div>"
            if r["badge"]
            else ""
        )
        bar = (
            f"<div class='bar-line single'>"
            f"<div class='bar' style='left:{p:.3f}%;width:{w:.3f}%;background:{color}'></div>"
            f"<div class='bval single' style='right:calc({100.0 - p:.3f}% + 5px)'>{r['delta']:+.4f}</div>"
            f"{badge_html}"
            f"</div>"
        )
        sb_rows.append(
            f"<div class='g-row wide-l tight'><div class='g-name'>{esc(r['label'])}"
            f"<span class='tag'>{esc(r['tag'])}</span></div>"
            f"<div class='g-track'>{sb_grid}{bar}</div></div>"
        )

    return (
        "<div class='panel'>"
        f"<div class='phead'><h2>{esc(d['title'])}</h2><span class='pill'>{esc(d['meta'])}</span></div>"
        f"<div class='psub'>{esc(d['subtitle'])}</div>"
        "<div class='sec-label'><span>Full-stack v13 ablations (frozen eval)</span><span>Δ MRR@25</span></div>"
        f"{''.join(fs_rows)}{axis_html(fs_ticks, fs_min, fs_max, wide_l=True)}"
        "<div class='sec-label'><span>Stage B physics knockouts (base BMG 0.7726)</span><span>Δ BMG · SwapGuard</span></div>"
        f"{''.join(sb_rows)}{axis_html(sb_ticks, sb_min, sb_max, wide_l=True)}"
        f"<div class='pnote'><div class='pnote-box'>{esc(d['note'])}</div></div>"
        "</div>"
    )


def render_panel_lb(d: dict) -> str:
    vmin, vmax = 0.35, 0.585
    ticks = [(0.35, "0.35"), (0.40, "0.40"), (0.45, "0.45"), (0.50, "0.50"), (0.55, "0.55")]
    grid = grid_html(ticks, vmin, vmax, zero=False)
    ref_x = pct(d["second_place_priv"], vmin, vmax)
    ref_line = f"<div class='refline' style='left:{ref_x:.3f}%'></div>"
    leg = (
        "<div class='legend'>"
        "<span><i style='background:var(--blue)'></i>Public LB</span>"
        "<span><i style='background:var(--green)'></i>Private LB</span>"
        "<span><i style='background:var(--mauve)'></i>Unselected Priv</span>"
        "<span><i style='background:var(--yellow);height:2px'></i>#2 Private (0.486)</span>"
        "</div>"
    )
    rows = []
    for m in d["milestones"]:
        p_pub = pct(m["pub"], vmin, vmax)
        cls_name = "g-name hl" if m.get("highlight") else ("g-name un" if m.get("unselected") else "g-name")
        if m["priv"] is None:
            bar = (
                f"<div class='bar-line single'>"
                f"<div class='bar' style='left:0;width:{p_pub:.3f}%;background:var(--blue)'></div>"
                f"<div class='bval single' style='left:calc({p_pub:.3f}% + 6px)'>{m['pub']:.3f} <span class='dim'>Pub</span></div>"
                f"</div>"
            )
        else:
            p_priv = pct(m["priv"], vmin, vmax)
            priv_col = "var(--mauve)" if m.get("unselected") else "var(--green)"
            bar = (
                f"<div class='bar-line m'>"
                f"<div class='bar' style='left:0;width:{p_pub:.3f}%;background:var(--blue)'></div>"
                f"<div class='bval' style='left:calc({p_pub:.3f}% + 5px)'>{m['pub']:.3f} Pub</div>"
                f"</div>"
                f"<div class='bar-line m'>"
                f"<div class='bar' style='left:0;width:{p_priv:.3f}%;background:{priv_col}'></div>"
                f"<div class='bval' style='left:calc({p_priv:.3f}% + 5px)'>{m['priv']:.3f} Priv</div>"
                f"</div>"
            )
        rows.append(
            f"<div class='g-row wide-l tight'><div class='{cls_name}'>{esc(m['label'])}"
            f"<span class='tag'>{esc(m['tag'])}</span></div>"
            f"<div class='g-track'>{grid}{ref_line}{bar}</div></div>"
        )

    probes_html = "".join(
        f"<div class='probe'><div class='pv'>{esc(p['value'])}</div>"
        f"<div class='pl'>{esc(p['label'])}</div>"
        f"<div class='ps'>{esc(p['sub'])}</div></div>"
        for p in d["probes"]
    )
    return (
        "<div class='panel'>"
        f"<div class='phead'><h2>{esc(d['title'])}</h2><span class='pill'>{esc(d['meta'])}</span></div>"
        f"<div class='psub'>{esc(d['subtitle'])}</div>"
        f"{leg}{''.join(rows)}{axis_html(ticks, vmin, vmax, wide_l=True)}"
        f"<div class='pnote'><div class='probes'>{probes_html}</div></div>"
        "</div>"
    )


def build_html(data: dict) -> str:
    tiles = "".join(
        f"<div class='tile'><div class='v'>{esc(t['value'])}"
        + (f"<small>{esc(t['unit'])}</small>" if t["unit"] else "")
        + f"</div><div class='l'>{esc(t['label'])}</div></div>"
        for t in data["tiles"]
    )
    body = f"""
<header>
  <div>
    <h1>{esc(data['title'])}</h1>
    <div class="subtitle">{esc(data['subtitle'])}</div>
  </div>
  <div class="badge">100% held-out · zero pc_sids</div>
</header>
<div class="tiles">{tiles}</div>
<div class="grid2">
  {render_panel_loo(data['panel_loo'])}
  {render_panel_shapley(data['panel_shapley'])}
</div>
<div class="grid2">
  {render_panel_v13(data['panel_v13_ablations'])}
  {render_panel_lb(data['panel_lb'])}
</div>
<div class="foot">{esc(data['footnote'])}</div>
"""
    return (
        "<!doctype html><html><head><meta charset='utf-8'><style>"
        + CSS % {"w": WIDTH}
        + "</style></head><body>"
        + body
        + "</body></html>"
    )


def render(html_text: str, out: Path, workdir: Path) -> None:
    chrome = shutil.which("chromium") or shutil.which("google-chrome") or shutil.which("chrome")
    if chrome is None:
        raise SystemExit("needs chromium on PATH")
    env = {**os.environ, "XDG_CONFIG_HOME": str(workdir / "config")}
    src = workdir / f"{out.stem}.html"
    src.write_text(html_text)
    measure = workdir / "measure.html"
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
        capture_output=True,
        env=env,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--html-only", type=Path, help="write HTML to this dir instead of PNG")
    args = ap.parse_args()
    data = json.loads(DATA.read_text())
    html_text = build_html(data)
    if args.html_only:
        args.html_only.mkdir(parents=True, exist_ok=True)
        (args.html_only / "feature_importance.html").write_text(html_text)
        return
    with tempfile.TemporaryDirectory(dir=ROOT / ".worktrees") as tmp:
        render(html_text, OUT, Path(tmp))
        print(OUT)


if __name__ == "__main__":
    main()
