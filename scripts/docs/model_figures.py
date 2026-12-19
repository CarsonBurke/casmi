"""Render the v13 parameter-count and training-compute figures for the README.

Reads assets/data/v13_models.json (counted from the submission-assets release
checkpoints and the mlq job records) and writes assets/params.png and
assets/training_time.png through headless Chromium.

    python scripts/docs/model_figures.py [--html-only]
"""

from __future__ import annotations

import argparse
import html
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "assets" / "data" / "v13_models.json"
ASSETS = ROOT / "assets"

WIDTH = 1200  # CSS px; rendered at 2x

# Catppuccin Mocha, ordered so neighbours in the stacked bar stay CVD-separable.
FAMILIES = {
    "writer": ("De novo writer", "#cba6f7"),
    "treecross": ("TreeCross", "#fab387"),
    "inverse": ("Inverse retriever", "#89b4fa"),
    "forward": ("Forward fragmentation", "#a6e3a1"),
    "e2e": ("Axial IsoFormer (E2E)", "#f38ba8"),
    "omni": ("Omni", "#94e2d5"),
}


@dataclass(frozen=True)
class Row:
    keys: tuple[str, ...]
    label: str
    tag: str
    family: str


ROWS = {
    "A": [
        Row(("writer_c2",), "Writer c2", "run/best.pt", "writer"),
        Row(("writer_aprime",), "Writer A′", "novel-z-a1", "writer"),
        Row(("writer_f0",), "Writer scorer f0", "f0.pt", "writer"),
        Row(("inverse",), "Inverse", "v3_frag", "inverse"),
        Row(("omni_kin2",), "Omni kin2", "ema_2822", "omni"),
        Row(("forward_v2", "readout"), "Forward-v2", "+ 6.9K readout", "forward"),
    ],
    "B": [
        Row(("tc_v3",), "TreeCross-v3", "RAG-free", "treecross"),
        Row(("tc_v7",), "TreeCross", "package-v7 · RAG", "treecross"),
        Row(("e2e_v2",), "E2E-v2", "stepped-CE", "e2e"),
        Row(("e2e_v7",), "E2E", "package-v7", "e2e"),
        Row(("fwd6b",), "Forward-v6b", "", "forward"),
        Row(("fwd5",), "Forward-v5", "latent-CE", "forward"),
        Row(("fwd45",), "Forward-v4.5", "", "forward"),
        Row(("e2e_backbone",), "E2E backbone", "ema_5176", "omni"),
    ],
}
STAGE_TITLES = {
    "A": "Stage A · shortlist + de novo",
    "B": "Stage B · physics ensemble",
}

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
.panel { background: var(--panel); border: 1px solid var(--panel-edge); border-radius: 14px;
  padding: 13px 18px 10px; margin-top: 12px; }
.panel h2 { font-size: 15.5px; margin-bottom: 4px; font-weight: 600; }
.panel .meta { color: var(--muted); font-size: 12px; float: right; margin-top: 3px; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 20px; margin-top: 10px; font-size: 12.5px;
  color: var(--sub); }
.legend span { display: inline-flex; align-items: center; gap: 7px; }
.legend i { width: 11px; height: 11px; border-radius: 3px; display: inline-block; }
.legend b { color: var(--text); font-weight: 500; font-family: "JetBrains Mono", monospace;
  font-size: 11.5px; }
.stack { display: flex; gap: 2px; height: 22px; margin-top: 12px; }
.stack div { height: 100%%; }
.stack div:first-child { border-radius: 5px 0 0 5px; }
.stack div:last-child { border-radius: 0 5px 5px 0; }
.cols { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
.row { display: grid; grid-template-columns: 158px 1fr; align-items: center; height: 28px; }
.name { font-size: 13.5px; text-align: right; padding-right: 12px; line-height: 1.12; }
.name .tag { display: block; color: var(--muted); font-size: 10.5px;
  font-family: "JetBrains Mono", monospace; }
.track { position: relative; height: 100%%; }
.gridline { position: absolute; top: 0; bottom: 0; width: 1px; background: var(--grid); }
.baseline { position: absolute; top: 0; bottom: 0; left: 0; width: 1px; background: #585b70; }
.bar { position: absolute; top: 7px; height: 14px; border-radius: 0 4px 4px 0; }
.ghost { position: absolute; top: 7px; height: 14px; border-radius: 0 4px 4px 0; opacity: 0.32; }
.val { position: absolute; top: 5px; font-family: "JetBrains Mono", monospace; font-size: 11.5px;
  color: var(--mono-ink); white-space: nowrap; }
.val .dim { color: var(--muted); }
.axis { display: grid; grid-template-columns: 158px 1fr; height: 18px; margin-top: 2px; }
.axis .ticks { position: relative; }
.axis .ticks span { position: absolute; transform: translateX(-50%%); font-size: 10.5px;
  color: var(--muted); font-family: "JetBrains Mono", monospace; white-space: nowrap; }
.keys { margin-top: 10px; }
.extra { margin-top: 10px; padding-top: 9px; border-top: 1px solid var(--grid);
  color: var(--sub); font-size: 12.5px; line-height: 1.5; }
.extra .mono { color: var(--text); font-size: 11.5px; }
.foot { margin-top: 12px; padding: 8px 14px; border: 1px solid var(--panel-edge);
  border-radius: 10px; background: #1b1b2a; color: var(--sub); font-size: 12.5px; }
.foot + .foot { margin-top: 8px; }
.foot .mono { color: var(--text); font-size: 11.5px; }
"""


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def fmt_params(n: float) -> str:
    if n >= 1e6:
        return f"{n / 1e6:.1f}M" if n < 1e8 else f"{n / 1e6:.0f}M"
    return f"{n / 1e3:.1f}K"


def page(body: str) -> str:
    return (
        "<!doctype html><html><head><meta charset='utf-8'><style>"
        + CSS % {"w": WIDTH}
        + "</style></head><body>"
        + body
        + "</body></html>"
    )


def axis(ticks: list[tuple[float, str]], vmax: float) -> str:
    spans = "".join(f"<span style='left:{100 * v / vmax:.3f}%'>{esc(t)}</span>" for v, t in ticks)
    return f"<div class='axis'><div></div><div class='ticks'>{spans}</div></div>"


def gridlines(ticks: list[tuple[float, str]], vmax: float) -> str:
    return "".join(
        f"<div class='gridline' style='left:{100 * v / vmax:.3f}%'></div>" for v, _ in ticks if v > 0
    )


def bar_row(row: Row, grid: str, segments: str, label_html: str, label_at: float) -> str:
    tag = f"<span class='tag'>{esc(row.tag)}</span>" if row.tag else ""
    return (
        f"<div class='row'><div class='name'>{esc(row.label)}{tag}</div>"
        f"<div class='track'>{grid}<div class='baseline'></div>{segments}"
        f"<div class='val' style='left:calc({label_at:.3f}% + 7px)'>{label_html}</div>"
        "</div></div>"
    )


def legend(items: list[tuple[str, str, str]]) -> str:
    return (
        "<div class='legend'>"
        + "".join(
            f"<span><i style='background:{c}'></i>{esc(n)}" + (f" <b>{esc(v)}</b>" if v else "") + "</span>"
            for n, c, v in items
        )
        + "</div>"
    )


def lgbm_key(entry: dict) -> str:
    """'S2 ranker (s2, omni features)' -> 's2'."""
    return esc(entry["name"].split("(")[1].split(",")[0].rstrip(")"))


def params_figure(data: dict) -> str:
    models = {m["key"]: m for m in data["models"]}
    totals = data["totals"]

    def eff(row: Row) -> int:
        return sum(models[k]["params_effective_distinct"] for k in row.keys)

    def stored(row: Row) -> int:
        return sum(models[k]["params"] for k in row.keys)

    rows = [r for stage in ROWS.values() for r in stage]
    by_family = {f: 0 for f in FAMILIES}
    for r in rows:
        by_family[r.family] += eff(r)
    total = sum(by_family.values())
    assert total == totals["params_effective_distinct_at_inference"], total

    stack = "".join(f"<div style='flex:{v};background:{FAMILIES[f][1]}'></div>" for f, v in by_family.items())
    fam_legend = legend([(FAMILIES[f][0], FAMILIES[f][1], fmt_params(v)) for f, v in by_family.items()])

    vmax = 70e6
    ticks = [(v * 1e6, f"{v}M" if v else "0") for v in range(0, 71, 10)]
    grid = gridlines(ticks, vmax)

    def stage_panel(stage: str, extra: str = "") -> str:
        out = []
        for r in ROWS[stage]:
            color = FAMILIES[r.family][1]
            e, s = eff(r), stored(r)
            segs = ""
            if s > e:
                segs += (
                    f"<div class='ghost' style='left:0;width:{100 * s / vmax:.3f}%;background:{color}'></div>"
                )
            segs += f"<div class='bar' style='left:0;width:{max(100 * e / vmax, 0.25):.3f}%;background:{color}'></div>"
            if s > e:
                label = f"{fmt_params(e)} <span class='dim'>live · {fmt_params(s)} stored</span>"
            else:
                label = fmt_params(e)
            out.append(bar_row(r, grid, segs, label, 100 * s / vmax))
        stage_total = sum(eff(r) for r in ROWS[stage])
        return (
            f"<div class='panel'><span class='meta mono'>{fmt_params(stage_total)}</span>"
            f"<h2>{esc(STAGE_TITLES[stage])}</h2>" + "".join(out) + axis(ticks, vmax) + extra + "</div>"
        )

    lgbm_txt = " · ".join(
        f"<span class='mono'>{lgbm_key(e)}</span> {e['boosters']}×{e['trees'] // e['boosters']}"
        for e in data["lightgbm"]
    )
    lgbm_extra = (
        "<div class='extra'>Not counted: three LightGBM lambdarank rankers, folds × trees "
        f"{lgbm_txt} ({totals['lightgbm_leaves']:,} leaves).</div>"
    )
    body = f"""
<header>
  <div>
    <h1>Model size · v13</h1>
    <div class="subtitle">Parameters in every checkpoint the 1st-place kernel loads, counted from the released weights</div>
  </div>
  <div class="badge">sha256-verified release files</div>
</header>
<div class="tiles">
  <div class="tile"><div class="v">{total / 1e6:.1f}<small>M</small></div><div class="l">neural parameters at inference</div></div>
  <div class="tile"><div class="v">{totals["neural_checkpoints_loaded"]}</div><div class="l">float32 checkpoints · largest 64.4M</div></div>
  <div class="tile"><div class="v">{totals["lightgbm_trees"]:,}</div><div class="l">LightGBM trees · {totals["lightgbm_leaves"] / 1e3:.1f}K leaves</div></div>
  <div class="tile"><div class="v">2<small>× T4</small></div><div class="l">Kaggle inference · FP16 autocast</div></div>
</div>
<div class="panel">
  <span class="meta">share of {total / 1e6:.1f}M</span><h2>By family</h2>
  <div class="stack">{stack}</div>
  {fam_legend}
</div>
<div class="cols">{stage_panel("A", lgbm_extra)}{stage_panel("B")}</div>
<div class="foot">Both E2E engines copy their fine-tuned Omni trunk (7.51M) over the shared <span class="mono">ema_5176</span> backbone, so only 46.6K of its 7.55M stored weights run (faded bar). Stored total: <span class="mono">{totals["params_stored_in_loaded_files"] / 1e6:.1f}M</span>.</div>
"""
    return page(body)


def time_figure(data: dict) -> str:
    models = {m["key"]: m for m in data["models"]}
    totals = data["totals"]

    def final(row: Row) -> float:
        return sum(models[k]["train_final_h"] for k in row.keys)

    def chain(row: Row) -> float:
        return sum(models[k]["train_chain_h"] for k in row.keys)

    def shared(row: Row) -> bool:
        return any("card was shared" in (models[k]["notes"] or "") for k in row.keys)

    rows = [r for stage in ROWS.values() for r in stage]
    final_sum = sum(final(r) for r in rows)
    assert abs(final_sum - totals["train_final_h_sum_known"]) < 0.01, final_sum

    vmax = 3.3  # headroom past the 2.5 h tick for the tip labels
    ticks = [(v / 2, f"{v / 2:g} h") for v in range(0, 6)]
    grid = gridlines(ticks, vmax)

    def stage_panel(stage: str, extra: str = "") -> str:
        out = []
        for r in ROWS[stage]:
            color = FAMILIES[r.family][1]
            f, c = final(r), chain(r)
            segs = ""
            if c - f > 1e-3:
                segs += (
                    f"<div class='ghost' style='left:0;width:{100 * c / vmax:.3f}%;background:{color}'></div>"
                )
            segs += f"<div class='bar' style='left:0;width:{100 * f / vmax:.3f}%;background:{color}'></div>"
            mark = "†" if shared(r) else ""
            if c - f > 1e-3:
                label = f"{f:.2f} h{mark} <span class='dim'>/ {c:.2f} h</span>"
            else:
                label = f"{f:.2f} h{mark}"
            out.append(bar_row(r, grid, segs, label, 100 * c / vmax))
        return (
            f"<div class='panel'><span class='meta mono'>{sum(final(r) for r in ROWS[stage]):.2f} h final</span>"
            f"<h2>{esc(STAGE_TITLES[stage])}</h2>" + "".join(out) + axis(ticks, vmax) + extra + "</div>"
        )

    key_legend = legend(
        [
            ("Final training run", "#9399b2", ""),
            (
                "Warm-start ancestors it was fine-tuned from · labels read final / with ancestors",
                "#9399b24f",
                "",
            ),
        ]
    )
    lgbm_extra = (
        "<div class='extra'>LightGBM rankers train on CPU: "
        + " · ".join(
            f"<span class='mono'>{lgbm_key(e)}</span> "
            + ("≤" if "upper bound" in e["training"]["status"] else "")
            + f"{e['training']['time_h']:.2f} h"
            for e in data["lightgbm"]
        )
        + ".</div>"
    )
    jobs = totals["train_gpu_h_dedup_union_basis"].split(" mlq jobs")[0].split()[-1]
    body = f"""
<header>
  <div>
    <h1>Training compute · v13</h1>
    <div class="subtitle">Measured GPU-hours for every loaded checkpoint, from the job-queue records of each run and its warm-start lineage</div>
  </div>
  <div class="badge">measured from mlq leases</div>
</header>
<div class="tiles">
  <div class="tile"><div class="v">{totals["train_gpu_h_dedup_union_all_chains"]:.1f}<small>GPU-h</small></div><div class="l">all runs incl. ancestors, each once</div></div>
  <div class="tile"><div class="v">{final_sum:.1f}<small>GPU-h</small></div><div class="l">final runs of the 15 checkpoints</div></div>
  <div class="tile"><div class="v">{jobs}</div><div class="l">training jobs in the lineage</div></div>
  <div class="tile"><div class="v">1<small>× RTX 5090</small></div><div class="l">every neural run · local, 32 GB</div></div>
</div>
<div class="keys">{key_legend}</div>
<div class="cols">{stage_panel("A", lgbm_extra)}{stage_panel("B")}</div>
<div class="foot">Ancestor chains overlap (both E2E engines descend from <span class="mono">ema_5176</span>), so per-row totals don't add up to the {totals["train_gpu_h_dedup_union_all_chains"]:.2f} GPU-h union. † The GPU was shared with other jobs for part of the run, so these hours overstate exclusive use.</div>
"""
    return page(body)


def render(html_text: str, out: Path, workdir: Path) -> None:
    chrome = shutil.which("chromium") or shutil.which("google-chrome") or shutil.which("chrome")
    if chrome is None:
        raise SystemExit("needs chromium on PATH")
    # Isolated profile + config home: headless runs never touch the user's browser state.
    env = {**os.environ, "XDG_CONFIG_HOME": str(workdir / "config")}
    src = workdir / f"{out.stem}.html"
    src.write_text(html_text)
    # Measure the content height so the screenshot is cropped to it.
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
    ap.add_argument("--html-only", type=Path, help="write HTML to this dir instead of PNGs")
    args = ap.parse_args()
    data = json.loads(DATA.read_text())
    figures = {
        "params": params_figure(data),
        "training_time": time_figure(data),
    }
    if args.html_only:
        args.html_only.mkdir(parents=True, exist_ok=True)
        for name, text in figures.items():
            (args.html_only / f"{name}.html").write_text(text)
        return
    with tempfile.TemporaryDirectory(dir=ROOT / ".worktrees") as tmp:
        for name, text in figures.items():
            render(text, ASSETS / f"{name}.png", Path(tmp))
            print(ASSETS / f"{name}.png")


if __name__ == "__main__":
    main()
