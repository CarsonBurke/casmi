"""Print a compact side-by-side comparison table of all `v8-release` ablation `report.json` artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path("/home/marvin/Documents/repositories/casmi/data/tmp/v8_release_20261129/ablations")


def fmt(d: dict, key: str = "arm") -> str:
    v = d.get(key)
    return f"{v:.5f}" if isinstance(v, (int, float)) else "  n/a  "


def fmt_d(d: dict) -> str:
    val = d.get("delta")
    ci = d.get("ci95", [None, None])
    if not isinstance(val, (int, float)):
        return "n/a"
    sig = "*" if (isinstance(ci[0], (int, float)) and ci[0] > 0) else ""
    return f"{val:+.5f}{sig}"


def main() -> None:
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    dirs = sorted(p for p in base.iterdir() if p.is_dir() and (p / "report.json").is_file())
    if not dirs:
        print(f"No report.json found in {base}")
        return
    hdr = (
        f"{'Arm':26s} | {'SG right/perm/rho':21s} | {'W1 all':16s} | {'W1 disj':16s} | "
        f"{'W1 chem':16s} | {'EnvNP250':16s} | {'EnvNP stp':15s} | {'H1 zs':16s} | {'NP500 zs':16s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for d in dirs:
        rep = json.loads((d / "report.json").read_text())
        sg = rep["swapguard_pure_physics"]
        ok = "PASS" if sg["passed"] else "FAIL"
        sg_s = f"{sg['right_mrr']:.4f}/{sg['perm_mrr']:.4f}/{sg['median_rho']:.3f}{ok[0]}"
        a2 = rep["w1_oof"]["arm2_cross_channel"]
        zs = rep["zero_shot"]
        chem_k = next((k for k in a2 if k.startswith("chemistry_")), None)
        chem_d = a2[chem_k] if chem_k else {}
        env_all = a2.get("enveda_np_250", {})
        env_stp = a2.get("enveda_np_stepped", {})
        h1 = zs["h1"]["arm2_cross_channel"]
        np5 = zs["np500"]["arm2_cross_channel"]
        print(
            f"{d.name:26s} | {sg_s:21s} | "
            f"{fmt(a2['all_2736'])} ({fmt_d(a2['all_2736']):>9s}) | "
            f"{fmt(a2['disjoint_1713'])} ({fmt_d(a2['disjoint_1713']):>9s}) | "
            f"{fmt(chem_d)} ({fmt_d(chem_d):>9s}) | "
            f"{fmt(env_all)} ({fmt_d(env_all):>9s}) | "
            f"{fmt(env_stp)} ({fmt_d(env_stp):>8s}) | "
            f"{fmt(h1)} ({fmt_d(h1):>9s}) | "
            f"{fmt(np5)} ({fmt_d(np5):>9s})"
        )


if __name__ == "__main__":
    main()
