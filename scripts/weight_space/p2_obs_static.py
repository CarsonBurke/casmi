"""Phase-2 obs: static first-layer / condition weight reads (CPU, small tensors only).

Forward v2: the learned measurement model (per-domain ppm accuracy and per (domain, mode) offset).
Inverse v3_frag / v3_mined8x: input-weight norms of the spectrum encoder's first layer (`spec.peak_in.0`,
258 inputs: m/z Fourier sin/cos x 64, loss Fourier sin/cos x 64, sqrt intensity, log intensity / 10) and the
condition MLP (`spec.cond.0`: precursor Fourier 128, has-CE, mean CE / 100, CE spread / 100, precursor / 1000),
the norms of the condition embedding rows, and their training updates (W - W0 from the exact seed-0 init).

    uv run python -m scripts.weight_space.p2_obs_static
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/weight_space"))
OUT = ROOT / "data/tmp/weight_space_20261108/phase2/obs"
N_F = 64
PERIODS = np.exp(np.linspace(math.log(1e-3), math.log(2000.0), N_F))


def forward_measurement() -> dict:
    from casmi.data.domains import DOMAINS
    sd = torch.load(ROOT / "runs/forward/v2/best.pt", map_location="cpu", weights_only=False)["model"]
    sig = torch.exp(sd["log_sigma_ppm"]).numpy()
    off = sd["offset_ppm"].numpy()
    out = {"sigma_abs_mDa": float(torch.exp(sd["log_sigma_abs"]) * 1e3), "domains": {}}
    for i, d in enumerate(DOMAINS):
        out["domains"][d] = {"sigma_ppm": float(sig[i]), "offset_ppm_pos": float(off[i, 1]), "offset_ppm_neg": float(off[i, 0])}
    cond = {k: v for k, v in sd.items() if k.startswith("cond.")}
    out["cond_row_norms"] = {k: v.norm(dim=1).tolist() for k, v in cond.items() if k.endswith("weight") and v.ndim == 2
                             and k.split(".")[1] in ("adduct", "lib", "domain", "mode")}
    return out


def inverse_reads(name: str) -> dict:
    from inverse_common import load_model
    model, cfg, init = load_model(name, "cpu", init=True)
    sd = model.state_dict()
    W = sd["spec.peak_in.0.weight"].double()  # (d, 258)
    W0 = init["spec.peak_in.0.weight"].double()
    col = W.norm(dim=0).numpy()
    dcol = (W - W0).norm(dim=0).numpy()
    groups = {"mz_band": [np.r_[k, N_F + k] for k in range(N_F)], "loss_band": [np.r_[2 * N_F + k, 3 * N_F + k] for k in range(N_F)]}
    res = {"peak_in": {
        "mz_band_norm": [float(np.sqrt((col[c] ** 2).sum())) for c in groups["mz_band"]],
        "loss_band_norm": [float(np.sqrt((col[c] ** 2).sum())) for c in groups["loss_band"]],
        "mz_band_update": [float(np.sqrt((dcol[c] ** 2).sum())) for c in groups["mz_band"]],
        "loss_band_update": [float(np.sqrt((dcol[c] ** 2).sum())) for c in groups["loss_band"]],
        "sqrt_int_norm": float(col[4 * N_F]), "log_int_norm": float(col[4 * N_F + 1]),
        "sqrt_int_update": float(dcol[4 * N_F]), "log_int_update": float(dcol[4 * N_F + 1]),
        "init_col_norm_median": float(np.median(W0.norm(dim=0).numpy())),
        "cos_sqrt_log": float(torch.nn.functional.cosine_similarity(W[:, 4 * N_F], W[:, 4 * N_F + 1], dim=0)),
    }}
    C = sd["spec.cond.0.weight"].double()
    C0 = init["spec.cond.0.weight"].double()
    cc, dc = C.norm(dim=0).numpy(), (C - C0).norm(dim=0).numpy()
    res["cond_in"] = {"prec_band_norm": [float(np.hypot(cc[k], cc[N_F + k])) for k in range(N_F)],
                      "has_ce": float(cc[2 * N_F]), "mean_ce": float(cc[2 * N_F + 1]), "spread_ce": float(cc[2 * N_F + 2]),
                      "prec_scalar": float(cc[2 * N_F + 3]),
                      "update": {"has_ce": float(dc[2 * N_F]), "mean_ce": float(dc[2 * N_F + 1]),
                                 "spread_ce": float(dc[2 * N_F + 2]), "prec_scalar": float(dc[2 * N_F + 3])}}
    for emb in ("adduct", "domain", "lib"):
        w, w0 = sd[f"spec.{emb}.weight"], init[f"spec.{emb}.weight"]
        res[f"{emb}_rows"] = {"norm": w.norm(dim=1).tolist(), "update": (w - w0).norm(dim=1).tolist()}
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"periods_Da": PERIODS.tolist(), "forward": forward_measurement()}
    for name in ("frag", "mined8x"):
        res[name] = inverse_reads(name)
    (OUT / "static.json").write_text(json.dumps(res, indent=1))
    f = res["forward"]
    print("forward sigma_abs mDa", round(f["sigma_abs_mDa"], 3))
    for d, v in f["domains"].items():
        print(d, {k: round(x, 3) for k, x in v.items()})
    for name in ("frag", "mined8x"):
        p = res[name]["peak_in"]
        print(name, "sqrt_int", round(p["sqrt_int_norm"], 3), "log_int", round(p["log_int_norm"], 3),
              "median mz band", round(float(np.median(p["mz_band_norm"])), 3), "median loss band",
              round(float(np.median(p["loss_band_norm"])), 3), "cos", round(p["cos_sqrt_log"], 3))
        c = res[name]["cond_in"]
        print(name, "cond", {k: round(v, 3) for k, v in c.items() if not isinstance(v, (list, dict))},
              "median prec band", round(float(np.median(c["prec_band_norm"])), 3), c["update"])


if __name__ == "__main__":
    main()
