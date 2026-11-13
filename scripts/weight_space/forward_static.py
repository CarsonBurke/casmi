"""Static weight reading of forward v2 and its three per-peak readouts (2026-11-08, CPU, 2 threads).

No model execution: the forward model is only *constructed* (seed 0, as `casmi.forward.train.main`) to recover
its exact initialization, so every tensor's training update W - W0 is available. Outputs
data/tmp/weight_space_20261108/forward/static.json.

    .venv/bin/python scripts/weight_space/forward_static.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(2)
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/tmp/weight_space_20261108/forward"
READOUTS = {
    "g": ROOT / "data/models/readout_fwd_v2_g.pt",
    "mined8x_g": ROOT / "data/tmp/w2_p1_20261022/models/readout_fwd_v2_mined8x_g.pt",
    "c_refit": ROOT / "data/tmp/w2_p1_20261022/models/readout_fwd_v2_c_refit.pt",
}


def sv(m: torch.Tensor) -> np.ndarray:
    return torch.linalg.svdvals(m.double()).numpy()


def ranks(s: np.ndarray) -> dict:
    e = s ** 2
    p = e / e.sum()
    return {"stable": float(e.sum() / e.max()), "participation": float(e.sum() ** 2 / (e ** 2).sum()),
            "entropy": float(np.exp(-(p * np.log(p + 1e-300)).sum())),
            "n90": int(np.searchsorted(np.cumsum(p), .9) + 1), "n99": int(np.searchsorted(np.cumsum(p), .99) + 1),
            "smax": float(s.max()), "smin": float(s.min()), "cond": float(s.max() / max(s.min(), 1e-30)),
            "s_top8": [float(x) for x in s[:8]]}


def item_labels():
    from casmi.forward.data import N_CARRIER, N_LOSS
    out = []
    for j in range(42):
        k = j % N_CARRIER
        loss = (j // N_CARRIER) % N_LOSS
        h = j // (N_CARRIER * N_LOSS) - 3
        out.append({"j": j, "h_shift": h, "water": loss, "carrier": "proton" if k == 0 else "adduct"})
    return out


def forward_reading() -> dict:
    from casmi.forward.model import ForwardConfig, ForwardModel
    from casmi.spectra import LIBS
    from casmi.data.domains import DOMAINS
    ck = torch.load(ROOT / "runs/forward/v2/best.pt", map_location="cpu", weights_only=False)
    last = torch.load(ROOT / "runs/forward/v2/last.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    torch.manual_seed(cfg["seed"])
    model = ForwardModel(ForwardConfig(**cfg["model"]))
    init = {k: v.detach().clone() for k, v in model.state_dict().items()}
    res = model.load_state_dict(ck["model"], strict=True)
    assert not res.missing_keys and not res.unexpected_keys
    sd = {k: v.double() for k, v in ck["model"].items()}
    names = list(sd)
    # last.pt: raw model + EMA averages in parameter order.
    params = [n for n, _ in model.named_parameters()]
    last_raw = {k: v.double() for k, v in last["model"].items()}
    last_ema = {n: a.double() for n, a in zip(params, last["ema"]["avg"], strict=True)}
    R: dict = {"checkpoint": {"step": ck["step"], "weights": ck["weights"], "last_step": last["step"],
                              "ema_n": float(last["ema"]["n"])}}

    # 1. Update from initialization, per tensor.
    upd = {}
    for k in names:
        w, w0 = sd[k], init[k].double()
        n0 = float(w0.norm())
        upd[k] = {"norm": float(w.norm()), "init_norm": n0, "update_norm": float((w - w0).norm()),
                  "rel_update": float((w - w0).norm() / n0) if n0 > 0 else None,
                  "ema_best_to_last_rel": float((last_ema[k] - w).norm() / max(float(w.norm()), 1e-12)),
                  "raw_last_vs_ema_last_rel": float((last_raw[k] - last_ema[k]).norm() / max(float(last_ema[k].norm()), 1e-12))}
    R["updates"] = upd
    # Embedding rows that never moved from initialization (no data, no decay on embeddings).
    untouched = {}
    for k in names:
        if k.endswith("weight") and ("emb" in k or k.startswith("cond.") and k.split(".")[1] in ("adduct", "lib", "domain", "mode")) and sd[k].dim() == 2:
            rows = (sd[k] - init[k].double()).abs().amax(1)
            untouched[k] = {"rows": int(sd[k].shape[0]), "exactly_init": [int(i) for i in torch.nonzero(rows == 0).flatten()],
                            "row_update_norm": [float(x) for x in (sd[k] - init[k].double()).norm(dim=1)],
                            "row_norm": [float(x) for x in sd[k].norm(dim=1)]}
    R["embedding_rows"] = untouched
    R["lib_names"] = list(LIBS)
    R["domain_names"] = list(DOMAINS)

    # 2. Condition embedding geometry (raw sum inputs to the condition MLP).
    lib = sd["cond.lib.weight"]
    dom = sd["cond.domain.weight"]
    cos = lambda a, b: float((a @ b) / (a.norm() * b.norm()))  # noqa: E731
    R["cond_geometry"] = {
        "lib_norms": dict(zip(LIBS, [float(x) for x in lib.norm(dim=1)], strict=True)),
        "domain_norms": dict(zip(DOMAINS, [float(x) for x in dom.norm(dim=1)], strict=True)),
        "lib_cos": [[cos(lib[i], lib[j]) for j in range(len(LIBS))] for i in range(len(LIBS))],
        "domain_cos": [[cos(dom[i], dom[j]) for j in range(len(DOMAINS))] for i in range(len(DOMAINS))],
        "lib_dist_to_enveda180": {LIBS[i]: float((lib[i] - lib[0]).norm()) for i in range(len(LIBS))},
        "mode_norms": [float(x) for x in sd["cond.mode.weight"].norm(dim=1)],
        "adduct_norms": [float(x) for x in sd["cond.adduct.weight"].norm(dim=1)],
    }

    # 3. Attention structural bias vs bounded content logits. With parameter-free RMS q/k norm (head dim 32),
    # q.k/sqrt(32) lies in [-sqrt(32), +sqrt(32)].
    dh = cfg["model"]["d_model"] // cfg["model"]["n_heads"]
    spd = sd["mol.spd_bias.weight"].numpy()
    R["attention_bias"] = {
        "content_logit_bound": math.sqrt(dh),
        "spd_bias": spd.tolist(),  # rows: distance 0..16, 17 = unreachable
        "bond_bias": sd["mol.bond_bias.weight"].numpy().tolist(),  # bond type rows 0..4 (0 = not bonded)
        "virtual_bias": sd["mol.virtual_bias"].numpy().tolist(),  # global->atom, atom->global
        "spd_range_per_head": (spd[:17].max(0) - spd[:17].min(0)).tolist(),
        "spd_1_minus_far_per_head": (spd[1] - spd[6:17].mean(0)).tolist(),
    }
    # 4. Per-layer per-head QK / OV circuits.
    d, h = cfg["model"]["d_model"], cfg["model"]["n_heads"]
    layers = []
    for i in range(cfg["model"]["n_layers"]):
        W = sd[f"mol.layers.{i}.qkv.weight"]
        B = sd[f"mol.layers.{i}.qkv.bias"]
        Wo = sd[f"mol.layers.{i}.out.weight"]
        g1 = sd[f"mol.layers.{i}.ln1.weight"]
        heads = []
        for j in range(h):
            q = W[j * dh:(j + 1) * dh] * g1
            k = W[d + j * dh:d + (j + 1) * dh] * g1
            v = W[2 * d + j * dh:2 * d + (j + 1) * dh] * g1
            o = Wo[:, j * dh:(j + 1) * dh]
            qk = q.T @ k
            ov = o @ v
            s_ov = sv(ov)
            heads.append({"qk": ranks(sv(qk)), "ov": ranks(s_ov), "ov_fro": float(ov.norm()),
                          "o_fro": float(o.norm()), "v_fro": float(v.norm()),
                          "q_bias_norm": float(B[j * dh:(j + 1) * dh].norm()),
                          "k_bias_norm": float(B[d + j * dh:d + (j + 1) * dh].norm()),
                          "qk_symmetry": float(((qk + qk.T) / 2).norm() / qk.norm()),
                          "ov_trace_over_fro": float(torch.trace(ov) / ov.norm())})
        f1 = sd[f"mol.layers.{i}.ffn.0.weight"]
        f2 = sd[f"mol.layers.{i}.ffn.2.weight"]
        unit = (f1.norm(dim=1) * f2.norm(dim=0)).numpy()
        layers.append({"heads": heads, "out_proj": ranks(sv(Wo)), "ffn_in": ranks(sv(f1)), "ffn_out": ranks(sv(f2)),
                       "ffn_unit_normprod_quantiles": np.quantile(unit, [0, .01, .1, .5, .9, .99, 1]).tolist(),
                       "ffn_units_normprod_below_1pct_of_median": int((unit < .01 * np.median(unit)).sum()),
                       "ffn_in_bias_mean": float(sd[f"mol.layers.{i}.ffn.0.bias"].mean()),
                       "ln1_gain_mean": float(g1.mean()), "ln2_gain_mean": float(sd[f"mol.layers.{i}.ln2.weight"].mean())})
    R["layers"] = layers

    # 5. Hidden matrices: Muon (NorMuon) vs AdamW singular spectra.
    from casmi.forward.train import hidden_matrices
    hid = {id(p) for p in hidden_matrices(model)}
    spectra = {}
    for n, p in model.named_parameters():
        if p.dim() == 2 and min(p.shape) >= 4:
            s = sv(p.detach())
            spectra[n] = {"optimizer": "muon" if id(p) in hid else "adamw", **ranks(s),
                          "init": ranks(sv(init[n]))}
    R["matrix_spectra"] = spectra

    # 6. Fragment head: pooling queries, FiLM, item_out, noise head, measurement.
    pq = sd["pool_q.weight"]
    R["pool_q"] = {"norms": [float(x) for x in pq.norm(dim=1)], "bias": sd["pool_q.bias"].tolist(),
                   "cos": [[cos(pq[i], pq[j]) for j in range(4)] for i in range(4)],
                   "max_score_bound_note": "base = 10 tanh(q.h/10); |h| after final LN ~ sqrt(256)*gain"}
    fw, fb = sd["film.weight"], sd["film.bias"]
    dp = cfg["model"]["d_pair"]
    R["film"] = {"gamma_w_fro": float(fw[:dp].norm()), "beta_w_fro": float(fw[dp:].norm()),
                 "gamma_b": float(fb[:dp].norm()), "beta_b": float(fb[dp:].norm()),
                 "gamma": ranks(sv(fw[:dp])), "beta": ranks(sv(fw[dp:]))}
    W, b = sd["item_out.weight"], sd["item_out.bias"]
    mean_row = W.mean(0)
    Wc = W - mean_row
    labels = item_labels()
    R["item_out"] = {"bias": b.tolist(), "labels": labels,
                     "row_norms": [float(x) for x in W.norm(dim=1)],
                     "mean_row_energy_share": float(42 * mean_row.norm() ** 2 / (W ** 2).sum()),
                     "centered": ranks(sv(Wc)), "raw": ranks(sv(W)),
                     "row_cos_to_mean": [cos(W[j], mean_row) for j in range(42)]}
    # Factor the centered contrasts by item label: H shift, water and carrier main effects.
    H = np.array([l["h_shift"] for l in labels])
    Wl = np.array([l["water"] for l in labels])
    C = np.array([l["carrier"] == "adduct" for l in labels])
    Xc = Wc.numpy()
    tot = (Xc ** 2).sum()
    eff = {}
    for name, lab in (("h_shift", H), ("water", Wl), ("carrier", C.astype(int))):
        means = np.stack([Xc[lab == u].mean(0) for u in np.unique(lab)])
        counts = np.array([(lab == u).sum() for u in np.unique(lab)])
        eff[name] = float((counts[:, None] * means ** 2).sum() / tot)
    R["item_out"]["centered_main_effect_energy_share"] = eff
    R["item_out"]["bias_by_h"] = {int(u): float(b.numpy()[H == u].mean()) for u in np.unique(H)}
    R["item_out"]["bias_by_water"] = {int(u): float(b.numpy()[Wl == u].mean()) for u in np.unique(Wl)}
    R["item_out"]["bias_by_carrier"] = {"proton": float(b.numpy()[~C].mean()), "adduct": float(b.numpy()[C].mean())}
    R["noise_head"] = {"in_glob_fro": float(sd["noise_head.0.weight"][:, :256].norm()),
                       "in_cond_fro": float(sd["noise_head.0.weight"][:, 256:].norm()),
                       "out_bias": float(sd["noise_head.2.bias"]), "out_w_norm": float(sd["noise_head.2.weight"].norm())}
    R["measurement"] = {"sigma_ppm": dict(zip(DOMAINS, np.exp(sd["log_sigma_ppm"].numpy()).tolist(), strict=True)),
                        "sigma_abs_da": float(np.exp(float(sd["log_sigma_abs"]))),
                        "offset_ppm": dict(zip(DOMAINS, sd["offset_ppm"].numpy().tolist(), strict=True))}
    fm = sd["frag_mlp.0.weight"]
    blocks = ["mean_in", "attn_in", "mean_out", "cut", "form", "cuts", "glob"]
    R["frag_mlp_blocks"] = {n: {"fro": float(fm[:, i * 256:(i + 1) * 256].norm()), **ranks(sv(fm[:, i * 256:(i + 1) * 256]))}
                            for i, n in enumerate(blocks)}
    return R


def readout_reading() -> dict:
    feats = ["tanh(d/8)", "sigmoid(d)", "tanh(rel/8)", "reach", "mz/prec", "NL/100", "rel_int", "iso"]
    out = {"features": feats}
    folds = {}
    for name, path in READOUTS.items():
        ck = torch.load(path, map_location="cpu", weights_only=False)
        out[f"{name}_config"] = ck["config"]
        folds[name] = [{k: v.double() for k, v in s.items()} for s in ck["folds"]]
    per = {}
    for name, fs in folds.items():
        rows = []
        for s in fs:
            W0, W1, W2 = s["h.0.weight"], s["h.2.weight"], s["h.4.weight"]
            s1 = sv(W1)
            U, S, Vh = torch.linalg.svd(W1)
            align = float((W2 @ U[:, 0]) ** 2 / (W2 ** 2).sum())
            lin = (W2 @ W1 @ W0).flatten()  # linear-composition proxy, GELUs omitted
            rows.append({"a": float(s["a"]), "in_col_norms": W0.norm(dim=0).tolist(), "mid": ranks(s1),
                         "out_along_mid_top": align, "linear_proxy": lin.tolist(),
                         "out_bias": float(s["h.4.bias"]), "out_norm": float(W2.norm())})
        per[name] = rows
    out["per_fold"] = per
    # Parameter distance between readouts (fold-matched), relative to fold-to-fold spread within one readout.
    def flat(s):
        return torch.cat([v.flatten() for k, v in sorted(s.items())])
    dist = {}
    for a in folds:
        for b in folds:
            if a < b:
                dist[f"{a}~{b}"] = [float((flat(x) - flat(y)).norm() / flat(x).norm()) for x, y in zip(folds[a], folds[b], strict=True)]
    within = {n: [float((flat(fs[i]) - flat(fs[j])).norm() / flat(fs[i]).norm()) for i in range(5) for j in range(i + 1, 5)]
              for n, fs in folds.items()}
    out["param_rel_distance_fold_matched"] = dist
    out["param_rel_distance_within_readout_across_folds"] = within
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    R = {"forward": forward_reading(), "readouts": readout_reading()}
    (OUT / "static.json").write_text(json.dumps(R, indent=1))
    print("wrote", OUT / "static.json")


if __name__ == "__main__":
    main()
