"""Static reading of both inverse checkpoints against their exactly reproduced seed-0 initialization.

Training updates dW = W - W0 per tensor (size, rank, cross-checkpoint update cosine), per-head QK/OV
structure of the spectrum encoder, condition-embedding motion and fingerprint-table rows left at
initialization. CPU, two threads, no model execution.

    uv run python scripts/weight_space/inverse_static.py
"""

from __future__ import annotations

import json

import numpy as np
import torch

from inverse_common import OUT, load_model

torch.set_num_threads(2)


def ranks(M: torch.Tensor) -> dict:
    s = torch.linalg.svdvals(M.double())
    e = s**2
    if e.sum() == 0:
        return {"pr": 0.0, "er": 0.0, "top1": 0.0, "n90": 0}
    p = e / e.sum()
    return {"pr": float(e.sum() ** 2 / (e**2).sum()), "er": float(torch.exp(-(p * torch.log(p.clamp(min=1e-300))).sum())),
            "top1": float(p[0]), "n90": int((torch.cumsum(p, 0) < 0.9).sum() + 1)}


def group(name: str) -> str:
    parts = name.split(".")
    if name.startswith("spec.layers") or name.startswith("mol.graph.layers"):
        return ".".join(parts[:4] if name.startswith("mol") else parts[:3])
    if name.startswith("cross.cross") or name.startswith("cross.blocks"):
        return ".".join(parts[:3])
    return ".".join(parts[:2]) if not name.startswith("mol.fp") else "mol.fp." + parts[2]


def main():
    res = {}
    deltas = {}
    for name in ("mined8x", "frag"):
        model, cfg, W0 = load_model(name, init=True)
        sd = {k: v.detach() for k, v in model.state_dict().items()}
        hidden = {id(p) for p in __import__("casmi.inverse.model", fromlist=["hidden_matrices"]).hidden_matrices(model)}
        muon = {k for k, p in model.named_parameters() if id(p) in hidden}
        tens = {}
        for k, w in sd.items():
            if not w.is_floating_point():
                continue
            w0 = W0[k]
            d = w - w0
            deltas.setdefault(k, {})[name] = d
            row = {"shape": list(w.shape), "muon": k in muon, "norm_w0": float(w0.norm()), "norm_w": float(w.norm()),
                   "norm_dw": float(d.norm()), "rel_dw": float(d.norm() / w0.norm()) if w0.norm() > 0 else None,
                   "frac_unchanged": float((d == 0).float().mean())}
            if w.dim() == 2 and min(w.shape) >= 16 and k != "mol.fp.fp_weight":
                row["rank_w"], row["rank_w0"], row["rank_dw"] = ranks(w), ranks(w0), ranks(d)
            tens[k] = row
        # Fingerprint table: rows never updated (exactly W0), per block.
        fpd = deltas["mol.fp.fp_weight"][name]
        row_d = fpd.norm(dim=1)
        untouched = (fpd == 0).all(1)
        blocks = {"morgan": (0, 4096), "pair": (4096, 6144), "torsion": (6144, 7168)}
        fp = {b: {"untrained_rows": int(untouched[a:z].sum()), "rows": z - a,
                  "median_row_dw": float(row_d[a:z].median()), "p90_row_dw": float(row_d[a:z].quantile(0.9)),
                  "row_w0_norm_mean": float(W0["mol.fp.fp_weight"][a:z].norm(dim=1).mean())}
              for b, (a, z) in blocks.items()}
        np.save(OUT / f"fp_row_dw_{name}.npy", row_d.numpy())
        # Condition embeddings: motion relative to init, and pairwise geometry.
        cond = {}
        for emb in ("lib", "domain", "adduct"):
            w, w0 = sd[f"spec.{emb}.weight"], W0[f"spec.{emb}.weight"]
            dn = (w - w0).norm(dim=1)
            wn = torch.nn.functional.normalize(w, dim=1)
            cos = wn @ wn.T
            off = cos[~torch.eye(len(w), dtype=torch.bool)]
            dd = torch.nn.functional.normalize(w - w0, dim=1)
            dcos = dd @ dd.T
            cond[emb] = {"row_norm": w.norm(dim=1).tolist(), "row_dw": dn.tolist(),
                         "dw_over_norm": (dn / w0.norm(dim=1)).tolist(), "offdiag_cos_absmean": float(off.abs().mean()),
                         "dw_dir_cos": dcos.tolist()}
        # Spectrum encoder heads: QK and OV products (with qk-norm only QK directions matter).
        heads = []
        d, H = 384, 8
        dh = d // H
        for l in range(6):
            Wqkv, bqkv = sd[f"spec.layers.{l}.qkv.weight"], sd[f"spec.layers.{l}.qkv.bias"]
            Wo = sd[f"spec.layers.{l}.out.weight"]
            for h in range(H):
                q = Wqkv[h * dh:(h + 1) * dh]
                k = Wqkv[d + h * dh: d + (h + 1) * dh]
                v = Wqkv[2 * d + h * dh: 2 * d + (h + 1) * dh]
                o = Wo[:, h * dh:(h + 1) * dh]
                ov = o @ v
                heads.append({"layer": l, "head": h, "ov_norm": float(ov.norm()), "o_norm": float(o.norm()),
                              "bq": float(bqkv[h * dh:(h + 1) * dh].norm()), "bk": float(bqkv[d + h * dh: d + (h + 1) * dh].norm()),
                              "q_norm": float(q.norm()), "k_norm": float(k.norm()),
                              "qk_rank": ranks(q.T @ k), "ov_rank": ranks(ov),
                              "ov_trace_over_norm": float(torch.trace(ov) / ov.norm())})
        # Group-level summaries (update size relative to init, by module group).
        groups = {}
        for k, r in tens.items():
            g = group(k)
            a = groups.setdefault(g, {"w0sq": 0.0, "dwsq": 0.0, "n": 0})
            a["w0sq"] += r["norm_w0"] ** 2
            a["dwsq"] += r["norm_dw"] ** 2
            a["n"] += int(np.prod(r["shape"]))
        for g, a in groups.items():
            a["rel_dw"] = (a["dwsq"] / a["w0sq"]) ** 0.5 if a["w0sq"] else None
            a["rms_dw"] = (a["dwsq"] / a["n"]) ** 0.5
        res[name] = {"tensors": tens, "fp": fp, "cond": cond, "heads": heads, "groups": groups,
                     "log_scale": float(sd["log_scale"]), "scale": float(sd["log_scale"].exp())}
    # Same init: cosine between the two runs' updates per tensor.
    cos = {}
    for k, d in deltas.items():
        a, b = d["mined8x"].flatten().double(), d["frag"].flatten().double()
        if a.norm() > 0 and b.norm() > 0:
            cos[k] = {"cos": float(a @ b / (a.norm() * b.norm())), "ratio": float(a.norm() / b.norm())}
    res["update_cosine_mined8x_vs_frag"] = cos
    (OUT / "static.json").write_text(json.dumps(res, indent=1))
    for name in ("mined8x", "frag"):
        r = res[name]
        print("==", name, "scale", round(r["scale"], 2))
        print("fp", json.dumps(r["fp"]))
        for g, a in sorted(r["groups"].items()):
            print(f"  {g:32s} rel_dw {a['rel_dw'] if a['rel_dw'] is None else round(a['rel_dw'], 3)} rms_dw {a['rms_dw']:.4f}")
    print("update cos (selected):")
    for k in sorted(cos):
        if any(s in k for s in ("peak_in.0.weight", "cond.0.weight", "spec.out.weight", "ann_in.weight", "frag_in", "score.weight",
                                "q_in.weight", "fp_weight", "fp.net.2.weight", "mol.out.weight", "spec.layers.0.qkv", "spec.layers.5.ffn.2",
                                "graph.layers.5.ffn.2", "cross.blocks.1.ffn.2", "frag_states.weight", "lib.weight", "adduct.weight")):
            print(f"  {k:40s} cos {cos[k]['cos']:.3f} ratio {cos[k]['ratio']:.3f}")


if __name__ == "__main__":
    main()
