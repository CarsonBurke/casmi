"""Static (weights-only, CPU) readings for the phase-2 inv_circuit study.

1. Retrieval bilinear form: score ~ <Ws LN(x_spec) + bs, Wm LN(g_mol) + bm> before normalisation, so the
   spectrum-molecule interaction is Ws^T Wm (d_model x graph_d). Its singular spectrum is the effective number of
   shared retrieval dimensions; principal angles between range(Ws) and range(Wm) in the 512-d embedding space say
   how much of each tower's output the other can see.
2. QK-norm temperature: with RMS-normalised q, k (no gain), a head's logit is bounded by sqrt(d_head).
3. Cross head static read-out: the direction g = gamma_final * w_score that a component of the condition token's
   final state is scored along; per fragment code (frag_in rows) and annotation feature (ann_in columns), its direct
   projection on g (condition-token path) and through each block's summed-head OV (peak-token path; attention
   weights and LayerNorm scale ignored, so a ranking, not a logit).

    uv run python -m scripts.weight_space.p2_inv_circuit_static
"""

from __future__ import annotations

import json
import math

import numpy as np
import torch

from scripts.weight_space.inverse_common import CKPTS
from scripts.weight_space.p2_inv_circuit_probe import OUT


def pr(s2):
    s2 = np.clip(s2, 0, None)
    return float(s2.sum() ** 2 / (s2 ** 2).sum())


def n90(s2):
    c = np.cumsum(s2) / s2.sum()
    return int((c < 0.9).sum() + 1)


def code_label(c: int) -> str:
    if c == 0:
        return "none"
    x = c - 1
    delta, x = x % 2, x // 2
    dh, cuts = x % 5 - 2, x // 5
    return f"cuts{cuts} dH{dh:+d} {'H+' if delta == 0 else 'carrier'}"


def main():
    res = {}
    for ck, path in CKPTS.items():
        sd = {k: v.float() for k, v in torch.load(path / "best.pt", map_location="cpu", weights_only=False)["model"].items()}
        cfg = json.loads((path / "config.json").read_text())["model"]
        r = {}
        Ws, bs = sd["spec.out.weight"].numpy(), sd["spec.out.bias"].numpy()  # (512, 384)
        Wm, bm = sd["mol.out.weight"].numpy(), sd["mol.out.bias"].numpy()  # (512, 256)
        gs, gm = sd["spec.ln.weight"].numpy(), sd["mol.graph.ln.weight"].numpy()
        # LN gains fold into the maps
        Ws_e, Wm_e = Ws * gs[None], Wm * gm[None]
        M = Ws_e.T @ Wm_e  # (384, 256)
        sv = np.linalg.svd(M, compute_uv=False)
        r["bilinear_pr"] = pr(sv ** 2)
        r["bilinear_n90"] = n90(sv ** 2)
        r["bilinear_top10_share"] = float((sv[:10] ** 2).sum() / (sv ** 2).sum())
        Us = np.linalg.svd(Ws_e, full_matrices=False)
        Um = np.linalg.svd(Wm_e, full_matrices=False)
        r["spec_out_pr"], r["mol_out_pr"] = pr(Us[1] ** 2), pr(Um[1] ** 2)
        # energy-weighted overlap: fraction of each tower's output energy inside the other tower's top-k range
        for k in (32, 64, 128):
            Ps = Us[0][:, :k]
            Pm = Um[0][:, :k]
            r[f"overlap_cos_top{k}"] = float(np.linalg.svd(Ps.T @ Pm, compute_uv=False).mean())
        # bias share: output bias norm vs mean column-energy-weighted output norm for unit-variance LN input
        r["spec_out_bias_norm"] = float(np.linalg.norm(bs))
        r["mol_out_bias_norm"] = float(np.linalg.norm(bm))
        r["spec_bias_dot_mol_bias_cos"] = float(bs @ bm / np.linalg.norm(bs) / np.linalg.norm(bm))
        # 2. temperature bounds
        r["qk_logit_bound"] = {"spectrum_encoder": math.sqrt(cfg["d_model"] / cfg["n_heads"]),
                               "cross": math.sqrt(cfg["graph_d"] / cfg["cross_heads"]),
                               "graph": math.sqrt(cfg["graph_d"] / cfg["graph_heads"])}
        # max attention on one key against n-1 orthogonal keys (logit 0) at the bound
        for n in (16, 64, 129):
            b = r["qk_logit_bound"]["spectrum_encoder"]
            r[f"max_p_vs_{n - 1}_orthogonal_keys"] = float(math.exp(b) / (math.exp(b) + n - 1))
        # 3. cross head readout
        g = sd["cross.ln.weight"].numpy() * sd["cross.score.weight"].numpy()[0]
        r["cross_g_norm"] = float(np.linalg.norm(g))
        d = g.shape[0]
        H = cfg["cross_heads"]
        dh = d // H
        E = sd["cross.frag_in.weight"].numpy()  # (codes, d)
        Ec = E - E.mean(1, keepdims=True)
        direct = Ec @ g
        via = {}
        for b in range(cfg["cross_layers"]):
            Wqkv = sd[f"cross.blocks.{b}.qkv.weight"].numpy()
            Wv = Wqkv[2 * d:]  # (d, d) rows h*dh..: value of head h
            Wo = sd[f"cross.blocks.{b}.out.weight"].numpy()
            g1 = sd[f"cross.blocks.{b}.ln1.weight"].numpy()
            R = np.zeros(d)
            per_head = []
            for h in range(H):
                sl = slice(h * dh, (h + 1) * dh)
                ov = Wo[:, sl] @ Wv[sl] * g1[None]  # (d, d): LN1-normalised input -> write
                rh = ov.T @ g
                per_head.append(float(np.linalg.norm(rh)))
                R += rh
            via[b] = Ec @ R
            r[f"block{b}_head_readout_norm"] = per_head
        r["frag_code_direct"] = {code_label(c): float(direct[c]) for c in range(len(direct))}
        r["frag_code_via_blocks"] = {code_label(c): [float(via[b][c]) for b in via] for c in range(len(direct))}
        A = sd["cross.ann_in.weight"].numpy()  # (d, N_ANN_FEATURES)
        Ac = A - A.mean(0, keepdims=True)
        r["ann_col_direct"] = (Ac.T @ g).tolist()
        r["ann_col_via_block0"] = (Ac.T @ (sum(  # summed-head OV readout of block 0
            (sd["cross.blocks.0.out.weight"].numpy()[:, h * dh:(h + 1) * dh]
             @ sd["cross.blocks.0.qkv.weight"].numpy()[2 * d + h * dh: 2 * d + (h + 1) * dh]
             * sd["cross.blocks.0.ln1.weight"].numpy()[None]).T @ g for h in range(H)))).tolist()
        res[ck] = r
    (OUT / "static.json").write_text(json.dumps(res, indent=1))
    for ck, r in res.items():
        print(ck, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                   if not isinstance(v, (dict, list))})
        dd = sorted(r["frag_code_via_blocks"].items(), key=lambda kv: -sum(kv[1]))
        print(" top codes via blocks:", [(k, [round(x, 2) for x in v]) for k, v in dd[:5]])
        print(" bottom:", [(k, [round(x, 2) for x in v]) for k, v in dd[-5:]])
        print(" none:", r["frag_code_via_blocks"]["none"], "direct none", round(r["frag_code_direct"]["none"], 2))


if __name__ == "__main__":
    main()
