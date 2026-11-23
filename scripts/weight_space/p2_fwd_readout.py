"""Phase-2 fwd GPU probe 3: per-candidate out-of-fold readout scores with coverage features, and per-peak readout
votes, on the readouts' own stage-2 training lists (C with readout g, A2 with mined8x_g). Reuses the phase-1 loader
(`forward_readout_probe`, frozen W1 readout source on sys.path).

Per candidate: OOF score s, its per-peak part disc (s = a * fwd_ll + disc), weighted coverage sum_p w_p 1[reached],
reached-peak count, gate-free mean density over reached peaks. Per sampled peak: vote = h(x) - h(x with the peak
unreached), i.e. what reaching this peak at this density is worth to this candidate, with the peak descriptors.

    mlq submit --memory SIZE ... -- uv run python -m scripts.weight_space.p2_fwd_readout
"""

from __future__ import annotations

import json
import time

import numpy as np
import polars as pl
import torch

# Importing the phase-1 probe puts the frozen W1 source tree first on sys.path (its casmi package is the one used).
from scripts.weight_space.forward_readout_probe import (DEV, E, KEYS, READOUTS, ROOT, Features, load_list,  # noqa: I001
                                                         load_readouts, oof_scores, read_queries)

OUT = ROOT / "data/tmp/weight_space_20261108/phase2/fwd"


@torch.no_grad()
def main() -> None:
    t0 = time.time()
    out = OUT / "readout"
    out.mkdir(parents=True, exist_ok=True)
    queries = read_queries(ROOT / "data/splits/queries.parquet")
    formula = pl.read_parquet(E / "pool.parquet", columns=[*KEYS, "formula"])
    summ = {}
    for ln, rn in (("C", "g"), ("A2", "mined8x_g")):
        L = load_list(ln, queries, formula)
        models = load_readouts(READOUTS[rn], DEV)
        s, disc = oof_scores(L, models)
        t, sc = L["table"], L["scored"]
        n = len(sc)
        cov = torch.zeros(n, device=DEV)
        nre = torch.zeros(n, device=DEV)
        dsum = torch.zeros(n, device=DEV)
        for a in range(0, n, 20000):
            rows = torch.arange(a, min(n, a + 20000), device=DEV)
            cand, dpos, qpos = t.expand(rows)
            d = t.dens[dpos].float()
            fin = torch.isfinite(d)
            w = t.w[qpos]
            cov.index_add_(0, cand + a, w * fin)
            nre.index_add_(0, cand + a, fin.float())
            dsum.index_add_(0, cand + a, torch.where(fin, d * w, 0.0))
        tab = sc.select(*KEYS, "q", "is_true", "fwd_ll", "n_peaks").with_columns(
            s=pl.Series(s), disc=pl.Series(disc), cov_w=pl.Series(cov.cpu().numpy()), n_reached=pl.Series(nre.cpu().numpy()),
            dens_w=pl.Series((dsum / cov.clamp(min=1e-9)).cpu().numpy()), fold=pl.Series(L["fold"][sc["q"].to_numpy()]),
            qweight=pl.Series(L["weight"][sc["q"].to_numpy()]), trained=pl.Series(L["trained"][sc["q"].to_numpy()]))
        tab.write_parquet(out / f"cands_{ln}_{rn}.parquet")
        # per-peak votes on a sample of trained queries (each by its held-out fold head)
        F_ = Features(t)
        rng = np.random.default_rng(0)
        qs = rng.choice(np.flatnonzero(L["trained"]), 300, replace=False)
        V = {k: [] for k in ("vote", "h", "tanh_d", "sig_d", "tanh_rel", "reach", "mz_rel", "nl", "rel_int", "iso", "w", "is_true", "q")}
        lab = t.label
        for q in qs:
            rows = t.query_rows(np.array([q]))
            x, w, cand, d, rel = F_.compute(rows)
            m = models[int(L["fold"][q])]
            h = m.h(x).squeeze(-1)
            xu = x.clone()
            xu[:, 0], xu[:, 1], xu[:, 2] = -1.0, 0.0, -1.0  # the unreached encoding: tanh(-inf), sigmoid(-inf), tanh(-inf)
            hu = m.h(xu).squeeze(-1)
            V["vote"].append((h - hu).cpu().numpy())
            V["h"].append(h.cpu().numpy())
            for i, k in enumerate(("tanh_d", "sig_d", "tanh_rel", "reach", "mz_rel", "nl", "rel_int", "iso")):
                V[k].append(x[:, i].cpu().numpy())
            V["w"].append(w.cpu().numpy())
            V["is_true"].append(lab[rows][cand].cpu().numpy())
            V["q"].append(np.full(len(cand), q, np.int32))
        np.savez(out / f"votes_{ln}_{rn}.npz", **{k: np.concatenate(v).astype(np.float32) for k, v in V.items()})
        summ[f"{ln}:{rn}"] = {"rows": n, "a": [float(mm.a) for mm in models], "seconds": time.time() - t0}
        print(ln, rn, summ[f"{ln}:{rn}"], flush=True)
    (out / "summary.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
