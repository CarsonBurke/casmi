"""Phase-2 inv_objective: embedding geometry versus the task (CPU, numpy/sklearn on saved embeddings).

Inputs (from `p2_inv_objective_batches`): `emb_<ckpt>.npz` (training-batch embeddings: 256 spectra and 4096 molecule
slots per batch, slot source / row / formula) and `formula_groups_<ckpt>.npz` (2048 training structures, 8 per formula,
one spectrum each, both towers).

  1. Linear probes (5-fold CV ridge R2) from molecule and spectrum embeddings of batch positives (distinct structures,
     random formulas) to mass, heavy atoms and element counts; formula identity by nearest centroid (formula groups).
  2. Variance between vs within formula: batch blocks (owner + its same-formula decoys) for molecules; formula groups
     for both towers.
  3. Singular spectra / effective rank (participation ratio, entropy rank, dims for 90% variance) of: random
     molecules, random spectra, within-formula (group-centred) and between-formula (group means) covariances.
  4. Where the isomer score lives: within-formula logit variance s^T Sigma_w s and the truth margin s.(m_true - mean)
     decomposed over the within-formula principal directions; overlap of within and between subspaces.
  5. Isomer descriptors (RDKit: rings, aromatic rings, rotatable bonds, HBD, HBA, TPSA, logP, Fsp3) probed from
     within-formula-centred embeddings of both towers (CV grouped by formula).

    CUDA_VISIBLE_DEVICES= uv run python -m scripts.weight_space.p2_inv_objective_geom
"""

from __future__ import annotations

import json

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold

from scripts.weight_space.inverse_common import ROOT, log

OUT = ROOT / "data/tmp/weight_space_20261108/phase2/inv_objective"
ELEMS = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br")


def cv_r2(X, y, groups=None, alphas=(0.1, 1.0, 10.0, 100.0)):
    best = -np.inf
    for a in alphas:
        folds = (GroupKFold(5).split(X, y, groups) if groups is not None
                 else KFold(5, shuffle=True, random_state=0).split(X))
        pred = np.zeros_like(y, dtype=np.float64)
        for tr, te in folds:
            pred[te] = Ridge(alpha=a).fit(X[tr], y[tr]).predict(X[te])
        r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        best = max(best, r2)
    return float(best)


def spectrum_stats(X):
    Xc = X - X.mean(0)
    lam = np.linalg.eigvalsh(Xc.T @ Xc / len(X))[::-1].clip(min=0)
    return lam


def rank_stats(lam):
    lam = np.asarray(lam)
    p = lam / lam.sum()
    pr = lam.sum() ** 2 / (lam ** 2).sum()
    er = float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum()))
    d90 = int(np.searchsorted(np.cumsum(p), 0.9) + 1)
    return {"participation_ratio": float(pr), "entropy_rank": er, "dims_90": d90, "total_var": float(lam.sum())}


def within_between(X, g):
    """Total, between-group and within-group covariance of rows X with group labels g (equal weight per row)."""
    mu = X.mean(0)
    _, inv, cnt = np.unique(g, return_inverse=True, return_counts=True)
    means = np.zeros((cnt.size, X.shape[1]))
    np.add.at(means, inv, X)
    means /= cnt[:, None]
    W = X - means[inv]
    Bm = means[inv] - mu
    Sw = W.T @ W / len(X)
    Sb = Bm.T @ Bm / len(X)
    return Sw, Sb, W, means, inv


def descriptors(smiles):
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        if m is None:
            out.append([np.nan] * 8)
            continue
        out.append([rdMolDescriptors.CalcNumRings(m), rdMolDescriptors.CalcNumAromaticRings(m),
                    Lipinski.NumRotatableBonds(m), Lipinski.NumHDonors(m), Lipinski.NumHAcceptors(m),
                    Descriptors.TPSA(m), Crippen.MolLogP(m), rdMolDescriptors.CalcFractionCSP3(m)])
    return np.array(out, np.float64)


DESC = ("rings", "aromatic_rings", "rot_bonds", "hbd", "hba", "tpsa", "logp", "fsp3")


def main():
    from casmi.chem import ELEMENT_MASSES, ELEMENTS
    from casmi.inverse.train import OWNER
    import polars as pl
    res = {}
    smiles_all = pl.read_parquet(ROOT / "data/corpus/structures.parquet", columns=["smiles"])["smiles"]
    for ck in ("frag", "mined8x"):
        e = np.load(OUT / f"emb_{ck}.npz")
        C = int(e["C"])
        mol, src, form, valid, spec = e["mol"].astype(np.float32), e["src"], e["formula"].astype(np.float64), e["valid"], e["spec"].astype(np.float32)
        nb, M, d = mol.shape
        B = M // C
        r = {}
        # 1. probes on batch positives (distinct structures; one spectrum each)
        pos = np.arange(B) * C
        Xm = mol[:, pos].reshape(-1, d)
        F = form[:, pos].reshape(-1, form.shape[-1])
        ok = valid[:, pos].reshape(-1)
        Xs = spec.reshape(nb, B, d).reshape(-1, d)
        Xm, Xs, F = Xm[ok], Xs[ok], F[ok]
        mass = F @ ELEMENT_MASSES[: F.shape[1]]
        heavy = F.sum(1) - F[:, ELEMENTS.index("H")]
        targets = {"mass": mass, "heavy_atoms": heavy, **{f"n_{el}": F[:, ELEMENTS.index(el)] for el in ELEMS}}
        targets["dbe"] = F[:, ELEMENTS.index("C")] - F[:, ELEMENTS.index("H")] / 2 + F[:, ELEMENTS.index("N")] / 2 + 1
        rng = np.random.default_rng(0)
        sub = rng.choice(len(Xm), min(6000, len(Xm)), replace=False)
        r["probe_random"] = {tower: {k: cv_r2(X[sub], v[sub]) for k, v in targets.items() if v[sub].std() > 0}
                             for tower, X in (("mol", Xm), ("spec", Xs))}
        log(ck, "probes", r["probe_random"])
        # 3a. spectra of random embeddings
        lam_m, lam_s = spectrum_stats(Xm), spectrum_stats(Xs)
        r["rank_random"] = {"mol": rank_stats(lam_m), "spec": rank_stats(lam_s)}
        # 2a. batch blocks: owner + own same-formula slots
        Xb, gb = [], []
        for b in range(nb):
            for i in range(0, B, 4):  # every 4th spectrum's block keeps it manageable
                sl = np.arange(i * C, (i + 1) * C)
                same = valid[b, sl] & (form[b, sl] == form[b, i * C]).all(1)
                Xb.append(mol[b, sl[same]])
                gb += [b * B + i] * int(same.sum())
        Xb, gb = np.concatenate(Xb), np.array(gb)
        Sw, Sb, _, _, _ = within_between(Xb, gb)
        tot = np.trace(Sw) + np.trace(Sb)
        r["batch_blocks"] = {"within_share": float(np.trace(Sw) / tot), "n": int(len(Xb)),
                             "within_rank": rank_stats(np.linalg.eigvalsh(Sw)[::-1].clip(min=0)),
                             "between_rank": rank_stats(np.linalg.eigvalsh(Sb)[::-1].clip(min=0))}
        # 2b / 3b / 4 / 5: formula groups (both towers)
        fg = np.load(OUT / f"formula_groups_{ck}.npz")
        S, Mg, chunk = fg["spec"].astype(np.float64), fg["mol"].astype(np.float64), fg["chunk"]
        g = np.repeat(np.arange(len(chunk) // 8), 8)
        out = {}
        for tower, X in (("mol", Mg), ("spec", S)):
            Sw, Sb, W, means, inv = within_between(X, g)
            lw, lb = np.linalg.eigvalsh(Sw)[::-1].clip(min=0), np.linalg.eigvalsh(Sb)[::-1].clip(min=0)
            out[tower] = {"within_share": float(np.trace(Sw) / (np.trace(Sw) + np.trace(Sb))),
                          "within_rank": rank_stats(lw), "between_rank": rank_stats(lb),
                          "lam_within": lw[:128].tolist(), "lam_between": lb[:128].tolist()}
            # overlap: share of within variance in the top-k between directions
            _, Ub = np.linalg.eigh(Sb)
            Ub = Ub[:, ::-1]
            _, Uw = np.linalg.eigh(Sw)
            Uw = Uw[:, ::-1]
            out[tower]["within_var_in_top_between"] = {k: float(np.trace(Ub[:, :k].T @ Sw @ Ub[:, :k]) / np.trace(Sw))
                                                       for k in (8, 16, 32, 64, 128)}
            out[tower]["between_var_in_top_within"] = {k: float(np.trace(Uw[:, :k].T @ Sb @ Uw[:, :k]) / np.trace(Sb))
                                                       for k in (8, 16, 32, 64, 128)}
            out[tower]["_Uw"] = Uw
            out[tower]["_Ub"] = Ub
            out[tower]["_Sw"] = Sw
        # formula identification by nearest group centroid, leave-one-out
        for tower, X in (("mol", Mg), ("spec", S)):
            Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
            sums = np.zeros((g.max() + 1, X.shape[1]))
            np.add.at(sums, g, Xn)
            cent = sums[g]  # own group's sum
            loo = (cent - Xn) / 7
            allc = sums / 8
            sim = Xn @ allc.T
            sim[np.arange(len(Xn)), g] = (Xn * loo).sum(1)
            out[tower]["formula_nn_acc_256"] = float((sim.argmax(1) == g).mean())
        # spectrum-side alignment with the molecule isomer subspace, and where the isomer score lives
        Uw_m, Sw_m = out["mol"]["_Uw"], out["mol"]["_Sw"]
        Sc = S - S.mean(0)
        share_spec_in_wm = {k: float(((Sc @ Uw_m[:, :k]) ** 2).sum() / (Sc ** 2).sum()) for k in (8, 16, 32, 64, 128)}
        _, _, Wm, means_m, inv_m = within_between(Mg, g)
        # within-group logit variance per spectrum: s^T Sigma_w(group) s; pooled: decomposition over mol Uw
        proj_s = S @ Uw_m  # (n, d)
        lam_wm = np.einsum("ij,jk,ki->i", Uw_m.T, Sw_m, Uw_m)  # variance along each within direction
        contrib = (proj_s ** 2) * lam_wm[None, :]
        cum = np.cumsum(contrib.mean(0)) / contrib.mean(0).sum()
        # truth margin s.(m_true - group mean) decomposed along within directions
        marg = (S * Wm).sum(1)
        mcontrib = (S @ Uw_m) * (Wm @ Uw_m)
        mcum = np.cumsum(mcontrib.mean(0)) / mcontrib.mean(0).sum()
        # within-group retrieval accuracy (8 candidates) as a sanity anchor
        sims = np.zeros(len(S))
        acc = []
        for gi in range(g.max() + 1):
            idx = np.flatnonzero(g == gi)
            sc = S[idx] @ Mg[idx].T
            acc += (sc.argmax(1) == np.arange(len(idx))).tolist()
        r["formula_groups"] = {t: {k: v for k, v in o.items() if not k.startswith("_")} for t, o in out.items()}
        r["formula_groups"]["spec_var_in_mol_within_topk"] = share_spec_in_wm
        r["formula_groups"]["logit_var_cum_by_within_dir"] = {k: float(cum[k - 1]) for k in (1, 2, 4, 8, 16, 32, 64, 128, 256)}
        r["formula_groups"]["margin_cum_by_within_dir"] = {k: float(mcum[k - 1]) for k in (1, 2, 4, 8, 16, 32, 64, 128, 256)}
        r["formula_groups"]["mean_margin_cos"] = float(marg.mean())
        r["formula_groups"]["top1_acc_8way"] = float(np.mean(acc))
        r["formula_groups"]["logit_cum_curve"] = cum.tolist()
        r["formula_groups"]["margin_cum_curve"] = mcum.tolist()
        # 5. isomer descriptors from within-formula-centred embeddings (grouped CV)
        D = descriptors(smiles_all.gather(chunk).to_list())
        Dw = D - (np.add.reduceat(D, np.r_[0, np.cumsum(np.bincount(g))[:-1]]) / 8)[g]  # g is sorted
        okd = np.isfinite(Dw).all(1)
        probes = {}
        for tower, X in (("mol", Mg), ("spec", S)):
            _, _, Wx, _, _ = within_between(X, g)
            probes[tower] = {nm: cv_r2(Wx[okd], Dw[okd, k], groups=g[okd]) for k, nm in enumerate(DESC)
                             if Dw[okd, k].std() > 0}
        r["isomer_descriptor_probe"] = probes
        r["lam_random_mol"], r["lam_random_spec"] = lam_m[:256].tolist(), lam_s[:256].tolist()
        log(ck, "groups", r["formula_groups"]["mol"]["within_share"], r["formula_groups"]["spec"]["within_share"], probes)
        res[ck] = r
    (OUT / "geometry.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
