"""Substructure-bit likelihood from the frozen inverse spectrum embedding (P3): a candidate-free readout.

The inverse model scores a candidate by a learned similarity between spectrum and molecule embeddings, and
prefers structures near its training set (redesign log, H-memo). A CSI:FingerID-style readout instead
predicts, from the spectrum alone, the probability of each fingerprint feature, and scores a candidate by
the log likelihood of its feature set. Features factorise over substructures, so a novel skeleton built
from familiar substructures is scored without a molecule tower.

Stages, one GPU job (`main`):
  embed  the frozen v3_mined8x spectrum embeddings (A3's `inv_*`; main's spectrum path and loader match the
         W1 tree's and load its state strictly), conditioned as A3 scored them (library "unknown"), for up
         to SPECTRA_PER_MOL training spectra per training molecule and for every query spectrum. Training
         spectra are the inverse model's eligibility filter minus its held-out molecules and spectra
         (`data/splits/train_excluded_*`), a leak-safe superset of its training set (C2/C3 truths are
         held out; C1 truths are training molecules, as for the inverse model).
  fit    targets: the inverse model's own fingerprint features (count Morgan r3, atom pairs, torsions),
         present / absent, kept where their training-molecule frequency is in [MIN_FREQ, 1 - MIN_FREQ].
         Probe: 512 -> HIDDEN -> bits MLP, BCE, AdamW; VAL_SHARE of molecules held out to pick the epoch.
  finetune  (separate, `--stages finetune`) the spectrum tower trained end to end on the same targets: a
         candidate-free model, the fixed fingerprint standing in for a molecule tower (P2 with P3's readout).
  score  per query spectrum, logit_b = log p_b - log(1 - p_b) and c = sum_b log(1 - p_b); a candidate's
         log likelihood is c + its present features' logits. `p3_ll` is its mean over the query's
         spectra, `p3_ll_max` the max (A3 rows, keyed qid, ik14).

    uv run python -m casmi.studies.p3 [--out data/tmp/p3_20261106]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch import nn

from casmi.device import amp_dtype
from casmi.inverse.data import FingerprintStore, collate_spectra, fp_cache
from casmi.inverse.model import FP_DIM
from casmi.inverse.score import embed_spectra, load_inverse
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore
from casmi.training import eligible_spectra

ROOT = Path(__file__).resolve().parents[3]
CKPT = ROOT / "runs/inverse/v3_mined8x/best.pt"
SHORT = ROOT / "data/tmp/repair_top_20261025/gate/a3_short.parquet"
SPLITS = ROOT / "data/splits"
SPECTRA_PER_MOL = 2
MIN_FREQ = 0.002
HIDDEN = 1024
VAL_SHARE = 0.05
EPOCHS = 12
BATCH = 4096
FT_SPECTRA_PER_MOL = 4
FT_EPOCHS = 3
FT_BATCH = 512
FT_LR_ENC = 1e-4
FT_LR_HEAD = 1e-3


def bits(store: FingerprintStore, rows: np.ndarray, keep: np.ndarray) -> sp.csr_matrix:
    """Present / absent kept features of fingerprint rows `rows`, as a (rows, kept) CSR matrix."""
    fp = store.gather(rows)
    col = np.full(FP_DIM, -1, np.int64)
    col[keep] = np.arange(len(keep))
    c = col[fp.idx]
    on = (c >= 0) & (fp.val > 0)
    m = sp.csr_matrix((np.ones(on.sum(), np.float32), (fp.row[on], c[on])), shape=(len(rows), len(keep)))
    m.sum_duplicates()
    m.data[:] = 1.0
    return m


def embed(out: Path, device) -> None:
    model, cfg = load_inverse(CKPT, device)
    spectra = SpectrumStore(ROOT / "data/corpus/spectra_store")
    ok = eligible_spectra(spectra, None, SimpleNamespace(**cfg))
    ok &= ~np.isin(spectra.mol_id, np.load(SPLITS / "train_excluded_mols.npy"))
    ok[np.load(SPLITS / "train_excluded_spectra.npy")] = False
    # Up to SPECTRA_PER_MOL per molecule, a fixed pseudo-random choice.
    train = (pl.DataFrame({"spec": np.flatnonzero(ok), "mol_id": spectra.mol_id[ok]})
             .with_columns(h=pl.col("spec").hash(7)).sort("mol_id", "h")
             .group_by("mol_id", maintain_order=True).head(SPECTRA_PER_MOL))
    queries = read_queries(SPLITS / "queries.parquet").select("qid", "spectra").explode("spectra")
    ids = np.concatenate([train["spec"].to_numpy(), queries["spectra"].to_numpy()])
    t0 = time.time()
    with torch.no_grad():
        emb = embed_spectra(model, spectra, ids, cfg["max_peaks"], device, chunk=4096).half().cpu().numpy()
    print(f"embedded {len(ids)} spectra in {time.time() - t0:.0f}s", flush=True)
    np.save(out / "emb.npy", emb)
    pl.DataFrame({"spec": ids, "mol_id": spectra.mol_id[ids],
                  "qid": np.r_[np.full(len(train), -1), queries["qid"].to_numpy()]}).write_parquet(out / "emb_ids.parquet")


class Probe(nn.Module):
    def __init__(self, d_in: int, n_bits: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, HIDDEN), nn.GELU(), nn.LayerNorm(HIDDEN), nn.Linear(HIDDEN, n_bits))

    def forward(self, x):
        return self.net(x)


def fit(out: Path, device) -> None:
    ids = pl.read_parquet(out / "emb_ids.parquet")
    emb = np.load(out / "emb.npy")
    tr = np.flatnonzero(ids["qid"].to_numpy() < 0)
    mol = ids["mol_id"].to_numpy()[tr]
    corpus = FingerprintStore.load(ROOT / "data/corpus/fp")
    mols = np.unique(mol)
    # Feature frequencies over training molecules, then the kept features.
    allbits = bits(corpus, mols, np.arange(FP_DIM))
    freq = np.asarray(allbits.mean(0)).ravel()
    keep = np.flatnonzero((freq >= MIN_FREQ) & (freq <= 1 - MIN_FREQ))
    targets = allbits[:, keep].tocsr()
    row_of = np.searchsorted(mols, mol)
    val_mol = (pl.Series(mols).hash(11).to_numpy() % 10_000) < VAL_SHARE * 10_000
    is_val = val_mol[row_of]
    print(f"{len(tr)} training spectra of {len(mols)} molecules; {len(keep)} of {FP_DIM} features kept; "
          f"{is_val.sum()} validation spectra", flush=True)

    x = torch.from_numpy(emb[tr]).to(device)
    probe = Probe(x.shape[1], len(keep)).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=0.01)
    tri, vai = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    steps = EPOCHS * (-(-len(tri) // BATCH))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.05)
    rng = np.random.default_rng(0)

    def batch_y(rows):
        return torch.from_numpy(targets[row_of[rows]].toarray()).to(device)

    best, history = (np.inf, None), []
    for ep in range(EPOCHS):
        probe.train()
        order = rng.permutation(tri)
        total = 0.0
        for a in range(0, len(order), BATCH):
            rows = order[a:a + BATCH]
            with torch.autocast("cuda", dtype=amp_dtype()):
                logits = probe(x[rows].float())
            loss = F.binary_cross_entropy_with_logits(logits.float(), batch_y(rows))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(rows)
        probe.eval()
        with torch.no_grad():
            vl = []
            for a in range(0, len(vai), BATCH):
                rows = vai[a:a + BATCH]
                with torch.autocast("cuda", dtype=amp_dtype()):
                    logits = probe(x[rows].float())
                vl.append(F.binary_cross_entropy_with_logits(logits.float(), batch_y(rows), reduction="sum").item())
            val = sum(vl) / (len(vai) * len(keep))
        history.append({"epoch": ep, "train_bce": total / len(order), "val_bce": val})
        print(history[-1], flush=True)
        if val < best[0]:
            best = (val, {k: v.detach().clone() for k, v in probe.state_dict().items()})
    torch.save({"state": best[1], "keep": keep, "freq": freq[keep], "history": history}, out / "probe.pt")


def write_scores(out: Path, name: str, qid_of: np.ndarray, logits: torch.Tensor, keep: np.ndarray) -> None:
    """Candidate log likelihoods (mean and max over a query's spectra) of A3's rows, from per query spectrum
    feature logits (rows of `logits`, query `qid_of`)."""
    logits = logits.double()
    const = F.logsigmoid(-logits).sum(1).cpu().numpy()  # sum_b log(1 - p_b)
    logits = logits.cpu().numpy()
    qrows = pl.DataFrame({"qid": qid_of}).with_row_index("r").group_by("qid").agg("r")
    qmap = dict(zip(qrows["qid"].to_list(), qrows["r"].to_list(), strict=True))
    t = pl.read_parquet(SHORT, columns=["qid", "ik14", "smiles"]).sort("qid", "ik14")
    cache = fp_cache()
    cand = bits(FingerprintStore.cached(cache), cache.rows(t["smiles"]), keep)
    qid = t["qid"].to_numpy()
    starts = np.flatnonzero(np.r_[True, qid[1:] != qid[:-1], True])
    ll_mean, ll_max = np.empty(len(t)), np.empty(len(t))
    for a, b in zip(starts[:-1], starts[1:], strict=True):
        r = qmap[int(qid[a])]
        s = cand[a:b] @ logits[r].T + const[r]  # (candidates, spectra)
        ll_mean[a:b], ll_max[a:b] = s.mean(1), s.max(1)
    t.select("qid", "ik14").with_columns(**{f"{name}_ll": ll_mean, f"{name}_ll_max": ll_max}).write_parquet(out / f"{name}.parquet")
    print(f"scored {len(t)} rows", flush=True)


def score(out: Path, device) -> None:
    ids = pl.read_parquet(out / "emb_ids.parquet").with_row_index("e").filter(pl.col("qid") >= 0)
    emb = np.load(out / "emb.npy")
    saved = torch.load(out / "probe.pt", weights_only=False)
    probe = Probe(emb.shape[1], len(saved["keep"])).to(device)
    probe.load_state_dict(saved["state"])
    probe.eval()
    with torch.no_grad():
        logits = probe(torch.from_numpy(emb[ids["e"].to_numpy()]).to(device).float())
    write_scores(out, "p3", ids["qid"].to_numpy(), logits, saved["keep"])


def finetune(out: Path, device) -> None:
    """The spectrum tower itself trained to predict the kept features (BCE), from v3_mined8x's weights, with
    a fresh head on its condition-token state; FT_SPECTRA_PER_MOL spectra per training molecule, the same
    validation molecules and features as `fit`. Then the query spectra's logits are scored as in `score`."""
    model, cfg = load_inverse(CKPT, device)
    enc = model.spec
    spectra = SpectrumStore(ROOT / "data/corpus/spectra_store")
    ok = eligible_spectra(spectra, None, SimpleNamespace(**cfg))
    ok &= ~np.isin(spectra.mol_id, np.load(SPLITS / "train_excluded_mols.npy"))
    ok[np.load(SPLITS / "train_excluded_spectra.npy")] = False
    train = (pl.DataFrame({"spec": np.flatnonzero(ok), "mol_id": spectra.mol_id[ok]})
             .with_columns(h=pl.col("spec").hash(13)).sort("mol_id", "h")
             .group_by("mol_id", maintain_order=True).head(FT_SPECTRA_PER_MOL))
    saved = torch.load(out / "probe.pt", weights_only=False, map_location="cpu")
    keep = saved["keep"]
    corpus = FingerprintStore.load(ROOT / "data/corpus/fp")
    mols = np.unique(train["mol_id"].to_numpy())
    targets = bits(corpus, mols, keep)
    spec, row_of = train["spec"].to_numpy(), np.searchsorted(mols, train["mol_id"].to_numpy())
    is_val = ((pl.Series(mols).hash(11).to_numpy() % 10_000) < VAL_SHARE * 10_000)[row_of]
    tri, vai = np.flatnonzero(~is_val), np.flatnonzero(is_val)[:25_000]
    print(f"fine-tune on {len(tri)} spectra, validate on {len(vai)}", flush=True)

    d = enc.out.in_features
    head = Probe(d, len(keep)).to(device)
    row_len = -(-(1 + cfg["max_peaks"]) // 8) * 8
    opt = torch.optim.AdamW([{"params": enc.parameters(), "lr": FT_LR_ENC}, {"params": head.parameters(), "lr": FT_LR_HEAD}],
                            weight_decay=0.01)
    steps = FT_EPOCHS * (-(-len(tri) // FT_BATCH))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[FT_LR_ENC, FT_LR_HEAD], total_steps=steps, pct_start=0.05)
    rng = np.random.default_rng(0)

    def logits_of(ids: np.ndarray) -> torch.Tensor:
        b = {k: v.to(device, non_blocking=True)
             for k, v in collate_spectra(spectra, ids.tolist(), cfg["max_peaks"], row_len).items()}
        with torch.autocast("cuda", dtype=amp_dtype()):
            _, x = enc.encode(b)
            return head(x[b["spec_tok"].long()]).float()

    def y_of(rows: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(targets[row_of[rows]].toarray()).to(device)

    best, history = (np.inf, None), []
    for ep in range(FT_EPOCHS):
        enc.train()
        head.train()
        order, total, t0 = rng.permutation(tri), 0.0, time.time()
        for a in range(0, len(order), FT_BATCH):
            rows = order[a:a + FT_BATCH]
            loss = F.binary_cross_entropy_with_logits(logits_of(spec[rows]), y_of(rows))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*enc.parameters(), *head.parameters()], 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(rows)
        enc.eval()
        head.eval()
        with torch.no_grad():
            val = sum(F.binary_cross_entropy_with_logits(logits_of(spec[vai[a:a + FT_BATCH]]), y_of(vai[a:a + FT_BATCH]),
                                                         reduction="sum").item()
                      for a in range(0, len(vai), FT_BATCH)) / (len(vai) * len(keep))
        history.append({"epoch": ep, "train_bce": total / len(order), "val_bce": val, "seconds": time.time() - t0})
        print(history[-1], flush=True)
        if val < best[0]:
            best = (val, {"enc": {k: v.detach().clone() for k, v in enc.state_dict().items()},
                          "head": {k: v.detach().clone() for k, v in head.state_dict().items()}})
    assert best[1] is not None
    enc.load_state_dict(best[1]["enc"])
    head.load_state_dict(best[1]["head"])
    torch.save({**best[1], "keep": keep, "history": history}, out / "ft.pt")
    enc.eval()
    head.eval()
    queries = read_queries(SPLITS / "queries.parquet").select("qid", "spectra").explode("spectra")
    qspec = queries["spectra"].to_numpy()
    with torch.no_grad():
        logits = torch.cat([logits_of(qspec[a:a + FT_BATCH]) for a in range(0, len(qspec), FT_BATCH)])
    write_scores(out, "p3ft", queries["qid"].to_numpy(), logits, keep)


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "data/tmp/p3_20261106")
    ap.add_argument("--stages", nargs="+", default=["embed", "fit", "score"])
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    for stage in args.stages:
        t0 = time.time()
        {"embed": embed, "fit": fit, "score": score, "finetune": finetune}[stage](args.out, device)
        print(f"{stage} done in {time.time() - t0:.0f}s", flush=True)
    (args.out / f"config_{'_'.join(args.stages)}.json").write_text(json.dumps(
        {"ckpt": str(CKPT), "spectra_per_mol": SPECTRA_PER_MOL, "min_freq": MIN_FREQ, "hidden": HIDDEN, "epochs": EPOCHS,
         "ft_spectra_per_mol": FT_SPECTRA_PER_MOL, "ft_epochs": FT_EPOCHS, "ft_batch": FT_BATCH,
         "ft_lr": [FT_LR_ENC, FT_LR_HEAD]}))


if __name__ == "__main__":
    main()
