"""Score candidates with a trained inverse model: cosine between query-spectrum and molecule embeddings.

    uv run python -m casmi.inverse.score --ckpt runs/inverse/base/best.pt --out data/eval/scores/inv_base.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
import torch
from tqdm import tqdm

from casmi.device import amp_dtype
from casmi.inverse.data import FingerprintStore, build_fp_store, collate_spectra
from casmi.inverse.model import InverseConfig, InverseModel
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[3]


def load_inverse(ckpt: Path, device) -> tuple[InverseModel, dict]:
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model = InverseModel(InverseConfig(**state["config"]["model"])).to(device)
    model.load_state_dict(state["model"])
    return model.eval(), state["config"]


@torch.no_grad()
def embed_molecules(model, fps: FingerprintStore, device, chunk: int = 16384) -> torch.Tensor:
    out = []
    for a in range(0, len(fps), chunk):
        b = {k: v.to(device, non_blocking=True) for k, v in fps.batch(a, min(a + chunk, len(fps))).items()}
        with torch.autocast("cuda", dtype=amp_dtype()):
            out.append(model.mol(b["fp_idx"], b["fp_val"], b["fp_off"]))
    return torch.cat(out).float()


@torch.no_grad()
def embed_spectra(model, spectra: SpectrumStore, ids: np.ndarray, max_peaks: int, device, chunk: int = 1024) -> torch.Tensor:
    out = []
    for a in range(0, len(ids), chunk):
        b = {k: v.to(device) for k, v in collate_spectra(spectra, ids[a : a + chunk].tolist(), max_peaks).items()}
        with torch.autocast("cuda", dtype=amp_dtype()):
            out.append(model.spec(b).float())
    return torch.cat(out)


def score_candidates(model, cfg: dict, cands: pl.DataFrame, queries: pl.DataFrame, spectra: SpectrumStore,
                     fp_dir: Path, device, block: int = 262144) -> pl.DataFrame:
    """Per (qid, ik14): mean and max over the query's spectra of scale * cosine similarity.

    Candidates (sorted by qid) are scored in blocks of whole queries; molecule embeddings are computed
    per block and never held for the whole table (tens of millions x d_embed would not fit).
    """
    assert cands["qid"].is_sorted(), "candidates must be sorted by qid"
    smiles = cands.select(pl.col("smiles").unique().sort())
    cached = fp_dir / "smiles.parquet"
    if not (cached.exists() and pl.read_parquet(cached).equals(smiles)):
        build_fp_store(smiles["smiles"].to_list(), fp_dir)
        smiles.write_parquet(cached)
    fps = FingerprintStore(fp_dir)
    cand_mol = cands.select("smiles").join(smiles.with_row_index("m"), on="smiles", how="left", maintain_order="left")
    cand_mol = cand_mol["m"].to_numpy().astype(np.int64)

    q = queries.select("qid", "spectra").explode("spectra")
    spec_emb = embed_spectra(model, spectra, q["spectra"].to_numpy(), cfg["max_peaks"], device)
    spec_rows = {qid: torch.tensor(r, device=device) for qid, r in q.with_row_index("row").group_by("qid").agg("row").iter_rows()}
    scale = model.scale().item()
    bounds = cands.with_row_index("i").group_by("qid", maintain_order=True).agg(
        pl.col("i").min().alias("lo"), (pl.col("i").max() + 1).alias("hi"))
    mean = torch.empty(len(cands), dtype=torch.float32, device=device)
    mx = torch.empty(len(cands), dtype=torch.float32, device=device)
    pending: list[tuple[int, int, int]] = []

    def flush() -> None:
        a, b = pending[0][1], pending[-1][2]
        fb = {k: v.to(device, non_blocking=True) for k, v in fps.gather(cand_mol[a:b]).items()}
        with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype()):
            emb = model.mol(fb["fp_idx"], fb["fp_val"], fb["fp_off"]).float()
        for qid, lo, hi in pending:
            sc = scale * emb[lo - a : hi - a] @ spec_emb[spec_rows[qid]].T  # (n_cands, n_spectra)
            mean[lo:hi] = sc.mean(1)
            mx[lo:hi] = sc.amax(1)
        pending.clear()

    for qid, lo, hi in tqdm(bounds.iter_rows(), total=bounds.height, desc="inverse scores"):
        if pending and hi - pending[0][1] > block:
            flush()
        pending.append((qid, lo, hi))
    if pending:
        flush()
    return cands.select("qid", "ik14").with_columns(pl.Series("inv_mean", mean.cpu().numpy()),
                                                    pl.Series("inv_max", mx.cpu().numpy()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--candidates", type=Path, default=ROOT / "data/eval/candidates.parquet")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--spectra", type=Path, default=ROOT / "data/corpus/spectra_store")
    ap.add_argument("--fp", type=Path, default=ROOT / "data/eval/candidate_fp")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    device = torch.device("cuda")
    model, cfg = load_inverse(args.ckpt, device)
    cands = pl.read_parquet(args.candidates, columns=["qid", "ik14", "smiles"])
    queries = pl.read_parquet(args.queries)
    if "qid" not in queries.columns:
        queries = queries.with_row_index("qid")
    out = score_candidates(model, cfg, cands, queries, SpectrumStore(args.spectra), args.fp, device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(args.out)


if __name__ == "__main__":
    main()
