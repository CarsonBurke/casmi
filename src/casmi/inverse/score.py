"""Score candidates with a trained inverse model: cosine between query-spectrum and molecule embeddings.

    uv run python -m casmi.inverse.score --ckpt runs/inverse/base/best.pt --out data/eval/scores/inv_base.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.inverse.data import FingerprintStore, build_fp_store, collate_fingerprints, collate_spectra
from casmi.inverse.model import InverseConfig, InverseModel
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[3]


def load_inverse(ckpt: Path, device) -> tuple[InverseModel, dict]:
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model = InverseModel(InverseConfig(**state["config"]["model"])).to(device)
    model.load_state_dict(state["model"])
    return model.eval(), state["config"]


@torch.no_grad()
def embed_molecules(model, fps: FingerprintStore, device, chunk: int = 8192) -> torch.Tensor:
    out = []
    for a in range(0, len(fps), chunk):
        b = collate_fingerprints([fps.get(i) for i in range(a, min(a + chunk, len(fps)))])
        b = {k: v.to(device) for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model.mol(b["fp_idx"], b["fp_val"], b["fp_off"]).float())
    return torch.cat(out)


@torch.no_grad()
def embed_spectra(model, spectra: SpectrumStore, ids: np.ndarray, max_peaks: int, device, chunk: int = 1024) -> torch.Tensor:
    out = []
    for a in range(0, len(ids), chunk):
        b = {k: v.to(device) for k, v in collate_spectra(spectra, ids[a : a + chunk].tolist(), max_peaks).items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model.spec(b).float())
    return torch.cat(out)


def score_candidates(model, cfg: dict, cands: pl.DataFrame, queries: pl.DataFrame, spectra: SpectrumStore,
                     fp_dir: Path, device) -> pl.DataFrame:
    """Per (qid, ik14): mean and max over the query's spectra of scale * cosine similarity."""
    smiles = sorted(set(cands["smiles"].to_list()))
    if not (fp_dir / "off.npy").exists():
        build_fp_store(smiles, fp_dir)
        pl.DataFrame({"smiles": smiles}).write_parquet(fp_dir / "smiles.parquet")
    stored = {s: i for i, s in enumerate(pl.read_parquet(fp_dir / "smiles.parquet")["smiles"].to_list())}
    mol_emb = embed_molecules(model, FingerprintStore(fp_dir), device)
    q = queries.select("qid", "spectra").explode("spectra")
    spec_ids = q["spectra"].to_numpy()
    spec_emb = embed_spectra(model, spectra, spec_ids, cfg["max_peaks"], device)
    scale = model.scale().item()
    spec_rows = q.with_row_index("row").group_by("qid").agg(pl.col("row"))
    rows_of = {qid: torch.tensor(r, device=device) for qid, r in spec_rows.iter_rows()}
    cand_mol = np.array([stored[s] for s in cands["smiles"].to_list()], np.int64)
    mean = np.empty(len(cands), np.float32)
    mx = np.empty(len(cands), np.float32)
    bounds = cands.with_row_index("i").group_by("qid", maintain_order=True).agg(pl.col("i").min(), pl.col("i").max())
    assert cands["qid"].is_sorted(), "candidates must be sorted by qid"
    for qid, lo, hi in bounds.iter_rows():
        m = mol_emb[torch.from_numpy(cand_mol[lo : hi + 1]).to(device)]
        sc = scale * m @ spec_emb[rows_of[qid]].T  # (n_cands, n_spectra)
        mean[lo : hi + 1] = sc.mean(1).cpu().numpy()
        mx[lo : hi + 1] = sc.amax(1).cpu().numpy()
    return cands.select("qid", "ik14").with_columns(pl.Series("inv_mean", mean), pl.Series("inv_max", mx))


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
