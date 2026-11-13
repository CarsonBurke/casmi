"""Full-shortlist spectral CSLS diagnostics, with one cached embedding per structure.

Run through mlq on one GPU. No cross head, fragment annotation, or neural CPU path.
The prescribed inverse arms use *scaled* inv_mean minus an unscaled cosine hub term;
scale-consistent arms are retained separately to distinguish units from mechanism.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from casmi.device import amp_dtype
from casmi.inverse.data import FingerprintStore, InverseShape, MolBatch, fp_cache, pack_first_fit
from casmi.inverse.score import load_inverse
from casmi.metric import expected_rr
from casmi.molgraph import GraphStore, graph_cache

ROOT = Path(__file__).resolve().parents[3]
SHORT = ROOT / "data/tmp/repair_top_20261025/gate/a3_short.parquet"


def csls_scores(inv, hub_all, hub_top32, scale):
    """Prescribed scores and unit-consistent cosine CSLS (same ordering after scaling)."""
    return {
        "inv_csls_all": inv - 0.5 * hub_all,
        "inv_csls_top32": inv - 0.5 * hub_top32,
        "inv_csls_all_scaled": inv - 0.5 * scale * hub_all,
        "inv_csls_top32_scaled": inv - 0.5 * scale * hub_top32,
        "neg_hub_top32": -hub_top32,
    }


class MoleculeBatches(Dataset):
    """Static graph/fingerprint collation without pair or fragment work."""

    def __init__(self, smiles, workers=2):
        fc, gc = fp_cache(), graph_cache()
        fp, graph = fc.rows(smiles, workers=max(1, workers)), gc.rows(smiles, workers=max(1, workers))
        self.fps, self.graphs = FingerprintStore.cached(fc), GraphStore.cached(gc)
        self.order = np.argsort(graph, kind="stable")
        self.fp, self.graph = fp[self.order], graph[self.order]
        self.shape = InverseShape(
            spectra=1,
            rows=1,
            row_len=8,
            peaks=1,
            mols=4097,
            entries=4096 * 320,
            ce_values=1,
            graph_rows=1024,
            graph_row_len=136,
        )
        tokens, entries = self.graphs.atoms(self.graph) + 1, self.fps.lengths(self.fp)
        self.bounds = []
        a = 0
        while a < len(fp):
            b = min(a + 4096, len(fp))
            b = a + max(
                1,
                min(
                    np.searchsorted(np.cumsum(tokens[a:b]), 1024 * 136, side="right"),
                    np.searchsorted(np.cumsum(entries[a:b]), self.shape.entries, side="right"),
                ),
            )
            while (pack_first_fit(tokens[a:b], 136, 1024)[0] < 0).any():
                b = a + max(1, (b - a) * 15 // 16)
            self.bounds.append((a, b))
            a = b

    def __len__(self):
        return len(self.bounds)

    def __getitem__(self, i):
        a, b = self.bounds[i]
        mol = MolBatch(self.fps.gather(self.fp[a:b]), np.arange(b - a), None, self.graphs, self.graph[a:b])
        buf, dropped = self.shape.collate(None, [], mol)
        assert dropped == 0
        return self.order[a:b], buf


@torch.inference_mode()
def embed(smiles, model, device, workers):
    ds = MoleculeBatches(smiles, workers)
    loader = DataLoader(ds, batch_size=None, num_workers=workers, pin_memory=True)

    dtype = amp_dtype()

    @torch.compile(dynamic=False, fullgraph=True)
    def encode(batch):
        with torch.autocast("cuda", dtype=dtype):
            _, global_state = model.mol.tokens(batch, ds.shape.mols)
            return F.normalize(model.mol.out(global_state), dim=-1).float()

    out = np.empty((len(smiles), model.cfg.d_embed), np.float16)
    for i, (rows, buf) in enumerate(loader):
        batch = ds.shape.views(buf.to(device, non_blocking=True))
        out[rows.numpy()] = encode(batch)[: len(rows)].cpu().numpy()
        if i % 25 == 0:
            print(f"encoded batch {i}/{len(ds)}", flush=True)
    return out


@torch.inference_mode()
def hubness(mols, spectra, ids, device):
    train = np.flatnonzero(ids["qid"].to_numpy() < 0)
    # Fixed, order-independent hash sample, not a tunable random replicate.
    chosen = train[np.argsort(ids["spec"].gather(train).hash(7).to_numpy(), kind="stable")[:16384]]
    query = np.flatnonzero(ids["qid"].to_numpy() >= 0)
    reference = F.normalize(
        torch.tensor(np.asarray(spectra[chosen]), device=device, dtype=torch.float32), dim=1
    ).to(amp_dtype())
    pool = F.normalize(
        torch.tensor(np.asarray(spectra[query]), device=device, dtype=torch.float32), dim=1
    ).to(amp_dtype())
    all_mean, top32, query_mean, query_top32 = [np.empty(len(mols), np.float32) for _ in range(4)]
    for a in range(0, len(mols), 4096):
        b = min(a + 4096, len(mols))
        x = F.normalize(torch.tensor(np.asarray(mols[a:b]), device=device, dtype=torch.float32), dim=1).to(
            amp_dtype()
        )
        cos = (x @ reference.T).float()
        all_mean[a:b] = cos.mean(1).cpu().numpy()
        top32[a:b] = cos.topk(min(32, cos.shape[1]), dim=1).values.mean(1).cpu().numpy()
        cos = (x @ pool.T).float()
        query_mean[a:b] = cos.mean(1).cpu().numpy()
        query_top32[a:b] = cos.topk(min(32, cos.shape[1]), dim=1).values.mean(1).cpu().numpy()
    return all_mean, top32, query_mean, query_top32, chosen


def diagnostic(t, extra):
    t = t.join(extra, on=["qid", "ik14"], how="left")
    q = pl.read_parquet(ROOT / "data/tmp/novelty_inverse_20261025/truth_novelty.parquet")
    truth = t.filter("is_true").group_by("qid").agg(pl.col("formula").first().alias("truth_formula"))
    sf = t.join(truth, on="qid").filter(pl.col("formula") == pl.col("truth_formula"))
    scores = ["inv_mean", "inv_csls_all", "inv_csls_top32", "inv_csls_all_scaled", "inv_csls_top32_scaled"]
    result = {
        "rr_definition": "expected-tie RR@25; truth-present same-formula lists, negative rows as in PoE"
    }
    for score in scores:
        z = sf.with_columns(pl.col(score).filter(pl.col("is_true")).max().over("qid").alias("_truth"))
        z = z.group_by("qid").agg(
            b=((~pl.col("is_true")) & (pl.col(score) > pl.col("_truth"))).sum(),
            e=((~pl.col("is_true")) & (pl.col(score) == pl.col("_truth"))).sum(),
        )
        z = z.with_columns(rr=pl.Series(expected_rr(z["b"].to_numpy(), z["e"].to_numpy()))).join(q, on="qid")
        result[score] = {
            "all": float(z["rr"].mean()),
            "novel_c2c3": z.filter((pl.col("maxsim_train") < 0.6) & pl.col("cls").is_in(["C2", "C3"]))
            .select(pl.len().alias("n"), pl.col("rr").mean())
            .to_dicts(),
            "np_pub_novel_c2c3": z.filter(
                (pl.col("maxsim_train") < 0.6)
                & pl.col("cls").is_in(["C2", "C3"])
                & pl.col("pool").is_in(["np", "pub"])
            )
            .select(pl.len().alias("n"), pl.col("rr").mean())
            .to_dicts(),
            "cells": z.group_by("pool", "cls")
            .agg(pl.len().alias("n"), pl.col("rr").mean())
            .sort("pool", "cls")
            .to_dicts(),
        }
    memo = ROOT / "data/tmp/directions_20261025/scratch/memo_pairs.parquet"
    if memo.exists():
        m = pl.read_parquet(memo, columns=["qid", "ik14", "r_maxsim", "grp"]).join(
            t.select("qid", "ik14", *scores), on=["qid", "ik14"]
        )
        result["train_similarity_scope"] = (
            "Existing frozen memo_pairs rivals (a<0.4; bad queries and fixed 300 clean); not all shortlist candidates"
        )
        result["train_similarity"] = []
        for score in scores:
            z = (
                m.group_by("qid", "grp")
                .agg(pl.len().alias("n"), pl.corr(score, "r_maxsim", method="spearman").alias("rho"))
                .filter((pl.col("n") >= 10) & pl.col("rho").is_finite())
            )
            result["train_similarity"].append(
                {
                    "score": score,
                    "all_queries": z.select(
                        pl.len().alias("nq"),
                        pl.col("rho").mean().alias("mean_rho"),
                        pl.col("rho").median().alias("median_rho"),
                    ).to_dicts(),
                    "groups": z.group_by("grp")
                    .agg(
                        pl.len().alias("nq"),
                        pl.col("rho").mean().alias("mean_rho"),
                        pl.col("rho").median().alias("median_rho"),
                    )
                    .to_dicts(),
                }
            )
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "data/tmp/refactor_20261106")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CSLS requires a queued CUDA job")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / "data/tmp/torchinductor"))
    os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / "data/tmp/triton"))
    torch.set_num_threads(8)
    t = pl.read_parquet(SHORT, columns=["qid", "ik14", "smiles", "formula", "is_true", "inv_mean"])
    unique = t.select("smiles").unique(maintain_order=True).with_row_index("mol_row")
    model, _ = load_inverse(ROOT / "runs/inverse/v3_mined8x/best.pt", "cuda")
    scale = float(model.scale().item())

    def digest(path):
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
        return h.hexdigest()

    binding = {
        str(p.relative_to(ROOT)): digest(p)
        for p in [
            ROOT / "runs/inverse/v3_mined8x/best.pt",
            ROOT / "src/casmi/inverse/model.py",
            ROOT / "src/casmi/inverse/data.py",
            ROOT / "src/casmi/molgraph.py",
            ROOT / "src/casmi/forward/model.py",
        ]
    }
    binding["embedding_dtype"] = "float16"
    binding["inference_dtype"] = str(amp_dtype())
    binding["torch_version"] = str(torch.__version__)
    path = args.out / "csls_mol_emb.npy"
    manifest = args.out / "csls_mol_emb.binding.json"
    if path.exists() and manifest.exists():
        if json.loads(manifest.read_text()) != binding:
            raise ValueError("cached molecule embedding checkpoint/code binding differs")
        stored = pl.read_parquet(args.out / "csls_mol_ids.parquet")
        if not stored.equals(unique):
            raise ValueError("cached molecule embedding rows disagree with current shortlist")
        mols = np.load(path, mmap_mode="r")
        if mols.shape != (len(unique), model.cfg.d_embed):
            raise ValueError("cached molecule embedding shape disagrees with ID table/model")
    else:
        mols = embed(unique["smiles"], model, "cuda", args.workers)
        temporary = path.with_suffix(".tmp.npy")
        np.save(temporary, mols)
        temporary.replace(path)
        temporary_ids = args.out / "csls_mol_ids.tmp.parquet"
        unique.write_parquet(temporary_ids)
        temporary_ids.replace(args.out / "csls_mol_ids.parquet")
        temporary_manifest = manifest.with_suffix(".tmp.json")
        temporary_manifest.write_text(json.dumps(binding, indent=2) + "\n")
        temporary_manifest.replace(manifest)
    encode_seconds = time.perf_counter() - started
    ids = pl.read_parquet(ROOT / "data/tmp/p3_20261106/emb_ids.parquet")
    spectra = np.load(ROOT / "data/tmp/p3_20261106/emb.npy", mmap_mode="r")
    if len(ids) != len(spectra) or spectra.shape[1] != model.cfg.d_embed:
        raise ValueError("reference spectrum IDs/embedding shape disagree")
    ha, ht, hq, hqt, chosen = hubness(mols, spectra, ids, "cuda")
    h = unique.with_columns(hub_all=ha, hub_top32=ht, hub_query=hq, hub_query_top32=hqt)
    h.write_parquet(args.out / "csls_hubness.parquet")
    np.save(args.out / "csls_train_rows.npy", chosen)
    joined = t.join(h, on="smiles", how="left", maintain_order="left")
    scores = csls_scores(
        joined["inv_mean"].to_numpy(), joined["hub_all"].to_numpy(), joined["hub_top32"].to_numpy(), scale
    )
    extra = joined.select("qid", "ik14").with_columns(**scores)
    if (
        extra.select(pl.struct("qid", "ik14").is_duplicated().any()).item()
        or extra.null_count().sum_horizontal().item()
    ):
        raise ValueError("CSLS extra keys or null contract failed")
    if not np.isfinite(extra.select(pl.exclude("qid", "ik14")).to_numpy()).all():
        raise ValueError("nonfinite CSLS feature")
    extra.select("qid", "ik14", "inv_csls_all", "inv_csls_top32", "neg_hub_top32").write_parquet(
        args.out / "csls_extra.parquet"
    )
    extra.select(
        "qid", "ik14", "inv_csls_all_scaled", "inv_csls_top32_scaled", "neg_hub_top32"
    ).write_parquet(args.out / "csls_scaled_extra.parquet")
    result = diagnostic(t, extra)
    result.update(
        checkpoint_and_code_binding=binding,
        reference_embedding_sha256=digest(ROOT / "data/tmp/p3_20261106/emb.npy"),
        reference_ids_sha256=digest(ROOT / "data/tmp/p3_20261106/emb_ids.parquet"),
        shortlist_sha256=digest(SHORT),
        rows=len(t),
        unique_molecules=len(unique),
        inverse_scale=scale,
        setup_and_encode_seconds=encode_seconds,
        total_seconds=time.perf_counter() - started,
        training_reference_spectra=len(chosen),
        query_reference_spectra=int((ids["qid"] >= 0).sum()),
    )
    (args.out / "csls_report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
