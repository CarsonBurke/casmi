"""Write a tiny actual forward/readout donor artifact with CUDA disabled."""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import polars as pl
import torch

from casmi import receipt, usage
from casmi.forward import predict, refit, score
from casmi.molstore import MolStore
from casmi.spectra import SpectrumStore
from scripts.bench import refit_forward_scores as adapter
from scripts.bench.refit_forward_preflight import CpuBatch, CpuTorch
from scripts.bench.refit_forward_scores import Donors
from scripts.bench.refit_rank import STAGE2_SCORES, load_scores


class CpuPredictionTorch(CpuTorch):
    cuda = SimpleNamespace(is_available=lambda: True, get_device_name=lambda: "CPU fixture",
                           get_device_capability=lambda: (0, 0))


class CpuForward:
    def __init__(self, wrapper, _compiled, batch, _precision):
        self.wrapper, self.batch = wrapper, batch

    def __call__(self, buf):
        self.batch.load(buf)
        return self.wrapper._tensor(self.batch.views)


def signed_layout(work: Path, fit: refit.PreparedFit, store: MolStore) -> tuple[np.ndarray, Path]:
    corpus = fit.data / "corpus"
    meta = pl.read_parquet(corpus / "spectra_store/meta.parquet", columns=["mol_id", "n_peaks"])
    owners = meta["mol_id"].to_numpy()
    frag = np.diff(store.frag_off)[owners]
    picked = fit.train[(frag[fit.train] >= 8) & (frag[fit.train] <= 24)
                       & (meta["n_peaks"].to_numpy()[fit.train] >= 12)]
    _, first = np.unique(owners[picked], return_index=True)
    rows = picked[np.sort(first)[:5]]
    qids = np.array([17, 41, 100, 130, 546], np.uint32)
    molecules = owners[rows]
    q = pl.DataFrame({"qid": qids, "mol_id": molecules, "spectra": [[int(row)] for row in rows],
                      "pool": ["pub"] * 5, "cls": ["C2"] * 5, "nn_lib": [.55] * 5})
    fold = pl.DataFrame({"qid": qids, "fold": np.arange(5, dtype=np.int8)})
    shapes = pl.read_parquet(corpus / "structures.parquet", columns=["key", "smiles"])
    unusable = np.flatnonzero(store.status == 2)[0]
    units = [(int(qid), int(m), i == 0) for qid, truth, rival in zip(qids, molecules, np.roll(molecules, 1), strict=True)
             for i, m in enumerate([truth, rival, *([unusable] if qid == qids[0] else [])])]
    mid = np.array([m for _, m, _ in units], dtype=np.int64)
    table = shapes[mid].rename({"key": "ik14"}).with_columns(
        pl.Series("qid", [q for q, _, _ in units], dtype=pl.UInt32),
        pl.Series("is_true", [truth for _, _, truth in units]),
        pl.lit(0).alias("pc_literature"), pl.lit(0).alias("pc_patents"), pl.lit(0).alias("pc_synonyms"),
    )
    freeze, guide, ranked = (work / name for name in ("freeze", "guide", "fit-guided"))
    for path in (freeze, guide, ranked):
        path.mkdir()
    q.write_parquet(freeze / "queries.parquet")
    fold.write_parquet(freeze / "fold-map.parquet")
    receipt.write(freeze / "manifest.json", {"format": 1, "inputs": {}, "outputs": {
        name: receipt.file_digest(freeze / name) for name in ("queries.parquet", "fold-map.parquet")}})
    table.write_parquet(guide / "pool.parquet")
    binding = {"format": 1, "donors": receipt.file_digest(freeze / "manifest.json"),
               "folds": receipt.file_digest(freeze / "fold-map.parquet")}
    pool = receipt.file_digest(guide / "pool.parquet")
    receipt.write(guide / "manifest.json", binding | {"outputs": {"pool.parquet": pool}})
    table.select("qid", "ik14", "smiles").write_parquet(ranked / "shortlist.parquet")
    table.select("qid", "ik14", "is_true").join(fold, on="qid").write_parquet(ranked / "ranked.parquet")
    receipt.write(ranked / "manifest.json", binding | {"inputs": {"pool": pool}, "outputs": {
        name: receipt.file_digest(ranked / name) for name in ("shortlist.parquet", "ranked.parquet")}})
    return mid, ranked / "shortlist.parquet"


def run(prepared: Path, model: Path, out: Path) -> dict:
    fit = refit.PreparedFit.open(prepared)
    spectra = SpectrumStore(fit.data / "corpus/spectra_store")
    store = MolStore(fit.data / "molstore/corpus")
    ids, roster = signed_layout(out, fit, store)
    donors = Donors.open(out)
    source = out / "forward-peaks"
    native = source / "peaks"
    with ExitStack() as stack:
        for owner, name, fn in (
            (predict, "torch", CpuPredictionTorch()),
            (predict, "StaticBatch", CpuBatch),
            (predict, "compile_static", lambda *_a, **_kw: None),
            (predict, "GraphedForward", CpuForward),
            (predict, "amp_dtype", lambda: torch.float32),
            (predict, "load_model", lambda ckpt, _: score.load_model(ckpt, torch.device("cpu"))),
        ):
            stack.enter_context(patch.object(owner, name, fn))
        queries = donors.acquisitions(spectra)
        direct = out / "direct-peaks"
        predict.forward_scores_with_peaks(model, donors.candidates, queries, spectra, 0,
                                          peaks=direct, records=(store, ids))
        _, cfg = score.load_model(model, torch.device("cpu"))
        packed = out / "native"
        staged = adapter.stage_native(donors, spectra, cfg, (store, ids), packed, workers=0, max_bytes=64 << 20)
        published = out / "native-published"
        packed.rename(published)
        stack.enter_context(patch.object(predict, "host_inputs", side_effect=AssertionError("staged path collated")))
        predict.forward_scores_with_peaks(model, donors.candidates, queries, None, 0, peaks=native, staged=published)
    for name in predict.PUBLIC:
        if receipt.file_digest(direct / name) != receipt.file_digest(native / name):
            raise ValueError(f"staged and direct native CPU outputs differ: {name}")
    receipt.write(source / "manifest.json", {"format": 1, **donors.binding,
                  "native_export": receipt.file_digest(native / "complete.json"),
                  "checkpoint": receipt.file_digest(model), "guarded_fit": fit.binding["guarded_forward"]})
    scores = out / "forward-scores"
    scores.mkdir()
    warm = out / "forward-warm"
    warm.mkdir()
    labels, weights = donors.labels_and_weights()
    labels.write_parquet(warm / "labels.parquet")
    weights.write_parquet(warm / "query-weights.parquet")
    receipt.write(warm / "manifest.json", {"format": 1, **donors.binding, "outputs": {
        name: receipt.file_digest(warm / name) for name in ("labels.parquet", "query-weights.parquet")}})
    with patch.object(adapter, "torch", CpuPredictionTorch()):
        report = adapter.readout(donors, source, warm, scores)
    provenance = report["provenance"] | {"cpu_fixture": True}
    receipt.write(scores / "manifest.json", {"format": 1, **donors.binding, **report, "provenance": provenance})
    consumed = load_scores(scores, roster, donors.candidates, out / "freeze", STAGE2_SCORES, fold_map=donors.folds)
    if (torch.cuda.is_initialized() or consumed["fwd_ll"].null_count() != 1
            or consumed["fwd_readout"].null_count() != 1 or not consumed.drop_nulls().height == 10):
        raise ValueError("the donor CPU fixture lost supported scores or the unsupported row")
    return {"queries": len(donors.folds), "candidate_rows": len(donors.candidates), "valid_forward_and_readout": 10,
            "score_manifest": receipt.file_digest(scores / "manifest.json"), "provenance": provenance,
            "native_pack": staged, "byte_equal_outputs": list(predict.PUBLIC)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "model", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=False)
    with usage.Scope(whole=True) as scope:
        result = run(args.prepared.resolve(), args.model.resolve(), args.out.resolve())
    receipt.write(args.out / "proof.json", result | {"scope": scope.report(), "source": receipt.source_digests()})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
