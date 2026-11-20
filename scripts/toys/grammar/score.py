"""Toy T-D: learned scorers on the closure lists (`lists.py`): c2's q and fwd-v2 F, standalone.

Run with the aligned branch's sources first on the path (`casmi.aligned` lives there):

    PYTHONPATH=.worktrees/aligned/src python score.py spell LISTS_DIR     # CPU: candidates' canonical spellings
    PYTHONPATH=.worktrees/aligned/src python score.py read LISTS_DIR [--spectra]   # GPU, through mlq

`spell`: `casmi.aligned.score.write_candidates` over the lists' distinct structures (RDKit once each, canonical
spelling only) into LISTS_DIR/cands/. `read`: runs/aligned/c2 over every row, the query hypothesis being the
target's formula: `writer_prior` (q(structure | formula), no spectrum: the structure prior c2 learned) always;
with `--spectra` (targets with spectra: m4) also `writer_canon` (q with the truth's spectra, the pack's first
`config.spectra`) and F (fwd-v2 `forward_scores` over the truth's corpus spectra). Without `--spectra` a target has
no spectrum; the slot then carries the first pack spectrum, which only `writer_canon` reads, so `writer_canon` is
not written; with `--spectra` the same holds per target for targets the pack has no spectrum of (`writer_canon`
null there, `writer_prior` always scored). F reads high-resolution spectra only (fwd-v2's `high_res_only`). Scores go to LISTS_DIR/scores.parquet (row order of rows.parquet; null where unscored).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path("/home/marvin/Documents/repositories/casmi")
C2 = ROOT / "runs/aligned/c2"
FWD = ROOT / "runs/forward/v2/best.pt"


def spell(lists: Path, workers: int) -> None:
    from casmi import usage
    from casmi.aligned.pack import vocab
    from casmi.aligned.score import write_candidates

    rows = pl.read_parquet(lists / "rows.parquet", columns=["key", "smiles"]).drop_nulls("smiles")
    with usage.Scope() as scope:
        report = write_candidates(lists / "cands", rows.select(ik14="key", smiles="smiles"), vocab().tokens, 0, workers)
    report |= {"scope": scope.report(), "main": usage.process()}
    (lists / "cands" / "spell.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def read(lists: Path, spectra: bool, workers: int) -> None:
    import torch

    from casmi import usage
    from casmi.aligned.pack import WriterPack
    from casmi.aligned.score import Candidates, ListReader, _cuda, plan
    from casmi.inverse.annotate import formula_counts

    start = time.monotonic()
    rows = pl.read_parquet(lists / "rows.parquet", columns=["tid", "key", "smiles", "is_true"])
    targets = pl.read_parquet(lists / "targets.parquet", columns=["tid", "id", "formula"]).sort("tid")
    tid = rows["tid"].to_numpy()
    assert (np.diff(tid) >= 0).all(), "rows are not grouped by target"
    bounds = np.searchsorted(tid, np.arange(targets.height + 1))
    model, state, device = _cuda(C2)
    pack, store = WriterPack(), Candidates(lists / "cands")
    assert pack.vocab.tokens == tuple(state["vocab"])
    spelled = pl.DataFrame({"ik14": store.ik14, "c": np.arange(len(store.ik14))})
    cand = rows.select(ik14="key").join(spelled, on="ik14", how="left", maintain_order="left")["c"]
    have = cand.is_not_null().to_numpy()
    cand = cand.fill_null(0).to_numpy()
    formula = formula_counts(targets["formula"].to_list())[tid]
    if spectra:
        mol = dict(pack.molecules.with_row_index("mol").select("mol_id", "mol").iter_rows())
        s_mol = np.load(pack.path / "s_mol.npy")
        order = np.argsort(s_mol, kind="stable")
        off = np.searchsorted(s_mol[order], np.arange(len(pack.molecules) + 1))
        q_rows = []
        for i in targets["id"].to_list():
            m = mol.get(int(i))
            q_rows.append(order[off[m]:off[m + 1]] if m is not None else np.zeros(0, np.int64))
            if m is not None:
                assert (pack.m_formula[m] == formula[bounds[len(q_rows) - 1]]).all(), "formula vectors disagree"
    else:
        q_rows = [np.zeros(0, np.int64)] * targets.height
    # A target without spectra still gets the prior: its slot carries pack spectrum 0, which only `writer_canon`
    # reads (the formula-only pass sees no spectrum), and its `writer_canon` is nulled below.
    measured = np.repeat(np.array([len(q) > 0 for q in q_rows]), np.diff(bounds))
    q_rows = [q if len(q) else np.zeros(1, np.int64) for q in q_rows]
    # rows without a spelling are read as candidate 0 and nulled after
    reader = ListReader(model, device, prior=True)
    with usage.Scope() as scope, torch.inference_mode():
        sc = reader.read(plan(pack, model.config, store, cand, bounds, q_rows, formula, random=False))
        out = {"writer_prior": sc["writer_prior"]}
        if spectra:
            out["writer_canon"] = np.where(measured, sc["writer_canon"], np.nan)
        out = {k: np.where(have, v, np.nan) for k, v in out.items()}
        pl.DataFrame({k: pl.Series(v).fill_nan(None) for k, v in out.items()}).write_parquet(lists / "scores.parquet")
        writer_gpu = reader.gpu_s
        del reader, model
        torch.cuda.empty_cache()
        f_s = 0.0
        if spectra:
            from casmi.forward.score import forward_scores
            from casmi.spectra import SpectrumStore

            store_ = SpectrumStore()  # spectra are addressed by store row; meta's mol_id says whose they are
            want = set(targets["id"].to_list())
            # high-resolution spectra only, as fwd-v2 trained (config high_res_only)
            hit = np.flatnonzero(np.isin(store_.mol_id, list(want)) & store_.high_res.astype(bool))
            by: dict[int, list[int]] = {}
            for r_, m_ in zip(hit.tolist(), store_.mol_id[hit].tolist()):
                by.setdefault(int(m_), []).append(r_)
            qs = {t: by.get(int(i), []) for t, i in targets.select("tid", "id").iter_rows()}
            ok = rows.with_row_index("r").filter(pl.col("tid").replace_strict(qs, return_dtype=pl.List(pl.Int64)).list.len() > 0)
            ok = ok.drop_nulls("smiles")
            tic = time.monotonic()
            f = forward_scores(FWD, ok.select(qid="tid", ik14="key", smiles="smiles"), qs, store_, workers)
            f_s = time.monotonic() - tic
            for name in ("fwd_ll", "fwd_explained"):
                v = np.full(rows.height, np.nan)
                v[ok["r"].to_numpy()] = f[name].cast(pl.Float64).fill_null(np.nan).to_numpy()
                out[name] = v
    pl.DataFrame({k: pl.Series(v).fill_nan(None) for k, v in out.items()}).write_parquet(lists / "scores.parquet")
    record = {"rows": rows.height, "targets": targets.height, "spelled": int(have.sum()),
              "scored": {k: int(np.isfinite(v).sum()) for k, v in out.items()},
              "targets_with_writer_spectra": int(sum(measured[bounds[:-1]])) if len(bounds) > 1 else 0, "writer_gpu_s": writer_gpu,
              "forward_s": f_s, "seconds": time.monotonic() - start,
              "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2**30, "scope": scope.report(), "main": usage.process()}
    (lists / "scores.json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("spell", "read"))
    ap.add_argument("lists", type=Path)
    ap.add_argument("--spectra", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    spell(a.lists, a.workers) if a.stage == "spell" else read(a.lists, a.spectra, a.workers)
