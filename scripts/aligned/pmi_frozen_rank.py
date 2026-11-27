"""Fit and read an evidence-only token scorer over a frozen analog writer."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.optimize import minimize
from torch.nn import functional as F

from casmi import receipt, usage
from casmi.aligned.holdout import NOVEL_Z, queries as holdout_queries
from casmi.aligned.pack import PEAKS_LOSSLESS, WriterPack
from casmi.aligned.score import Candidates, TokenReader, _cuda, plan
from casmi.aligned.writer import token_nll
from casmi.cuda_graph import use_blocking_sync
from casmi.forward.refit import signed
from casmi.spectra import SpectrumStore
from scripts.aligned.pmi_margin_c3 import self_rank
from scripts.aligned.pmi_margin_eval import KEY, nominal_rows, read_scope
from scripts.aligned.pmi_margin_fit import checked_pack, encode_once
from scripts.aligned.pmi_margin_pack import PACK, WRITER
from scripts.aligned.score_analog_panels import NP500_DIR, NP500_SPECTRA, _bounds, _external_acquired
from scripts.aligned.stage1_guided_eval import _boot_ci, _summarize

PARENT = WRITER / "runs/analog_v4_24k"
PORTFOLIO = WRITER / "c3_portfolio_v4_24k/portfolio"
NP_CANDIDATES = Path("data/tmp/writer_lossless_20261123/cands/np500_db")
PANELS = ("np500", "clean_z")
SCALE = .2


def reduce_tokens(target: np.ndarray, nll: np.ndarray, roles: np.ndarray, count: int,
                  vocab: int) -> tuple[np.ndarray, np.ndarray]:
    """Sum signed evidence by target token, preserving empty and unsupported roles."""
    evidence = nll[:, 1].astype(np.float32) - nll[:, 0].astype(np.float32)
    channel = target.astype(np.int32) * 2 + (evidence < 0)
    result = np.zeros((count, vocab * 2), dtype=np.float32)
    np.add.at(result, (roles, channel), evidence)
    canon = np.zeros(count, dtype=np.float32)
    np.add.at(canon, roles, -nll[:, 0])
    valid = np.bincount(roles, minlength=count) > 0
    valid &= np.isfinite(result).all(axis=1)
    result[~valid] = np.nan
    canon[~valid] = np.nan
    return result, canon


def fit_features(root: Path, np_pack: Path, model, device: torch.device) -> list[Path]:
    bundle, manifest = (np_pack / name for name in ("fit.npz", "admission.json"))
    _, packed = checked_pack(bundle, manifest, PARENT / "best.pt", "v2")
    formula = torch.from_numpy(packed["formula"]).to(device)
    memory = encode_once(model, formula, packed)
    tokens = torch.from_numpy(packed["tokens"]).to(device)
    b, q, c, length = tokens.shape
    owner = torch.arange(q, device=device).repeat_interleave(c)
    score_rows = []
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for i, ft in enumerate(formula):
            tape = tokens[i].reshape(-1, length).long()
            target = tape[:, 1:]
            increments = model.heavy(ft)[owner, None] - model.token_atoms[tape[:, :-1]].cumsum(1)
            mem, mask, ctx, ctx_mask = memory[i]
            cond = model.decode(tape[:, :-1], increments, mem[owner], mask[owner], ctx, ctx_mask, None, owner)
            null, null_mask = model.encode_formula(ft)
            prior = model.decode(tape[:, :-1], increments, null[owner], null_mask[owner])
            nll = torch.stack([token_nll(z, target, model.config.pad) for z in (cond, prior)], -1)
            score_rows.append(nll.half())
    target = packed["tokens"][..., 1:].reshape(-1, length - 1)
    keep = target != model.config.pad
    nll = torch.stack(score_rows).cpu().numpy().reshape(-1, length - 1, 2)
    role = np.repeat(np.arange(len(target), dtype=np.int32), keep.sum(axis=1))
    features, canon = reduce_tokens(target[keep], nll[keep], role, len(target), model.config.vocab)
    if not np.isfinite(features).all():
        raise ValueError("a certified fit role has incomplete per-token evidence")
    np.savez(root / "fit.npz", features=features.reshape(b, q, c, -1),
             canonical=canon.reshape(b, q, c), dev=packed["dev"])
    return [bundle, manifest]


def tape(out: Path, rows: pl.DataFrame, path: Path, scans: dict, sp_store: SpectrumStore | None,
         pack: WriterPack, model, reader: TokenReader) -> list[Path]:
    store = Candidates(path)
    ids = rows["qid"].to_numpy()
    bounds = _bounds(ids)
    recent = [scans[int(q)] for q in ids[bounds[:-1]]]
    src = pack
    if sp_store is not None:
        src, recent = _external_acquired(sp_store, recent, pack.vocab, peaks=PEAKS_LOSSLESS)
    cand = store.rows(rows["ik14"])
    member = plan(src, model.config, store, cand, bounds, recent, store.formula[cand], random=False)
    nll, offsets = reader.read(member, store)
    sizes = np.diff(offsets)
    roles = np.repeat(member.table_row, sizes).astype(np.int32)
    position = np.repeat(store.off[member.spelling] + 1 - offsets[:-1], sizes) + np.arange(offsets[-1])
    features, canon = reduce_tokens(store.tok[position], nll, roles, len(rows), len(store.vocab))
    np.savez(out, features=features, canonical=canon, qid=ids, ik14=np.asarray(rows["ik14"].to_list(), dtype=str))
    print(json.dumps({"panel": out.stem, "roles": len(rows), "finite_roles": int(np.isfinite(canon).sum())}), flush=True)
    return [path / name for name in ("cands.parquet", "c_sp.npy", "sp_off.npy", "sp_tok.npy", "c_formula.npy", "vocab.json")]


def extract(root: Path, np_pack: Path) -> dict:
    use_blocking_sync()
    model, state, device = _cuda(PARENT)
    pack = WriterPack(PACK)
    if state["step"] != 24000 or state["holdout"] != pack.guard["cohort_sha256"] or not model.config.lossless:
        raise ValueError("the frozen rank read must use the original guarded writer")
    del state
    model.requires_grad_(False)
    inputs = {"fit_wire": fit_features(root, np_pack, model, device), "parent": PARENT / "best.pt"}
    pool = torch.cuda.graph_pool_handle()
    reader = TokenReader(model, device, lambda: pool)
    native = NP_CANDIDATES / "table.parquet"
    np_rows = pl.read_parquet(native)
    sp = SpectrumStore(NP500_SPECTRA)
    queries = {}
    for split in ("table", "table_perm"):
        acq_file = NP500_DIR / ("queries.parquet" if split == "table" else "queries_perm.parquet")
        slate, kin = NP500_DIR / split / "table.parquet", NP500_DIR / split / "scores/kin2.parquet"
        keys = nominal_rows(slate, kin)
        rows = np_rows.join(keys, on=KEY, how="semi", maintain_order="left")
        if len(rows) != len(keys):
            raise ValueError("an NP500 nomination is out of the registered writer store")
        queries[split] = {int(q): np.asarray(s, dtype=np.int64) for q, s in
                          pl.read_parquet(acq_file).select("qid", "spectra").iter_rows()}
        inputs[split] = [native, acq_file, slate, kin,
                         *tape(root / f"{split}.npz", rows, NP_CANDIDATES, queries[split], sp, pack, model, reader)]
    held = holdout_queries(pack, NOVEL_Z).filter(pl.col("pool").is_in(["z_np", "z_other"]))
    z = {int(q): np.asarray(s, dtype=np.int64) for q, s in held.select("qid", "spectra").iter_rows()}
    for panel in PANELS:
        source = PORTFOLIO / "rescore_cands" / f"{panel}_w0p00"
        rows = pl.read_parquet(source / "table.parquet")
        inputs[panel] = [source / "table.parquet", *tape(root / f"{panel}.npz", rows, source,
                         queries["table"] if panel == "np500" else z, sp if panel == "np500" else None,
                         pack, model, reader)]
    inputs["outputs"] = [root / f"{tag}.npz" for tag in ("fit", "table", "table_perm", *PANELS)]
    return receipt.receipt(inputs, {"features": "signed per-token logp residual", "analog_context": "blind", "step": 24000})


def loss_terms(scores: torch.Tensor) -> torch.Tensor:
    """Contrast ordered role rows and directly penalize the wrong-truth relative rank."""
    q = scores.shape[1]
    swapped = torch.arange(q) ^ 1
    right, wrong = scores[..., 0], scores[:, swapped, 1]
    # In each destination row, compare the wrong truth to its catalogue NP
    # rival. The destination acquisition's true molecule has its own CE.
    high = ((wrong - scores[:, swapped, 2]) * SCALE).relu()
    ranking = (torch.logsumexp(scores * SCALE, dim=-1) - right * SCALE).mean()
    row = F.softplus((wrong - right) * SCALE).mean()
    veto = F.smooth_l1_loss(high, torch.zeros_like(high))
    return torch.stack((ranking, row, veto))


def train(features: np.ndarray, dev: np.ndarray) -> tuple[np.ndarray, dict]:
    fit = torch.from_numpy(features[~dev]).double()
    held = torch.from_numpy(features[dev]).double()
    mix = torch.tensor([1., .5, .8], dtype=torch.float64)
    init = np.ones(features.shape[-1], dtype=np.float64)

    def objective(values):
        w = torch.from_numpy(values).requires_grad_()
        loss = loss_terms(fit @ w).dot(mix) + .01 * (w - 1.).square().sum()
        (grad,) = torch.autograd.grad(loss, w)
        return float(loss.detach()), grad.numpy()

    result = minimize(objective, init, jac=True, method="L-BFGS-B",
                      bounds=[(.1, 3.)] * len(init), options={"maxiter": 100})
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f"the guarded CPU rank fit did not converge: {result.message}")
    report = {"iterations": result.nit, "changed_weights": int((np.abs(result.x - 1) > .01).sum()),
              "parent_development": loss_terms(held @ torch.from_numpy(init)).tolist(),
              "adapter_development": loss_terms(held @ torch.from_numpy(result.x)).tolist()}
    return result.x, report


def scores(path: Path, weights: np.ndarray) -> pl.DataFrame:
    with np.load(path, allow_pickle=False) as data:
        rows = data["features"]
        return pl.DataFrame({"qid": data["qid"], "ik14": data["ik14"], "canonical": data["canonical"],
                             "pmi": rows.sum(axis=1), "rank": rows @ weights.astype(np.float32)})


def read(root: Path) -> dict:
    seal_path = root / "features.json"
    seal = json.loads(seal_path.read_text())
    physical = [NOVEL_Z, *sorted(NP500_SPECTRA.iterdir()),
                *(PACK / name for name in ("fit_guard.json", "molecules.parquet", "queries.parquet",
                                           "vocab.json", "adduct_deltas.npy", "peak_off.npy")),
                *sorted(PACK.glob("s_*.npy")), *sorted(PACK.glob("p_*.npy"))]
    started = datetime.fromisoformat(seal["usage"]["since"]).timestamp()
    if any(path.stat().st_mtime > started for path in physical):
        raise ValueError("a physical spectrum input changed during or after the frozen score pass")
    npz = {tag: signed(root / f"{tag}.npz", stamp) for tag, stamp in
           zip(("fit", "table", "table_perm", *PANELS), seal["inputs"]["outputs"], strict=True)}
    with np.load(npz["fit"], allow_pickle=False) as data:
        weight, fit = train(data["features"], data["dev"])
    labels_path = NP500_DIR / "rows.parquet"
    labels = pl.read_parquet(labels_path, columns=[*KEY, "pool", "is_true"]).filter(pool="db").drop("pool")
    result = {"fit": fit, "np500_k64": {}, "fixed_c3": {}, "weight": weight.tolist()}
    for tag in ("table", "table_perm"):
        mass = scores(npz[tag], weight).cast({key: labels.schema[key] for key in KEY})
        bound = mass.join(labels, on=KEY, validate="1:1")
        if len(bound) != len(mass):
            raise ValueError("a frozen NP500 candidate lacks its registered label")
        compared = read_scope(labels, bound.rename({"pmi": "live_pmi", "rank": "frozen_pmi"}))
        result["np500_k64"][tag] = {"canonical": compared["canonical"], "pmi": compared["live_pmi"],
                                   "rank": compared["frozen_pmi"], "queries": compared["queries"]}
    result["passes_perm"] = result["np500_k64"]["table_perm"]["rank"]["mrr25"] <= .100
    archive = []
    for panel in PANELS:
        stem = PORTFOLIO / f"{panel}_w0p00"
        meta = PORTFOLIO / f"{panel}_meta.parquet"
        reach = stem.with_name(f"{stem.name}_reach.parquet")
        raw = stem.with_suffix(".npz")
        seeds = PORTFOLIO / f"{panel}_seeds.parquet"
        archive.extend((raw, seeds, reach, meta))
        pane = scores(npz[panel], weight)
        queries = pl.read_parquet(meta)
        original = pl.read_parquet(stem.with_name(f"{stem.name}_canon.parquet"), columns=KEY)
        if not pane.select(KEY).cast(original.schema).sort(KEY).equals(original.sort(KEY)):
            raise ValueError("the frozen scorer and original generation archive have different identities")
        reads = {field: self_rank(pane, queries, field) for field in ("canonical", "pmi", "rank")}
        result["fixed_c3"][panel] = {f"{name}_mrr25": _boot_ci(value) for name, value in reads.items()}
        result["fixed_c3"][panel]["rank_vs_pmi"] = _boot_ci(reads["rank"] - reads["pmi"])
        result["fixed_c3"][panel]["parent_generation"] = _summarize(pl.read_parquet(reach))
    return receipt.receipt({"features": seal_path, "parent_portfolio": archive,
                            "physical_evidence": physical, "labels": labels_path}, result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("features", "read"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--np-pack", type=Path, default=Path("data/tmp/codex_writer_pmi_20261126/v2"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.stage}.json"
    if path.exists():
        raise FileExistsError(path)
    with usage.Scope() as scope, torch.set_grad_enabled(args.stage == "read"):
        result = extract(args.out, args.np_pack) if args.stage == "features" else read(args.out)
    receipt.write(path, result | {"usage": scope.report()})
    print(json.dumps(result["config"]), flush=True)


if __name__ == "__main__":
    main()
