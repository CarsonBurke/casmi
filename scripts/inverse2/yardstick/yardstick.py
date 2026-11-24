"""The inverse encoder yardstick: an encoder checkpoint -> genrank's stage-0 table (far-frontier ordering on the
oracle beam's rounds; data/tmp/gen_20261122/far/adraw/stage0/PREDICTION.md), reading the encoder-free cache that
build.py writes once. Per encoder the cost is its spectrum embeddings, the probe's fit, its inv/joint scores of the
round rows (one GPU job) and array arithmetic.

    python yardstick.py trainset --ckpt CKPT --out OUT/NAME            (CPU, cpujob: the encoder's training structures)
    python yardstick.py run --ckpt CKPT --out OUT/NAME [--domain D] [--seed 0] [--workers 4]   (GPU, gpuscope)
    python yardstick.py report OUT/NAME ... [--splits inner inner_depth>=2]                    (markdown table)

`trainset` lists the structures the checkpoint's run trained on, by the trainer's own population
(scripts/inverse2/train_structures.py's rule; config keys the current trainer no longer has are dropped and listed).
`run` needs it: an encoder that trained on a z truth is in-sample here, and `table.json`'s `leakage.in_sample` says so.

`run` is stage 0's probe.py and score.py, with the encoder as a parameter:
- the probe: probe.py's, exactly (torch seeded at the start, before the encoder loads; probe training structures,
  holdout, architecture, schedule, epoch choice and per-bit AUC as there). Its three reads: the probe's 5% holdout,
  S1-P's selection structures it never trained on that this encoder's training lacks too (`never_trained`; for
  S1-P and S1-A probe.py's s1p_val_only), and the paired half's z truths from their query spectra.
- the inverse's columns over the round rows: casmi.inverse.score.score_joint, `load_inverse(ckpt, device, "unknown")`
  (with `domain=D` given), as score_inverse.py; the columns are suffixed `_own` there and here.
- the table: score.py's guides, statistics and splits (stats.py). Rounds are in (qid, depth) order; score.py's came
  from an unordered group_by, so the bootstrap intervals equal stage0.json's only on its stored order (means,
  recalls and per-round values are equal on any order).
The casmi that loads the encoder is the process's (the venv hook's tree rule, or CASMI_SRC=<tree>/src); its commit is
recorded. CASMI_CACHE_ROOT must name the cache's featcache (the fp and molgraph rows of the round candidates).

Outputs in OUT/NAME: table.json (stage0.json's layout, plus the encoder, leakage, probe and cost), rounds.parquet (one
row per round), probe.json, auc_bits.npz, probe_logits.parquet, inv.parquet (the six inverse columns per (qid, ik14)).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stats  # noqa: E402

R = Path(__file__).resolve().parents[3]
CACHE = R / "data/tmp/inverse_yardstick_20261123/cache"
COLUMNS = tuple(f"{k}_{a}_own" for k in ("inv", "xe", "joint") for a in ("mean", "max"))


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def casmi_identity() -> dict:
    import casmi
    tree = Path(casmi.__file__).resolve().parents[2]
    git = lambda *a: subprocess.run(["git", "-C", str(tree), *a], capture_output=True, text=True).stdout.strip()
    return {"casmi": casmi.__file__, "commit": git("rev-parse", "HEAD"),
            "src_dirty": bool(git("status", "--porcelain", "--untracked-files=no", "--", "src"))}


# ------------------------------------------------------------------------------------------------------ trainset


def known_keys(obj, d: dict, prefix: str = "") -> tuple[dict, list[str], list[str]]:
    """`d` without the keys `obj`'s dataclass (nested) lacks; those keys; and `obj`'s fields `d` lacks (they take
    today's defaults, not necessarily the trainer's of the run)."""
    from dataclasses import fields, is_dataclass
    out, dropped = {}, []
    missing = [prefix + f.name for f in fields(obj) if f.name not in d]
    for k, v in d.items():
        if not hasattr(obj, k):
            dropped.append(prefix + k)
            continue
        sub = getattr(obj, k)
        if isinstance(v, dict) and is_dataclass(sub):
            out[k], more, less = known_keys(sub, v, f"{prefix}{k}.")
            dropped += more
            missing += less
        else:
            out[k] = v
    return out, dropped, missing


def trainset(ckpt: Path, out: Path) -> dict:
    """The structures the checkpoint's run trained on (every structure with a training spectrum), its held-out
    structures (`held_out.npy`: the only ones the trainer keeps out of the negatives) and its validation spectra's
    structures (`val_mols.npy`)."""
    import torch

    from casmi.config import apply_overrides
    from casmi.inverse.train import InverseTrainConfig, populations
    from casmi.spectra import SpectrumStore

    config = torch.load(ckpt, map_location="cpu", weights_only=False)["config"]
    cfg = InverseTrainConfig()
    kept, dropped, missing = known_keys(cfg, config)
    apply_overrides(cfg, kept)
    if cfg.e180_share != 1.0:
        raise SystemExit("e180_share < 1 samples structures per epoch; the list would overstate training")
    spectra = SpectrumStore()
    _, pop = populations(cfg, spectra)
    mol, n = np.unique(spectra.mol_id[pop.train], return_counts=True)
    keys = pl.read_parquet(R / "data/corpus/structures.parquet", columns=["mol_id", "key"])
    table = (pl.DataFrame({"mol_id": mol, "n_train_spectra": n}).join(keys, on="mol_id", how="left", maintain_order="left")
             .with_columns(ik14=pl.col("key").str.slice(0, 14)))
    assert table["key"].null_count() == 0, "training structures without a corpus key"
    out.mkdir(parents=True, exist_ok=True)
    table.write_parquet(out / "train-structures.parquet")
    np.save(out / "held_out.npy", np.asarray(pop.held_out, np.int64))
    np.save(out / "val_mols.npy", np.unique(spectra.mol_id[pop.val]).astype(np.int64))
    rep = {"ckpt": str(ckpt), "sha256": sha(ckpt), "splits": str(cfg.splits), "structures": table.height,
           "spectra": int(n.sum()), "held_out": int(len(pop.held_out)), "val_spectra": int(len(pop.val)),
           "initialisers": {"init_tower": cfg.init_tower, "init_model": cfg.init_model},
           "dropped_config_keys": dropped, "defaulted_config_keys": missing, "code": casmi_identity()}
    (out / "train-structures.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))
    return rep


# ------------------------------------------------------------------------------------------------------ run


def among(df: pl.DataFrame, mol: np.ndarray, ik14: set[str]) -> np.ndarray:
    """Rows of `df` (mol_id, ik14) whose structure is in the set by mol_id or by ik14 (a structure has more than
    one ik14 spelling and more than one mol_id)."""
    return (df["mol_id"].cast(pl.Int64).is_in(mol.tolist()) | df["ik14"].is_in(list(ik14))).to_numpy()


def leakage(cache: Path, run_dir: Path) -> dict:
    """The z truths (all 688, and the paired half the rounds read) among the encoder's training structures and its
    validation structures, by mol_id or ik14; those its trainer could draw as negatives (not held out); the probe's
    training structures the encoder trained on (the probe holdout is in-sample for it on those); and the round
    candidates that are training structures. `in_sample`: a z truth trained on or selected on."""
    train = pl.read_parquet(run_dir / "train-structures.parquet")
    tmol, tik = train["mol_id"].cast(pl.Int64).to_numpy(), set(train["ik14"].to_list())
    held, val = np.load(run_dir / "held_out.npy"), np.load(run_dir / "val_mols.npy")
    keys = pl.read_parquet(R / "data/corpus/structures.parquet", columns=["mol_id", "key"])
    val_ik = set(keys.filter(pl.col("mol_id").cast(pl.Int64).is_in(val.tolist()))["key"].str.slice(0, 14).to_list())
    z = pl.read_parquet(cache / "z_truths.parquet")
    zh = z.join(pl.read_parquet(cache / "eval_queries.parquet", columns=["qid"]), on="qid", how="semi")
    rows = pl.read_parquet(cache / "score_cands.parquet", columns=["ik14"])
    probe = pl.read_parquet(cache / "probe_train.parquet", columns=["mol_id"])
    rep = {"train_structures": train.height, "z_truths": z.height,
           "z_truths_trained": int(among(z, tmol, tik).sum()),
           "half_truths_trained": int(among(zh, tmol, tik).sum()),
           "z_truths_in_validation": int(among(z, val, val_ik).sum()),
           "z_truths_not_held_out": int((~z["mol_id"].cast(pl.Int64).is_in(held.tolist())).sum()),
           "round_rows_trained_ik14": int(rows["ik14"].is_in(list(tik)).sum()),
           "probe_train_structures_trained": round(float(probe["mol_id"].cast(pl.Int64).is_in(tmol.tolist()).mean()), 4)}
    rep["in_sample"] = bool(rep["z_truths_trained"] or rep["z_truths_in_validation"])
    rep["decoy_eligible"] = bool(rep["z_truths_not_held_out"])  # the trainer masks negatives by held-out key only
    return rep


def fit_probe(X, Y, dev, timing: dict):
    """probe.py's fit: a 5% structure holdout (seeded permutation), MLP probe from the bit frequencies, AdamW, 30
    epochs, early stop at 3 stale epochs on the holdout BCE, best epoch kept."""
    import torch
    import torch.nn.functional as F

    t = time.monotonic()
    n = len(X)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(0))
    ho, trn = perm[: n // 20].to(dev), perm[n // 20:].to(dev)
    probe = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 1024), torch.nn.GELU(), torch.nn.Dropout(0.1),
                                torch.nn.Linear(1024, stats.BITS)).to(dev)
    with torch.no_grad():  # start at the bit frequencies
        p0 = Y[trn].mean(0).clamp(1e-4, 1 - 1e-4)
        probe[-1].bias.copy_(torch.log(p0 / (1 - p0)))
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-2)
    best, best_state, hist, stale = 1e9, None, [], 0
    for ep in range(30):
        probe.train()
        for idx in trn[torch.randperm(len(trn), device=dev)].split(1024):
            loss = F.binary_cross_entropy_with_logits(probe(X[idx]), Y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        probe.eval()
        with torch.no_grad():
            vl = F.binary_cross_entropy_with_logits(probe(X[ho]), Y[ho]).item()
            base = F.binary_cross_entropy_with_logits(probe[-1].bias.new_zeros(1).expand(len(ho), stats.BITS) + torch.log(p0 / (1 - p0)), Y[ho]).item()
        hist.append({"epoch": ep, "train_bce": loss.item(), "val_bce": vl, "freq_bce": base})
        if vl < best - 1e-5:
            best, best_state, stale = vl, {k: v.clone() for k, v in probe.state_dict().items()}, 0
        else:
            stale += 1
            if stale >= 3:
                break
    probe.load_state_dict(best_state)
    probe.eval()
    timing["probe_fit_s"] = round(time.monotonic() - t, 1)
    return probe, ho.cpu().numpy(), {"train": int(len(trn)), "holdout": int(len(ho)), "history": hist,
                                     "best_val_bce": best, "epochs": len(hist)}


def run(ckpt: Path, out: Path, cache: Path, domain: str | None, seed: int, workers: int, device_name: str) -> dict:
    import torch
    torch.manual_seed(seed)  # first, as probe.py's module-level seed: the encoder's construction draws from it too

    from casmi import usage
    from casmi.inverse.score import embed_spectra, load_inverse, score_joint
    from casmi.spectra import SpectrumStore

    ts_path = out / "train-structures.json"
    if not ts_path.exists():
        raise SystemExit(f"{ts_path} is missing: run `trainset` first")
    ckpt_sha = sha(ckpt)
    if json.loads(ts_path.read_text())["sha256"] != ckpt_sha:
        raise SystemExit(f"{ts_path} lists another checkpoint's training structures")
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device_name)
    timing: dict = {}
    t0 = time.monotonic()
    with usage.Scope(whole=False) as scope:
        model, cfg = load_inverse(ckpt, dev, "unknown", **({"domain": domain} if domain is not None else {}))
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        enc = {"ckpt": str(ckpt), "sha256": ckpt_sha, "domain": domain,
               "redirectable": bool(model.spec.redirectable), "code": casmi_identity()} | {
            k: state.get(k) for k in ("step", "weights", "selection", "selection_value")}
        del state
        train = pl.read_parquet(out / "train-structures.parquet")
        leak = leakage(cache, out)
        store = SpectrumStore()
        timing["load_s"] = round(time.monotonic() - t0, 1)

        # the probe (probe.py)
        t = time.monotonic()
        one = pl.read_parquet(cache / "probe_train.parquet")
        y = np.unpackbits(np.load(cache / "probe_train_bits.npy"), axis=1, bitorder="little")
        vo = pl.read_parquet(cache / "probe_val.parquet")
        yv = np.unpackbits(np.load(cache / "probe_val_bits.npy"), axis=1, bitorder="little")
        keep = ~among(vo, train["mol_id"].cast(pl.Int64).to_numpy(), set(train["ik14"].to_list()))
        vo, yv = vo.filter(pl.Series(keep)), yv[keep]
        X = embed_spectra(model, store, one["row"].to_numpy().astype(np.int64), cfg["max_peaks"], dev)
        XV = embed_spectra(model, store, vo["row"].to_numpy().astype(np.int64), cfg["max_peaks"], dev)
        eq = pl.read_parquet(cache / "eval_queries.parquet")
        e = eq.explode("spectra")
        timing["embed_s"] = round(time.monotonic() - t, 1)
        Y = torch.from_numpy(y).to(dev).float()
        probe, ho, prep = fit_probe(X, Y, dev, timing)
        del Y
        t = time.monotonic()
        with torch.no_grad():
            s_ho = probe(X[torch.from_numpy(ho).to(dev)]).float().cpu().numpy()
            s_vo = probe(XV).float().cpu().numpy()
            XE = embed_spectra(model, store, e["spectra"].to_numpy().astype(np.int64), cfg["max_peaks"], dev)
            le = probe(XE).float().cpu().numpy()
        del X, XV, XE
        qid = e["qid"].to_numpy()
        uq, inv = np.unique(qid, return_inverse=True)
        L = np.zeros((len(uq), stats.BITS), np.float32)
        np.add.at(L, inv, le)
        L /= np.bincount(inv)[:, None]
        assert (uq == eq["qid"].to_numpy()).all(), "eval queries out of the cache's order"
        pl.DataFrame({"qid": uq.astype(np.uint32), "logits": L}).write_parquet(out / "probe_logits.parquet")
        ye = np.unpackbits(np.load(cache / "eval_truth_bits.npy"), axis=1, bitorder="little")
        oke = np.load(cache / "eval_truth_ok.npy")
        auc = {"probe_holdout": stats.auc_per_bit(y[ho], s_ho), "eval_truths": stats.auc_per_bit(ye[oke], L[oke])}
        if len(vo):  # S1-P's never-trained structures this encoder trained on too are out of the set
            auc["never_trained"] = stats.auc_per_bit(yv, s_vo)
        np.savez(out / "auc_bits.npz", **auc)
        timing["probe_read_s"] = round(time.monotonic() - t, 1)
        prep |= {"never_trained": int(len(vo)), "eval_queries": int(oke.sum()), "spectra_eval": int(len(e)),
                 "auc_mean": {k: float(np.nanmean(v)) for k, v in auc.items()},
                 "bits_read": {k: int(np.isfinite(v).sum()) for k, v in auc.items()}}
        (out / "probe.json").write_text(json.dumps(prep, indent=1) + "\n")
        del probe
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # the inverse over the round rows (score_inverse.py's score)
        t = time.monotonic()
        cands = pl.read_parquet(cache / "score_cands.parquet")
        sq = pl.read_parquet(cache / "score_queries.parquet")
        s = score_joint(model, cfg, cands, sq.select("qid", "spectra"), store, dev, workers)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        timing["score_s"] = round(time.monotonic() - t, 1)
        # suffixed `_own` as score_inverse.py's, whatever the conditioning (`encoder.domain` records it)
        s = s.rename({c: f"{c}_own" for c in s.columns if c not in ("qid", "ik14")})
        assert set(s.columns[2:]) <= set(COLUMNS) and "inv_mean_own" in s.columns, s.columns
        assert s.select("qid", "ik14").equals(cands.select("qid", "ik14")), "rows out of the table's order"
        cols = s.columns[2:]
        ok = cands["featurised"]
        assert np.isfinite(s.filter(ok).select(cols).to_numpy()).all(), "non-finite scores on featurised rows"
        s = s.with_columns(*(pl.when(ok).then(pl.col(c)).otherwise(None).alias(c) for c in cols))
        s.write_parquet(out / "inv.parquet")
        gpu = {"max_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2)} if dev.type == "cuda" else {}

        # the table (score.py)
        t = time.monotonic()
        table, R = read(cache, L, s)
        R.write_parquet(out / "rounds.parquet")
        timing["table_s"] = round(time.monotonic() - t, 1)
        flips = np.load(cache / "flips.npy")
        timing["seconds"] = round(time.monotonic() - t0, 1)
    rep = {"rounds": R.height, "auc": stats.auc_report(auc, flips), "n_round_median": float(R["n"].median())} | table
    rep["encoder"] = enc
    rep["leakage"] = leak
    rep["probe"] = {k: v for k, v in prep.items() if k != "history"}
    rep["cost"] = {"timing": timing, "workers": workers, "usage": scope.report()} | gpu
    rep["cache"] = {"path": str(cache), "manifest_sha256": sha(cache / "manifest.json")}
    (out / "table.json").write_text(json.dumps(rep, indent=1, default=str) + "\n")
    print(json.dumps({k: rep[k] for k in ("auc", "encoder", "leakage", "probe", "cost")}, indent=1, default=str))
    print(report([out], ("inner", "inner_depth>=2")))
    return rep


def read(cache: Path, L: np.ndarray, inv: pl.DataFrame) -> tuple[dict, pl.DataFrame]:
    """The table from the probe's logits per eval query (cache order) and the inverse's columns per (qid, ik14)."""
    rows = pl.read_parquet(cache / "rows.parquet")
    c, d = np.load(cache / "child.npz"), np.load(cache / "diff.npz")
    child, diff = stats.Bits(c["ptr"], c["idx"]), stats.Bits(d["ptr"], d["idx"], d["sgn"])
    f0 = np.clip(np.load(cache / "bit_freq.npy"), 1e-4, 1 - 1e-4)
    L0 = np.log(f0 / (1 - f0)).astype(np.float32)  # the training bit frequencies' logits: the probe's prior
    scores = stats.edit_scores(L, L0, rows["qi"].to_numpy(), child, diff)
    cols = [c for c in ("inv_mean_own", "joint_mean_own") if c in inv.columns]  # a cross-less encoder has no joint
    rows = rows.with_columns(**scores).join(inv.select("qid", "ik14", *cols), on=["qid", "ik14"], how="left",
                                            maintain_order="left")
    guides = tuple(g for g in stats.GUIDES if g in rows.columns)
    R = stats.round_table(rows, guides)
    return stats.aggregate(R, guides), R


# ------------------------------------------------------------------------------------------------------ report

REPORT_GUIDES = ("inv_mean_own", "joint_mean_own", "b_edit", "b_edit_pmi", "b_edit_prior", "noisy0.1", "noisy0.3")


def report(dirs: list[Path], splits=("inner", "inner_depth>=2")) -> str:
    """Per encoder and split: percentile and recall@1% of the inverse's and the probe's guides, the prior-only and
    noisy rungs as references, and the probe's AUCs."""
    lines = []
    for sp in splits:
        lines += [f"\n{sp}:", "| encoder | in-sample | AUC holdout / never-trained / z | " +
                  " | ".join(f"{g} pct / r@1%" for g in REPORT_GUIDES) + " |",
                  "|---" * (3 + len(REPORT_GUIDES)) + "|"]
        for d in dirs:
            t = json.loads((d / "table.json").read_text())
            a = t["auc"]
            auc = " / ".join(f"{a[k]['mean_over_bits']:.3f}" if k in a else "-" for k in ("probe_holdout", "never_trained", "eval_truths"))
            cells = [f"{t[sp][g]['percentile']:.3f} / {t[sp][g]['recall@1%']:.3f}" if g in t[sp] else "-" for g in REPORT_GUIDES]
            auc += f" (n {t['probe']['never_trained']})"
            lines.append(f"| {d.name} | {t['leakage']['in_sample']} | {auc} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("trainset")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run")
    r.add_argument("--ckpt", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--cache", type=Path, default=CACHE)
    r.add_argument("--domain", default=None, help="test spectra conditioned as this domain (load_inverse's domain)")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--workers", type=int, default=int(os.environ.get("MLQ_CPUS", 4)))
    r.add_argument("--device", default="cuda")
    t = sub.add_parser("report")
    t.add_argument("dirs", type=Path, nargs="+")
    t.add_argument("--splits", nargs="+", default=["inner", "inner_depth>=2"])
    a = ap.parse_args()
    if a.cmd == "trainset":
        trainset(a.ckpt, a.out)
    elif a.cmd == "run":
        run(a.ckpt, a.out, a.cache, a.domain, a.seed, a.workers, a.device)
    else:
        print(report(a.dirs, tuple(a.splits)))


if __name__ == "__main__":
    main()
