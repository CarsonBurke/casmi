"""S2-ft's downstream read of each arm as it finishes: the scoring (GPU, one scorer kept across arms) and the read
(CPU, a group-by over `read_scopes.py`'s rows).

Scoring: a checkpoint's weights (raw, or the EMA's averaged weights copied into the parameters in
`model.parameters()` order as `EMA.applied` does) scored on every scope row through `score_joint`, the np scopes
under their own domain and under qtof in one pass (`domains`), e180 and pub C2 under their own. The scorer keeps one
model object, so `score_joint`'s compiled callables are reused across checkpoints. Weights load in place and the
read's conditioning (unknown library, own domain) is reapplied, then checked against a fresh `load_inverse` on CPU.
Output: OUT/NAME.parquet aligned to the scope rows, with columns {inv,xe,joint}_mean_{own,qtof} (qtof null outside
the np scopes).

Read (per query, `grouped_rr` as issued: one slot per metric key, a query whose truth is not listed is a miss):
- np113 (catalogue, joint_mean; the registered primary), np250 by class, e180, pub C2.
- A fold arm on its held fold's queries ("held") and on the 200 it released ("in-sample"), paired against control and
  f844f216 on the same queries; stitched over the finished arms of a kind (r8: fk, r1: r1-fk); r8 - r1 per fold,
  held. Intervals: 90%, resampling npchem's clusters (np) or queries (e180, pub).
usage (read only): arm_read.py OUT_DIR"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from casmi.metric import grouped_rr

D = Path("/home/marvin/Documents/repositories/casmi/data")
SCOPES = D / "tmp/inverse2_20261121/s2ft/read/scopes.parquet"
NP = ("np113", "np250")
CHANNELS = ("inv_mean", "xe_mean", "joint_mean")
BOOT = 2000
PRIMARY = ("np113", "joint_mean_own")


# ---------------------------------------------------------------- scoring (GPU)

class Scorer:
    def __init__(self, device: str = "cuda", workers: int = 4, scopes: Path = SCOPES):
        import torch

        from casmi.queries import read_queries
        from casmi.spectra import SpectrumStore

        self.torch, self.device, self.workers = torch, torch.device(device), workers
        self.rows = pl.read_parquet(scopes, columns=["scope", "qid", "ik14", "smiles", "formula"])
        self.scopes_sha = sha256(scopes)
        qids = self.rows["qid"].unique().implode()
        self.queries = read_queries(D / "splits/queries.parquet").with_columns(pl.col("qid").cast(pl.UInt32)).filter(
            pl.col("qid").is_in(qids)).select("qid", "spectra")
        self.store = SpectrumStore()
        self.model = self.cfg = None

    def _condition(self, model) -> None:
        """What `load_inverse(path, device, "unknown")` applies after the weights: the read's conditioning."""
        if model.spec.redirectable:
            model.spec.condition_unseen_as("unknown")
            model.spec.condition_all_as_unseen()
            model.spec.condition_domain_as(model.cfg.serve_domain)

    def _ema(self, model, state) -> float:
        torch = self.torch
        if state.get("ema") is None:
            raise ValueError("the checkpoint carries no EMA")
        params, avg = list(model.parameters()), state["ema"]["avg"]
        assert len(avg) == len(params) and all(a.shape == p.shape for a, p in zip(avg, params, strict=True))
        with torch.no_grad():
            for p, a in zip(params, avg, strict=True):
                p.copy_(a.to(p.device, p.dtype))
        return float(state["ema"]["n"])

    def load(self, path: Path, ema: bool) -> dict:
        import casmi.inverse.score as score

        torch = self.torch
        from dataclasses import asdict

        from casmi.inverse.model import InverseConfig
        from casmi.inverse.train import RECIPE_FIELDS

        state = torch.load(path, map_location="cpu", weights_only=False)
        # architecture only: older checkpoints omit newer fields, which their defaults fill
        shape = lambda c: ({k: v for k, v in asdict(InverseConfig(**c["model"])).items()  # noqa: E731
                            if k not in RECIPE_FIELDS}, c["max_peaks"])
        if self.model is not None and shape(state["config"]) != shape(self.cfg):
            # another architecture (a physics-conditioned model after a domain one): a model of its own, compiled anew
            self.model = self.cfg = None
            torch.cuda.empty_cache()
        if self.model is None:
            self.model, self.cfg = score.load_inverse(path, self.device, "unknown")
        else:
            self.model.load_state_dict(state["model"])
            self._condition(self.model)
        info = {"path": str(path), "step": state.get("step"), "weights": state.get("weights", "raw")}
        if ema:
            info |= {"weights": "ema", "ema_updates": self._ema(self.model, state)}
        # the reused model must equal a fresh load of the same weights, buffers and conditioning included
        fresh, _ = score.load_inverse(path, torch.device("cpu"), "unknown")
        if ema:
            self._ema(fresh, state)
        mine = dict(self.model.named_parameters()) | dict(self.model.named_buffers())
        theirs = dict(fresh.named_parameters()) | dict(fresh.named_buffers())
        assert mine.keys() == theirs.keys()
        bad = [k for k in mine if not torch.equal(mine[k].detach().cpu(), theirs[k].detach())]
        assert not bad, f"reused scorer differs from a fresh load in {bad[:5]}"
        assert self.model.cfg.serve_domain == "", "the read conditions every spectrum as its own domain"
        self.model.eval()
        return info

    def score(self, path: Path, ema: bool, out: Path, scopes: tuple[str, ...] | None = None) -> dict:
        """Score the rows of `scopes` (None: every scope; other rows null); write `out` (.parquet) and its .json,
        atomically. Skipped if `out` exists."""
        import time

        import casmi.inverse.score as score

        provenance = {"checkpoint_sha256": sha256(path), "scopes_sha256": self.scopes_sha, "ema": ema,
                      "scopes": list(scopes) if scopes else None}
        if out.exists():
            info = json.loads(out.with_suffix(".json").read_text())
            assert {k: info.get(k) for k in provenance} == provenance, f"{out} was scored from other inputs: {info}"
            return info | {"skipped": True}
        t0 = time.time()
        info = self.load(path, ema) | provenance
        frames = []
        for name, rows in self.rows.group_by("scope", maintain_order=True):
            if scopes is not None and name[0] not in scopes:
                frames.append(pl.DataFrame({"joint_mean_own": pl.Series([None] * rows.height, dtype=pl.Float32)}))
                continue
            # a model without domain conditioning (condition "physics") reads every spectrum as itself: one
            # encoding, labelled own, and no qtof column (score_joint's domains path needs a domain to redirect)
            redirect = self.model.spec.redirectable
            domains = (("", "qtof") if name[0] in NP else ("",)) if redirect else None
            queries = self.queries.filter(pl.col("qid").is_in(rows["qid"].unique().implode()))
            s = score.score_joint(self.model, self.cfg, rows, queries, self.store, self.device, self.workers,
                                  domains=domains)
            if not redirect:
                s = s.rename({c: f"{c}_own" for c in CHANNELS})
            assert s.select("qid", "ik14").equals(rows.select("qid", "ik14"))
            frames.append(s.select(pl.col(f"^({'|'.join(CHANNELS)})_(own|qtof)$")))
        frame = self.rows.select("qid", "ik14").hstack(pl.concat(frames, how="diagonal_relaxed"))
        assert frame.height == self.rows.height
        tmp = out.with_suffix(".tmp")
        frame.write_parquet(tmp)
        info |= {"scopes": scopes, "rows": frame.height, "seconds": round(time.time() - t0, 1)}
        out.with_suffix(".json").write_text(json.dumps(info))
        tmp.replace(out)
        self.torch.cuda.empty_cache()
        return info


# ---------------------------------------------------------------- read (CPU)

def sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def labels(scopes: Path = SCOPES) -> pl.DataFrame:
    return pl.read_parquet(scopes, columns=["scope", "qid", "ik14", "is_true", "mkey", "cls", "fold", "cluster"])


def per_query(lab: pl.DataFrame, scores: pl.DataFrame) -> pl.DataFrame:
    """RR per (scope, query, column): scope rows are contiguous by query in scope order. `scores` carries qid and
    ik14 of the rows it was scored on, which must be `lab`'s."""
    out = []
    if "ik14" in scores.columns:
        assert scores.height == lab.height and (scores["qid"] == lab["qid"]).all(), "scores not aligned to the scopes"
        assert "ik14" not in lab.columns or (scores["ik14"] == lab["ik14"]).all(), "scores not aligned to the scopes"
        scores = scores.drop("qid", "ik14")
    frame = lab.hstack(scores)
    cols = [c for c in scores.columns if frame[c].null_count() < frame.height]
    for (scope,), f in frame.group_by("scope", maintain_order=True):
        q = f["qid"].to_numpy()
        starts = np.r_[0, 1 + np.flatnonzero(q[1:] != q[:-1])]
        assert len(starts) == f["qid"].n_unique(), f"{scope}: rows not contiguous by query"
        keys = f["mkey"].to_numpy()
        res = {"scope": [scope] * len(starts), "qid": q[starts]}
        for c in cols:
            if f[c].null_count() == f.height:
                continue
            assert f[c].null_count() == 0, (scope, c)
            res[c] = np.nan_to_num(grouped_rr(starts, f["is_true"].to_numpy(), f[c].to_numpy(), keys), nan=0.0)
        out.append(pl.DataFrame(res))
    meta = lab.group_by("scope", "qid").agg(pl.col("cls", "fold", "cluster").first())
    return pl.concat(out, how="diagonal_relaxed").join(meta, on=["scope", "qid"], validate="1:1",
                                                             maintain_order="left")


def boot(d: np.ndarray, cl: np.ndarray, rng, q: tuple[float, float] = (.05, .95)) -> list[float]:
    labels_, g = np.unique(cl, return_inverse=True)
    s, c = np.bincount(g, d, len(labels_)), np.bincount(g, minlength=len(labels_))
    pick = rng.integers(len(labels_), size=(BOOT, len(labels_)))
    return [round(float(v), 4) for v in np.quantile(s[pick].sum(1) / c[pick].sum(1), q)]


def delta(a: pl.DataFrame, b: pl.DataFrame, col: str, rng, col_b: str | None = None, ci95: bool = False) -> dict:
    """Paired mean of a[col] - b[col_b or col] over their common (scope, qid), 90% interval (and 95% if asked) over
    clusters (np) or queries."""
    j = a.select("scope", "qid", "cluster", pl.col(col).alias("a")).join(
        b.select("scope", "qid", pl.col(col_b or col).alias("b")), on=["scope", "qid"], validate="1:1")
    if j.is_empty():
        return {"n": 0}
    d = (j["a"] - j["b"]).to_numpy()
    cl = np.where(j["cluster"].is_null().to_numpy(), -1 - j["qid"].to_numpy().astype(np.int64),
                  j["cluster"].fill_null(0).to_numpy())
    return {"n": len(d), "a": round(float(j["a"].mean()), 4), "b": round(float(j["b"].mean()), 4),
            "mean": round(float(d.mean()), 4), "ci90": boot(d, cl, rng)} | ({"ci95": boot(d, cl, rng, (.025, .975))} if ci95 else {})


def fold_of(arm: str) -> int | None:
    base = arm.removesuffix("-raw")
    return None if base in ("control", "f844") else int(base.removeprefix("r1-")[1:])


def cells(rr: dict[str, pl.DataFrame], arm: str, base: str, rng, held: bool | None) -> dict:
    """arm - base on each read; `held` True: the arm's held fold, False: its released folds, None: all queries."""
    a, b = rr[arm], rr[base]
    k = fold_of(arm)
    if held is not None and k is not None:
        keep = (pl.col("fold") == k) if held else (pl.col("fold") != k)
        a = a.filter(pl.col("scope").is_in(NP) & keep)
    out = {}
    reads = [("np113", "joint_mean_own"), ("np113", "joint_mean_qtof"), ("np113", "inv_mean_own"),
             ("np113", "xe_mean_own"), ("np250", "joint_mean_own"), ("np250", "joint_mean_qtof")]
    for scope, col in reads:
        f = a.filter(pl.col("scope") == scope)
        out[f"{scope}:{col}"] = delta(f, b, col, rng)
        if scope == "np250":
            for c in ("C1", "C2", "C3"):
                out[f"{scope}:{c}:{col}"] = delta(f.filter(pl.col("cls") == c), b, col, rng)
    if held is not False:
        for scope in ("e180", "pubc2"):
            out[f"{scope}:joint_mean_own"] = delta(rr[arm].filter(pl.col("scope") == scope), b, "joint_mean_own", rng)
    return out


def stitched(rr: dict[str, pl.DataFrame], arms: list[str], base: str, rng) -> dict:
    """The held fold of each arm, concatenated (each np query once, from the arm that held it)."""
    a = pl.concat([rr[x].filter(pl.col("scope").is_in(NP) & (pl.col("fold") == fold_of(x))) for x in arms])
    e = pl.concat([rr[x].filter(~pl.col("scope").is_in(NP)) for x in arms])  # forgetting: every arm, every query
    out = {f"{s}:{c}": delta(a.filter(pl.col("scope") == s), rr[base], c, rng)
           for s, c in (("np113", "joint_mean_own"), ("np113", "joint_mean_qtof"), ("np250", "joint_mean_own"),
                        ("np250", "joint_mean_qtof"))}
    out |= {f"np250:{c}:joint_mean_own": delta(a.filter((pl.col("scope") == "np250") & (pl.col("cls") == c)),
                                                rr[base], "joint_mean_own", rng) for c in ("C1", "C2", "C3")}
    base_e = pl.concat([rr[base].filter(~pl.col("scope").is_in(NP))] * len(arms))
    for s in ("e180", "pubc2"):
        ea, eb = e.filter(pl.col("scope") == s), base_e.filter(pl.col("scope") == s)
        d = (ea["joint_mean_own"] - eb["joint_mean_own"]).to_numpy()
        assert (ea["qid"] == eb["qid"]).all()
        out[f"{s}:joint_mean_own"] = {"n": len(d), "arms": len(arms), "mean": round(float(d.mean()), 4)}
    return out


def read(out: Path, order: list[str]) -> dict:
    rng = np.random.default_rng(20261122)
    lab = labels()
    rr = {}
    for name in ("f844", *order, *(f"{x}-raw" for x in order)):
        p = out / f"{name}.parquet"
        if p.exists():
            rr[name] = per_query(lab, pl.read_parquet(p))
    report = {"arms": sorted(rr), "means": {}, "vs_control": {}, "vs_f844": {}, "in_sample_vs_control": {},
              "stitched": {}}
    for name, f in rr.items():
        report["means"][name] = {f"{s}:{c}": round(float(f.filter(pl.col("scope") == s)[c].mean()), 4)
                                 for s in ("np113", "np250", "e180", "pubc2") for c in ("joint_mean_own", "joint_mean_qtof")
                                 if c in f.columns and f.filter(pl.col("scope") == s)[c].null_count() == 0
                                 and not f.filter(pl.col("scope") == s).is_empty()}
    report["raw_minus_ema"] = {}
    for name in rr:
        if name.endswith("-raw"):
            ema = rr[name.removesuffix("-raw")]
            report["raw_minus_ema"][name] = {
                f"np113:{c}": delta(rr[name].filter(pl.col("scope") == "np113"), ema, c, rng)
                for c in ("joint_mean_own", "joint_mean_qtof")}
            continue
        if name == "f844":
            continue
        report["vs_f844"][name] = cells(rr, name, "f844", rng, True)
        if "control" in rr and name != "control":
            report["vs_control"][name] = cells(rr, name, "control", rng, True)
            if fold_of(name) is not None:
                report["in_sample_vs_control"][name] = cells(rr, name, "control", rng, False)
    for kind, pred in (("r8", lambda x: x.startswith("f")), ("r1", lambda x: x.startswith("r1-"))):
        arms = [x for x in order if x in rr and pred(x)]
        if arms:
            report["stitched"][kind] = {"arms": arms, **{f"vs_{b}": stitched(rr, arms, b, rng)
                                                         for b in ("control", "f844") if b in rr}}
    pairs = [k for k in range(5) if f"f{k}" in rr and f"r1-f{k}" in rr]
    if pairs:
        a = pl.concat([rr[f"f{k}"].filter(pl.col("scope").is_in(NP) & (pl.col("fold") == k)) for k in pairs])
        b = pl.concat([rr[f"r1-f{k}"].filter(pl.col("scope").is_in(NP) & (pl.col("fold") == k)) for k in pairs])
        report["stitched"]["r8_minus_r1"] = {"folds": pairs, **{f"{s}:{c}": delta(a.filter(pl.col("scope") == s), b, c, rng)
                                             for s, c in (("np113", "joint_mean_own"), ("np250", "joint_mean_own"))}}
    return report


# ---------------------------------------------------------------- autocull (registered in the S2-ft record)

def cull(report: dict, order: list[str], done: list[str]) -> tuple[list[str], str | None]:
    """The arms still to run after `done`, and why any were dropped."""
    left = [x for x in order if x not in done]
    key = ":".join(PRIMARY)
    if done == ["control"] or (done and done[-1] == "control"):
        c = report["vs_f844"]["control"]
        if c[key]["mean"] < -0.03 or c["e180:joint_mean_own"]["mean"] < -0.03:
            return [], f"control - f844f216 np113 {c[key]['mean']:+.3f}, e180 {c['e180:joint_mean_own']['mean']:+.3f}: the recipe still damages"
    r8 = report["stitched"].get("r8")
    if r8 and "vs_control" in r8 and len(r8["arms"]) >= 2:
        e = r8["vs_control"]["e180:joint_mean_own"]["mean"]
        if e < -0.05:
            return [], f"r8 arms forget e180 ({e:+.3f} against control over {len(r8['arms'])} arms)"
    if r8 and "vs_control" in r8 and len(r8["arms"]) == 3 and r8["vs_control"][key]["ci90"][1] < 0.02:
        return [], f"r8 held np113 over {r8['arms']}: {r8['vs_control'][key]}, upper bound under +.02"
    if r8 and "vs_f844" in r8 and len(r8["arms"]) == 5 and not any(x.startswith("f") for x in left) \
            and r8["vs_f844"][key]["mean"] < 0.02:
            return [x for x in left if not x.startswith("r1-")], \
                f"r8 - f844f216 np113 {r8['vs_f844'][key]['mean']:+.3f} < +.02: no dose question, r1 arms skipped"
    return left, None


if __name__ == "__main__":
    out = Path(sys.argv[1])
    order = json.loads((out / "order.json").read_text())
    print(json.dumps(read(out, order), indent=1))
