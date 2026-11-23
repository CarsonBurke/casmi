"""S1-P as a checkpoint v7's frozen inverse tree loads with no code change, and the check that it scores as S1-P.

A physics-conditioned spectrum encoder conditions on cond(physics) + adduct. v7's domain-conditioned encoder
adds domain(domain_id) + lib(lib). With both embedding tables zero, the two are the same function. The shim takes
S1-P's state and adds zero `spec.domain.weight` / `spec.lib.weight` (v7's DOMAINS x d, LIBS x d) and v7's buffers
(`lib_seen` all True, `unseen_lib` "unknown"). It drops the six config fields v7's InverseConfig lacks; each is at
the value that makes it a no-op: condition "physics" becomes v7's domain mode over zero tables, prior_hidden is
unused at source_prior 0, and domain_dropout 0, serve_domain "" and fragment_alternatives 0 are off. lib_dropout is
set to 0 (training only).
A domain token (INVERSE_DOMAIN) then reads a zero row, so the token probe cannot change S1-P's scores.

  kaggle_shim.py build OUT_PT                 (CPU)
  kaggle_shim.py check OUT_PT OUT_DIR [N]     (GPU: score N roster queries with S1-P in this tree and with the shim in
                                               v7's tree, each in its own process, and compare)"""
import json
import os
import subprocess
import sys
from pathlib import Path

CASMI = Path("/home/marvin/Documents/repositories/casmi")
S1P = CASMI / "runs/inverse/inverse2-s1-p/best.pt"
V7 = CASMI / "data/kaggle/casmi-overlay-s2o-nbl-mk-em1/src"
HERE = CASMI / ".worktrees/inverse-s2/src"
ROSTER = CASMI / "data/tmp/inverse2_20261121/shortlist/roster.parquet"
DROP = ("condition", "domain_dropout", "fragment_alternatives", "serve_domain", "prior_hidden", "source_prior")
NOOP = {"condition": "physics", "domain_dropout": 0.0, "fragment_alternatives": 0, "serve_domain": "", "source_prior": 0}

SCORE = r"""
import sys, polars as pl, torch
from casmi.inverse.score import load_inverse, score_joint
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore
import casmi
ckpt, roster, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
r = pl.read_parquet(roster)
keep = r["qid"].unique(maintain_order=True)[:n]
r = r.filter(pl.col("qid").is_in(keep.implode()))
q = read_queries("/home/marvin/Documents/repositories/casmi/data/splits/queries.parquet").filter(
    pl.col("qid").is_in(keep.implode())).select("qid", "spectra")
dev = torch.device("cuda")
model, cfg = load_inverse(ckpt, dev, "unknown")
s = score_joint(model, cfg, r, q, SpectrumStore(), dev, 2)
s = s.rename({c: c.removesuffix("_own") for c in s.columns})
s.write_parquet(out)
print(casmi.__file__, s.height, s.columns, flush=True)
"""


def build(out: Path) -> dict:
    import torch
    sys.path.insert(0, str(V7))
    from casmi.inverse import model as v7model  # v7's tree (its DOMAINS, LIBS and LIB_INDEX as its model reads them)
    assert Path(v7model.__file__).is_relative_to(V7), v7model.__file__
    st = torch.load(S1P, map_location="cpu", weights_only=False)
    m = st["config"]["model"]
    for k, v in NOOP.items():
        assert m[k] == v, (k, m[k])
    d = st["model"]["spec.cond.2.weight"].shape[0]
    new = dict(st["model"])
    new["spec.domain.weight"] = torch.zeros(len(v7model.DOMAINS), d)
    new["spec.lib.weight"] = torch.zeros(len(v7model.LIBS), d)
    new["spec.lib_seen"] = torch.ones(len(v7model.LIBS), dtype=torch.bool)
    new["spec.unseen_lib"] = torch.tensor(v7model.LIB_INDEX["unknown"])
    cfg = dict(st["config"])
    cfg["model"] = {k: v for k, v in m.items() if k not in DROP} | {"lib_dropout": 0.0}
    v7cfg = v7model.InverseConfig(**cfg["model"])  # loads in v7's config
    net = v7model.InverseModel(v7cfg)
    net.load_state_dict(new)  # and v7's module, strict
    shim = dict(st) | {"model": new, "config": cfg, "kaggle_shim": {"source": str(S1P), "dropped": list(DROP)}}
    torch.save(shim, out)
    return {"out": str(out), "bytes": out.stat().st_size, "domains": len(v7model.DOMAINS), "libs": len(v7model.LIBS), "d": d}


def check(shim: Path, out: Path, n: int) -> dict:
    import numpy as np
    import polars as pl
    out.mkdir(parents=True, exist_ok=True)
    runs = {"here": (HERE, S1P), "v7": (V7, shim)}
    for name, (src, ckpt) in runs.items():
        env = dict(os.environ, PYTHONPATH=str(src))
        subprocess.run([sys.executable, "-c", SCORE, str(ckpt), str(ROSTER), str(n), str(out / f"{name}.parquet")],
                       env=env, check=True)
    a, b = (pl.read_parquet(out / f"{k}.parquet") for k in runs)
    assert a.select("qid", "ik14").equals(b.select("qid", "ik14"))
    cols = [c for c in a.columns if c not in ("qid", "ik14") and c in b.columns]
    rep = {"rows": a.height, "queries": a["qid"].n_unique(), "columns": cols}
    for c in cols:
        x, y = a[c].to_numpy(), b[c].to_numpy()
        top = (a.with_columns(y=pl.Series(y)).group_by("qid")
               .agg(same=pl.col(c).arg_max() == pl.col("y").arg_max())["same"].mean())
        rep[c] = {"max_abs": float(np.abs(x - y).max()), "bit_equal": float((x == y).mean()), "top1_agree": float(top)}
    (out / "check.json").write_text(json.dumps(rep, indent=1))
    return rep


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "build":
        print(json.dumps(build(Path(sys.argv[2]))))
    else:
        print(json.dumps(check(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 40)))
