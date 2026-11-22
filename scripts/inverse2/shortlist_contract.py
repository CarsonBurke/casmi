"""Release-train contract for f844f216 on S2o-nbL's shortlist, and its standalone strict read.

Inputs: the three token reads of the shortlist packs (`submit_domain.sh {own,qtof,unknown}`), each three parts under
data/tmp/inverse2_20261121/shortlist/read/<token>/score-000<i>.
Contract (new-lines.md, "Release train"): one parquet, qid u32, ik14 unique per query, in the shortlist's row order
(cands_omni-kin2, 1,371,319 rows), numeric columns `<token>_<channel>`. The `own_*` columns are f844f216 as served
(each spectrum's own domain) and stand in for S2o-nbL's six raw inverse columns (inv_v3_frag's inv/xe/joint
mean/max, same names). `qtof_*` and `unknown_*` are extra channel sets. Strict: f844f216 trains under bench's
whole-source v2 guards with strict HELD_EXCLUDE, so no dev query's truth was in training.
Standalone read: the ranker lab's own per-population read (scripts/ranker/lab.py `read`: best-of-spellings raw and
+2q, one-representative +2q, family bootstrap), with the joint_mean of each token against the incumbent's inv_v3
joint_mean and against f844f216's own.

usage: shortlist_contract.py write | read
Run `read` with the ranker worktree's lab importable (it is imported by path).
"""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

CASMI = Path("/home/marvin/Documents/repositories/casmi")
DATA = CASMI / "data"
SCRATCH = DATA / "tmp/inverse2_20261121/shortlist"
READS = SCRATCH / "read"
OUT = SCRATCH / "f844f216-tokens.parquet"
SHORTLIST = DATA / "tmp/omnifull_20261120/readout/cands_omni-kin2.parquet"
CHECKPOINT = "f844f2160d36e4cc173657d0b91c8ef2cb0b9ab5ea1396aa8b62d5d6a545ce2d"
TOKENS = {"own": None, "qtof": "qtof", "unknown": "unknown"}
CHANNELS = ("inv_mean", "inv_max", "xe_mean", "xe_max", "joint_mean", "joint_max")
ROWS = 1_371_319


def token_scores(token: str, domain: str | None) -> pl.DataFrame:
    frames = []
    for part in sorted((READS / token).glob("score-000*")):
        spec = json.loads((part / "manifest.json").read_text())
        assert spec["checkpoint"]["sha256"] == CHECKPOINT, part
        assert spec.get("domain") == domain, (part, spec.get("domain"))
        frames.append(pl.read_parquet(part / "inverse.parquet", columns=["qid", "ik14", *CHANNELS]))
    assert len(frames) == 3, token
    return pl.concat(frames)


def write() -> None:
    rows = pl.read_parquet(SHORTLIST, columns=["qid", "ik14"])
    assert rows.height == ROWS and not rows.select(pl.struct("qid", "ik14").is_duplicated().any()).item()
    out = rows
    for token, domain in TOKENS.items():
        s = token_scores(token, domain)
        assert s.height == ROWS, (token, s.height)
        s = s.rename({c: f"{token}_{c}" for c in CHANNELS})
        out = out.join(s, on=["qid", "ik14"], how="left", maintain_order="left", validate="1:1")
    cols = [c for c in out.columns if c not in ("qid", "ik14")]
    nulls = out.select(pl.sum_horizontal(pl.col(cols).is_null() | pl.col(cols).is_nan()).sum()).item()
    assert nulls == 0, f"{nulls} missing scores"
    out.with_columns(pl.col("qid").cast(pl.UInt32)).write_parquet(OUT)
    print(json.dumps({"path": str(OUT), "rows": out.height, "columns": cols}))


def read() -> None:
    sys.argv = sys.argv[:1]
    sys.path.insert(0, str(CASMI / ".worktrees/ranker/scripts/ranker"))
    import lab

    contract = pl.read_parquet(OUT)
    incumbent = pl.read_parquet(lab.R.assemble(lab.NET), columns=["qid", "ik14", "joint_mean"])
    assert contract.select("qid", "ik14").equals(incumbent.select("qid", "ik14"))
    columns = {"inv_v3": incumbent["joint_mean"]} | {t: contract[f"{t}_joint_mean"] for t in TOKENS}
    _scores_of = lab.scores_of
    lab.scores_of = lambda spec: (columns[spec].cast(pl.Float64).to_numpy() if spec in columns else _scores_of(spec))
    why = "inverse2: f844f216 token channels standalone on the shortlist (release-train standalone read)"
    result = {scope: {ref: lab.read([t for t in columns if t != ref], ref, scope=scope, e180=why)
                      for ref in ("inv_v3", "own")} for scope in ("all", "known")}
    (SCRATCH / "standalone.json").write_text(json.dumps(result, indent=1))
    for scope, by_ref in result.items():
        for ref, res in by_ref.items():
            print(f"== scope {scope}, ref {ref}")
            for unit, row in res["units"].items():
                rr = " ".join(f"{k} {v:.3f}" for k, v in row["rr"].items() if k.endswith("+2q") or "+" not in k)
                deltas = row.get(f"vs {ref}", {})
                d = " ".join(f"{k}-{ref} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for k, v in deltas.items())
                print(f"  {unit:14s} n {row['n']:4d} | {rr} | {d}")


if __name__ == "__main__":
    {"write": write, "read": read}[sys.argv[1]]()
