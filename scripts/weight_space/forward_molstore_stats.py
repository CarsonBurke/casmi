"""Fragment-enumeration statistics of the frozen development candidates (CPU, light).

Joins data/tmp/fcp/dev_candidates.parquet to the dev MolStore (data/molstore/fcp_dev) by SMILES and reports
status (0 ok / 1 truncated to 2 cuts after the 8192 cap / 2 unusable), fragment and formula counts, truth vs
same-query decoys. Output data/tmp/weight_space_20261108/forward/molstore_stats.json and a per-candidate parquet.
"""
from pathlib import Path
import json
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/tmp/weight_space_20261108/forward"
S = ROOT / "data/molstore/fcp_dev"
smi = pl.read_parquet(S / "smiles.parquet")
status = np.load(S / "status.npy")
frag_off = np.load(S / "frag_off.npy")
form_off = np.load(S / "formula_off.npy")
atom_off = np.load(S / "atom_off.npy")
st = smi.with_row_index("m").with_columns(status=pl.Series(status), n_frag=pl.Series(np.diff(frag_off)),
                                          n_form=pl.Series(np.diff(form_off)), n_atoms=pl.Series(np.diff(atom_off)))
c = pl.read_parquet(ROOT / "data/tmp/fcp/dev_candidates.parquet").with_row_index("cand")
q = pl.read_parquet(ROOT / "data/tmp/fcp/dev_queries.parquet").select("qid", "cell", pl.col("metric_key").alias("tkey"))
col = [x for x in smi.columns if x != "m"][0]
j = c.join(st.rename({col: "smiles"}), on="smiles", how="left").join(q, on="qid").with_columns(
    is_true=pl.col("metric_key") == pl.col("tkey"))
j.select("cand", "qid", "cell", "is_true", "status", "n_frag", "n_form", "n_atoms").write_parquet(OUT / "dev_candidate_frag_stats.parquet")
res = {"n": j.height, "unmatched": int(j["m"].null_count()),
       "status_counts_all": j.group_by("status").len().sort("status").to_dicts(),
       "status_counts_truth": j.filter(pl.col("is_true")).group_by("status").len().sort("status").to_dicts(),
       "frag_cap_hits(n_frag==8192 or status1)": int(((j["n_frag"] >= 8192) | (j["status"] == 1)).sum()),
       "by_truth": j.group_by("is_true").agg(pl.col("n_frag").median().alias("n_frag_med"), pl.col("n_form").median().alias("n_form_med"),
                                             pl.col("n_atoms").median().alias("atoms_med"), (pl.col("status") == 1).mean().alias("trunc_share")).to_dicts()}
# within-query: truth's fragment count percentile among its candidates
pct = j.with_columns(r=pl.col("n_frag").rank().over("qid") / pl.len().over("qid"),
                     rf=pl.col("n_form").rank().over("qid") / pl.len().over("qid")).filter(pl.col("is_true"))
res["truth_within_query_percentile_n_frag"] = {"median": float(pct["r"].median()), "mean": float(pct["r"].mean())}
res["truth_within_query_percentile_n_formulas"] = {"median": float(pct["rf"].median()), "mean": float(pct["rf"].mean())}
res["queries_with_truncated_candidates"] = int(j.filter(pl.col("status") == 1)["qid"].n_unique())
(OUT / "molstore_stats.json").write_text(json.dumps(res, indent=1, default=str))
print(json.dumps(res, indent=1, default=str))
