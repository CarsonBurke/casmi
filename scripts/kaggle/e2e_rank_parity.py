"""Does a local e2e of the release rank as dev does? (CPU only.) The lead's first condition for the e-m1:mk@300 submit.

The e2e's stage-2 rows (`e2e_dump/casmi_e2e_dump.py`: the S2o overlay's shortlist, as the kernel built it, beside
the scores its boosters returned) are rescored by the dev path. That is the code omni-full's `score_served` came
from (`casmi.rank.predict` of main's tree: omni-full's src/casmi/pipeline/rank.py is byte-identical to it) with the managed
r300 boosters, in a child process on that tree alone. Pass:
  - the scores are bit-equal, with nulls in the same rows;
  - every query's ranks are identical (descending score, ties by ik14, as `top_answers` orders them);
  - the W1 ranking the e2e wrote before the writer stage (`tree/writer/work/ranked.parquet`) orders each query's
    shortlist rows exactly as the dumped scores do, which ties the dump to the run's output.

usage: e2e_rank_parity.py E2E_DIR   (writes E2E_DIR/rank_parity.json; exits 1 unless every check passes)
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

M = Path("/home/marvin/Documents/repositories/casmi")
DEV = M / "src"  # main's tree: its casmi/rank.py is omni-full's
CHILD = """
import sys, numpy as np, polars as pl
import casmi.rank as rank
assert rank.__file__.startswith(sys.argv[3]), rank.__file__
t = pl.read_parquet(sys.argv[1])
np.save(sys.argv[2], np.asarray(rank.predict(sys.argv[4], t), dtype=np.float64))
print(rank.__file__)
"""


def ranks(qid: pl.Series, ik14: pl.Series, score: np.ndarray) -> np.ndarray:
    """Each row's 1-based rank within its query: descending score (nulls last), ties by ik14."""
    t = pl.DataFrame({"qid": qid, "ik14": ik14, "s": score}).with_row_index("i").with_columns(
        pl.col("s").fill_nan(None))
    order = t.sort("qid", "s", "ik14", descending=[False, True, False], nulls_last=True)
    order = order.with_columns(r=pl.int_range(1, pl.len() + 1).over("qid"))
    return order.sort("i")["r"].to_numpy()


def boosters(e2e: Path) -> Path:
    """The managed fit the mounted overlay's stage 2 was staged from (its header's `stage2_omni.boosters`)."""
    headers = [json.loads(h.read_text()) for h in (e2e / "input").glob("*/casmi-overlay.json")]
    assert len(headers) == 1, f"{len(headers)} overlays mounted under {e2e / 'input'}"
    return M / headers[0]["stage2_omni"]["boosters"]


def main() -> None:
    e2e = Path(sys.argv[1]).resolve()
    fit = boosters(e2e)
    dumps = sorted((e2e / "stage2").glob("*.parquet"))
    if not dumps:
        raise SystemExit(f"no stage-2 dump under {e2e / 'stage2'}: was casmi_e2e_dump installed for the run?")
    report: dict = {"e2e": str(e2e), "boosters": str(fit), "dev_tree": str(DEV), "dumps": {}}
    ok = True
    for dump in dumps:
        table = pl.read_parquet(dump)
        served = table["stage2_score"].to_numpy().astype(np.float64)
        with tempfile.TemporaryDirectory(dir=e2e) as tmp:
            out = Path(tmp) / "dev.npy"
            child = subprocess.run([str(M / ".venv/bin/python"), "-c", CHILD, str(dump), str(out), str(DEV),
                                    str(fit)], capture_output=True, text=True,
                                   env={"PYTHONPATH": str(DEV), "PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "2",
                                        "PYTHONDONTWRITEBYTECODE": "1"})
            if child.returncode:
                raise SystemExit(f"dev stage-2 rescore failed for {dump.name}:\n{child.stderr}")
            dev = np.load(out)
        nan_s, nan_d = np.isnan(served), np.isnan(dev)
        both = ~(nan_s | nan_d)
        r_s = ranks(table["qid"], table["ik14"], served)
        r_d = ranks(table["qid"], table["ik14"], dev)
        moved = table.select("qid").with_columns(m=pl.Series(r_s != r_d)).group_by("qid").agg(pl.col("m").any())
        rec = {"rows": table.height, "queries": table["qid"].n_unique(), "dev_rank": child.stdout.strip(),
               "nulls_same": bool((nan_s == nan_d).all()), "nulls": int(nan_s.sum()),
               "max_abs": float(np.abs(served[both] - dev[both]).max()) if both.any() else 0.0,
               "bit_equal": bool(np.array_equal(served[both].view(np.uint64), dev[both].view(np.uint64))),
               "rows_rank_differs": int((r_s != r_d).sum()), "queries_rank_differs": int(moved["m"].sum())}
        rec["pass"] = rec["nulls_same"] and rec["bit_equal"] and rec["rows_rank_differs"] == 0
        report["dumps"][dump.name] = rec
        ok &= rec["pass"]

    # The run's own W1 ranking (before the writer stage) orders the shortlist rows as the dumped scores do.
    ranked_path = e2e / "tree/writer/work/ranked.parquet"
    if len(dumps) == 1 and ranked_path.is_file():
        table = pl.read_parquet(dumps[0], columns=["qid", "ik14", "stage2_score"])
        ranked = pl.read_parquet(ranked_path, columns=["qid", "ik14", "score"])
        j = table.join(ranked.with_columns(pl.col("qid").cast(table.schema["qid"])), on=["qid", "ik14"],
                       how="left", validate="1:1")
        r_dump = ranks(j["qid"], j["ik14"], j["stage2_score"].to_numpy().astype(np.float64))
        r_run = ranks(j["qid"], j["ik14"], j["score"].to_numpy().astype(np.float64))
        tie = {"ranked": str(ranked_path), "matched": int(j["score"].is_not_null().sum()), "rows": j.height,
               "rows_order_differs": int((r_dump != r_run).sum())}
        tie["pass"] = tie["matched"] == tie["rows"] and tie["rows_order_differs"] == 0
    else:
        tie = {"pass": False, "why": f"{len(dumps)} dumps; ranked.parquet present: {ranked_path.is_file()}"}
    report["run_ranking"] = tie
    ok &= tie["pass"]
    report["pass"] = ok
    (e2e / "rank_parity.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
