"""S2-ft negative masks: f844f216's negative-identity manifest with every row whose metric key is a shortlist
candidate of one of the 250 np-example queries (S2o-nbL's shortlist; metric keys from the project key store, plus
the rows' ik14 to be conservative), and the 250 truths' own keys, added to each table's training and selection masks. Splits and tables are
f844f216's, so the manifest contains its initialiser's (casmi.holdout.initialised_binding).
usage: ft_masks.py OUT_DIR"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.eval.candidates import metric_keys
from casmi.receipt import file_digest

if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    D = Path("/home/marvin/Documents/repositories/casmi/data")
    base_path = D / "tmp/bench_20261120/refit/whole-source-v2/inverse-prepared/negative-identity.json"
    assert file_digest(base_path)["sha256"].startswith("262119f6"), "not f844f216's manifest"
    base = json.loads(base_path.read_text())
    folds = pl.read_parquet(D / "e2s/npft/v1/folds.parquet", columns=["key", "fold"])
    q = pl.read_parquet(D / "splits/queries.parquet", columns=["key"]).with_row_index("qid")
    qids = q.join(folds, on="key")["qid"].cast(pl.UInt32)
    roster = pl.read_parquet(D / "tmp/inverse2_20261121/shortlist/roster.parquet").filter(pl.col("qid").is_in(qids.implode()))
    assert roster["qid"].n_unique() == 250, roster["qid"].n_unique()
    mk = metric_keys(roster["smiles"].to_list(), 4)
    # the 250 truths' own keys too (npchem's folds and hold, both keys): a truth whose shortlist SMILES keys otherwise
    # would leave its decoy rows unmasked for selection (leak check D found two)
    hold = pl.read_parquet(D / "e2s/npft/v1/hold.parquet", columns=["key", "metric_key"])
    truths = pl.read_parquet(D / "e2s/npft/v1/folds.parquet", columns=["metric_key"])["metric_key"]
    keys = (set(mk["key"].drop_nulls().to_list()) | set(roster["ik14"].to_list()) | set(truths.to_list())
            | set(hold["key"].to_list()) | set(hold["metric_key"].to_list()))
    print(f"{roster.height} shortlist rows of 250 queries; {mk['key'].null_count()} unkeyable; {len(keys)} keys", flush=True)
    key_series = pl.Series(sorted(keys))
    manifest = json.loads(json.dumps(base))
    counts = {}
    for name, source in manifest["sources"].items():
        tkey = pl.read_parquet(D.parent / source["table"]["path"] if not source["table"]["path"].startswith("/")
                               else source["table"]["path"], columns=["key"])["key"]
        assert len(tkey) == source["rows"]
        extra = tkey.is_in(key_series.implode()).to_numpy()
        counts[name] = {"rows": int(extra.sum())}
        for field in ("corrected_exclusion_mask", "selection_exclusion_mask"):
            old = np.load(source[field]["path"])
            new = old | extra
            counts[name][field] = {"before": int(old.sum()), "after": int(new.sum())}
            path = out / f"{name}-{field.split('_')[0]}.npy"
            np.save(path, new)
            source[field] = {"path": str(path), "sha256": file_digest(path)["sha256"]}
    manifest["s2ft_extension"] = {"base": str(base_path), "base_sha256": file_digest(base_path)["sha256"],
                                  "queries": 250, "shortlist_rows": roster.height, "keys": len(keys), "counts": counts}
    (out / "negative-identity.json").write_text(json.dumps(manifest, indent=1))
    pl.DataFrame({"key": key_series}).write_parquet(out / "excluded_keys.parquet")
    print(json.dumps(counts, indent=1), flush=True)
    print(usage.process(), flush=True)
