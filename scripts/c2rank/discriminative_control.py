"""Read the signed continuation holdout against its archived same-formula alternatives."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi import usage
from casmi.aligned.pack import WriterPack
from casmi.cache import cached_values
from casmi.denovo.tokens import Vocab
from casmi.receipt import file_digest

from scripts.c2rank.discriminative import Cohort, ORIGIN, PACK, ROOT, encode, load, read
from scripts.c2rank.discriminative_audit import SPLIT, check, sign_output

REG = Path("data/aligned/hardneg/v1")
ROUND = REG / "rounds/00000000"
CONTROL = ROOT / "control64"


def token_rows(names, vocab):
    rows = []
    for name in names:
        try:
            seq = vocab.encode(name)
        except AssertionError:
            seq = None
        rows.append((None if seq is None else seq.astype(np.uint8).tobytes(),))
    return rows


def prepare():
    bags = sign_output(SPLIT / "controls", "control64").with_row_index("bag")
    registry = json.loads((ROUND / "manifest.json").read_text())
    sig = check(ROUND / "negatives.parquet", registry["files"]["negatives.parquet"])
    protected = set(sign_output(SPLIT, "protected_keys")["key"])
    pairs = (pl.scan_parquet(ROUND / "negatives.parquet")
             .filter(pl.col("source").is_in(["formula_isomer", "own_write"]),
                     ~pl.col("metric_key").is_in(sorted(protected)))
             .join(bags.lazy().select("bag", "bag_id", "formula", "truth_key"), on="bag_id", validate="m:1")
             .filter(pl.col("candidate_formula") == pl.col("formula"), pl.col("metric_key") != pl.col("truth_key"))
             .select("bag", "bag_id", "metric_key", "smiles", "rank", origin="source").collect())
    truth = bags.select("bag", "bag_id", metric_key="truth_key", smiles="truth_smiles",
                        rank=pl.lit(0, dtype=pairs.schema["rank"]), origin=pl.lit("truth"))
    raw = pl.concat([truth, pairs])
    vocab_path = ROOT / "fit_v1/vocab.json"
    vocab = Vocab(tuple(json.loads(vocab_path.read_text())["tokens"]))
    vocabulary_hash = hashlib.sha256(json.dumps(vocab.tokens, separators=(",", ":")).encode()).hexdigest()
    cache = REG / "spellings" / f"literal-v1-{vocabulary_hash}"
    spell = cached_values(cache, raw["smiles"].unique().to_list(), partial(token_rows, vocab=vocab),
                          {"tokens": pl.Binary}, workers=1)
    spell = spell.filter(pl.col("tokens").is_not_null() & (pl.col("tokens").bin.size() <= 162))
    raw = (raw.join(spell.select("smiles"), on="smiles", how="semi")
           .sort("bag", pl.col("origin") != "truth", "rank", "origin", "metric_key", "smiles")
           .unique(["bag", "metric_key"], keep="first", maintain_order=True))
    truth = raw.filter(pl.col("origin") == "truth")
    rivals = (raw.filter(pl.col("origin") != "truth").group_by("bag", "origin", maintain_order=True)
              .head(16))
    rows = pl.concat([truth, rivals.select(truth.columns)]).sort("bag", pl.col("origin") != "truth", "rank", "origin", "metric_key")
    if len(truth) != 64 or rivals["bag"].n_unique() != 64:
        raise ValueError("Control cohort needs a scoreable truth and rival in every signed bag")
    spell = spell.join(rows.select("smiles").unique(), on="smiles", how="semi").with_row_index("spelling")
    rows = rows.join(spell.select("smiles", "spelling"), on="smiles", validate="m:1", maintain_order="left")
    tokens = [np.frombuffer(x, np.uint8) for x in spell["tokens"]]
    for name, seq in zip(spell["smiles"], tokens, strict=True):
        assert seq[0] == vocab.bos and seq[-1] == vocab.eos and vocab.decode(seq) == name
    CONTROL.mkdir(exist_ok=False)
    bags.write_parquet(CONTROL / "bags.parquet")
    rows.write_parquet(CONTROL / "pairs.parquet")
    np.save(CONTROL / "sp_tok.npy", np.concatenate(tokens))
    np.save(CONTROL / "sp_off.npy", np.r_[0, np.cumsum([len(seq) for seq in tokens])])
    return {"inputs": {str(ROUND / "negatives.parquet"): sig,
                       str(SPLIT / "controls/control64.parquet"): file_digest(SPLIT / "controls/control64.parquet")},
            "files": {p.name: file_digest(p) for p in CONTROL.iterdir()}, "pairs": len(rows),
            "counts": rows.group_by("origin").agg(pl.len(), bags=pl.col("bag").n_unique()).to_dicts()}


def score():
    binding = json.loads((CONTROL / "binding.json").read_text())
    for name, sig in binding["files"].items():
        check(CONTROL / name, sig)
    device = torch.device("cuda")
    pack = WriterPack(PACK)
    cohort = Cohort(CONTROL, pack)
    scores = []
    with torch.inference_mode():
        for arm in ("origin", "mle", "listwise"):
            model, vocab = load(device, ORIGIN if arm == "origin" else ROOT / f"{arm}.pt")
            assert vocab == pack.vocab.tokens
            for start in range(0, len(cohort.bags), 16):
                ids = np.arange(start, start + 16)
                formula, evidence = cohort.batch(ids, model, device)
                groups, owner, candidate, _, _ = cohort.paths(ids, model, device, rivals=True)
                q = -read(model, groups, formula, *encode(model, formula, evidence))[:, 0]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    f, mask = model.encode_formula(formula)
                q0 = -read(model, groups, formula, f, mask)[:, 0]
                at = cohort.edges[ids[owner.cpu().numpy()]] + candidate.cpu().numpy()
                assert q.isfinite().all().item() and q0.isfinite().all().item()
                scores.append(cohort.pairs[at].with_columns(
                    arm=pl.lit(arm), conditional=pl.Series(q.cpu().numpy()), prior=pl.Series(q0.cpu().numpy())))
            del model
    table = pl.concat(scores)
    table.write_parquet(CONTROL / "scores.parquet")
    truth = table.filter(pl.col("origin") == "truth").select(
        "bag", "arm", truth_conditional="conditional", truth_prior="prior")
    margins = (table.filter(pl.col("origin") != "truth").join(truth, on=["bag", "arm"], validate="m:1")
               .with_columns(q_margin=pl.col("conditional") - pl.col("truth_conditional"),
                             q0_margin=pl.col("prior") - pl.col("truth_prior"))
               .group_by("bag", "arm", "origin").agg(pl.col("q_margin", "q0_margin").mean())
               .group_by("arm", "origin").agg(pl.len().alias("bags"),
                                              pl.col("q_margin", "q0_margin").mean())
               .sort("arm", "origin"))
    margins.write_csv(CONTROL / "margins.tsv", separator="\t")
    return {"device_peak_bytes": torch.cuda.max_memory_allocated(), "margins": margins.to_dicts()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("prepare", "score"))
    stage = ap.parse_args().stage
    with usage.Scope() as scope:
        result = prepare() if stage == "prepare" else score()
    result["usage"] = scope.report()
    with (CONTROL / ("binding.json" if stage == "prepare" else "read.json")).open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("inputs", "files")}))
