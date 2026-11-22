"""Bind exact physical drawing strings to the shared native spelling cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import usage
from casmi.denovo.tokens import Vocab
from casmi.receipt import file_digest

STORE = Path("data/aligned/hardneg/v1")
VOCAB = Path("data/aligned/wpack2/vocab.json")


def drawings_for(roster_path, witness):
    roster = pl.read_parquet(roster_path)
    usage_path = roster_path.with_name("usage.json")
    receipt = json.loads(usage_path.read_text())
    basis = [roster_path, usage_path]
    if witness is None:
        binding = roster_path.parent.parent / "binding.json"
        published = json.loads(binding.read_text())
        if published["internal_role"] not in ("control", "fit"):
            raise ValueError("The literal measured side requires Astra's signed roster")
        if any(file_digest(path) != published["outputs"][f"{path.parent.name}/{path.name}"] for path in basis):
            raise ValueError("Changed canonical control rows")
        if receipt["outputs"]["roster"] != file_digest(roster_path):
            raise ValueError("Control inputs no longer match the published roster")
        basis.append(binding)
    else:
        binding = witness.with_name("binding.json")
        published = json.loads(binding.read_text())
        expected = [digest for path, digest in receipt["inputs"].items() if Path(path).resolve() == binding.resolve()]
        if expected != [file_digest(binding)] or published["drawings"] != file_digest(witness):
            raise ValueError("The synthetic list requires its exact simulator drawing witness")
        physical = pl.read_parquet(witness, columns=["row", "smiles", "metric_key"]).unique()
        roster = roster.join(physical, on="row", how="left", validate="m:1")
        basis.extend((witness, binding))
    rows = roster.select("drawing_id", "row", "smiles", "metric_key").unique().sort("drawing_id")
    if rows["drawing_id"].is_duplicated().any() or rows["smiles"].null_count() or rows["metric_key"].null_count():
        raise ValueError("Each spelling must identify one exact physical drawing")
    return roster, rows, basis


def prepare(roster_path, witness, out):
    from scripts.hardneg.judge import literal_spellings

    roster, drawings, basis = drawings_for(roster_path, witness)
    vocab_bytes = VOCAB.read_bytes()
    vocab = Vocab(tuple(json.loads(vocab_bytes)["tokens"]))
    cached = literal_spellings(STORE, drawings["smiles"], vocab)
    supported = [seq is not None and len(seq) <= 162 for seq in (cached[s] for s in drawings["smiles"])]
    have = drawings.filter(pl.Series(supported))
    lengths = np.asarray([len(cached[s]) for s in have["smiles"]], np.int64)
    if not len(have):
        raise ValueError("No drawing spells in the frozen vocabulary")
    have.select("drawing_id", "smiles", "metric_key", ik14=pl.col("drawing_id").cast(pl.String),
                canonical=pl.lit(True), spellings=pl.lit(1)).write_parquet(out / "cands.parquet")
    np.save(out / "c_sp.npy", np.arange(len(have) + 1, dtype=np.int64))
    np.save(out / "sp_off.npy", np.r_[0, np.cumsum(lengths)])
    np.save(out / "sp_tok.npy", np.concatenate([cached[s] for s in have["smiles"]]))
    (out / "vocab.json").write_bytes(vocab_bytes)
    blocked = (roster.join(have.select("drawing_id"), on="drawing_id", how="anti")
               .select("qid").unique().sort("qid"))
    blocked.write_parquet(out / "blocked_lists.parquet")
    return {
        "roster": file_digest(roster_path), "inputs": {str(path): file_digest(path) for path in [*basis, VOCAB]},
        "files": {path.name: file_digest(path) for path in sorted(out.iterdir())},
        "drawings": drawings.height, "lexical_drawings": have.height, "unsupported_drawings": drawings.height - have.height,
        "lists": roster["qid"].n_unique(), "blocked_lists": blocked.height,
        "supported_pairs": roster.join(blocked, on="qid", how="anti").height,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roster", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--drawings", type=Path, help="Synthetic stage's exact simulator drawing witness")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with usage.Scope() as scope:
        result = prepare(args.roster, args.drawings, args.out)
    result.update(scope=scope.report(), main=usage.process())
    (args.out / "literal.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
