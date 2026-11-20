"""Preserve issued graph identities while probing canonical respell and native trajectory fallbacks."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl

from casmi.cache import cached_values, locked
from casmi.receipt import file_digest
from scripts.hardneg import judge


def checked(path, digest):
    if file_digest(path) != digest:
        raise ValueError(f"changed artifact {path}")
    return path


def respell_rows(strings, tokens):
    from casmi.aligned.pack import _init_spell, _spell

    _init_spell(tokens, drawing=True)

    out = []
    for i, s in enumerate(strings):
        _, seqs, canonical, _ = _spell((i, s, 0))
        out.append((seqs[0].tobytes() if canonical and seqs else None,))
    return out


def prepare(side: Path, archive: Path, store: Path, out: Path, commit: str):
    import casmi.chem as chem
    from casmi.aligned import pack
    from casmi.denovo import tokens
    from casmi.eval.candidates import metric_keys

    # A changed project's private spelling rules must never be silently substituted on replay.
    pin = subprocess.check_output(["git", "rev-parse", commit], text=True).strip()
    for module in (chem, pack, tokens):
        contents = Path(module.__file__).read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(contents)).encode() + b"\0" + contents).hexdigest()
        expected = subprocess.check_output(
            ["git", "rev-parse", pin + ":src/" + module.__name__.replace(".", "/") + ".py"], text=True
        ).strip()
        if expected != blob:
            raise ValueError(f"{module.__name__} differs from pinned source {pin}")
    m = json.loads((side / "side.json").read_text())
    ord_binding = json.loads((archive / "ordinal_binding.json").read_text())
    a = checked(archive / "ordinals.parquet", ord_binding["ordinals"])
    checked(archive / "finish.json", ord_binding["finish"])
    checked(archive / "finish.json", m["inputs"]["c2_binding"])
    checked(archive / "emitted.parquet", m["inputs"]["c2_emissions"])
    path = checked(side / "blind/graph_pairs.parquet", m["files"]["blind/graph_pairs.parquet"])
    rows = pl.read_parquet(path).filter(pl.col("feature_row").is_null()).sort(judge.IDENTITY)
    bags = pl.read_parquet(checked(side / "blind/graph_bags.parquet", m["files"]["blind/graph_bags.parquet"]))
    vocab_path = checked(side / "blind/cands/vocab.json", m["files"]["blind/cands/vocab.json"])
    vocab = tokens.Vocab(tuple(json.loads(vocab_path.read_text())["tokens"]))
    raw = (
        pl.scan_parquet(a)
        .join(rows.lazy().select(judge.PHYSICAL), on=judge.PHYSICAL, how="semi")
        .select(*judge.PHYSICAL, "raw_smiles", "token_path", "draw")
        .collect()
        .sort("bag_id", "metric_key", "draw")
    )
    if raw.select(judge.PHYSICAL).unique().height != len(rows):
        raise ValueError("a required original physical trajectory could not be recovered")
    for raw_smiles, token_path in raw.select("raw_smiles", "token_path").unique().iter_rows():
        seq = np.frombuffer(token_path, np.uint8)
        if vocab.decode(seq) != raw_smiles or not np.array_equal(vocab.encode(raw_smiles), seq):
            raise ValueError("ordinal lexical path differs from frozen ids")
    inputs = sorted(set(rows["smiles"]) | set(raw["raw_smiles"]))
    cache = store / "spellings" / ("maintained-" + pin[:12] + "-" + file_digest(vocab_path)["sha256"][:16])
    fallback = cached_values(
        cache, inputs, partial(respell_rows, tokens=vocab.tokens), {"respell": pl.Binary}, workers=1
    )
    alternate = {
        s: vocab.decode(np.frombuffer(seq, np.uint8)) if seq else None for s, seq in fallback.iter_rows()
    }
    raw = raw.with_columns(
        raw_maintained=pl.col("raw_smiles").replace_strict(alternate, return_dtype=pl.String)
    )
    # Use the same fixed policy on every candidate: maintained issued, first maintained original draw,
    # then earliest recorded lexical path as emitted. Outcome labels and scores do not enter.
    init = raw.group_by(judge.PHYSICAL, maintain_order=True).agg(
        pl.col("raw_maintained").drop_nulls().first(),
        first_draw=pl.col("draw").first(),
        raw_smiles=pl.col("raw_smiles").first(),
        raw_alternates=pl.col("raw_smiles").n_unique(),
        raw_trajectories=pl.len(),
    )
    chosen = (
        rows.join(init, on=judge.PHYSICAL, validate="1:1", maintain_order="left")
        .with_columns(issued_maintained=pl.col("smiles").replace_strict(alternate, return_dtype=pl.String))
        .with_columns(
            scored_smiles=pl.coalesce("issued_maintained", "raw_maintained", "raw_smiles"),
            policy=pl.when(pl.col("issued_maintained").is_not_null())
            .then(pl.lit("maintained_issued"))
            .when(pl.col("raw_maintained").is_not_null())
            .then(pl.lit("maintained_original"))
            .otherwise(pl.lit("original_native_traversal")),
        )
    )
    keys = metric_keys(chosen["scored_smiles"].unique().to_list(), 1).rename(
        {"smiles": "scored_smiles", "key": "scored_key"}
    )
    chosen = chosen.join(keys, on="scored_smiles", validate="m:1", maintain_order="left")
    if chosen["scored_key"].null_count() or not chosen["scored_key"].eq(chosen["metric_key"]).all():
        raise ValueError("alternate spelling changes the normalized metric identity")
    signatures = dict(
        source=file_digest(path),
        ordinal_binding=file_digest(archive / "ordinal_binding.json"),
        pin=pin,
        spelling=file_digest(Path(pack.__file__)),
        vocab=file_digest(vocab_path),
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with locked(out.parent / ("." + out.name + ".lock")):
        if out.exists():
            previous = json.loads((out / "manifest.json").read_text())
            if previous["inputs"] != signatures:
                raise ValueError("fill artifact already frozen with different inputs")
            for name, digest in previous["files"].items():
                checked(out / name, digest)
            return previous
        with tempfile.TemporaryDirectory(dir=out.parent) as staging:
            dest = Path(staging) / "ready"
            dest.mkdir()
            chosen.write_parquet(dest / "encodings.parquet")
            raw.write_parquet(dest / "trajectory_probe.parquet")
            # The graph belongs to the original issuer, while the auxiliary token side names only its scored string.
            token_rows = chosen.drop("feature_row", "graph_sid").rename(
                {"smiles": "issued_smiles", "scored_smiles": "smiles"}
            )
            judge.prepare_side(
                store,
                [],
                dest / "native",
                vocab_path.parent,
                physical_roster=(bags, token_rows),
                declared_pool=True,
            )
            report = dict(
                inputs=signatures,
                keys=len(chosen),
                owners=chosen["bag_id"].n_unique(),
                trajectories=len(raw),
                distinct_raw=raw["raw_smiles"].n_unique(),
                maintained_issued=chosen["issued_maintained"].is_not_null().sum(),
                maintained_raw=raw.filter(pl.col("raw_maintained").is_not_null())["raw_smiles"].n_unique(),
                policies=chosen.group_by("policy").len().to_dicts(),
                files={str(p.relative_to(dest)): file_digest(p) for p in dest.rglob("*") if p.is_file()},
            )
            (dest / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
            dest.rename(out)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("side", "archive", "store", "out"):
        ap.add_argument(arg, type=Path)
    ap.add_argument("--commit", required=True)
    args = ap.parse_args()
    print(json.dumps({k: v for k, v in prepare(**vars(args)).items() if k != "files"}, indent=2))


if __name__ == "__main__":
    main()
