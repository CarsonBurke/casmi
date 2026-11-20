"""Resolve exact issued trajectory order, including paths the native chemical ranking rejects."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi.cache import CACHE, cached_values
from casmi.eval.candidates import metric_keys
from casmi.generate.pipeline import IDENTITY_CACHE, _identities
from casmi.receipt import file_digest
from scripts.hardneg import c2

PHYSICAL = ["smiles", "ik14", "metric_key", "candidate_formula"]


def table(out: Path, native, bags, start, stop, observed, workers):
    """Return all issued paths with exact ordinal, raw/effective spelling and actual competition identity.

    Different standard-InChI aliases can win the 128- and 512-draw prefix, so key even valid canonical
    drawings that the full-budget native standard-InChI collapse hid. All other properties reuse the caches
    fill-fed by C2 finish. Ended paths are trimmed inclusively at EOS; the entire buffer is kept on timeout.
    """
    formulas, tokens, chemistry = c2.release_chemistry(c2.RELEASE)
    vocab = tokens.Vocab(tuple(native["vocab"]))
    paths, draws = {}, []
    for qid in range(start, stop):
        if native["status"][qid] != "decoded":
            continue
        path = c2.checked(out / "draws" / f"{qid}.npz", native["files"][str(qid)])
        with np.load(path) as data:
            for ordinal, (row, score, done) in enumerate(
                zip(data["ids"], data["scores"], data["done"], strict=True), 1
            ):
                if done:
                    eos = np.flatnonzero(row == vocab.eos)
                    if eos.size == 0 or not np.isfinite(score):
                        raise ValueError("invalid ended C2 trajectory")
                    row = row[: eos[0] + 1]
                token_path = row.tobytes()
                if done and token_path not in paths:
                    paths[token_path] = vocab.decode(row)
                draws.append((qid, ordinal, bool(done), token_path, float(score)))
    draw = pl.DataFrame(
        draws,
        orient="row",
        schema={
            "qid": pl.UInt32,
            "draw": pl.UInt32,
            "ended": pl.Boolean,
            "token_path": pl.Binary,
            "sampled_logp": pl.Float64,
        },
    )
    spell = pl.DataFrame(
        list(paths.items()), orient="row", schema={"token_path": pl.Binary, "raw_smiles": pl.String}
    )
    tag = file_digest(Path(chemistry.__file__))["sha256"][:12]
    chem = cached_values(
        CACHE / f"writer_canonical_formula_{tag}",
        sorted(set(paths.values())),
        c2.chemistry_chunk,
        {"canonical": pl.String, "composition": pl.String},
        workers,
    ).rename({"smiles": "raw_smiles"})
    b = bags.slice(start, stop - start).select(
        "qid", "bag_id", pl.col("formula").alias("native_hypothesis_formula")
    )
    b = b.with_columns(
        expected=pl.Series(
            [json.dumps(sorted(formulas.parse_formula(f).items())) for f in b["native_hypothesis_formula"]],
            dtype=pl.String,
        )
    )
    x = (
        draw.join(spell, on="token_path", how="left", validate="m:1")
        .join(chem, on="raw_smiles", how="left", validate="m:1")
        .join(b, on="qid", validate="m:1")
        .with_columns(
            smiles=pl.when(pl.col("ended") & (pl.col("expected") == pl.col("composition"))).then("canonical")
        )
    )
    phys = observed.select(PHYSICAL).unique()
    if phys["smiles"].is_duplicated().any():
        raise ValueError("C2 emitted physical drawing has inconsistent formula or identity")
    misses = x.select("smiles").drop_nulls().unique().join(phys, on="smiles", how="anti")["smiles"].to_list()
    if misses:
        standard = cached_values(
            IDENTITY_CACHE,
            misses,
            _identities,
            {"ik14": pl.String, "formula": pl.String, "mono": pl.Float64},
            workers,
        )
        keys = metric_keys(misses, workers).rename({"key": "metric_key"})
        extra = standard.join(keys, on="smiles", validate="1:1").select(
            "smiles", "ik14", "metric_key", candidate_formula="formula"
        )
        phys = pl.concat([phys, extra])
    return (
        x.join(phys, on="smiles", how="left", validate="m:1")
        .with_columns(
            chem_status=pl.when(~pl.col("ended"))
            .then(pl.lit("unfinished"))
            .when(pl.col("canonical").is_null())
            .then(pl.lit("invalid"))
            .when(pl.col("smiles").is_null())
            .then(pl.lit("formula_mismatch"))
            .when(pl.col("ik14").is_null() | pl.col("metric_key").is_null())
            .then(pl.lit("unkeyed"))
            .otherwise(pl.lit("valid"))
        )
        .sort("qid", "draw")
        .select(
            "qid",
            "bag_id",
            "draw",
            "ended",
            "token_path",
            "raw_smiles",
            "sampled_logp",
            *PHYSICAL,
            "native_hypothesis_formula",
            "chem_status",
        )
    )


def confirm_place(draws, emitted):
    """Replay full-budget distinct-token probability aggregation + native standard-key dedup from the sidecar."""
    records = []
    for group in draws.partition_by("qid", maintain_order=True):
        qid = group["qid"][0]
        spelling = {}
        standard = {}
        for path, smi, score, key in group.select("token_path", "smiles", "sampled_logp", "ik14").iter_rows():
            if smi is not None:
                spelling[path] = (smi, score)
                standard[smi] = key
        by_structure = {}
        for smi, score in spelling.values():
            by_structure.setdefault(smi, []).append(score)
        orders = sorted(
            ((float(np.logaddexp.reduce(scores)), s) for s, scores in by_structure.items()), reverse=True
        )
        seen = set()
        for rank, (score, smi) in enumerate(orders, 1):
            key = standard[smi]
            if key and key not in seen:
                records.append((qid, rank, smi, score))
                seen.add(key)
    compare = emitted.select("qid", "rank", "smiles", "sampled").sort("qid", "rank")
    expected = pl.DataFrame(records, schema=compare.schema, orient="row")
    if not expected.equals(compare):
        raise ValueError("C2 raw ordinal replay disagrees with full native emitted order or sampled score")


def seal(out, finish):
    """Independently test the full physical roster against raw ranks and bind each ordered trajectory."""
    from casmi.cache import locked, write_part
    from casmi.receipt import require

    out = Path(out)
    with locked(out / ".ordinal.lock"):
        native, _, bags = c2.generation_tables(out)
        observed = pl.read_parquet(c2.checked(out / "emitted.parquet", finish["emitted"]))
        path = out / "ordinals.parquet"
        receipt = out / "ordinal_binding.json"
        if receipt.exists():
            current = c2.load_json(receipt)
            c2.checked(path, current["ordinals"])
            c2.checked(out / "finish.json", current["finish"])
            return current
        driver = file_digest(Path(__file__))
        if "ordinals" in finish:
            ordinals = pl.read_parquet(c2.checked(path, finish["ordinals"]))
        else:
            ordinals = table(out, native, bags, 0, len(bags), observed, 2)
            write_part(ordinals, path)
        confirm_place(ordinals, observed)
        if driver != file_digest(Path(__file__)):
            raise ValueError("raw ordinal verifier changed during the replay")
        bound = dict(
            format="casmi.hardneg.c2.ordinal_v1",
            native=file_digest(out / "native.json"),
            finish=file_digest(out / "finish.json"),
            ordinals=file_digest(path),
            archive_sha256=driver["sha256"],
            draws=len(ordinals),
            attempted=len(bags),
            full_place_replay="exact",
        )
        require(receipt, bound)
        return bound


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    print(seal(a.out, c2.load_json(a.out / "finish.json")), flush=True)
