"""Seal label-free W1 C3 features from the frozen formula-valid blind draw tape."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.chem import metric_keys
from casmi.compile_cache import grant
from casmi.denovo.tokens import Vocab
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.editsearch.c3_w1_writer_issue import KEY, read, requests, signed, sources

PROMPT = ["qid", "formula_order"]
PRIMARY = (
    "p_absent", "formula_posterior", "formula_logp", "draw_count", "draw_share",
    "formula_draw_share", "draw_entropy", "formula_draw_entropy",
)
ORDER = ["qid", "formula_order", "seq_logp", "draw_idx"]
DESCENDING = [False, False, True, False]


def _input_paths(data: Path) -> tuple[dict[str, Path], dict]:
    paths, _ = sources(data)
    root = data / "tmp/c3_open_20261126"
    issuance = root / "issuance/blind"
    writer = root / "w1"
    seal_path = issuance / "seal.json"
    seal = read(seal_path)
    if seal["config"]["arm"] != "blind":
        raise ValueError("frozen input must be the blind arm")
    for name in ("draws", "issue", "requests"):
        paths[name] = signed(issuance / f"{name}.parquet", seal["outputs"][name])
    paths["issue_seal"] = seal_path
    paths["formula_ranks"] = signed(writer / "formula/ranks.parquet", seal["inputs"]["formula_ranks"])
    paths["blind_plan"] = signed(writer / "plans/blind.parquet", seal["inputs"]["blind_plan"])
    paths["proposals"] = signed(writer / "proposals/proposals.json", seal["inputs"]["producer"])
    proposals = read(paths["proposals"])["inputs"]
    vocab = data / "tmp/writer_analog_20261124/wpack2_p128_guarded/vocab.json"
    paths["vocab"] = signed(vocab, proposals["vocab"])
    paths["decode"] = signed(writer / "decode/decode.json", proposals["decode"])
    decode = read(paths["decode"])
    tape = "blind_w0p00.npz"
    paths["tape"] = signed(writer / f"decode/{tape}", decode["outputs"][tape])
    signed(paths["blind_plan"], decode["inputs"]["blind"])
    config = decode["config"]["arms"]["blind"]
    if config["arms"]["blind_w0p00"]["use_prior"]:
        raise ValueError("unexpected prior scoring protocol")
    return paths, config


def draw_lengths(paths: dict[str, Path], width: int, draws: pl.DataFrame) -> pl.DataFrame:
    plan = (
        pl.read_parquet(paths["blind_plan"], columns=PROMPT)
        .with_row_index("prompt_index")
    )
    registered = draws.join(plan, on=PROMPT, validate="m:1", maintain_order="left")
    local = registered["draw_idx"].to_numpy().astype(np.int64) - (
        registered["formula_order"].to_numpy().astype(np.int64) - 1
    ) * width
    if registered["prompt_index"].null_count() or not ((local >= 0) & (local < width)).all():
        raise ValueError("frozen proposal has invalid prompt coordinates")
    ix = registered["prompt_index"].to_numpy()
    vocab = Vocab(tuple(read(paths["vocab"])["tokens"]))
    with np.load(paths["tape"], allow_pickle=False) as tape:
        if not np.array_equal(tape["qids"], plan["qid"].to_numpy()) or np.count_nonzero(tape["score_prior"]):
            raise ValueError("token tape contradicts its blind sampling receipt")
        seq = tape["ids"][ix, local]
        is_eos = seq == vocab.eos
        if (
            not tape["done"][ix, local].all()
            or not is_eos.any(1).all()
            or not np.array_equal(tape["score_cond"][ix, local], registered["q"].to_numpy())
        ):
            raise ValueError("proposal likelihood or completion differs from the signed token tape")
    return registered.drop("prompt_index").with_columns(
        pl.Series("tokens_to_eos", is_eos.argmax(1).astype(np.uint32))
    )


def draw_mass(draws: pl.DataFrame, group: list[str]) -> pl.DataFrame:
    """Exact-key empirical mass within a query or a formula prompt, before filtering copies."""
    return (
        draws.group_by(*group, "key").len(name="n_draws")
        .with_columns(share=pl.col("n_draws") / pl.col("n_draws").sum().over(group))
        .with_columns(entropy=-((pl.col("share") * pl.col("share").log()).sum().over(group)))
    )


def feature_table(
    draws: pl.DataFrame,
    posterior: pl.DataFrame,
    request: pl.DataFrame,
    incumbent: pl.DataFrame,
) -> pl.DataFrame:
    # Highest-scoring draw in the earliest available formula is the frozen policy's key representative.
    # Distinct draws, including repeated spellings and incumbent copies, determine empirical mass.
    keyed = draws.filter(pl.col("key").str.len_chars() == 14)
    keyed = (
        keyed.rename({"q": "seq_logp"})
        .join(posterior, on=PROMPT, how="left", validate="m:1")
        .with_columns(
            seq_logp_mean=pl.col("seq_logp") / pl.col("tokens_to_eos"),
            formula_logp=pl.col("formula_posterior").log(),
        )
        .with_columns(joint_logp=pl.col("formula_logp") + pl.col("seq_logp"))
    )
    if not keyed["formula_posterior"].is_between(0.0, 1.0, closed="right").fill_null(False).all():
        raise ValueError("missing or invalid signed posterior for a generated formula")
    reps = (
        keyed.sort(ORDER, descending=DESCENDING)
        .with_columns(joint_logp=pl.col("joint_logp").max().over(KEY))
        .unique(KEY, maintain_order=True)
        .join(incumbent, on=KEY, how="anti", maintain_order="left")
    )
    query_mass = draw_mass(keyed, ["qid"]).rename({
        "n_draws": "draw_count", "share": "draw_share", "entropy": "draw_entropy",
    })
    formula_mass = draw_mass(keyed, PROMPT).select(
        *PROMPT, "key", formula_draw_share=pl.col("share"), formula_draw_entropy=pl.col("entropy"),
    )
    return (
        reps.join(query_mass, on=KEY, validate="1:1", maintain_order="left")
        .join(formula_mass, on=[*PROMPT, "key"], validate="1:1", maintain_order="left")
        .join(request.select("qid", "p_absent"), on="qid", validate="m:1", maintain_order="left")
    )


def stage(data: Path, out: Path) -> None:
    with usage.Scope() as scope:
        paths, config = _input_paths(data)
        request = pl.read_parquet(paths["requests"])
        if not request.equals(requests(paths)):
            raise ValueError("cached requests differ from the signed gate")
        draws = draw_lengths(paths, int(config["draws"]), pl.read_parquet(paths["draws"]))
        posterior = (
            pl.read_parquet(paths["formula_ranks"], columns=["qid", "formula", "rank", "posterior"])
            .filter(pl.col("rank") <= 5).cast({"qid": draws.schema["qid"]})
            .rename({"rank": "formula_order", "posterior": "formula_posterior"})
        )
        planned = pl.read_parquet(paths["blind_plan"], columns=[*PROMPT, "formula"])
        columns = [*PROMPT, "formula"]
        if not planned.sort(PROMPT).equals(posterior.select(columns).sort(PROMPT)):
            raise ValueError("posterior formulas differ from the exact decoded plan")
        structures = draws["smiles"].unique(maintain_order=True)
        keys = metric_keys(structures.to_list(), workers=grant())
        keyed = draws.join(
            pl.DataFrame({"smiles": structures, "key": keys.astype(str)}),
            on="smiles", validate="m:1", maintain_order="left",
        )
        incumbent = (
            pl.scan_parquet(paths["rows"]).select("qid", key=pl.col("mkey").cast(pl.String))
            .join(request.select("qid").lazy(), on="qid", how="semi")
            .unique().collect()
        )
        candidates = feature_table(keyed, posterior, request, incumbent)
        if (
            not candidates.group_by("qid", maintain_order=True).head(1).select(KEY).sort(KEY)
            .equals(pl.read_parquet(paths["issue"], columns=KEY).sort(KEY))
        ):
            raise ValueError("candidate ledger no longer reproduces the frozen single-key policy")

        with _sealed_directory(out) as dest:
            candidates.write_parquet(dest / "candidates.parquet")
            request.write_parquet(dest / "requests.parquet")
            meta = receipt.receipt(paths | {"code": Path(__file__)}, {
                "features": PRIMARY,
                "likelihood_diagnostics": ["seq_logp", "seq_logp_mean", "joint_logp"],
                "missing_features": {
                    "writer_pmi": "No prior likelihood was computed in the w=0 archive.",
                    "writer_canon_minus_top1_db_writer": "No canonical generated drawing scores were computed.",
                },
                "draw_mass": "Among metric-keyable, formula-valid draws before removing incumbent copies.",
                "queries": len(request),
                "queries_with_candidates": candidates["qid"].n_unique(),
                "valid_formula_draws": len(draws),
                "valid_metric_draws": keyed.filter(pl.col("key").str.len_chars() == 14).height,
                "unique_drawn_structures": len(structures),
                "novel_candidates": len(candidates),
                "usage": scope.report(),
            })
            meta["outputs"] = {p.name: receipt.file_digest(p) for p in dest.iterdir()}
            receipt.write(dest / "features.json", meta)
    print(meta["config"], flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    stage(args.data, args.out)


if __name__ == "__main__":
    main()
