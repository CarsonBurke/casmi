"""Replay the frozen C5 curriculum as three matched, provenance-free native c2-rank training arms."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from casmi import hardneg
from casmi.cache import locked, write_part
from casmi.denovo.tokens import Vocab
from casmi.receipt import file_digest
from casmi.usage import Scope
from scripts.hardneg import fit_cached as scalar
from scripts.hardneg import judge
from scripts.hardneg.loop import score_binding

STUDY = Path("data/tmp/hardneg_20261120")
FITS = STUDY / "judge/measured"
SPLITS = STUDY / "c2/draw_split/c2rank"
STORE = Path("data/aligned/hardneg/v1")
PACK = Path("data/aligned/wpack2")
EVAL = Path("data/aligned/c2tables/v1/eval")
DEST = STUDY / "judge/curriculum/v1"
ARMS = ["base", "mined", "random"]
KEY = judge.IDENTITY
DRAW = judge.PHYSICAL
C2 = "b8aab786911d20930f236941958a4992419df46c017e1fb8c333fdb831e65450"
EVAL_PAIRS = "5dc7e7360b9837edcc4d91581933046467dee220827fb0cebc1e07d197ec2bb5"
EVAL_FOLDS = "e5c47b43658a822119822b578d092cd7a57db20123aa3eb3eebdff3e89ded6ec"


def read_json(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def matched(membership):
    counts = membership.group_by("bag_id").agg(
        pl.col(*ARMS).sum(),
        *[(pl.col(arm) & pl.col("is_true")).sum().alias(arm + "_truths") for arm in ARMS],
    )
    require(
        len(counts) > 0
        and not counts.filter(
            (pl.col("base") < 2)
            | (pl.col("mined") != pl.col("random"))
            | pl.any_horizontal(pl.col([a + "_truths" for a in ARMS]) != 1)
        ).height,
        "unequal per-bag counts or missing target after projecting arms",
    )
    require(
        not membership.filter(pl.col("base") & ~(pl.col("mined") & pl.col("random"))).height,
        "base row missing from an enlarged arm",
    )
    return counts


def replay(train, found):
    base = (
        train.filter(pl.col("retained") & ~pl.col("is_true"))
        .sort("bag_id", "canon", "metric_key")
        .group_by("bag_id", maintain_order=True)
        .head(8)
    )
    base = pl.concat([train.filter("is_true"), base]).sort(KEY)
    mined = train.join(found.select(DRAW).unique(), on=DRAW, how="semi")
    require(
        len(mined) == found.select(DRAW).unique().height and not mined["is_true"].any(),
        "round-one feedback does not map to the actual fit-pool physical drawings",
    )
    added = mined.join(base.select(KEY), on=KEY, how="anti")
    counts = added.group_by("bag_id").len().rename({"len": "n"})
    random = (
        train.filter(~pl.col("is_true"))
        .join(base.select(KEY), on=KEY, how="anti")
        .join(counts, on="bag_id", validate="m:1")
        .sort("bag_id", pl.struct(KEY).hash(seed=6207), "metric_key")
        .filter(pl.int_range(pl.len()).over("bag_id") < pl.col("n"))
        .drop("n")
    )
    arms = [base, pl.concat([base, mined]).unique(KEY).sort(KEY), pl.concat([base, random]).sort(KEY)]
    flags = pl.concat([a.select(*DRAW, arm=pl.lit(name)) for name, a in zip(ARMS, arms, strict=True)])
    flags = flags.group_by(DRAW).agg(*(pl.col("arm").eq(n).any().alias(n) for n in ARMS))
    selection = train.join(flags, on=DRAW, validate="1:1").sort(KEY)
    matched(selection)
    return selection, arms


def verify_loss(rows, model):
    x = (scalar.features(rows) - np.asarray(model["center"])) / np.asarray(model["scale"])
    got, _ = scalar.objective(np.asarray(model["weights"]), x, *scalar.boundaries(rows), model["l2"])
    require(
        np.isclose(got, model["objective"], atol=1e-11, rtol=0), "replay differs from frozen fit objective"
    )
    return float(got)


def complete_bags(rows, available):
    """Apply losses of support to the common union once. Never replace any selected draw."""
    return rows.with_columns(_ok=pl.Series(available)).filter(pl.col("_ok").all().over("bag_id")).drop("_ok")


def stats(frame):
    return dict(
        bags=frame["bag_id"].n_unique(),
        rows=len(frame),
        **{arm: int(frame[arm].sum()) for arm in ARMS},
        shared_additions=int((~frame["base"] & frame["mined"] & frame["random"]).sum()),
    )


def bindings():
    paths = [
        FITS / name
        for name in (
            "cycle.json",
            "fit0.json",
            "fit1.json",
            "model0.json",
            "model1.json",
            "random_control.json",
            "split.parquet",
            "pool.parquet",
            "scores.parquet",
            "score_binding.json",
            "scores_next.parquet",
            "score_binding_next.json",
        )
    ]
    paths += [SPLITS / n for n in ("split.json", "registry_folds.parquet", "allowed_bags.parquet")]
    paths += [SPLITS.parent / n for n in ("split.json", "protected_keys.parquet")]
    paths += [
        STUDY / "own/pilot_512/source_rows.parquet",
        STUDY / "retrieval/pool.parquet",
        EVAL / "pairs.parquet",
        EVAL / "folds.parquet",
        EVAL / "read.json",
        Path("data/tmp/c2rank_20261119/CONTRACT.md"),
        Path(__file__),
        Path(scalar.__file__),
        Path(judge.__file__),
        PACK / "vocab.json",
    ]
    return {str(p): file_digest(p) for p in paths}


def produce(out, inputs):
    cycle = read_json(FITS / "cycle.json")
    rounds = [hardneg.verify_round(STORE, i) for i in range(2)]
    models = [read_json(FITS / n) for n in ("model0.json", "model1.json", "random_control.json")]
    reports = [read_json(FITS / f"fit{i}.json") for i in range(2)]
    own, search = STUDY / "own/pilot_512/source_rows.parquet", STUDY / "retrieval/pool.parquet"
    for i in range(2):
        signed = score_binding(
            store=STORE,
            trained_through=i,
            judge=reports[i]["model_id"],
            model=FITS / f"model{i}.json",
            pool=FITS / "pool.parquet",
            scores=FITS / ("scores.parquet" if i == 0 else "scores_next.parquet"),
        )
        require(
            signed == read_json(FITS / ("score_binding.json" if i == 0 else "score_binding_next.json")),
            "wrong measured score bundle",
        )
        parent = file_digest(STORE / f"rounds/{i:08d}/manifest.json")
        require(
            models[i]["round_manifest"] == cycle[f"round{i}"] == parent
            and models[i]["own_input"] == inputs[str(own)]
            and models[i]["pool_input"] == inputs[str(search)]
            and models[i]["split"] == inputs[str(FITS / "split.parquet")],
            "wrong published round or inputs",
        )
    require(
        rounds[1]["inputs"]["judge"] == reports[0]["model_id"]
        and models[2]["round1_binding"] == cycle["round1"],
        "wrong mined or random baseline",
    )
    data, _ = scalar.roster(STORE, search, own)
    split = data.select("bag_id", "formula", "held").unique().sort("bag_id")
    require(split.equals(pl.read_parquet(FITS / "split.parquet")), "frozen internal formula split changed")
    found = hardneg.observations(STORE, [1]).filter(pl.col("source") == "judge_search").collect()
    require(found["producer"].eq(reports[0]["model_id"]).all(), "mixed judge versions in round one")
    selected, arms = replay(data.filter(~pl.col("held")), found)
    objectives = dict(zip(ARMS, [verify_loss(r, m) for r, m in zip(arms, models, strict=True)], strict=True))
    observed = stats(selected)
    require(
        [observed[a] for a in ARMS]
        == [reports[0]["fit_pairs"], reports[1]["fit_pairs"], reports[1]["equal_count_random"]["fit_pairs"]]
        and observed["shared_additions"] == reports[1]["equal_count_random"]["accidental_overlap"] == 27,
        "measured selection replay differs",
    )
    master = read_json(SPLITS / "split.json")
    parent = read_json(SPLITS.parent / "split.json")
    for name in ("registry_folds", "allowed_bags"):
        require(master["outputs"][name] == inputs[str(SPLITS / (name + ".parquet"))], "changed C2 fold table")
    require(
        inputs[str(SPLITS.parent / "split.json")] in master["inputs"].values()
        and parent["outputs"]["protected_keys"] == inputs[str(SPLITS.parent / "protected_keys.parquet")],
        "C2 embargo ancestry changed",
    )
    require(
        inputs[str(EVAL / "pairs.parquet")]["sha256"] == EVAL_PAIRS
        and inputs[str(EVAL / "folds.parquet")]["sha256"] == EVAL_FOLDS,
        "native eval side changed",
    )
    allowed = pl.read_parquet(SPLITS / "allowed_bags.parquet").filter(
        (pl.col("role") == "fit") & (pl.col("external_split") == "TRAIN")
    )
    folds = pl.read_parquet(SPLITS / "registry_folds.parquet").filter(
        pl.col("allowed") & (pl.col("role") == "fit")
    )
    allowed = allowed.join(
        folds.select("bag_id", "formula", "fold"), on=["bag_id", "formula", "fold"], how="semi"
    )
    cols = [*DRAW, "is_true", "formula", "candidate_formula", "native_hypothesis_formula", *ARMS]
    selected = selected.select(cols)
    write_part(selected, out / "replay.parquet")
    embargo = selected.join(allowed.select("bag_id", "formula"), on=["bag_id", "formula"], how="semi")
    protected = pl.read_parquet(SPLITS.parent / "protected_keys.parquet")["key"].unique()
    good = complete_bags(embargo, ~embargo["metric_key"].is_in(protected.implode()))
    bags = hardneg.training_bags(STORE, [0], good["bag_id"].unique().to_list()).collect().sort("bag_id")
    bag_check = ["bag_id", "truth_key", "truth_smiles", "formula", "spectra", "mol_id"]
    require(
        allowed.join(bags.select("bag_id"), on="bag_id", how="semi")
        .select(bag_check)
        .sort("bag_id")
        .equals(bags.select(bag_check)),
        "physical registry differs from embargo cohort",
    )
    bags = (
        bags.join(allowed.select("bag_id", "fold", "e180"), on="bag_id", validate="1:1")
        .sort("bag_id")
        .with_row_index("bag")
    )
    union = good.join(bags.select("bag_id", "bag"), on="bag_id", validate="m:1").with_columns(
        graph_sid=pl.lit(None, dtype=pl.UInt64), hypothesis="native_hypothesis_formula"
    )
    union, cache = judge.bind_graphs(union, workers=2)
    vocab = Vocab(tuple(read_json(PACK / "vocab.json")["tokens"]))
    strings = union.select("smiles", "metric_key").unique()
    tokens = judge.archived_spellings(strings, own, search, Path("data/aligned/contests"), vocab)
    require(set(tokens) == set(strings["smiles"]), "missing native physical archive token sequence")
    n = {s: len(t) for s, t in tokens.items()}
    union = union.with_columns(length=pl.col("smiles").replace_strict(n, return_dtype=pl.UInt32))
    readable = (
        union["graph_available"] & union["length"].is_between(2, 162) & union["hypothesis"].is_not_null()
    )
    final = complete_bags(union, readable)
    matched(final)
    bags = bags.join(final.select("bag_id").unique(), on="bag_id", how="semi")
    side = out / "native"
    clean = final.drop(ARMS).sort("bag", "metric_key")
    prepare = judge.prepare_side(
        STORE, [0, 1], side, PACK, physical_roster=(bags, clean), declared_pool=True, stored_tokens=tokens
    )
    native = pl.read_parquet(side / "pairs.parquet").with_row_index("feature_row")
    membership = native.select("feature_row", *DRAW, "is_true").join(
        final.select(*DRAW, *ARMS), on=DRAW, validate="1:1", maintain_order="left"
    )
    require(len(membership) == len(final), "native reader silently dropped a selected pair")
    matched(membership)
    write_part(membership, out / "membership.parquet")
    write_part(bags, out / "graph_bags.parquet")
    write_part(
        native.select(
            "feature_row", "bag", *DRAW, "hypothesis", "graph_sid", "graph_available", "c", "spelling"
        ),
        out / "graph_pairs.parquet",
    )
    write_part(bags.select("bag_id", "bag", "formula", "fold", "e180"), out / "folds.parquet")
    counts = dict(original=observed, c2_fit=stats(embargo), protected_keys=stats(good), physical=stats(final))
    files = {str(p.relative_to(out)): file_digest(p) for p in sorted(out.rglob("*")) if p.is_file()}
    return dict(
        inputs=inputs,
        rounds=[cycle["round0"], cycle["round1"]],
        counts=counts,
        objectives=objectives,
        files=files,
        targets=int((final["length"] - 1).sum()),
        graph_cache=cache.root.name,
        graph_generation=cache.generation(),
        native_prepare=prepare,
        eval_pairs_sha=EVAL_PAIRS,
        eval_folds_sha=EVAL_FOLDS,
        segmentation="No producer features. Use complete identical bags across arms.",
    )


def snapshot(out):
    out.parent.mkdir(parents=True, exist_ok=True)
    with locked(out.parent / ".curriculum.lock"):
        pins = bindings()
        if out.exists():
            saved = read_json(out / "manifest.json")
            require(saved["inputs"] == pins, "different curriculum inputs; use a new output path")
            for name, digest in saved["files"].items():
                require(file_digest(out / name) == digest, "changed curriculum output " + name)
            return saved
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            staging = Path(tmp) / "curriculum"
            staging.mkdir()
            result = produce(staging, pins)
            require(pins == bindings(), "curriculum source changed during materialization")
            (staging / "manifest.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
            staging.rename(out)
        return result


def finalize(out):
    """Select identical bags across all arms after the frozen native reader's per-token evidence exists."""
    snapshot_info = read_json(out / "manifest.json")
    for name in ("membership.parquet", "native/pairs.parquet"):
        require(file_digest(out / name) == snapshot_info["files"][name], "changed physical source " + name)
    side = out / "native"
    receipt = judge._read_binding(side)
    require(receipt["checkpoint_sha256"] == C2, "unexpected native C2 checkpoint")
    for name in judge.SIDE_INPUTS:
        require(
            receipt["inputs"][name] == snapshot_info["files"][f"native/{name}"]["sha256"],
            "native scores were read from different frozen curriculum inputs: " + name,
        )
    terms = np.load(side / "read/tok.npy", mmap_mode="r")
    off = np.load(side / "read/tok_off.npy", mmap_mode="r")
    rows = pl.read_parquet(out / "membership.parquet")
    native = pl.read_parquet(side / "pairs.parquet")
    require(
        rows.select(DRAW).equals(native.select(DRAW))
        and np.array_equal(rows["feature_row"], np.arange(len(rows))),
        "physical feature order changed",
    )
    expected = np.diff(np.load(side / "cands/sp_off.npy", mmap_mode="r"))[native["spelling"].to_numpy()] - 1
    require(
        terms.shape == (off[-1], 2) and off[0] == 0 and np.array_equal(np.diff(off), expected),
        "native per-token offsets differ from signed physical spellings",
    )
    keep = complete_bags(rows, np.logical_and.reduceat(np.isfinite(terms).all(axis=1), off[:-1]))
    matched(keep)
    dest = out / "ready"
    pins = dict(manifest=file_digest(out / "manifest.json"), read=file_digest(side / "read/read.json"))
    with locked(out / ".ready.lock"):
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                stage = Path(tmp) / "ready"
                stage.mkdir()
                write_part(keep, stage / "membership.parquet")
                result = dict(
                    inputs=pins, counts=stats(keep), membership=file_digest(stage / "membership.parquet")
                )
                (stage / "binding.json").write_text(json.dumps(result, indent=2) + "\n")
                stage.rename(dest)
        result = read_json(dest / "binding.json")
        require(
            result["inputs"] == pins and result["membership"] == file_digest(dest / "membership.parquet"),
            "existing ready arms belong to different native read",
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "finalize"])
    parser.add_argument("--out", type=Path, default=DEST)
    args = parser.parse_args()
    with Scope(whole=True) as usage:
        result = snapshot(args.out) if args.stage == "prepare" else finalize(args.out)
    print(json.dumps(dict(counts=result["counts"], scope=usage.report()), indent=2))
