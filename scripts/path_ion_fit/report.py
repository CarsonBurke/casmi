"""Read fixed PathIon score tapes against signed slates and exposure-qualified pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from casmi import receipt, usage
from scripts.frag_physics.roster import Inputs, read
from scripts.iso_unified.evaluate import expected_rr, paired, signed_compact
from scripts.w1_autopsy.inputs import load as load_w1_archive

SLOT = ("bag_id", "qid", "ik14")
PHYSICAL = (*SLOT, "row")
SLATE = (*SLOT, "key", "formula")
PANELS = ("w1", "h1-k128", "np500-k128")
PERM = "np500-table_perm"
RIGHT_K64 = "np500-table"
# The historical archived K64 scorer predates bundle receipts for table
# outputs. Bind each score tape, drawing table and acquisitions explicitly.
K64_DIGESTS = {
    RIGHT_K64: (
        "958d36e4b53d7c6ccdd750965c49bb276eab796c0498039f38320867e1b7493e",
        "9c1cd026e7d818e63545a81521a5c5be88a28d6abec786e234be4cc70dea18bd",
        "f1b9a946869b50f3da0158bdb2346fa0f5f9749732b8eea781bcea88a7d9449a",
    ),
    PERM: (
        "1927a4dafedb5b974b097a66bdf3aa47c202af168bf5e6d8bcf83e4bd29cb3b0",
        "4744b1a1d676a27308f2dd0c22966ce9c4a2833a43f8a76ebc32ba3de222df91",
        "cab797b9f42891ebbdafcca8685f88de3fd74533b2a12e29b009871e820a5071",
    ),
}
TMP = Path("tmp")
CASES = TMP / "frag_physics_20261126"
ISO = TMP / "gemini_20261125/e2e_v9"
WIDE = TMP / "iso_rag_20261125/wide-donors"
UNIFIED = TMP / "iso_unified_20261124"
NP = TMP / "verifier_20261122/np500"
SCORE_CHECKPOINT = Path("runs/isoformer/e2e-v9-native-physics-3600/ema_fixed.pt")
W1_TARGET = 0.6107
PERM_TARGET = 0.10


def validate_keys(table: pl.DataFrame, columns: tuple[str, ...], what: str) -> None:
    identity = table.select(columns)
    if any(identity.null_count().row(0)) or identity.n_unique() != identity.height:
        raise ValueError(f"{what}: null or repeated identity")


def exact_identity(left: pl.DataFrame, right: pl.DataFrame, columns: tuple[str, ...], what: str) -> None:
    validate_keys(left, columns, what)
    validate_keys(right, columns, what)
    if not left.select(columns).sort(columns).equals(right.select(columns).sort(columns)):
        raise ValueError(f"{what}: physical row sets do not agree")


def score_rows(expected: pl.DataFrame, got: pl.DataFrame) -> pl.DataFrame:
    """Normalize types and require finite scores for every signed eligible row."""
    got = got.select(
        *[pl.col(c).cast(expected.schema[c], strict=True) for c in PHYSICAL],
        pl.col("score").cast(pl.Float64).alias("pathion"),
        pl.col("ll").cast(pl.Float64).alias("pathion_ll"),
    )
    validate_keys(got, SLOT, "PathIon score tape")
    validate_keys(expected, SLOT, "candidate ledger")
    if got.join(expected.select(PHYSICAL), on=PHYSICAL, how="anti").height:
        raise ValueError("PathIon scored an unknown drawing or physical row")
    joined = expected.join(got, on=PHYSICAL, how="left", validate="1:1", maintain_order="left")
    for col in ("pathion", "pathion_ll"):
        finite = joined[col].is_finite().fill_null(False)
        if not finite.equals(joined["ok"], check_names=False):
            raise ValueError(f"PathIon {col} eligible coverage differs from signed slate")
    return joined


def native_panel(
    data: Path, panel: str, got: pl.DataFrame, inputs: Inputs, v9_checkpoint: dict,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    folder = data / WIDE / f"{panel}-input"
    stamp = read(inputs.bind(folder / "input.json"))
    labelled = data / UNIFIED / "eval" / panel
    slate = read(inputs.bind(labelled / "eval.json"))
    if stamp["format"] != "iso-rag-input-v1":
        raise ValueError(f"unknown physical candidate format for {panel}")

    def native(role, columns):
        entry = stamp["tables"][role]
        return pl.read_parquet(inputs.bind(folder / entry["path"], entry["digest"]), columns=columns)

    def labels(name, columns=None):
        return pl.read_parquet(inputs.bind(labelled / name, slate["outputs"][name]), columns=columns)

    bags = labels("bags.parquet").sort("bag_id")
    native_bags = native("bags", ["bag_id", "spectra"]).sort("bag_id")
    if not native_bags.equals(bags.select("bag_id", "spectra")):
        raise ValueError(f"{panel} labels refer to another acquisition bag")
    if bags["bag_id"].n_unique() != bags.height:
        raise ValueError(f"{panel} has duplicate bag IDs")
    row_fields = [*SLATE, "row", "ok"]
    candidates = native("candidates", row_fields)
    exact_identity(candidates, labels("lists_s3.parquet", list(SLATE)), SLATE, f"{panel} metric-key labels")
    candidates = candidates.join(bags.select("bag_id", "qid", "truth_key"), on=["bag_id", "qid"], validate="m:1")
    candidates = candidates.with_columns(is_true=pl.col("truth_key") == pl.col("key"))

    archive_path = data / ISO / f"{panel}.parquet"
    archive = read(inputs.bind(archive_path.with_suffix(".receipt.json")))
    if (archive["inputs"]["checkpoint"] != v9_checkpoint
            or archive["inputs"]["bags"] != stamp["tables"]["bags"]["digest"]
            or archive["inputs"]["candidates"] != stamp["tables"]["candidates"]["digest"]):
        raise ValueError(f"{panel} v9 baseline cites a different model or physical slate")
    v9 = pl.read_parquet(inputs.bind(archive_path, archive["output"]), columns=[*SLOT, "score", "ll_weighted"])
    exact_identity(candidates, v9, SLOT, f"{panel} v9 rows")
    candidates = candidates.join(
        v9.rename({"score": "e2e_v9", "ll_weighted": "e2e_v9_ll"}), on=SLOT, validate="1:1",
    )
    incumbent = {"h1-k128": "stage2_score", "np500-k128": "kin2"}.get(panel)
    if incumbent is not None:
        control = labels("baselines.parquet", [*SLOT, incumbent])
        exact_identity(candidates, control, SLOT, f"{panel} protocol baseline")
        candidates = candidates.join(control, on=SLOT, validate="1:1")
    selected_variants = (bags.join(got.select("bag_id").unique(), on="bag_id", how="semi")
                         ["variant"].unique().to_list())
    if "primary" not in selected_variants:
        raise ValueError(f"{panel} is missing primary score rows")
    bags = bags.filter(pl.col("variant").is_in(selected_variants))
    candidates = candidates.join(bags.select("bag_id"), on="bag_id", how="semi")
    return bags, score_rows(candidates, got)


def summarize_ranks(
    queries: pl.DataFrame, arms: tuple[str, ...], comparisons: tuple[tuple[str, str], ...],
) -> dict:
    return {
        "queries": queries.height,
        "mrr_at_25": {name: queries[name].mean() for name in arms},
        "delta": {
            f"{a}-{b}": paired((queries[a] - queries[b]).to_numpy(), queries["family"].to_numpy())
            for a, b in comparisons
        },
    }


def zscore(name: str) -> pl.Expr:
    values = pl.when(pl.col(name).is_finite()).then(pl.col(name).cast(pl.Float64))
    std = values.std(ddof=0).over("bag_id")
    return pl.when(std > 0).then((values - values.mean().over("bag_id")) / std).otherwise(0.).fill_null(0.)


def nonnegative_listwise_weight(
    base: np.ndarray, residual: np.ndarray, target: np.ndarray, lengths: np.ndarray,
) -> float:
    """Learn one residual scale from fit bags (fixed unit z-scored incumbent)."""
    if len(lengths) == 0:
        raise ValueError("calibration requires truth-present training bags")
    offsets = np.r_[0, lengths.cumsum()[:-1]]
    positives = np.add.reduceat(target, offsets)
    if (positives < 1).any():
        raise ValueError("calibration requires truth-present training bags")
    y = target / np.repeat(positives, lengths)

    def objective(scale):
        logits = base + scale[0] * residual
        shifted = logits - np.repeat(np.maximum.reduceat(logits, offsets), lengths)
        exp = np.exp(shifted)
        norm = np.repeat(np.add.reduceat(exp, offsets), lengths)
        error = exp / norm - y
        nll = np.sum(y * (np.log(norm) - shifted)) + .01 * scale[0] ** 2
        grad = np.dot(residual, error) + .02 * scale[0]
        return nll / len(lengths), np.array([grad / len(lengths)])

    fit = minimize(objective, np.array([0.]), jac=True, bounds=[(0., None)], method="L-BFGS-B")
    if not fit.success:
        raise ValueError(f"held-family calibrator failed: {fit.message}")
    return float(fit.x[0])


def oof_readout(bags: pl.DataFrame, rows: pl.DataFrame, base: str) -> tuple[pl.DataFrame, list[dict]]:
    """Keep truth keys, family and physical scan identities within original folds."""
    if sorted(bags["fold_family"].unique().to_list()) != list(range(5)):
        raise ValueError("expected the registered five W1 folds")
    instances = bags.explode("spectra", empty_as_null=False)
    for name in ("family", "truth_key", "spectra"):
        if instances.group_by(name).agg(pl.col("fold_family").n_unique())["fold_family"].max() != 1:
            raise ValueError(f"registered fold crosses {name}")
    rows = rows.with_columns(_base=zscore(base), _path=zscore("pathion")).sort("bag_id")
    ordered = rows.select("bag_id", "is_true", "_base", "_path")
    row_bags = ordered["bag_id"].to_numpy()
    offsets = np.flatnonzero(np.r_[True, row_bags[1:] != row_bags[:-1]])
    lengths = np.diff(np.r_[offsets, len(ordered)])
    group = pl.DataFrame({"bag_id": ordered["bag_id"].gather(offsets)}).join(
        bags.select("bag_id", "fold_family", "guarded"), on="bag_id", validate="1:1", maintain_order="left",
    )
    fold = group["fold_family"].to_numpy()
    y = ordered["is_true"].to_numpy().astype(np.float64)
    z_base, z_path = (ordered[k].to_numpy() for k in ("_base", "_path"))
    eligible = group["guarded"].to_numpy() & (np.add.reduceat(y, offsets) > 0)
    oof = np.empty(len(rows))
    fits = []
    for val in range(5):
        train_group = eligible & (fold != val)
        train = np.repeat(train_group, lengths)
        scale = nonnegative_listwise_weight(z_base[train], z_path[train], y[train], lengths[train_group])
        test = np.repeat(fold == val, lengths)
        oof[test] = z_base[test] + scale * z_path[test]
        fits.append({"held_fold": val, "fit_bags": int(train_group.sum()), "pathion_weight": scale})
    return rows.with_columns(pl.Series("held_family_fusion", oof)).drop("_base", "_path"), fits


def w1_read(
    data: Path, bags: pl.DataFrame, rows: pl.DataFrame, inputs: Inputs,
) -> tuple[dict, pl.DataFrame]:
    archive = load_w1_archive(data)
    for path in archive.sources.values():
        inputs.bind(path)
    identity = ("bag_id", "qid", "truth_key", "family", "fold_family")
    if not bags.select(identity).sort("bag_id").equals(archive.queries.select(identity).sort("bag_id")):
        raise ValueError("historical W1 scores use different truth/family/acquisition bags")
    flags = archive.queries.select("bag_id", "guarded", "any_candidate_identity_donor")
    bags = bags.join(flags, on="bag_id", validate="1:1")
    exact_identity(rows, archive.rows, SLATE, "W1 archived incumbent")
    rows = rows.join(archive.rows.select(*SLATE, "full", "full_2q"), on=SLATE, validate="1:1")
    rows, fits = oof_readout(bags, rows, "full_2q")
    arms = ("full", "full_2q", "pathion", "pathion_ll", "e2e_v9", "held_family_fusion")
    rr = expected_rr(bags, rows, arms)
    strict = rr.filter("guarded")
    disjoint = strict.filter(~pl.col("any_candidate_identity_donor"))
    incumbent = disjoint["full_2q"].mean()
    if strict.height != 2736 or disjoint.height != 1713 or not np.isclose(incumbent, .5851964, rtol=0., atol=1e-7):
        raise ValueError("exact W1 denominator or published incumbent replay changed")
    comparisons = (("held_family_fusion", "full_2q"), ("held_family_fusion", "full"))
    return {
        "fold_fits": fits,
        "strict_2736": summarize_ranks(strict, arms, comparisons),
        "disjoint_1713": summarize_ranks(disjoint, arms, comparisons),
        "disjoint_target": W1_TARGET,
        "disjoint_target_pass": disjoint["held_family_fusion"].mean() > W1_TARGET,
        "disjoint_positive_lift": disjoint["held_family_fusion"].mean() > incumbent,
        "incumbent_scope": "Fixed held-family W1 archive; older upstream features can have exposure.",
    }, rr


def transfer_read(panel: str, bags: pl.DataFrame, rows: pl.DataFrame) -> tuple[dict, pl.DataFrame]:
    """Apply a fixed fusion dose to held acquisitions, with no held-label fitting."""
    fixed = zscore("e2e_v9") + .5 * zscore("pathion")
    rows = rows.with_columns(
        e2e_v9_scaled=zscore("e2e_v9"),
        fixed_e2e_v9_plus_pathion=pl.when(pl.col("ok")).then(fixed),
    )
    incumbent = "stage2_score" if panel == "h1-k128" else "kin2"
    arms = ("pathion", "pathion_ll", "e2e_v9", "e2e_v9_ll", incumbent,
            "e2e_v9_scaled", "fixed_e2e_v9_plus_pathion")
    per = expected_rr(bags, rows, arms)
    comparisons = (
        ("pathion", "e2e_v9"), ("pathion_ll", "e2e_v9_ll"), ("pathion", incumbent),
        ("fixed_e2e_v9_plus_pathion", "e2e_v9"),
        ("fixed_e2e_v9_plus_pathion", "e2e_v9_scaled"),
    )
    result = {name: summarize_ranks(q, arms, comparisons) for (name,), q in per.group_by("variant")}
    primary = per.filter(variant="primary")
    expected = 154 if panel == "h1-k128" else 500
    if primary.height != expected:
        raise ValueError(f"primary {panel} denominator changed")
    if panel == "h1-k128":
        for label, condition in (
            ("heavy", pl.col("mass") >= 550), ("sodium", pl.col("adducts").list.contains("[M+Na]+")),
            ("chloride", pl.col("adducts").list.contains("[M+Cl]-")),
        ):
            subset = primary.filter(condition)
            result[label] = summarize_ranks(subset, arms, comparisons)
    else:
        result["positive_fixed_fusion_lift"] = (
            primary["fixed_e2e_v9_plus_pathion"].mean() > max(primary["e2e_v9"].mean(), primary["e2e_v9_scaled"].mean())
        )
    return result, per


def score_k64(
    data: Path, panel: str, scores: pl.DataFrame, inputs: Inputs,
) -> tuple[dict, pl.DataFrame]:
    folder = data / NP / panel.removeprefix("np500-")
    score_digest, table_digest, query_digest = K64_DIGESTS[panel]
    archive = inputs.bind(data / ISO / f"{panel}-k64.parquet", score_digest)
    table = inputs.bind(folder / "table.parquet", table_digest)
    queries = inputs.bind(folder / "queries.parquet", query_digest)
    rows = pl.read_parquet(table).filter(pool="db").with_columns(bag_id=pl.col("qid"))
    reference = pl.read_parquet(archive).with_columns(bag_id=pl.col("qid"))
    exact_identity(rows, reference, SLOT, f"{panel} DB membership")
    # The permutation archive itself has only drawing IDs. Bind the metric
    # keys and truth flags from the same frozen unpermuted DB candidate list.
    _, keyed_path = signed_compact(data, "np500-native")
    keys = pl.read_parquet(inputs.bind(keyed_path), columns=["qid", "ik14", "mkey", "is_true"])
    canonical = ("qid", "ik14", "is_true")
    exact_identity(rows, keys, canonical, "NP500 exact key and truth projection")
    rows = rows.join(keys.rename({"mkey": "key"}), on=canonical, validate="1:1")
    rows = rows.join(
        reference.select(*SLOT, "scored_by_iso", pl.col("score").alias("e2e_v9")), on=SLOT, validate="1:1",
    )
    nominated = score_rows(rows.filter("scored_by_iso"), scores)
    if nominated.height != 24787:
        raise ValueError(f"{panel} K64 nominations changed")
    rows = rows.join(nominated.select(*PHYSICAL, "pathion", "pathion_ll"), on=PHYSICAL, how="left", validate="1:1")
    # E2E archives retain permuted Kin2 order below the last read candidate
    # and apply a gap of ten. Preserve this comparator's rank tail policy.
    path_min = pl.col("pathion").min().over("bag_id")
    tail_max = pl.when(~pl.col("scored_by_iso")).then(pl.col("e2e_v9")).max().over("bag_id")
    tail_score = path_min - 10. + pl.col("e2e_v9") - tail_max
    rows = rows.with_columns(pl.col("pathion").fill_null(tail_score).alias("pathion_with_tail"))
    bags = pl.read_parquet(queries).with_columns(bag_id=pl.col("qid"))
    if bags.height != 500 or nominated["bag_id"].n_unique() != 500:
        raise ValueError(f"{panel} does not cover all 500 intended queries")
    arms = ("pathion", "pathion_ll", "pathion_with_tail", "e2e_v9")
    per = expected_rr(bags, rows, arms)
    mrr = {name: per[name].mean() for name in arms}
    result = {
        "queries": bags.height,
        "nominated_drawings": nominated.height,
        "mrr_at_25": mrr,
        "tail_scope": "Recovered this acquisition lane's archived Kin2 tail order below all PathIon nominees.",
    }
    if panel == PERM:
        result["permutation_target"] = PERM_TARGET
        result["gate_pass"] = max(mrr["pathion_with_tail"], mrr["pathion"]) <= PERM_TARGET
    return result, per


def endpoint_columns(which: str) -> list[pl.Expr | str]:
    return ["bag_id", "qid", pl.col(f"{which}_ik14").alias("ik14"), pl.col(f"{which}_row").alias("row")]


def pair_scores(pairs: pl.DataFrame, scores: pl.DataFrame) -> pl.DataFrame:
    for side in ("truth", "rival"):
        keys = pairs.select(endpoint_columns(side))
        truth = scores.select(*PHYSICAL, "pathion", "pathion_ll", "e2e_v9", "e2e_v9_ll")
        bound = keys.join(truth, on=PHYSICAL, how="left", validate="1:1", maintain_order="left")
        if not bound["pathion"].is_finite().fill_null(False).all():
            raise ValueError(f"fixed pair {side} absent from signed score tape")
        pairs = pairs.hstack([bound[k].alias(f"{side}_{k}") for k in ("pathion", "pathion_ll", "e2e_v9", "e2e_v9_ll")])
    return pairs.with_columns(
        (pl.col(f"truth_{name}") - pl.col(f"rival_{name}")).alias(name)
        for name in ("pathion", "pathion_ll", "e2e_v9", "e2e_v9_ll")
    )


def compare_pairs(data: Path, scored: dict[str, pl.DataFrame], inputs: Inputs) -> tuple[dict, pl.DataFrame]:
    folder = data / CASES
    roster = read(inputs.bind(folder / "roster.json"))
    raw = pl.read_parquet(inputs.bind(folder / "pairs.parquet", roster["pairs"]))
    baseline = pl.read_parquet(inputs.bind(
        folder / "combined-qualified/pair_contrasts.parquet",
        "accd2950e764706c6dceef1e66a715509c10fc1966c2b88588915537f153d965",
    ))
    pair_id = ("panel", "bag_id", "qid", "truth_ik14", "rival_ik14", "truth_row", "rival_row")
    baseline = baseline.with_columns(pl.col("bag_id").cast(raw.schema["bag_id"]))
    exact_identity(raw, baseline, pair_id, "prior paired native emissions")
    cols = ("fwd_native_ll", "omni_native_ll", "fwd_equal_occupied", "omni_equal_occupied")
    raw = raw.join(baseline.select(*pair_id, *cols), on=pair_id, validate="1:1")
    pairs = pl.concat([pair_scores(raw.filter(panel=name), scored[name]) for name in PANELS])
    arms = ("pathion", "pathion_ll", "e2e_v9", "e2e_v9_ll", "fwd_native_ll", "omni_native_ll")

    def summary(q: pl.DataFrame, active: tuple[str, ...], control: str) -> dict:
        wins, margins = {}, {}
        for name in active:
            x = q[name].to_numpy()
            if q.is_empty() or not np.isfinite(x).all():
                raise ValueError(f"{name} did not return every fixed pair margin")
            wins[name] = (x > 1e-12) + .5 * (np.abs(x) <= 1e-12)
            margins[name] = float(x.mean())
        return {
            "pairs": q.height,
            "win_rate": {name: float(v.mean()) for name, v in wins.items()},
            "mean_margin": margins,
            "compared_to": control,
            "pathion_delta": paired(wins["pathion"] - wins[control], q["family_component"].to_numpy()),
            "rel_density_delta": paired(wins["pathion"] - wins["pathion_ll"], q["family_component"].to_numpy()),
            "pathion_minus_e2e_v9": paired(wins["pathion"] - wins["e2e_v9"], q["family_component"].to_numpy()),
        }

    w1 = pairs.filter((pl.col("panel") == "w1") & pl.col("fwd_pair_clean"))
    if w1.height != 1548:
        raise ValueError("frozen W1 clean pair count changed")
    w1_result = summary(w1, arms, "fwd_native_ll")
    w1_result["pass"] = w1_result["win_rate"]["pathion"] >= w1_result["win_rate"]["fwd_native_ll"]
    w1_ablation = folder / "w1-readout"
    witness = read(inputs.bind(w1_ablation / "replay.json"))
    legacy = pl.read_parquet(inputs.bind(w1_ablation / "w1_readout_margins.parquet", witness["output"]))
    match = ("bag_id", "qid", "truth_ik14", "rival_ik14")
    exact = w1.join(legacy.select(*match, pl.col("full").alias("archive_fwd_readout")), on=match, validate="1:1")
    if exact.height != 1547:
        raise ValueError("frozen W1 head intersection lost a signed pair")
    legacy_result = summary(exact, (*arms, "archive_fwd_readout"), "archive_fwd_readout")
    rescue = w1.filter(physics_case="lgbm_only").filter("fwd_equal_occupied", "omni_equal_occupied")
    result = {
        "w1_1548_clean": w1_result,
        "w1_archived_head_intersection": legacy_result,
        "w1_clean_equal_occupancy_rescues": summary(rescue, arms, "fwd_native_ll"),
    }
    h1 = pairs.filter(panel="h1-k128")
    for tag, condition in (
        ("heavy_minor", pl.lit(True)), ("heavy", pl.col("mass") >= 550),
        ("sodium", pl.col("adducts").list.contains("[M+Na]+")),
        ("chloride", pl.col("adducts").list.contains("[M+Cl]-")),
    ):
        row = summary(h1.filter(condition), arms, "omni_native_ll")
        win = row["win_rate"]
        row["beats_omni_and_v9"] = win["pathion"] > max(win["e2e_v9"], win["omni_native_ll"])
        if tag == "chloride":
            row["pass_45pct"] = win["pathion"] >= .45
        result[f"h1_{tag}"] = row
    result["np500_diagnostic_legacy_fwd_exposed"] = summary(
        pairs.filter(panel="np500-k128"), arms, "omni_native_ll",
    )
    return result, pairs


def bind_score_receipt(
    inputs: Inputs, tape: Path, spec: Path | None, eval_inputs: tuple[Path, ...],
) -> set[str] | None:
    if spec is None:
        if eval_inputs:
            raise ValueError("evaluation inputs require the PathIon score receipt")
        return None
    manifest = read(inputs.bind(spec))
    if manifest["output"] != receipt.file_digest(tape):
        raise ValueError("PathIon score tape differs from its inference receipt")
    bound = manifest["panels"]
    if eval_inputs:
        visited = set()
        for folder in eval_inputs:
            path = folder / "manifest.json"
            stage = read(inputs.bind(path))
            panel = stage["panel"]
            if stage["format"] != "path-ion-eval-input-v1" or panel in visited or panel not in bound:
                raise ValueError("staged acquisition lane differs from the PathIon score receipt")
            inputs.bind(path, bound[panel])
            visited.add(panel)
        if visited != set(bound):
            raise ValueError("staged acquisitions must cover every scored panel")
    return set(bound)


def run(
    data: Path, score_path: Path, out: Path, score_manifest: Path | None,
    eval_inputs: tuple[Path, ...] = (),
) -> dict:
    inputs = Inputs()
    score_path = inputs.bind(score_path)
    signed_panels = bind_score_receipt(inputs, score_path, score_manifest, eval_inputs)
    data = data.resolve()
    v9_checkpoint = receipt.file_digest(inputs.bind(data.parent / SCORE_CHECKPOINT))
    scores = pl.read_parquet(score_path)
    lanes = set(scores["panel"].unique().to_list())
    required = {*PANELS, PERM}
    if not required <= lanes <= required | {RIGHT_K64}:
        raise ValueError("score tape must contain the three native lanes and table_perm, with optional right table")
    if signed_panels is not None and signed_panels != lanes:
        raise ValueError("score tape and inference receipt panel sets differ")
    result, staged, per = {}, {}, []
    for name in PANELS:
        bags, rows = native_panel(data, name, scores.filter(panel=name), inputs, v9_checkpoint)
        staged[name] = rows
        if name == "w1":
            result[name], rr = w1_read(data, bags, rows, inputs)
        else:
            result[name], rr = transfer_read(name, bags, rows)
        per.append(rr.with_columns(panel=pl.lit(name)))
    for panel in K64_DIGESTS:
        if panel in lanes:
            result[panel], rr = score_k64(data, panel, scores.filter(panel=panel), inputs)
            per.append(rr.with_columns(panel=pl.lit(panel)))
    result["pairs"], pair_rows = compare_pairs(data, staged, inputs)
    result["bindings"] = {
        "inputs": inputs.digests,
        "pathion_score_receipt": score_manifest is not None,
        "rebound_staged_acquisitions": bool(eval_inputs),
    }
    out.mkdir(parents=True, exist_ok=False)
    pl.concat(per, how="diagonal_relaxed").write_parquet(out / "query_rr.parquet")
    pair_rows.write_parquet(out / "pair_margins.parquet")
    result["outputs"] = {p.name: receipt.file_digest(p) for p in out.glob("*.parquet")}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--score-receipt", type=Path)
    parser.add_argument("--eval-inputs", type=Path, nargs="+", default=())
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with usage.Scope() as scope:
        result = run(args.data, args.scores, args.out, args.score_receipt, tuple(args.eval_inputs))
        result["usage"] = scope.report()
    receipt.write(args.out / "report.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("bindings", "outputs")}, indent=2))


if __name__ == "__main__":
    main()
