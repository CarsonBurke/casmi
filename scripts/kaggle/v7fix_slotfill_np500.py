"""Prepare blind NP500 slot-fill inputs and read the paired incumbent-relative guard."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.specworld.data import check_unsealed
from scripts.frag_physics.roster import Inputs
from scripts.kaggle import v7fix_np500_blind_ranker as prewriter
from scripts.kaggle.v7fix_clean_slotfill_h1 import BUNDLE_SHA
from scripts.kaggle.v7fix_slotfill_assay import FORMAT as ASSAY_FORMAT
from scripts.specworld.read_union_incumbent import ROOT, _artifact, _read

FORMAT = "casmi-v7fix-np500-clean-slotfill-v1"
GUARD = Path("tmp/kaggle_v8_20261128/runtime/v5-issuance/clean-v8")
ROUTES_SHA = "0e5323a595a5bed994ab026b320784523d9000efec6b22bda6b50857cc3b0624"
CANONICAL_SHA = {
    "right": "2128912108b2e86f3b10a52c22b099b0612dfdbb933cda566276485acea76b2b",
    "perm": "a4bb8ab6253d345e2b56903afd7e3155f1b98cb198216cefeb0fff193f12a03b",
}
TRUTH = Path("bench/np-series/input-v1/answers.parquet")
TRUTH_SHA = "e8e4917bf8af01fcbb6a7afc20986b678d7eca4e94c2f9620ac0b35c02a57c6b"
SHELF_SHA = "7d6600e6abf22a038d0a07e8b2c5361a23e01737ebf6e759f14f86304e753b62"
LANES = ("right", "perm")
ARMS = ("base", "append")
KEYS = ("qid", "ik14")
METRIC = ("qid", "metric_key")
OFFERS = (*KEYS, "smiles", "formula", "metric_key", "source_rank")
SLOTFILL = Path(__file__).resolve().parents[2] / "kaggle/writer/v7fix_clean_slotfill.py"
ISSUER = Path(__file__).with_name("v7fix_clean_slotfill_h1.py")
OVERLAY_SUBMIT_SHA = "9f5bcc5514d895441d0a84c583b43df41957a93fc22a2495e8bb86253ba5fe2d"
DRAWS = 5000


def _novel(ranked: Path, offered: pl.DataFrame, workers: int) -> pl.DataFrame:
    from casmi.cache import cached_values
    from casmi.chem import parse_formula
    from casmi.generate.pipeline import IDENTITY_CACHE, _identities
    from scripts.kaggle.v7fix_clean_append import _match_novel

    schema = pl.read_parquet_schema(ranked)
    # The per-shortlist breakdown is optional here. The exclusion still scans the full pool.
    no_shortlist = pl.DataFrame(schema={key: schema[key] for key in KEYS})
    novel, _, excluded = _match_novel(ranked, no_shortlist, offered, workers)
    if novel.height + excluded != offered.height:
        raise ValueError("every signed clean offer must be retained or matched to the native pool")
    if novel.is_empty():
        return novel.select(*METRIC, "smiles", "formula").with_columns(
            ik14=pl.lit(None, pl.String), source_rank=pl.lit(None, offered.schema["source_rank"]),
        ).select(OFFERS)
    literal = cached_values(IDENTITY_CACHE, novel["smiles"].unique().sort().to_list(), _identities,
                            {"ik14": pl.String, "formula": pl.String, "mono": pl.Float64}, workers, chunk=256)
    joined = novel.join(literal.rename({"formula": "literal_formula"}), on="smiles", how="left", validate="m:1")
    composition = {f: parse_formula(f) for f in set(joined["formula"]) | set(joined["literal_formula"].drop_nulls())}
    if joined["ik14"].null_count() or any(composition.get(a) != composition[b]
                                         for a, b in joined.select("literal_formula", "formula").iter_rows()):
        raise ValueError("signed clean Writer literal identity or formula changed")
    order = offered.select(*METRIC, "source_rank").cast({"qid": schema["qid"]})
    rows = joined.join(order, on=METRIC, how="left", validate="1:1").select(OFFERS).sort("qid", "source_rank")
    collisions = pl.scan_parquet(ranked).select(KEYS).join(rows.select(KEYS).lazy(), on=KEYS, how="semi")
    if (rows.select(KEYS).is_duplicated().any() or rows.null_count().sum_horizontal().item()
            or collisions.limit(1).collect(engine="streaming").height):
        raise ValueError("clean offer duplicates an original exact drawing")
    return rows


def prepare(data: Path, blind: Path, lane: str, rank: Path, out: Path, workers: int) -> None:
    from scripts.specworld.clean_writer_guard_replay import _inputs, _offers

    inputs = Inputs()
    out.parent.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope, TemporaryDirectory(prefix=".np500-prep-", dir=out.parent) as tmp:
        right, perm, store = prewriter.blind_inputs(blind)
        seal = _read(inputs, blind / "manifest.json", prewriter.BLIND_SHA)
        queries = (right if lane == "right" else perm).sort("qid")
        rank_stamp = inputs.bind(rank / "manifest.json")
        rank_proof = _read(inputs, rank_stamp)
        if (rank_proof["format"] != prewriter.FORMAT or rank_proof["lane"] != lane
                or rank_proof["blind_sha256"] != prewriter.BLIND_SHA
                or rank_proof["release_sha256"] != prewriter.RELEASE_SHA
                or rank_proof["queries"] != queries.height):
            raise ValueError("expected the completed frozen ranking on the same signed lane")
        if lane == "right":
            if tuple(rank_proof["stages"]) != prewriter.STAGES:
                raise ValueError("NP500 right prewriter fell back")
        else:
            owner_path = _artifact(inputs, rank, rank_proof, "source-owners.parquet")
            if not pl.read_parquet(owner_path).equals(prewriter.owner_map(right, perm)):
                raise ValueError("NP500 perm ranks changed the official physical donor assignment")
        ranked = _artifact(inputs, rank, rank_proof, "ranked.parquet")
        actual = pl.scan_parquet(ranked).select("qid").unique().sort("qid").collect(engine="streaming")
        if not actual.equals(queries.select("qid")):
            raise ValueError("NP500 ranked candidate owner coverage differs from the signed query tape")

        root = data / GUARD
        inputs.bind(root / "guard-inputs/manifest.json", ROUTES_SHA)
        inputs.bind(root / f"guard-canonical-{lane}/manifest.json", CANONICAL_SHA[lane])
        routes, spectra = _inputs(data, root, inputs)
        if spectra != seal["store_files"] or not store.samefile(Path(routes["raw_store"])):
            raise ValueError("clean issuance used a different physical spectrum store")
        offers = _offers(data, root, lane, routes, spectra, queries, inputs)
        novel = _novel(ranked, offers, workers)

        stage = Path(tmp) / "ready"
        stage.mkdir()
        queries.write_parquet(stage / "queries.parquet")
        novel.write_parquet(stage / "offers.parquet")
        plan = {
            "format": FORMAT, "lane": lane, "queries": queries.height, "ranked": str(ranked), "spectra": str(store),
            "rank": str(rank_stamp), "rank_proof": inputs.digests[str(rank_stamp)],
            "ranked_digest": inputs.digests[str(ranked)], "spectra_digests": spectra,
            "ranked_rows": rank_proof["rows"], "k16": offers.height, "novel": novel.height,
            "excluded_native_pool": offers.height - novel.height, "inputs": inputs.digests,
            "outputs": {name: receipt.file_digest(stage / name) for name in ("queries.parquet", "offers.parquet")},
            "usage": scope.report(),
        }
        receipt.write(stage / "plan.json", plan)
        stage.rename(out)


def _scored(prep: Path, scores: Path, lane: str, inputs: Inputs) -> tuple[dict, dict, dict, dict, pl.DataFrame]:
    plan_path = inputs.bind(prep / "plan.json")
    plan = _read(inputs, plan_path)
    if (plan["format"] != FORMAT or plan["lane"] != lane or plan["queries"] != prewriter.ROSTER_SIZE
            or not plan["inputs"]):
        raise ValueError("unexpected prepared NP500 writer input")
    rank_proof = _read(inputs, Path(plan["rank"]), plan["rank_proof"])
    issued = _read(inputs, scores / "scores.json")
    if (issued["format"] != ASSAY_FORMAT or issued["plan"] != inputs.digests[str(plan_path)]
            or issued["slotfill_source"] != receipt.file_digest(SLOTFILL)
            or issued["issuer_source"] != receipt.file_digest(ISSUER)
            or issued["overlay_submit"]["sha256"] != OVERLAY_SUBMIT_SHA):
        raise ValueError(f"{lane} issued lists must bind this plan and the frozen overlay answer reader")
    report = _read(inputs, _artifact(inputs, scores, issued, "manifest.json"))
    native = report["base"]
    bound = report["inputs"]
    if (report["format"] != "casmi-v7fix-clean-slotfill-v1" or report["source"] != receipt.file_digest(SLOTFILL)
            or report["queries"] != plan["queries"] or report["ranked_rows"] != plan["ranked_rows"]
            or report["clean_offers"] != plan["novel"] or bound["ranked"] != plan["ranked_digest"]
            or bound["queries"] != plan["outputs"]["queries.parquet"]
            or bound["offers"] != plan["outputs"]["offers.parquet"]
            or bound["spectra"] != plan["spectra_digests"] or bound["native_rows"] is not None
            or bound["writer"]["release"]["sha256"] != BUNDLE_SHA or native["policy"] != "slot_fill"
            or min(native["read_share_of_queries"], native["written"]["decoded_queries"] / plan["queries"]) < .5):
        raise ValueError(f"{lane} scorer differed from the planned original v7-fix slot-fill path")
    roster = pl.read_parquet(_artifact(inputs, prep, plan, "queries.parquet")).sort("qid")
    return plan, rank_proof, report, issued, roster


def _issued(scores: Path, report: dict, owners: pl.DataFrame, inputs: Inputs, workers: int) -> dict[str, np.ndarray]:
    from casmi.chem import metric_keys

    guesses = {arm: pl.read_parquet(_artifact(inputs, scores, report, f"{arm}-issued.parquet")).sort("qid")
               for arm in ARMS}
    for arm, frame in guesses.items():
        if (not frame["qid"].equals(owners["qid"]) or frame["smiles"].null_count()
                or not frame["smiles"].list.len().is_between(1, 25).all()):
            raise ValueError(f"{arm} did not issue the full native NP500 query roster")
    literals = sorted({s for frame in guesses.values() for row in frame["smiles"] for s in row})
    keys = dict(zip(literals, np.char.decode(metric_keys(literals, workers), "ascii"), strict=True))
    result = {}
    for arm, frame in guesses.items():
        rr = []
        for truth, row in zip(owners["truth_key"], frame["smiles"], strict=True):
            distinct = list(dict.fromkeys(keys[s] for s in row if keys[s]))
            rr.append(1 / (distinct.index(truth) + 1) if truth in distinct else 0.)
        result[arm] = np.asarray(rr)
    return result


def _active(scores: Path, report: dict, inputs: Inputs) -> pl.DataFrame:
    arms = []
    for arm in ARMS:
        slots = _artifact(inputs, scores, report, f"{arm}-slots.parquet")
        answers = _artifact(inputs, scores, report, f"{arm}-answers.parquet")
        rows = pl.read_parquet(slots, columns=[*KEYS, "smiles"])
        # Use the actual occupied score after refill and read only active slot rows from the full answer tape.
        final = (pl.scan_parquet(answers).select(*KEYS, "score")
                 .join(rows.select(KEYS).lazy(), on=KEYS, how="semi").collect(engine="streaming"))
        rows = rows.join(final, on=KEYS, how="left", validate="1:1").rename({"score": arm})
        if not rows[arm].is_finite().fill_null(False).all():
            raise ValueError(f"{arm} is missing final scores on its active slot rows")
        arms.append(rows)
    base, append = arms
    join = (*KEYS, "smiles")
    if base.join(append.select(join), on=join, how="anti").height:
        raise ValueError("the treatment deleted a native active slot drawing")
    return append.join(base, on=join, how="left", validate="1:1")


def _spearman(right: pl.DataFrame, perm: pl.DataFrame, qids: pl.DataFrame, workers: int) -> tuple[pl.DataFrame, dict]:
    from casmi.chem import keys_sharing

    def metric_scores(lane: pl.DataFrame, other: pl.DataFrame, suffix: str) -> pl.DataFrame:
        keys = keys_sharing(lane["smiles"], other["smiles"], workers, groups=lane["qid"], target_groups=other["qid"])
        return (lane.with_columns(metric_key=pl.Series(np.char.decode(keys, "ascii")))
                .filter(pl.col("metric_key") != "").group_by(METRIC)
                .agg(pl.col(arm).max().alias(arm + suffix) for arm in ARMS))

    pairs = metric_scores(right, perm, "").join(metric_scores(perm, right, "_perm"), on=METRIC, validate="1:1")
    support = {}
    out = qids
    for label, arms in (("fixed", ARMS), ("native_base", ("base",)), ("native_append", ("append",))):
        columns = tuple(col for arm in arms for col in (arm, arm + "_perm"))
        rows = pairs.filter(pl.all_horizontal(pl.col(col).is_finite() for col in columns))
        per = rows.group_by("qid").agg(
            pl.len().alias(f"{label}_keys"),
            *(pl.corr(arm, arm + "_perm", method="spearman").alias(f"{label}_{arm}_rho") for arm in arms),
        )
        rho_columns = [f"{label}_{arm}_rho" for arm in arms]
        usable = per.filter(pl.all_horizontal(pl.col(col).is_finite() for col in rho_columns))
        out = (out.join(per.select("qid", f"{label}_keys"), on="qid", how="left", validate="1:1", maintain_order="left")
               .join(usable.select("qid", *rho_columns), on="qid", how="left", validate="1:1", maintain_order="left")
               .with_columns(pl.col(f"{label}_keys").fill_null(0)))
        support[label] = {"common_finite_keys": rows.height, "owners_with_keys": per.height,
                          "usable_owners": usable.height,
                          "median_rho": {arm: usable[col].median() for arm, col in zip(arms, rho_columns, strict=True)}}
    return out, support


def _resamples(families: np.ndarray) -> list[np.ndarray]:
    _, codes = np.unique(families, return_inverse=True)
    groups = np.split(np.argsort(codes, kind="stable"), np.cumsum(np.bincount(codes))[:-1])
    draws = np.random.default_rng(0).integers(len(groups), size=(DRAWS, len(groups)), dtype=np.int32)
    return [np.concatenate([groups[i] for i in row]) for row in draws]


def _paired(base: np.ndarray, append: np.ndarray, samples: list[np.ndarray], *, median: bool = False) -> dict:
    a, b = np.isfinite(base), np.isfinite(append)
    if not np.array_equal(a, b):
        raise ValueError("paired guard requires the same usable owners in both arms")
    if not a.any():
        return {name: None for name in ("base", "append", "delta", "base_ci95", "append_ci95", "delta_ci95", "allowance")} | {
            "bootstrap_draws": 0, "within_parent_noise": False,
        }
    stat = np.median if median else np.mean
    points = [float(stat(x[a])) for x in (base, append)]
    valid = [i[a[i]] for i in samples]
    ran = np.asarray([(stat(base[i]), stat(append[i])) for i in valid if len(i)])
    base_ci = np.quantile(ran[:, 0], (.025, .975)).tolist()
    append_ci = np.quantile(ran[:, 1], (.025, .975)).tolist()
    delta_ci = np.quantile(ran[:, 1] - ran[:, 0], (.025, .975)).tolist()
    allowance = base_ci[1] - points[0]
    return {"base": points[0], "append": points[1], "delta": points[1] - points[0], "base_ci95": base_ci,
            "append_ci95": append_ci, "delta_ci95": delta_ci, "allowance": allowance, "bootstrap_draws": len(ran),
            "within_parent_noise": delta_ci[1] <= allowance}


def read(data: Path, blind: Path, prep: dict[str, Path], scores: dict[str, Path], out: Path, workers: int) -> None:
    inputs = Inputs()
    out.parent.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope, TemporaryDirectory(prefix=".np500-read-", dir=out.parent) as tmp:
        right, perm, _ = prewriter.blind_inputs(blind)
        seal = _read(inputs, blind / "manifest.json", prewriter.BLIND_SHA)
        completed = {lane: _scored(prep[lane], scores[lane], lane, inputs) for lane in LANES}
        right_plan, _, _, _, _ = completed["right"]
        _, perm_rank, _, _, _ = completed["perm"]
        if perm_rank["right_replay"] != right_plan["rank_proof"]:
            raise ValueError("both lanes must descend from one identical frozen prewriter replay")
        for lane, original in zip(LANES, (right, perm), strict=True):
            if not completed[lane][-1].equals(original.sort("qid")):
                raise ValueError("the writer run changed signed ordered physical acquisitions")

        owners = pl.read_parquet(inputs.bind(blind / "right/queries.parquet", seal["outputs"]["right/queries.parquet"]),
                                 columns=["qid", "molecule_id"])
        truth = pl.read_parquet(inputs.bind(data / TRUTH, TRUTH_SHA), columns=["molecule_id", "key"])
        shelf = data / ROOT / "incumbent-plus/np500-shelf"
        stamp = _read(inputs, shelf / "manifest.json", SHELF_SHA)
        families = pl.read_parquet(_artifact(inputs, shelf, stamp, "queries.parquet"),
                                   columns=["qid", "truth_key", "family"])
        owners = (owners.join(truth.rename({"key": "truth_key"}), on="molecule_id", validate="1:1")
                  .join(families, on=("qid", "truth_key"), validate="1:1").sort("qid"))
        if not owners["qid"].equals(right["qid"].sort()) or owners["family"].null_count():
            raise ValueError("NP500 signed truths and families differ from the physical owner roster")

        rr, active = {}, {}
        for lane in LANES:
            _, _, report, issued, _ = completed[lane]
            rr[lane] = _issued(scores[lane], issued, owners, inputs, workers)
            active[lane] = _active(scores[lane], report, inputs)
        rho, support = _spearman(active["right"], active["perm"], owners.select("qid"), workers)
        samples = _resamples(owners["family"].to_numpy())
        held = _paired(**rr["right"], samples=samples)
        wrong = _paired(**rr["perm"], samples=samples)
        fixed = _paired(rho["fixed_base_rho"].to_numpy(), rho["fixed_append_rho"].to_numpy(), samples, median=True)
        gates = {"right_ci_low_ge_minus_0p01": held["delta_ci95"][0] >= -.01,
                 "perm_mrr_within_parent_noise": wrong["within_parent_noise"],
                 "fixed_rho_within_parent_noise": fixed["within_parent_noise"]}
        stage = Path(tmp) / "ready"
        stage.mkdir()
        rows = {f"{lane}_{arm}_rr": values for lane, per in rr.items() for arm, values in per.items()}
        owners.with_columns(pl.Series(k, v) for k, v in rows.items()).hstack(rho.drop("qid")).write_parquet(
            stage / "paired-owners.parquet",
        )
        report = {
            "format": FORMAT, "scope": "500 blind frozen v7-fix right and official permuted owner lists",
            "queries": owners.height, "families": owners["family"].n_unique(), "planned_bootstrap_draws": DRAWS,
            "right_native_issued_mrr25": held, "perm_native_issued_mrr25": wrong, "fixed_active_slot_rho": fixed,
            "active_slot_support": support, "gates": gates, "passed": all(gates.values()),
            "lanes": {lane: {"novel_to_pool": completed[lane][0]["novel"], "appended": completed[lane][2]["appended"],
                             "active_drawings": {arm: active[lane][arm].count() for arm in ARMS}} for lane in LANES},
            "inputs": inputs.digests, "outputs": {"paired-owners.parquet": receipt.file_digest(stage / "paired-owners.parquet")},
            "source": receipt.file_digest(Path(__file__)), "usage": scope.report(),
        }
        receipt.write(stage / "manifest.json", report)
        stage.rename(out)
    print({key: report[key] for key in ("right_native_issued_mrr25", "perm_native_issued_mrr25", "fixed_active_slot_rho",
                                        "active_slot_support", "gates", "passed")}, flush=True)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    phases = cli.add_subparsers(dest="phase", required=True)
    prep = phases.add_parser("prepare", help="prepare one blind writer lane")
    prep.add_argument("--lane", choices=LANES, required=True)
    prep.add_argument("--rank", type=Path, required=True)
    paired = phases.add_parser("read", help="read signed native writer outputs on both lanes")
    for lane in LANES:
        paired.add_argument(f"--{lane}", type=Path, required=True)
        paired.add_argument(f"--{lane}-score", type=Path, required=True)
    for phase in (prep, paired):
        phase.add_argument("--data", type=Path, required=True)
        phase.add_argument("--blind", type=Path, required=True)
        phase.add_argument("--out", type=Path, required=True)
        phase.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    if not 1 <= args.workers <= min(8, len(os.sched_getaffinity(0))):
        cli.error("--workers must fit the admitted CPU affinity and native cap")
    data, blind, out = map(check_unsealed, (args.data, args.blind, args.out))
    if out.exists():
        raise FileExistsError(out)
    if args.phase == "prepare":
        prepare(data, blind, args.lane, check_unsealed(args.rank), out, args.workers)
    else:
        plans = {lane: check_unsealed(getattr(args, lane)) for lane in LANES}
        scores = {lane: check_unsealed(getattr(args, f"{lane}_score")) for lane in LANES}
        read(data, blind, plans, scores, out, args.workers)


if __name__ == "__main__":
    main()
