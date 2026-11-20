"""Publish a nested physics fit or a fixed internal control, using only already bound native C2 inputs."""

import argparse
import tempfile
from pathlib import Path
from types import SimpleNamespace

import polars as pl

from casmi.cache import locked, write_part
from casmi.chem import hill, parse_formula
from casmi.receipt import file_digest
from casmi.usage import Scope
from scripts.hardneg import physics as ph

ROOT = ph.STUDY / "physics/tier256"
DRAW = ph.STUDY / "c2/draw_split"
PERMANENT = Path("data/aligned/hardneg/physics/v1")
REG = ph.STUDY / "own/registry_v2"
CACHE_FIELDS = (
    "fragment_cache",
    "cache_generation",
    "drawn_graph_cache",
    "graph_generation",
    "overflow_generation",
    "overflow_rows",
    "spectra_namespace",
)


def spec(role, span=None):
    block = {"block_0128_0256": 0, "block_0256_0384": 1}.get(role)
    cohort = DRAW / ({"control64": "controls", "first128": "c2rank"}.get(role, "expansion"))
    native = ph.C2.parent / (role if block is None else "add_0128_1024")
    out = ph.STUDY / "physics/first128" if role == "first128" else ROOT / role
    if span:
        out = out / f"slice{span[0]}_{span[1]}"
    stem = native / "chemistry" / f"{block:05d}" if block is not None else None
    return SimpleNamespace(
        selection=cohort / (role + ".parquet"),
        split=cohort / "split.json",
        native=native,
        block=block,
        native_span=span,
        out=out,
        ordinals=stem.with_suffix(".ordinals.parquet") if stem else native / "ordinals.parquet",
        ordinals_binding=stem.with_suffix(".json") if stem else native / "ordinal_binding.json",
        study=ph.STUDY,
        store=ph.STORE,
    )


def checked_table(path, sign):
    ph.check_file(path, sign)
    return pl.read_parquet(path)


def attempt_policy(bags):
    """Keep every owner, in native order, even when both budgets lack two supported rivals."""
    bags = bags.with_columns(prefix_used=pl.when(pl.col("c2_128") >= 4).then(128).otherwise(512))
    return bags.with_columns(
        usable=pl.when(pl.col("prefix_used") == 128)
        .then(pl.col("c2_128") >= 2)
        .otherwise(pl.col("c2_512") >= 2)
    ).sort("native_qid")


def read_part(args):
    bags, _ = ph.acquire(args)
    bags = bags.rename({"qid": "native_qid"})
    prep = ph.load(args.out / "prepared.json")
    raw = ph.load(args.native / "native.json")
    stems = ph.stamped_inputs(args)
    for k, v in stems.items():
        if prep["inputs"][k] != v:
            raise ValueError(f"physics prepare input changed: {k}")
    # Locate raw chemistry before either the physical formula or union identity guard was applied.
    physical = checked_table(args.out / "views.parquet", prep["outputs"]["views"])
    other = checked_table(args.out / "other.parquet", prep["outputs"]["other"])
    source_ledger = {
        str(args.out / "prepared.json"): file_digest(args.out / "prepared.json"),
        str(args.ordinals): file_digest(args.ordinals),
        str(args.ordinals_binding): file_digest(args.ordinals_binding),
    }
    if args.selection.stem == "first128":
        parent = PERMANENT / "first128/binding.json"
        parent_receipt = ph.load(parent)
        source_ledger[str(parent)] = file_digest(parent)
    refs = {}
    guard = ph.guard(args, bags)
    draws = pl.scan_parquet(args.ordinals).filter(pl.col("bag_id").is_in(bags["bag_id"].to_list()))
    valid = (
        draws.filter(pl.col("chem_status") == "valid")
        .select("bag_id", "smiles", "metric_key", "candidate_formula", "native_hypothesis_formula", "draw")
        .group_by("bag_id", "smiles", "metric_key", "candidate_formula", "native_hypothesis_formula")
        .agg(pl.col("draw").min().alias("first_raw_draw"))
        .collect()
        .join(bags.select("bag_id", "truth_key", truth_formula="formula"), on="bag_id")
    )
    rejected = valid.filter(
        (pl.col("truth_formula") != pl.col("candidate_formula"))
        | (pl.col("truth_formula") != pl.col("native_hypothesis_formula"))
    )
    valid = valid.join(rejected.select("bag_id", "smiles"), on=["bag_id", "smiles"], how="anti")
    denied = valid.join(guard, on="metric_key", how="semi")
    proposals = valid.join(guard, on="metric_key", how="anti").filter(
        pl.col("metric_key") != pl.col("truth_key")
    )
    bags = bags.with_columns(
        decoded=pl.Series([raw["status"][q] == "decoded" for q in bags["native_qid"]]),
        archive=pl.lit(args.native.name),
        source_cohort=pl.lit(args.selection.stem),
    )
    views = physical.group_by("bag_id").agg(pl.col("physical_view").all().alias("all_views"))
    bags = bags.join(views, on="bag_id", validate="1:1")
    count_cols = []
    for n in (128, 512):
        prefix = args.out / f"prefix{n}"
        usage = ph.load(prefix / "usage.json")
        if (
            usage["inputs"]["physics_prepare"] != file_digest(args.out / "prepared.json")
            or usage["inputs"]["ordinals"] != file_digest(args.ordinals)
            or usage["inputs"]["ordinal_receipt"] != file_digest(args.ordinals_binding)
            or usage["inputs"]["attempt_prefix"] != n
        ):
            raise ValueError("mixed raw trajectories or native prefix")
        if args.selection.stem == "first128":
            ph.check_file(prefix / "usage.json", parent_receipt["files"][f"prefix{n}/usage.json"])
        source_ledger[str(prefix / "usage.json")] = file_digest(prefix / "usage.json")
        tables = {
            k: checked_table(prefix / (k + ".parquet"), usage["outputs"][k]) for k in ("roster", "provenance")
        }
        roster = tables["roster"]
        rows = roster.filter(pl.col("channel") == "c2_own").group_by("bag_id").len(f"c2_{n}")
        chem = (
            proposals.filter(pl.col("first_raw_draw") <= n)
            .group_by("bag_id")
            .agg(pl.col("metric_key").n_unique().alias(f"same_formula_wrong_{n}"))
        )
        bags = bags.join(rows, on="bag_id", how="left").join(chem, on="bag_id", how="left")
        count_cols.extend([f"c2_{n}", f"same_formula_wrong_{n}"])
        refs[n] = (tables, {k: usage[k] for k in CACHE_FIELDS})
    bags = bags.with_columns(pl.col(count_cols).fill_null(0))
    bags = attempt_policy(bags)
    other_avail = (
        other.join(bags.select("bag_id", "formula", "truth_key"), on="bag_id")
        .filter(
            pl.col("metric_key") != pl.col("truth_key"),
            pl.col("candidate_formula") == pl.col("formula"),
            pl.col("native_hypothesis_formula") == pl.col("formula"),
        )
        .group_by("bag_id", "channel")
        .agg(pl.col("metric_key").n_unique().alias("n_distinct"))
    )
    return bags, physical, refs, source_ledger, rejected, denied, other_avail


def exposure(attempts, denominator):
    """Check every admitted owner against the signed registry, chemistry, physical acquisition and formula guards."""
    guard_files = {}

    def reg(path, expected):
        frame = checked_table(path, expected)
        guard_files[str(path)] = expected
        return frame

    frozen = DRAW / "controls/split.json"
    cs = ph.load(frozen)
    guard_files[str(frozen)] = file_digest(frozen)
    allfit = DRAW / "expansion/ordered_fit.parquet"
    exp = DRAW / "expansion/split.json"
    strict = DRAW / "c2rank/split.json"
    base = DRAW / "split.json"
    for src in (exp, strict, base):
        ph.check_file(src, cs["inputs"][str(src.absolute())])
        guard_files[str(src)] = file_digest(src)
    fit = reg(allfit, ph.load(exp)["outputs"]["ordered_fit"])
    hold = reg(DRAW / "controls/control64.parquet", cs["outputs"]["control64"])
    registered = hold if attempts["role"].unique().to_list() == ["control"] else fit
    if not attempts["bag_id"].equals(registered["bag_id"].head(len(attempts))):
        raise ValueError("attempted acquisitions are not the whole contiguous frozen prefix")
    if registered is hold and len(attempts) != 64:
        raise ValueError("control must include every reserved acquisition")
    field = ["bag_id", "mol_id", "spectra", "formula", "truth_key", "truth_smiles", "pack_rows"]
    original = reg(REG / "bags.parquet", cs["inputs"][str(REG / "bags.parquet")])
    sel = registered.head(len(attempts)).select(*field, "hill_formula", "fold", "e180")
    if sel.join(original.select(field), on=field, how="anti").height:
        raise ValueError("changed physical scans, target or pack views")
    if attempts.join(sel.select(field[:-1]), on=field[:-1], how="anti").height:
        raise ValueError("physics attended a different native spectrum bag")
    targets = (
        pl.scan_parquet("data/corpus/structures.parquet")
        .select("mol_id", "smiles", "key", "formula")
        .filter(pl.col("mol_id").is_in(attempts["mol_id"].to_list()))
        .collect()
        .rename({"smiles": "truth_smiles", "key": "truth_key"})
    )
    if sel.join(targets, on=["mol_id", "truth_smiles", "truth_key", "formula"], how="anti").height:
        raise ValueError("signed target chemistry does not match its indexed exact corpus drawing")
    guard_files["data/corpus/structures.parquet"] = file_digest(Path("data/corpus/structures.parquet"))
    suppressed = reg(
        DRAW / "c2rank/protected_formulas.parquet", ph.load(strict)["outputs"]["protected_formulas"]
    )
    masked = reg(DRAW / "protected_keys.parquet", ph.load(base)["outputs"]["protected_keys"])
    excluded = reg(REG / "excluded_keys.parquet", cs["inputs"][str(REG / "excluded_keys.parquet")])
    blocked = reg(REG / "excluded_spectra.parquet", cs["inputs"][str(REG / "excluded_spectra.parquet")])
    denied = set(masked["key"]) | set(excluded["metric_key"])
    normalized = [hill(parse_formula(v)) for v in sel["formula"]]
    if (
        sel["hill_formula"].to_list() != normalized
        or set(normalized) & set(suppressed["hill_formula"])
        or set(denominator["spectrum_row"]) & set(blocked["spectrum_row"])
        or set(sel["truth_key"]) & denied
    ):
        raise ValueError("protected formula, target or physical scan in attempted denominator")
    if registered is not hold and (
        set(sel["hill_formula"]) & set(hold["hill_formula"])
        or set(sel["truth_key"]) & set(hold["truth_key"])
        or set(denominator["spectrum_row"]) & set(hold["spectra"].explode(empty_as_null=False))
    ):
        raise ValueError("control/fit exposure overlaps")
    if (
        cs["fit_2048_key_overlap"]
        or cs["fit_2048_normalized_formula_overlap"]
        or cs["fit_2048_direct_or_group_copy_overlap"]
    ):
        raise ValueError("protected control appears in a registered fit acquisition")
    guard_files[str(ph.STORE / "rounds/00000000/exclusions.json")] = file_digest(
        ph.STORE / "rounds/00000000/exclusions.json"
    )
    if registered is not hold:
        # Enforce the fixed control truth exclusion on all emitted physical pairs, as well as on owners.
        denied.update(hold["truth_key"])
    return sel.select("bag_id", "pack_rows", "hill_formula", "fold", "e180"), denied, guard_files


def merge_bank(parts, attempts, slots, dest, mode, prohibited, side):
    accepted = attempts.filter("usable")
    tables = {k: [] for k in ("roster", "provenance")}
    bases = []
    for _, _, refs, *_ in parts:
        for n in (128, 512):
            if mode != "adaptive" and mode != f"prefix{n}":
                continue
            subset = accepted.filter(pl.col("prefix_used") == n) if mode == "adaptive" else accepted
            t, basis = refs[n]
            bases.append(basis)
            for k, frame in t.items():
                tables[k].append(frame.join(subset.select("bag_id"), on="bag_id", how="semi"))
    if any(x != bases[0] for x in bases):
        raise ValueError("incompatible graph or fragment generations; rebind the archive")
    all_rows = pl.concat(tables["roster"], how="vertical_relaxed").drop("qid", "drawing_id")
    roster, drawings = reindex(all_rows, attempts)
    provenance = pl.concat(tables["provenance"], how="vertical_relaxed").sort(
        "bag_id", "metric_key", "channel", "rank"
    )
    assess = attempts.select("bag_id", r2_assessed=pl.col("source_cohort") == "first128")
    alignment = (
        roster.select("bag_id", "metric_key", "smiles", "graph_sid", "is_true", "channel")
        .join(assess, on="bag_id", validate="m:1")
        .join(side, on=["bag_id", "metric_key", "smiles"], how="left", validate="1:1")
        .join(
            side.select("bag_id", "metric_key").unique().with_columns(side_key=pl.lit(True)),
            on=["bag_id", "metric_key"],
            how="left",
            validate="m:1",
        )
        .with_columns(
            pl.when("r2_assessed").then(pl.col("side_key").fill_null(False)).otherwise(None).alias("side_key")
        )
    )
    if alignment.filter(
        (pl.col("side_graph_sid") != pl.col("graph_sid"))
        | (~pl.col("r2_assessed") & pl.col("feature_row").is_not_null())
    ).height:
        raise ValueError("guarded native side contains a conflicting drawing or acquisition")
    if (
        roster["metric_key"].is_in(sorted(prohibited)).any()
        or provenance["metric_key"].is_in(sorted(prohibited)).any()
        or roster.filter(pl.col("formula") != pl.col("candidate_formula")).height
    ):
        raise ValueError("chemistry/identity exposure in selected physical records")
    bags = attempts.join(roster.select("bag_id").unique(), on="bag_id", how="semi")
    views = slots.join(bags.select("bag_id"), on="bag_id", how="semi").sort("bag_id", "slot")
    request = roster.select("bag_id", "row", "graph_sid", "drawing_id").join(
        views.select("bag_id", "slot", "spectrum_row", "condition_id", "physical_view"), on="bag_id"
    )
    if not request["physical_view"].all() or len(request) != roster["spectrum_rows"].list.len().sum():
        raise ValueError("missing selected drawing/acquisition pairs")
    from scripts.physics.fragment_bank import bind_views

    true_requests, _, view_refs = bind_views(roster)
    if len(true_requests) != request.select("row", "spectrum_row").n_unique() or min(view_refs) < 0:
        raise ValueError("physics fragment_bank sees a different request set")
    dest.mkdir()
    output = {}
    for k, f in (
        ("roster", roster),
        ("r2_alignment", alignment),
        ("bags", bags),
        ("drawings", drawings),
        ("provenance", provenance),
        ("views", views),
        ("requests", request),
    ):
        path = dest / (k + ".parquet")
        write_part(f, path)
        output[k] = file_digest(path)
    receipt = bases[0] | {
        "outputs": output,
        "attempted_owners": len(attempts),
        "usable_in_bank": len(bags),
        "pairs": len(roster),
        "r2_exact": alignment["feature_row"].count(),
        "r2_assessed": alignment["r2_assessed"].sum(),
        "unique_drawings": len(drawings),
        "unique_scans": views["spectrum_row"].n_unique(),
        "unique_draw_scan": len(true_requests),
        "graph_conditions": request.select("graph_sid", "condition_id").n_unique(),
        "by_source": roster.group_by("channel")
        .agg(pl.len(), pl.col("bag_id").n_unique().alias("bags"))
        .sort("channel")
        .to_dicts(),
    }
    ph.seal(dest / "usage.json", receipt)
    return {k: v for k, v in receipt.items() if k not in CACHE_FIELDS and k != "outputs"}


def reindex(rows, attempts):
    drawings = rows.select("smiles", "row", "graph_sid").unique().sort("smiles").with_row_index("drawing_id")
    if any(drawings[c].is_duplicated().any() for c in ("row", "graph_sid", "smiles")):
        raise ValueError("one physical drawing maps to multiple archive identities")
    roster = (
        rows.join(attempts.select("bag_id", "qid"), on="bag_id", validate="m:1")
        .join(drawings, on=["smiles", "row", "graph_sid"], validate="m:1")
        .sort("qid", "drawing_id")
    )
    if (
        roster.select("qid", "drawing_id").is_duplicated().any()
        or roster.select("qid", "metric_key").is_duplicated().any()
    ):
        raise ValueError("physically duplicated roster")
    return roster, drawings


def publish(role, spans):
    sources = (
        [spec("control64")]
        if role == "control64"
        else [spec("first128"), spec("block_0128_0256"), *(spec("block_0256_0384", s) for s in spans)]
    )
    for i, span in enumerate(spans):
        if span[0] != (0 if i == 0 else spans[i - 1][1]) or span[1] <= span[0]:
            raise ValueError("physical slices must form a contiguous raw prefix")
    out = PERMANENT / ("control64" if role == "control64" else "fit256")
    with locked(out.parent / ("." + out.name + ".lock")):
        if out.exists():
            binding = ph.load(out / "binding.json")
            if binding.get("raw_spans") != spans:
                raise ValueError("a different frozen cohort already owns this role")
            for k, v in binding["outputs"].items():
                ph.check_file(out / k, v)
            return binding
        with Scope(whole=True) as scope, tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            dest = Path(tmp) / "ready"
            dest.mkdir()
            parts = [read_part(src) for src in sources]
            attempts = pl.concat([p[0] for p in parts], how="vertical_relaxed").with_row_index("qid")
            if role == "fit256" and (attempts["usable"].sum() != 256 or not attempts["usable"].item(-1)):
                raise ValueError("fit must stop on the 256th usable owner")
            slots = pl.concat([p[1] for p in parts], how="vertical_relaxed")
            more, denied, guard_files = exposure(attempts, slots)
            attempts = attempts.join(more, on="bag_id", validate="1:1", maintain_order="left")
            # Record target failures on zero-yield acquisitions using already registered drawn structures.
            truth_records, _ = ph.physical_records(attempts.select(smiles="truth_smiles").unique(), 2)
            attempts = attempts.join(
                truth_records.select(
                    truth_smiles="smiles",
                    truth_fragment_status="fragment_status",
                    truth_graph_ok="graph_ok",
                    truth_fragment_row="row",
                    truth_graph_sid="graph_sid",
                ),
                on="truth_smiles",
                validate="m:1",
                maintain_order="left",
            )
            attempts = attempts.with_columns(
                outcome=pl.when(pl.col("usable"))
                .then(pl.lit("usable"))
                .when(~pl.col("decoded"))
                .then(pl.lit("no_raw_decode"))
                .when(~pl.col("all_views"))
                .then(pl.lit("incomplete_acquisition"))
                .when(~pl.col("truth_graph_ok") | (pl.col("truth_fragment_status") != 0))
                .then(pl.lit("unsupported_target"))
                .otherwise(pl.lit("below_two_supported_c2"))
            )
            outputs = {
                "attempts": attempts,
                "attempt_views": slots,
                "formula_mismatches": pl.concat([p[4] for p in parts], how="vertical_relaxed").select(
                    "bag_id",
                    "first_raw_draw",
                    "candidate_formula",
                    "native_hypothesis_formula",
                    "truth_formula",
                ),
                "protected_c2_proposals": pl.concat([p[5] for p in parts], how="vertical_relaxed").select(
                    "bag_id",
                    "first_raw_draw",
                    "candidate_formula",
                    "native_hypothesis_formula",
                    "truth_formula",
                ),
                "other_available": pl.concat([p[6] for p in parts], how="vertical_relaxed"),
            }
            for k, frame in outputs.items():
                write_part(frame, dest / (k + ".parquet"))
            side_dir = ph.STORE / "sides/c2rank_first128_r2_guarded"
            first128 = ph.load(PERMANENT / "first128/binding.json")
            ph.check_file(side_dir / "side.json", first128["inputs"]["side"])
            side, side_rows = ph.side_alignment(side_dir)
            ph.check_file(side_rows, first128["inputs"]["r2_cands"])
            banks = {
                m: merge_bank(parts, attempts, slots, dest / m, m, denied, side)
                for m in ("adaptive", "prefix128", "prefix512")
            }
            ledger = {k: v for p in parts for k, v in p[3].items()}
            result = {
                "role": role,
                "external_split": "TRAIN",
                "internal_role": "control" if role == "control64" else "fit",
                "raw_spans": spans,
                "inputs": ledger,
                "exposures": guard_files,
                "builder": file_digest(Path(__file__)),
                "first128_physics": file_digest(PERMANENT / "first128/binding.json"),
                "guarded_r2_side": file_digest(side_dir / "side.json"),
                "guarded_r2_candidates": file_digest(side_rows),
                "physics_builder": file_digest(Path(ph.__file__)),
                "attempted": len(attempts),
                "decoded": attempts["decoded"].sum(),
                "attempted_scans": slots["spectrum_row"].n_unique(),
                "scope": scope.report(),
                "banks": banks,
                "early_stop_at_four": True,
                "budget_rule": "Keep the original 128-attempt roster when it retained at least four C2 wrongs. Otherwise use the 512-attempt roster. Every acquisition in the declared prefix is retained in attempts.",
                "native_gpu_s": 0,
                "source_semantics": "The historic edit source used owner-fingerprint seeds. Same-formula and union identity checks precede the physical ranking; other_available counts only signed actual prior sources.",
                "outputs": {
                    str(p.relative_to(dest)): file_digest(p) for p in sorted(dest.rglob("*")) if p.is_file()
                },
            }
            result["scope"] = scope.report()
            ph.seal(dest / "binding.json", result)
            dest.rename(out)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("role", choices=["fit256", "control64"])
    ap.add_argument("--span", nargs=2, action="append", type=int, default=[])
    args = ap.parse_args()
    result = publish(args.role, args.span)
    print(result["role"], result["attempted"], result["banks"]["adaptive"])
