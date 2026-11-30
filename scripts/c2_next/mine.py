"""Mine final-order rivals and raw acquisition pointers from one signed V4 fold.

The teacher bundle binds a predeclared shortlist of (qid, metric_key, formula,
smiles) rows including every truth. Forward and Stage 1 score each row, and
the Writer's finite scores and explicit structural exclusions partition the
same rows. Join by exact metric key within physical owner.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.aligned.feedback_contract import require_digest
from casmi.specworld.data import check_unsealed
from scripts.specworld.fragment_reader_roster import ROOT, V4, FoldRoster, open_fold

KEYS = ["qid", "metric_key"]
DRAWING = [*KEYS, "formula", "smiles"]
ROLES = ("c2", "forward", "stage1")
TEACHER_FORMAT = "casmi-c2-next-teachers-v2"
OUTPUT_FORMAT = "casmi-c2-next-mined-fold-v2"
ROSTER_SHA256 = "5ca2e6ab882f144d214c5eb04fe20c93d76c0363a3e73db43d74cf3ceaaf1c63"
NATIVE_DRAWINGS = {"bytes": 18689694, "sha256": "31044efea4b0170fecc6566dd93699b0c382f4fe6132e77d6965910e0511f765"}
RAW_ADDUCTS = {"bytes": 206, "sha256": "154a3879e57401fd0c7229edbfcfa232cbde5903c299003a767072d74b0eadb6"}
WRITER_CHECKPOINT = "8bed6d3381a0c9372ab2792330ca34e14d4ce29db7ae7096719aef08c4cf108b"
FORWARD_CHECKPOINT = "f6bc19850481ab8b46c29cc65816e1f1a4742702b9f3343c1b8f93c66b15a7be"
V7_SCOPE = "family/copy-out-of-fold V7 spectral posterior (length-normalized)"
DEFAULT_WEIGHTS = (2., 1., 1.)
CE_COLUMNS = [f"ce_{i}" for i in range(6)]
CONDITIONS = ["adduct", "domain", "high_res", "mode", *CE_COLUMNS]


def _key_rows(frame: pl.DataFrame, name: str) -> pl.DataFrame:
    if (not frame.schema["qid"].is_integer() or frame.schema["metric_key"] != pl.String
            or any(frame.select(KEYS).null_count().row(0))
            or frame["metric_key"].str.len_bytes().ne(14).any()
            or frame.select(KEYS).is_duplicated().any()):
        raise ValueError(f"{name} has invalid or repeated candidate identities")
    return frame.with_columns(pl.col("qid").cast(pl.Int64))


def rank_rivals(
    roster: FoldRoster, truth_drawings: pl.DataFrame, shortlist: pl.DataFrame, teachers: dict[str, pl.DataFrame], *,
    unsupported: pl.DataFrame, weights: tuple[float, ...] = DEFAULT_WEIGHTS, max_rivals: int = 4,
    near_margin: float = .5,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Mine on the common teacher support and retain owners outside it."""
    if (set(teachers) != set(ROLES) or len(weights) != len(ROLES)
            or not all(w > 0 and np.isfinite(w) for w in weights) or max_rivals < 1
            or not np.isfinite(near_margin) or near_margin < 0):
        raise ValueError("require all three teacher roles with positive weights and a valid mining budget")
    owners = roster.owners.select("qid", "truth_key", "formula", "fold")
    truth = owners.select("qid", metric_key="truth_key")
    shortlist = _key_rows(shortlist.select(DRAWING), "shortlist")
    if any(shortlist.null_count().row(0)) or truth_drawings.join(shortlist, on=DRAWING, how="anti").height:
        raise ValueError("shortlist must contain every signed exact truth drawing")
    proposals = roster.negatives.select(*DRAWING, "source_flags")
    negatives = (shortlist.join(truth, on=KEYS, how="anti")
                 .join(proposals, on=DRAWING, how="left", validate="1:1"))
    if negatives["source_flags"].null_count():
        raise ValueError("shortlist contains a drawing outside the signed same-formula offers")

    unsupported = _key_rows(
        unsupported.select(*DRAWING, "reason", "is_truth", "canonical", "formula_supported"), "Writer unsupported",
    )
    rejected = (unsupported.join(truth.with_columns(truth=pl.lit(True)), on=KEYS, how="left", validate="1:1")
                .with_columns(pl.col("truth").fill_null(False)))
    valid_reason = (
        ((pl.col("reason") == "canonical_spelling") & ~pl.col("canonical") & pl.col("formula_supported"))
        | ((pl.col("reason") == "formula_vocabulary") & ~pl.col("formula_supported"))
    )
    if (any(rejected.schema[name] != pl.Boolean for name in ("is_truth", "canonical", "formula_supported"))
            or rejected.schema["reason"] != pl.String or any(rejected.null_count().row(0))
            or not rejected.select(valid_reason.all()).item()
            or not rejected["is_truth"].equals(rejected["truth"])
            or rejected.join(shortlist, on=DRAWING, how="anti").height):
        raise ValueError("Writer exclusions must explicitly identify exact unsupported slate rows and truth roles")
    supported = shortlist.select(KEYS).join(rejected, on=KEYS, how="anti")
    scored = shortlist.select(KEYS)
    for role in ROLES:
        table = _key_rows(teachers[role].select(*KEYS, "score"), role)
        expected = supported if role == "c2" else shortlist
        score = table["score"]
        if (len(table) != len(expected) or not score.dtype.is_numeric()
                or score.null_count() or not score.is_finite().all()):
            raise ValueError(f"{role} must have one finite scalar per row of its declared shortlist support")
        if expected.join(table, on=KEYS, how="anti").height:
            raise ValueError(f"{role} does not cover the exact declared shortlist identities")
        scored = scored.join(table.with_columns(pl.col("score").cast(pl.Float64)).rename({"score": role}),
                             on=KEYS, how="inner", validate="1:1")
    scored = scored.join(supported.join(truth, on=KEYS, how="semi").select("qid"), on="qid", how="semi")

    def standardize(role: str) -> pl.Expr:
        column = pl.col(role)
        spread = column.std(ddof=0).over("qid")
        return pl.when(spread > 0).then((column - column.mean().over("qid")) / spread).otherwise(0.)

    blend = pl.sum_horizontal(w * standardize(role) for role, w in zip(ROLES, weights, strict=True))
    ranked = (scored.with_columns(incumbent_score=blend)
              .sort("qid", "incumbent_score", "metric_key", descending=[False, True, False])
              .with_columns(incumbent_rank=pl.int_range(1, pl.len() + 1, dtype=pl.UInt32).over("qid")))
    if not ranked["incumbent_score"].is_finite().all():
        raise ValueError("teacher blend produced nonfinite ranks")
    own = ranked.join(truth, on=KEYS, how="semi").select(
        "qid", truth_rank="incumbent_rank", truth_score="incumbent_score")
    rivals = (ranked.join(negatives, on=KEYS, how="inner", maintain_order="left", validate="1:1")
              .join(own, on="qid", maintain_order="left", validate="m:1")
              .with_columns(margin=pl.col("incumbent_score") - pl.col("truth_score"),
                            above_truth=pl.col("incumbent_rank") < pl.col("truth_rank"))
              .filter(pl.col("margin") >= -near_margin)
              .group_by("qid", maintain_order=True).head(max_rivals)
              .select(*KEYS, "smiles", "source_flags", "incumbent_rank", "margin", "above_truth", *ROLES))
    owners = (owners.join(own, on="qid", how="left", maintain_order="left", validate="1:1")
              .join(rivals.group_by("qid").len(name="rival_count"), on="qid", how="left",
                    maintain_order="left", validate="1:1")
              .join(rejected.filter(~pl.col("is_truth")).group_by("qid").len(name="q_unsupported_rivals"),
                    on="qid", how="left", maintain_order="left", validate="1:1")
              .with_columns(truth_q_supported=pl.col("truth_score").is_not_null(),
                            rival_count=pl.col("rival_count").fill_null(0),
                            q_unsupported_rivals=pl.col("q_unsupported_rivals").fill_null(0)))
    return owners, rivals


def reciprocal_partners(owners: pl.DataFrame, rivals: pl.DataFrame, conditions: pl.DataFrame) -> pl.DataFrame:
    """Match mutual hard rivals on at least one shared known acquisition condition."""
    anchors = owners.select("qid", "truth_key", "formula", "component_key")
    partner = anchors.select("formula", metric_key="truth_key", donor_qid="qid", donor_component="component_key")
    directed = (rivals.select(*KEYS, "margin").join(anchors, on="qid", validate="m:1")
                .join(partner, on=["metric_key", "formula"])
                .filter(pl.col("component_key") != pl.col("donor_component"))
                .select("qid", "donor_qid", "margin"))
    mutual = (directed.filter(pl.col("qid") < pl.col("donor_qid"))
              .join(directed.select(qid="donor_qid", donor_qid="qid", reverse_margin="margin"),
                    on=["qid", "donor_qid"], validate="1:1")
              .with_columns(priority=pl.min_horizontal("margin", "reverse_margin")))
    common = (mutual.select("qid", "donor_qid").join(conditions, on="qid")
              .join(conditions.rename({"qid": "donor_qid"}), on=["donor_qid", *CONDITIONS], nulls_equal=True)
              .select("qid", "donor_qid").unique())
    eligible = mutual.join(common, on=["qid", "donor_qid"], how="semi").sort(
        "priority", "qid", "donor_qid", descending=[True, False, False])
    matched = {}
    for qid, donor in eligible.select("qid", "donor_qid").iter_rows():
        if qid not in matched and donor not in matched:
            matched[qid], matched[donor] = donor, qid
    return pl.DataFrame(
        {"qid": list(matched), "reciprocal_qid": list(matched.values())}, schema={"qid": pl.Int64, "reciprocal_qid": pl.Int64},
    )


def bind_donors(owners, rivals, physical, conditions, broad_pairs):
    reciprocal = reciprocal_partners(owners, rivals, conditions)
    owners = (owners.join(reciprocal, on="qid", how="left", validate="1:1")
              .join(broad_pairs, on="qid", how="left", validate="1:1")
              .with_columns(donor_qid=pl.coalesce("reciprocal_qid", "swap_qid")).drop("swap_qid"))
    owners = owners.join(owners.select(donor_qid="qid", donor_key="truth_key"), on="donor_qid",
                         how="left", validate="m:1").sort("qid")
    right = physical.select("qid", scan_qid="qid", scan="scan", role=pl.lit("right"))
    wrong = (owners.filter(pl.col("donor_qid").is_not_null()).select("qid", scan_qid="donor_qid")
             .join(physical.rename({"qid": "scan_qid"}), on="scan_qid").with_columns(role=pl.lit("wrong")))
    return owners, pl.concat([right, wrong]).sort("qid", "role", "scan")


def open_truth_drawings(data: Path, roster: FoldRoster) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Resolve native V4 graph rows to their existing exact spellings."""
    manifest = require_digest(check_unsealed(data / V4 / "manifest.json"), roster.binding["v4"])
    seal = json.loads(manifest.read_text())
    member_path = require_digest(check_unsealed(manifest.with_name("members.parquet")), seal["outputs"]["members.parquet"])
    members = (pl.scan_parquet(member_path).select(qid="mol_id", formula="formula", row="row", spectra="spectra")
               .join(roster.owners.select("qid", "formula").lazy(), on=["qid", "formula"], how="semi").collect())
    literal = require_digest(check_unsealed(data / "e2s/kmine2/smiles.parquet"), NATIVE_DRAWINGS)
    native = (pl.scan_parquet(literal).select("row", "smiles")
              .join(members.select("row").unique().lazy(), on="row", how="semi").collect(engine="streaming"))
    draws = (roster.owners.select("qid", "formula", metric_key="truth_key")
             .join(members.drop("spectra"), on=["qid", "formula"], how="left", validate="1:1")
             .join(native, on="row", how="left", validate="m:1").select(DRAWING))
    if draws["smiles"].str.len_bytes().fill_null(0).eq(0).any():
        raise ValueError("signed V4 owner has no exact native truth spelling")
    blocked_path = require_digest(check_unsealed(manifest.with_name("blocked-copy-scans.npy")),
                                  seal["outputs"]["blocked-copy-scans.npy"])
    physical = (members.select("qid", scan="spectra").explode("scan", empty_as_null=False)
                .sort("qid", "scan"))
    blocked = np.load(blocked_path, allow_pickle=False)
    if (physical["scan"].null_count() or physical["scan"].is_duplicated().any()
            or np.isin(physical["scan"].to_numpy(), blocked).any()):
        raise ValueError("V4 raw truth history has an incomplete or copy-embargoed physical acquisition")
    return draws, physical


def open_physical(data: Path, roster: FoldRoster, fold: int, member_scans: pl.DataFrame):
    """Bind the full raw physical bags and the existing acquisition-matched fallback."""
    from scripts.specworld.union_spectrum_views import open_v4_slots

    routes = data / ROOT / "family-routes"
    slots, binding = open_v4_slots(data / ROOT / "formula-recipients", routes, fold)
    manifest = require_digest(check_unsealed(routes / "manifest.json"), roster.binding["route"])
    seal = json.loads(manifest.read_text())
    roles_file = require_digest(check_unsealed(routes / "keys.parquet"), seal["outputs"]["keys.parquet"])
    roles = pl.read_parquet(roles_file, columns=["qid", "fold", "metric_key", "component_key"]).filter(pl.col("fold") == fold)
    scans_file = require_digest(check_unsealed(routes / "routes.parquet"), seal["outputs"]["routes.parquet"])
    physical = (pl.scan_parquet(scans_file).filter(pl.col("fold") == fold)
                .select(qid="mol_id", scan="scan", truth_key="metric_key").collect())
    authorized = roster.owners.select("qid", "truth_key")
    if (not roles.select("qid", truth_key="metric_key").sort("qid").equals(authorized.sort("qid"))
            or physical["scan"].is_duplicated().any()
            or not physical.select("qid", "truth_key").unique().sort("qid").equals(authorized.sort("qid"))
            or not physical.select("qid", "scan").sort("qid", "scan").equals(member_scans)):
        raise ValueError("physical acquisitions disagree with the signed candidate owners and keys")
    # The registered digest binds the same copy-closed scan source as the donor ledger.
    raw = check_unsealed(Path(binding["raw"]))
    for name, identity in binding["physical"].items():
        path = check_unsealed(raw / name)
        if name == "adducts.txt":
            require_digest(path, RAW_ADDUCTS)
        elif not receipt.matches_file_identity(path, identity):
            raise ValueError(f"signed physical file changed: {name}")
    meta = (pl.scan_parquet(raw / "meta.parquet").with_row_index("scan")
            .select(pl.col("scan").cast(pl.Int64), pl.col("mol_id").cast(pl.Int64).alias("scan_owner"),
                    "adduct", "domain", "high_res", "mode").collect())
    meta = physical.join(meta, on="scan", validate="1:1", how="left")
    if meta.filter((pl.col("qid") != pl.col("scan_owner")).fill_null(True)).height:
        raise ValueError("raw scan belongs to another owner")
    energy = np.load(raw / "ce.npy", mmap_mode="r", allow_pickle=False)[meta["scan"].to_numpy()]
    if energy.shape != (len(meta), len(CE_COLUMNS)):
        raise ValueError("unexpected native collision-energy vector")
    conditions = (meta.hstack(pl.DataFrame(energy, schema=CE_COLUMNS, orient="row").with_columns(
        pl.when(pl.all().is_finite()).then(pl.all()).otherwise(None).name.keep()))
                  .filter(pl.col("adduct").is_not_null() & pl.col("domain").is_not_null() & (pl.col("domain") != "unknown")
                          & pl.col("high_res").is_not_null() & pl.col("mode").is_not_null()
                          & pl.any_horizontal(pl.col(*CE_COLUMNS).is_finite()))
                  .select("qid", *CONDITIONS).unique())
    return (roles.select("qid", "component_key"), physical.select("qid", "scan"), conditions,
            slots.select("qid", "swap_qid").unique(),
            {**binding, "full_scan_routes": seal["outputs"]["routes.parquet"], "truth_spellings": NATIVE_DRAWINGS,
             "adduct_vocabulary": RAW_ADDUCTS})


def open_teachers(root: Path, expected_sha: str, fold: int, roster: FoldRoster, physical: dict):
    path = check_unsealed(root / "manifest.json")
    stamp = receipt.file_digest(path)
    seal = json.loads(path.read_text())
    if (stamp["sha256"] != expected_sha or seal.get("format") != TEACHER_FORMAT or seal.get("fold") != fold
            or seal.get("roster") != roster.binding or seal.get("full_scan_routes") != physical.get("full_scan_routes")
            or set(seal.get("producers", {})) != set(ROLES)):
        raise ValueError("teacher bundle must use the pinned receipt, candidate and physical routes, and all three producer roles")
    producers = seal["producers"]
    for role, producer in producers.items():
        if producer.get("role") != role or not producer.get("name") or producer.get("zero_exposure") is not True:
            raise ValueError(f"{role} lacks its explicitly admitted producer identity")
        require_digest(check_unsealed(Path(producer["receipt"])), producer["digest"])

    def read(name):
        return pl.read_parquet(require_digest(check_unsealed(Path(seal["paths"][name])), seal["outputs"][name]))
    scores = {role: read(f"{role}.parquet") for role in ROLES}
    unsupported = read("unsupported.parquet")
    if len(unsupported) != seal["q_unsupported"] or len(scores["c2"]) != seal["q_scored"]:
        raise ValueError("Writer support counts differ from the sealed score and exclusion tapes")
    return read("shortlist.parquet"), scores, unsupported, stamp, producers


def seal_teachers(data: Path, slate: Path, writer: Path, forward: Path, fold: int, out: Path) -> dict:
    """Bind the three producer receipts and their common exact slate without copying tapes."""
    data, slate, writer, forward, out = map(check_unsealed, (data, slate, writer, forward, out))
    if out.exists():
        raise FileExistsError(out)
    if fold not in range(4):
        raise ValueError("require one of the four signed V4 fit folds")
    role_root = data / ROOT
    roster_path = check_unsealed(role_root / "specreader-hard-negatives/packed/manifest.json")
    root = receipt.file_digest(roster_path)
    if root["sha256"] != ROSTER_SHA256:
        raise ValueError("cannot combine scores from an unsigned V4 roster")
    fold_ref = json.loads(roster_path.read_text())["parts"][fold]["manifest"]
    v4_path = check_unsealed(data / V4 / "manifest.json")
    route_path = check_unsealed(role_root / "family-routes/manifest.json")
    roster = {"manifest": fold_ref, "v4": receipt.file_digest(v4_path), "route": receipt.file_digest(route_path)}
    routes = json.loads(route_path.read_text())["outputs"]["routes.parquet"]

    manifests = {role: check_unsealed(directory / "manifest.json") for role, directory in (
        ("c2", writer), ("forward", forward), ("stage1", slate),
    )}
    specs = {role: json.loads(path.read_text()) for role, path in manifests.items()}
    q, f, s = (specs[role] for role in ROLES)
    if any(spec.get("fold") != fold for spec in specs.values()):
        raise ValueError("teacher receipts target different V4 folds")
    shortlist_path = check_unsealed(slate / "slate.parquet")
    shortlist = receipt.file_digest(shortlist_path)
    if (s.get("format") != "casmi-c2-next-teacher-slate-v1" or s.get("roster") != roster
            or s.get("stage1") != V7_SCOPE or s.get("outputs", {}).get(shortlist_path.name) != shortlist):
        raise ValueError("Stage-1 does not bind the exact signed cross-fitted V7 slate")
    if (q.get("format") != "casmi-c2-next-writer-v5-q-v1" or q.get("checkpoint", {}).get("sha256") != WRITER_CHECKPOINT
            or q.get("inputs", {}).get(str(shortlist_path)) != shortlist):
        raise ValueError("c2 does not bind the same slate and admitted clean Writer V5 checkpoint")
    if (f.get("format") != "casmi-c2-next-forward-teacher-v1" or f.get("checkpoint", {}).get("sha256") != FORWARD_CHECKPOINT
            or f.get("slate") != shortlist or f.get("roles", {}).get("root") != root
            or f.get("roles", {}).get("fold") != fold_ref or f.get("fit", {}).get("corpus") != roster["v4"]):
        raise ValueError("Forward does not bind the same slate and admitted stock Forward-v4.0 checkpoint")
    if (q["candidates"] != f["cells"] or f["cells"] != s["owners"] + s["rivals"]
            or q["owners"] != f["owners"] or f["owners"] != s["owners"]
            or min(q["scored"], q["unsupported"]) < 0 or q["scored"] + q["unsupported"] != q["candidates"]):
        raise ValueError("teacher receipts disagree on the sealed candidate and owner population")
    names = ("clean Writer V5 canonical q", "stock Forward-v4.0 likelihood", V7_SCOPE)
    producers = {
        role: {"role": role, "name": name, "zero_exposure": True, "recipient_oof": role == "stage1",
               "receipt": str(manifests[role]), "digest": receipt.file_digest(manifests[role])}
        for role, name in zip(ROLES, names, strict=True)
    }
    outputs = {
        "shortlist.parquet": shortlist, "c2.parquet": q["outputs"]["c2.parquet"],
        "unsupported.parquet": q["outputs"]["unsupported.parquet"],
        "forward.parquet": f["output"], "stage1.parquet": s["outputs"]["stage1.parquet"],
    }
    paths = {"shortlist.parquet": str(shortlist_path)}
    for role, path in manifests.items():
        name = f"{role}.parquet"
        paths[name] = str(require_digest(check_unsealed(path.with_name(name)), outputs[name]))
    name = "unsupported.parquet"
    paths[name] = str(require_digest(check_unsealed(writer / name), outputs[name]))
    result = {"format": TEACHER_FORMAT, "fold": fold, "roster": roster, "full_scan_routes": routes,
              "producers": producers, "outputs": outputs, "paths": paths,
              "q_scored": q["scored"], "q_unsupported": q["unsupported"],
              "source": receipt.file_digest(Path(__file__))}
    out.mkdir(parents=True, exist_ok=False)
    receipt.write(out / "manifest.json", result)
    return result


def mine(data: Path, root: Path, teachers: Path, teacher_sha: str, fold: int, out: Path, *,
         weights=DEFAULT_WEIGHTS, max_rivals=4, near_margin=.5):
    data, root, teachers, out = map(check_unsealed, (data, root, teachers, out))
    if out.exists():
        raise FileExistsError(out)
    if fold not in range(4):
        raise ValueError("require one of the four signed V4 fit folds")
    root_file = check_unsealed(root / "manifest.json")
    root_digest = receipt.file_digest(root_file)
    if root_digest["sha256"] != ROSTER_SHA256:
        raise ValueError("require the published all-fold V4 roster")
    part_dir = root / f"fold-{fold}"
    root_seal = json.loads(root_file.read_text())
    part = root_seal["parts"][fold]
    if part["fold"] != fold or part["path"] != part_dir.name:
        raise ValueError("the published root does not bind the requested fold")
    require_digest(check_unsealed(part_dir / "manifest.json"), part["manifest"])
    with usage.Scope() as scope:
        roster = open_fold(data, part_dir, fold)
        truth_drawings, member_scans = open_truth_drawings(data, roster)
        components, physical, conditions, broad, physical_binding = open_physical(data, roster, fold, member_scans)
        shortlist, scores, unsupported, teachers_binding, producers = open_teachers(
            teachers, teacher_sha, fold, roster, physical_binding)
        owners, rivals = rank_rivals(roster, truth_drawings, shortlist, scores, unsupported=unsupported,
                                     weights=weights, max_rivals=max_rivals, near_margin=near_margin)
        owners = owners.join(components, on="qid", validate="1:1")
        owners, scans = bind_donors(owners, rivals, physical, conditions, broad)
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent, prefix=".c2-next-mine-") as temporary:
            stage = Path(temporary) / "publish"
            stage.mkdir()
            outputs = {}
            for name, table in (("owners", owners), ("rivals", rivals), ("scans", scans)):
                path = stage / f"{name}.parquet"
                table.write_parquet(path)
                outputs[path.name] = receipt.file_digest(path)
            supported = owners.filter("truth_q_supported")
            report = {
                "format": OUTPUT_FORMAT, "fold": fold, "roster": roster.binding, "roster_root": root_digest,
                "physical": physical_binding, "teachers": teachers_binding, "producers": producers,
                "weights": dict(zip(ROLES, weights, strict=True)), "max_rivals": max_rivals,
                "near_margin": near_margin, "outputs": outputs, "owners": len(owners), "rivals": len(rivals),
                "no_hard_rival": int(owners["rival_count"].eq(0).sum()),
                "supported_no_hard_rival": int(supported["rival_count"].eq(0).sum()),
                "truth_q_unsupported": len(owners) - len(supported),
                "rival_q_unsupported": int(owners["q_unsupported_rivals"].sum()),
                "owners_with_matched_wrong": len(owners) - owners["donor_qid"].null_count(),
                "reciprocal_pairs": (len(owners) - owners["reciprocal_qid"].null_count()) // 2,
                "source": receipt.file_digest(Path(__file__)), "usage": scope.report(),
            }
            receipt.write(stage / "manifest.json", report)
            stage.rename(out)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("mine")
    bundle = sub.add_parser("seal-teachers")
    for command in (run, bundle):
        command.add_argument("--data", type=Path, default=Path("data"))
        command.add_argument("--fold", type=int, choices=range(4), required=True)
        command.add_argument("--out", type=Path, required=True)
    for name in ("slate", "writer", "forward"):
        bundle.add_argument(f"--{name}", type=Path, required=True)
    run.add_argument("--roster", type=Path)
    run.add_argument("--teachers", type=Path, required=True)
    run.add_argument("--teacher-sha", required=True)
    run.add_argument("--weights", type=float, nargs=3, default=DEFAULT_WEIGHTS, metavar=("C2", "FORWARD", "STAGE1"))
    run.add_argument("--max-rivals", type=int, default=4)
    run.add_argument("--near-margin", type=float, default=.5)
    args = parser.parse_args()
    if args.command == "seal-teachers":
        report = seal_teachers(args.data, args.slate, args.writer, args.forward, args.fold, args.out)
    else:
        roster = args.roster or args.data / ROOT / "specreader-hard-negatives/packed"
        report = mine(args.data, roster, args.teachers, args.teacher_sha, args.fold, args.out,
                      weights=tuple(args.weights), max_rivals=args.max_rivals, near_margin=args.near_margin)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
