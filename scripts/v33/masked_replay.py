"""Issue one full, masked, raw development replay or grade two completed runs.

The serving subprocess gets the shared catalogue masks, the raw acquisitions
and frozen assets. Only the separate CPU comparison reads the answer roster.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import polars as pl

from casmi.compile_cache import grant
from casmi.eval import cumulative
from casmi.eval.replay import paired, require, roster
from casmi.eval.screen import anchors
from casmi.eval.transfer import checked
from casmi.usage import process
from casmi.v33.isorefine_policy import POLICIES as ISOREFINE_POLICIES
from casmi.v33.isorefine_policy import check_sampling
from casmi.v33.precursor_policy import check_precursor_policy
from scripts.v33.masked_policy import DATASET, ROOT, alias_keys, opaque, population

INPUTS = ROOT / "inputs"
PINS = {
    "test_sha256": "5dc3249ff6d79ea3a84676e20cbc040b19e3ec06a0ed3c131ca6382b32d55d92",
    "exclusions_sha256": "74f36871c7280585c70f9c87b122a4921c6fc2626ae96fd768bfc668cf10bf2f",
    "catalogue_exclusions_sha256": "701d07a6beaff50040b18312e723a5a8146fac656841cfd259c435bf3bdd9f63",
}
FILES = ("digests.json", "report.json", "submission.csv", "digests.support.parquet")
N = 845
WRITER = Path("data/tmp/discovery_20261211/raw-v5-offers")
WRITER_SHA = "bc7e722b36bea61ad8dd2b40dcf9bfd04816b0324f89cfc1764ecb4f08fb0998"


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate(
    digest: dict, report: dict, ids: list[str], ckpt_sha: str, *, scan_selection: str | None = None,
    disable_alt_hyps: bool = False, isorefine_sampling: str | None = None,
) -> None:
    p = digest["provenance"]
    require(p.get("writer_offers_sha256") in (None, WRITER_SHA), "unregistered writer")
    require(all(p[k] == v for k, v in PINS.items()), "changed raw acquisitions or exclusions")
    require(p["checkpoint_sha256"] == ckpt_sha, "checkpoint changed")
    require(digest["version"] == 1 and digest["assembly_only"] is False, "incomplete scoring")
    require(
        digest["roster"] == list(digest["digests"]) == ids
        and len(set(ids)) == N
        and all(re.fullmatch("[0-9a-f]{64}", v) for v in digest["digests"].values()),
        "changed or incomplete query roster",
    )
    cfg = p["policy"]
    check_precursor_policy(disable_alt_hyps, cfg, report)
    check_sampling(isorefine_sampling, cfg, report, len(ids))
    require(
        scan_selection in (None, "coverage-v1")
        and cfg.get("scan_selection") == report.get("scan_selection") == scan_selection,
        "different scan selection",
    )
    require(
        cfg["strict_no_failsafe"]
        and cfg["pin_ppm_cal"]
        and not cfg["no_ema"]
        and cfg["max_queries"] is None
        and cfg["max_candidates"] == 608
        and cfg["isorefine_max_candidates"] == 32,
        "different serving recipe",
    )
    meta = report["checkpoint_meta"]
    require(
        meta["used_ema"] and (meta["step"] or 0) > 0 and meta["effective_k_total"] >= 640,
        "require a trained full-slate EMA",
    )
    require(
        report["n_queries"] == len(ids)
        and report["n_templates_total"] > 0
        and report["assembly_only"] is False
        and report["errors"] == []
        and all(report[k] == 0 for k in ("n_deadline_skips", "n_fallbacks", "n_fp32_fallbacks")),
        "degraded inference",
    )


def command(
    ckpt: Path, out: Path, *, scan_selection: str | None = None, disable_alt_hyps: bool = False,
    isorefine_sampling: str | None = None,
) -> tuple[list[str], list[str]]:
    from scripts.kaggle import run_v33_gate2_replay as gate

    raw = checked(INPUTS / "test.parquet", PINS["test_sha256"])
    refs = checked(INPUTS / "references.json", PINS["exclusions_sha256"])
    mask = checked(INPUTS / "catalogue.json", PINS["catalogue_exclusions_sha256"])
    ids = json.loads(refs.read_bytes())["roster"]
    cli = gate._v33_cli_args(
        DATASET,
        gate._resolve_templates_store(DATASET, None),
        Path.cwd(),
        raw,
        out / "submission.csv",
        out / "report.json",
        scan_selection=scan_selection,
        disable_alt_hyps=disable_alt_hyps,
    )
    cli[cli.index("--joint-ckpt") + 1] = str(ckpt)
    if isorefine_sampling is not None:
        require(isorefine_sampling in ISOREFINE_POLICIES, "Unknown IsoRefine sampling policy")
        cli.extend(["--isorefine-sampling", isorefine_sampling])
    cli.extend(
        [
            "--reference-exclusions",
            str(refs),
            "--catalogue-exclusions",
            str(mask),
            "--slate-digests",
            str(out / "digests.json"),
        ]
    )
    return cli, ids


def verify() -> dict:
    """Read back the global masks through the production loaders, with no model."""
    from scripts.kaggle import run_v33_serve as runner
    from scripts.v33.masked_policy import verify_representatives

    cli, ids = command(DATASET / "joint_v33.pt", ROOT)
    args = runner.build_parser().parse_args(cli)
    runner._require_masked_assets(args)
    expected = runner.catalogue_input_hashes(
        args.test_parquet,
        args.reference_exclusions,
        args.isomers_index_dir,
        args.curated_prior,
        args.curated_missing,
        args.reflib_v2,
    )
    masks, dig = runner._read_catalogue_exclusions(args.catalogue_exclusions, expected)
    require(dig == PINS["catalogue_exclusions_sha256"], "unexpected catalogue")
    index = args.isomers_index_dir
    verify_representatives(
        np.load(index / "ident.npy", mmap_mode="r"),
        np.load(index / "key_rows.npy", mmap_mode="r"),
        masks["isomer_rows"],
    )
    bags = runner.load_test_bags(args.test_parquet)
    require([b.molecule_id for b in bags] == ids == population(Path("data"))["id"].to_list(), "wrong roster")
    n = len(np.load(args.reflib_v2 / "spec_mol.npy", mmap_mode="r"))
    refs = runner._read_exclusions(
        args.reference_exclusions, ids, n, expected_sha256=PINS["exclusions_sha256"], require_global=True
    )
    require(all(refs[k] is refs[ids[0]] for k in ids), "different reference policies")
    return dict(
        n_questions=len(ids),
        n_scans=sum(len(b.scans) for b in bags),
        reference_rows=len(refs[ids[0]]),
        withheld={k: len(v) for k, v in masks.items()},
        usage=process(),
        allow_promotion=False,
    )


def issue(
    ckpt: Path, out: Path, *, writer: bool = False, scan_selection: str | None = None,
    disable_alt_hyps: bool = False, isorefine_sampling: str | None = None,
) -> dict:
    from scripts.kaggle import run_v33_gate2_replay as gate

    ckpt = ckpt.resolve(strict=True)
    ckpt_sha = sha(ckpt)
    require(
        ckpt_sha != "658d4cbbe5ac932845608634eff4e5011409bde87aba82e2043d33f2b91b18b2",
        "the staging fixture is untrained",
    )
    cli, ids = command(
        ckpt, out, scan_selection=scan_selection, disable_alt_hyps=disable_alt_hyps,
        isorefine_sampling=isorefine_sampling,
    )
    if writer:
        checked(WRITER / "receipt.json", WRITER_SHA)
        cli.extend(["--writer-offers", str(WRITER)])
    runner = Path("scripts/kaggle/run_v33_serve.py")
    stack = [runner, Path(gate.__file__), Path(__file__), *Path("src/casmi").rglob("*.py")]
    stack = sorted(set(path.resolve() for path in stack))
    dependencies = [
        Path(cli[cli.index(arg) + 1])
        for arg in (
            "--spec2fp-ckpt",
            "--brics-index",
            "--isorefine-ckpt",
            "--isorefine-trunk-ckpt",
            "--a1-priors",
        )
    ]
    before = {f: f.stat() for f in [ckpt, *stack, *dependencies]}
    stack_sha = hashlib.sha256("".join(sha(f) for f in stack).encode()).hexdigest()
    assets = {f.name: sha(f) for f in dependencies}
    out.mkdir(parents=True, exist_ok=False)
    gate._run_replay_runner(sys.executable, Path.cwd() / "src", runner.resolve(), cli, out / "process")
    require(
        all(
            f.stat().st_mtime_ns == s.st_mtime_ns
            and f.stat().st_ino == s.st_ino
            and f.stat().st_size == s.st_size
            for f, s in before.items()
        ),
        "serving inputs changed",
    )
    digest = json.loads((out / "digests.json").read_bytes())
    report = json.loads((out / "report.json").read_bytes())
    validate(
        digest, report, ids, ckpt_sha, scan_selection=scan_selection, disable_alt_hyps=disable_alt_hyps,
        isorefine_sampling=isorefine_sampling,
    )
    require(
        digest["provenance"].get("writer_offers_sha256") == (WRITER_SHA if writer else None),
        "unexpected writer assignment",
    )
    files = {k: sha(out / k) for k in FILES}
    require(digest["support_sha256"] == files["digests.support.parquet"], "changed proposal census")
    receipt = dict(version=1, files=files, stack=stack_sha, assets=assets, checkpoint=ckpt_sha)
    if scan_selection is not None:
        receipt["scan_selection"] = scan_selection
    if disable_alt_hyps:
        receipt["disable_alt_hyps"] = True
    if isorefine_sampling is not None:
        receipt["isorefine_sampling"] = isorefine_sampling
    with (out / "release.json").open("x") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
    return receipt


def score(panel: pl.DataFrame, support: pl.DataFrame, emitted: np.ndarray, empty: list[str]) -> dict:
    """Use canonical issued keys for rank. Padding and unreached truths contribute zero."""
    ids = panel["id"].to_list()
    require(emitted.shape == (len(ids), 25), "wrong number of guesses")
    require(
        dict(support.schema)
        == {"id": pl.String, "source_key": pl.String, "mk": pl.String, "is_c3": pl.Boolean},
        "invalid proposal schema",
    )
    missing = set(empty)
    require(len(missing) == len(empty) and missing.issubset(ids), "invalid empty support")
    require(
        not any(support.null_count().row(0))
        and support["id"].unique(maintain_order=True).to_list() == [i for i in ids if i not in missing],
        "empty or missing proposal bag",
    )
    require(
        support.n_unique(["id", "source_key"]) == support.height
        and support["mk"].str.contains("^[A-Z]{14}$").all(),
        "invalid proposal identities",
    )
    blocked = [k.decode() for k in alias_keys(panel.filter(pl.col("masked_c3")))]
    leaked = support.filter(
        ~pl.col("is_c3") & (pl.col("mk").is_in(blocked) | pl.col("source_key").is_in(blocked))
    )
    require(leaked.is_empty(), "withheld identity surfaced as a database candidate")
    # Group by query before materializing Python strings. Tautomer aliases
    # collapse by canonical key, even when separate source keys were scored.
    groups = dict(support.group_by("id").agg(pl.col("mk").unique()).iter_rows())
    rr, reach, padding = [], [], 0
    for uid, truth, row in zip(ids, panel["truth_key"], emitted.tolist(), strict=True):
        require(
            len(set(row)) == 25 and all(re.fullmatch("[A-Z]{14}", k) for k in row),
            "invalid or repeated issued key",
        )
        available = set(groups.get(uid, ()))
        count = min(25, len(available))
        require(
            all((key in available) == (i < count) for i, key in enumerate(row)),
            "emitted slate differs from scored proposals",
        )
        padding += 25 - count
        reach.append(float(truth in available))
        rr.append(1 / (1 + row.index(truth)) if truth in row[:count] else 0.0)
    return dict(rr=np.asarray(rr), reach=np.asarray(reach), padding=padding, empty_bags=len(empty))


def read_release(root: Path, panel: pl.DataFrame) -> dict:
    from casmi.chem import metric_keys

    raw = (root / "release.json").read_bytes()
    receipt = json.loads(raw)
    require(receipt["version"] == 1 and set(receipt["files"]) == set(FILES), "incomplete release")
    paths = {k: checked(root / k, receipt["files"][k]) for k in FILES}
    digest = json.loads(paths["digests.json"].read_bytes())
    report = json.loads(paths["report.json"].read_bytes())
    ids = panel["id"].to_list()
    validate(
        digest, report, ids, receipt["checkpoint"], scan_selection=receipt.get("scan_selection"),
        disable_alt_hyps=receipt.get("disable_alt_hyps", False),
        isorefine_sampling=receipt.get("isorefine_sampling"),
    )
    require(
        digest["support_sha256"] == receipt["files"]["digests.support.parquet"], "changed proposal census"
    )
    support = pl.read_parquet(paths["digests.support.parquet"])
    require(
        support.height == report["n_cands_total"]
        and support["is_c3"].sum() == report["n_c3_total"]
        and report["n_empty_support"] == len(digest["empty_support"])
        and (support["id"].value_counts()["count"].max() or 0) == report["max_slate_size"]
        and report["max_slate_size"] <= report["checkpoint_meta"]["effective_k_total"],
        "proposal census and report disagree",
    )
    csv = pl.read_csv(paths["submission.csv"], infer_schema=False)
    require(
        csv.columns == ["molecule_id", "smiles"] and csv["molecule_id"].to_list() == ids, "wrong CSV roster"
    )
    rows = csv["smiles"].str.split(";")
    require(rows.null_count() == 0 and (rows.list.len() == 25).all(), "wrong CSV width")
    keys = (
        metric_keys(rows.explode(empty_as_null=False).to_list(), workers=grant())
        .astype("U14")
        .reshape(-1, 25)
    )
    result = score(panel, support, keys, digest["empty_support"])
    require((root / "release.json").read_bytes() == raw, "receipt changed while grading")
    result.update(
        checkpoint=receipt["checkpoint"],
        receipt=hashlib.sha256(raw).hexdigest(),
        policy=(digest["provenance"]["policy"], receipt["stack"], receipt["assets"]),
        writer=digest["provenance"].get("writer_offers_sha256"),
        n_writer_added=report.get("n_writer_added", 0),
        n_alt_pass1=report.get("n_alt_pass1"),
        isorefine_sampling=report.get("isorefine_sampling"),
        support=support,
    )
    return result


def check_expansion(base: pl.DataFrame, trial: pl.DataFrame, offers: pl.DataFrame, added: int) -> None:
    """The only allowed change to support is appending unseen canonical writer keys."""
    cols = ["id", "mk"]
    # Keep the exact original order within each query, including aliases.
    extra = offers.join(base, on=cols, how="anti")
    # Number before filtering so interleaved additions cannot change tie order.
    slot = pl.int_range(pl.len()).over("id").alias("_slot")
    prefix = trial.with_columns(slot).join(extra, on=cols, how="anti", maintain_order="left")
    require(prefix.equals(base.with_columns(slot)), "writer displaced or changed a base candidate")
    actual = trial.join(extra, on=cols, how="semi")
    require(
        added == actual.height == extra.height
        and actual["is_c3"].all()
        and actual.select(cols).sort(cols).equals(extra.select(cols).sort(cols)),
        "writer candidates missing, duplicated or treated as catalogue hits",
    )


def verify_pair(
    c: dict, t: dict, writer_treatment: bool, *, scan_treatment: bool = False, precursor_treatment: bool = False,
    isorefine_treatment: bool = False,
) -> None:
    if isorefine_treatment:
        policy, stack, assets = c["policy"]
        before, after = ISOREFINE_POLICIES
        for arm, assigned in ((c, before), (t, after)):
            check_sampling(assigned, arm["policy"][0], arm, N)
        ci, ti = c["isorefine_sampling"], t["isorefine_sampling"]
        require(
            not (writer_treatment or scan_treatment or precursor_treatment)
            and t["policy"] == (dict(policy, isorefine_sampling=after), stack, assets)
            and c["checkpoint"] == t["checkpoint"] and c["writer"] == t["writer"]
            and ci["queries"] == ti["queries"] and ci["inputs_sha256"] == ti["inputs_sha256"],
            "IsoRefine intervention requires matched decoder inputs and only the sampling policy may change",
        )
        return
    if precursor_treatment:
        policy, stack, assets = c["policy"]
        require(
            not writer_treatment
            and not scan_treatment
            and policy.get("disable_alt_hyps") is False
            and t["policy"][0].get("disable_alt_hyps") is True
            and t["policy"] == (dict(policy, disable_alt_hyps=True), stack, assets)
            and c["checkpoint"] == t["checkpoint"]
            and c["writer"] == t["writer"]
            and (c.get("n_alt_pass1") or 0) > 0
            and t.get("n_alt_pass1") == 0,
            "precursor intervention requires the same weights and assets, changing only raw alternatives",
        )
        return
    if scan_treatment:
        policy, stack, assets = c["policy"]
        require(
            not writer_treatment
            and "scan_selection" not in policy
            and t["policy"] == (dict(policy, scan_selection="coverage-v1"), stack, assets)
            and c["checkpoint"] == t["checkpoint"]
            and c["writer"] == t["writer"],
            "scan intervention requires identical weights, writer, assets and all other policies",
        )
        return
    require(c["policy"] == t["policy"], "different serving policies or assets")
    if writer_treatment:
        require(
            c["checkpoint"] == t["checkpoint"] and c["writer"] is None and t["writer"] == WRITER_SHA,
            "writer intervention requires the same checkpoint and exactly one proposal change",
        )
        receipt = json.loads(checked(WRITER / "receipt.json", WRITER_SHA).read_bytes())
        file = checked(WRITER / "offers.parquet", receipt["outputs"]["offers.parquet"]["sha256"])
        offers = pl.read_parquet(file, columns=["molecule_id", "metric_key"]).rename(
            {"molecule_id": "id", "metric_key": "mk"}
        )
        check_expansion(c["support"], t["support"], offers, t["n_writer_added"])
    else:
        require(
            c["checkpoint"] != t["checkpoint"] and c["writer"] == t["writer"],
            "checkpoint comparison requires different weights and identical proposal policy",
        )


def compare(
    control: Path, trial: Path, *, writer_treatment: bool = False, scan_treatment: bool = False,
    precursor_treatment: bool = False, isorefine_treatment: bool = False,
) -> dict:
    data = Path("data")
    exact = population(data)
    releases = {"control": read_release(control, exact), "trial": read_release(trial, exact)}
    c, t = releases.values()
    verify_pair(
        c, t, writer_treatment, scan_treatment=scan_treatment, precursor_treatment=precursor_treatment,
        isorefine_treatment=isorefine_treatment,
    )
    panel, cells = roster(data)
    keep = cells["v13_C1C2"] | cells["c3"]
    by_id = {k: i for i, k in enumerate(exact["id"])}
    order = np.asarray([by_id[opaque(uid)] for uid in panel.filter(pl.Series(keep))["uid"]])
    families = panel["family"].to_numpy()[keep]
    masks = {k: mask[keep] for k, mask in cells.items()}
    require(np.array_equal(masks["c3"], masks["v13_C3"]), "wrong class mapping")
    results = {
        "intervention": (
            "isorefine-acquisition-v1" if isorefine_treatment else
            "declared-only" if precursor_treatment else
            "coverage-v1" if scan_treatment else "writer" if writer_treatment else "weights"
        )
    }
    for key in ("rr", "reach"):
        scores = {arm: v[key][order] for arm, v in releases.items()}
        entry = paired(families, masks, scores, [("trial", "control")], draws=8192)
        # The broad historical condition is undefined on this restricted roster.
        entry["counts"].pop("v13_C3")
        for block in [entry["scores"], *entry["contrasts"].values()]:
            for name in ("v13_C3", "v13cond"):
                block.pop(name)
        results[key] = entry
    hist = anchors(data, panel)
    results["historical_context_only"] = {
        name: float(0.85 * a[cells["v13_C1C2"]].mean() + 0.15 * a[cells["c3"]].mean())
        for name, a in hist.items()
    }
    results["runs"] = {
        arm: {k: v[k] for k in ("receipt", "checkpoint", "padding", "empty_bags", "writer", "n_writer_added")}
        for arm, v in releases.items()
    }
    if precursor_treatment:
        for name, result in releases.items():
            results["runs"][name]["n_alt_pass1"] = result["n_alt_pass1"]
    if isorefine_treatment:
        for name, result in releases.items():
            results["runs"][name]["isorefine_sampling"] = result["isorefine_sampling"]
    results["cumulative"] = cumulative.record(
        data,
        panel["uid"].to_numpy()[keep].tolist(),
        masks["v13_C1C2"],
        "raw/" + results["intervention"],
        c["receipt"],
        t["receipt"],
        {"rr": t["rr"][order] - c["rr"][order]},
    )
    results.update(
        usage=process(), allow_promotion=False, scope="Adaptive raw development. No public calibration."
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("verify")
    run = subs.add_parser("issue")
    run.add_argument("checkpoint", type=Path)
    run.add_argument("output", type=Path)
    run.add_argument("--writer", action="store_true", help="Add the frozen V5 raw offers")
    run.add_argument("--scan-selection", choices=("coverage-v1",))
    run.add_argument("--isorefine-sampling", choices=ISOREFINE_POLICIES)
    run.add_argument("--disable-alt-hyps", action="store_true", help="Use observed precursor clusters only")
    grade = subs.add_parser("compare")
    grade.add_argument("control", type=Path)
    grade.add_argument("trial", type=Path)
    treatment = grade.add_mutually_exclusive_group()
    treatment.add_argument(
        "--writer-treatment", action="store_true", help="Compare the same weights with and without V5"
    )
    treatment.add_argument(
        "--scan-treatment", action="store_true", help="Compare first scans against coverage-v1"
    )
    treatment.add_argument(
        "--precursor-treatment", action="store_true", help="Compare all raw hypotheses against declared only"
    )
    treatment.add_argument(
        "--isorefine-treatment", action="store_true", help="Compare batch-v1 against acquisition-v1"
    )
    args = parser.parse_args()
    if args.action == "issue":
        result = issue(
            args.checkpoint, args.output, writer=args.writer, scan_selection=args.scan_selection,
            disable_alt_hyps=args.disable_alt_hyps,
            isorefine_sampling=args.isorefine_sampling,
        )
    elif args.action == "compare":
        result = compare(
            args.control,
            args.trial,
            writer_treatment=args.writer_treatment,
            scan_treatment=args.scan_treatment,
            precursor_treatment=args.precursor_treatment,
            isorefine_treatment=args.isorefine_treatment,
        )
    else:
        result = verify()
    print(json.dumps(result, indent=2, allow_nan=False))
