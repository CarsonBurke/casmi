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
from casmi.receipt import write
from casmi.usage import process
from casmi.v33.isorefine_policy import POLICIES as ISOREFINE_POLICIES
from casmi.v33.isorefine_policy import check_sampling
from scripts.v33 import masked_contract as contract
from scripts.v33.masked_contract import FILES as FILES
from scripts.v33.masked_contract import sha as sha
from scripts.v33.masked_policy import DATASET, ROOT, alias_keys, opaque, population

INPUTS = ROOT / "inputs"
PINS = {
    "test_sha256": "5dc3249ff6d79ea3a84676e20cbc040b19e3ec06a0ed3c131ca6382b32d55d92",
    "exclusions_sha256": "74f36871c7280585c70f9c87b122a4921c6fc2626ae96fd768bfc668cf10bf2f",
    "catalogue_exclusions_sha256": "701d07a6beaff50040b18312e723a5a8146fac656841cfd259c435bf3bdd9f63",
}
N = 845
WRITER = Path("data/tmp/discovery_20261211/raw-v5-offers")
WRITER_SHA = "bc7e722b36bea61ad8dd2b40dcf9bfd04816b0324f89cfc1764ecb4f08fb0998"


def _registration():
    return contract.Registration(size=N, pins=PINS, writer_sha=WRITER_SHA)


def validate(digest, report, ids, ckpt_sha, **options):
    """Check producer metadata without reading predictions or labels."""
    _registration().validate(digest, report, ids, ckpt_sha, **options)


def command(
    ckpt: Path, out: Path, *, scan_selection: str | None = None, disable_alt_hyps: bool = False,
    isorefine_sampling: str | None = None, precursor_physics: str | None = None,
) -> tuple[list[str], list[str]]:
    from scripts.kaggle import run_v33_gate2_replay as gate

    require(type(disable_alt_hyps) is bool, "invalid precursor option")
    raw = checked(INPUTS / "test.parquet", PINS["test_sha256"])
    refs = checked(INPUTS / "references.json", PINS["exclusions_sha256"])
    mask = checked(INPUTS / "catalogue.json", PINS["catalogue_exclusions_sha256"])
    ids = contract.load(refs.read_bytes())["roster"]
    cli = gate._v33_cli_args(
        DATASET,
        gate._resolve_templates_store(DATASET, None),
        Path.cwd(),
        raw,
        out / "submission.csv",
        out / "report.json",
        scan_selection=scan_selection,
        disable_alt_hyps=disable_alt_hyps,
        precursor_physics=precursor_physics,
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
    disable_alt_hyps: bool = False, isorefine_sampling: str | None = None, precursor_physics: str | None = None,
) -> dict:
    from scripts.kaggle import run_v33_gate2_replay as gate
    from scripts.kaggle import run_v33_serve as runner

    require(type(writer) is bool, "invalid writer option")
    ckpt = ckpt.resolve(strict=True)
    cli, ids = command(
        ckpt, out, scan_selection=scan_selection, disable_alt_hyps=disable_alt_hyps,
        isorefine_sampling=isorefine_sampling, precursor_physics=precursor_physics,
    )
    if writer:
        checked(WRITER / "receipt.json", WRITER_SHA)
        cli.extend(["--writer-offers", str(WRITER)])
    args = runner.build_parser().parse_args(cli)
    with contract.inventory(args) as inputs:
        receipt = dict(version=contract.VERSION, writer=WRITER_SHA if writer else None, **inputs)
        if scan_selection is not None:
            receipt["scan_selection"] = scan_selection
        if disable_alt_hyps:
            receipt["disable_alt_hyps"] = True
        if precursor_physics:
            receipt["precursor_physics"] = precursor_physics
        if isorefine_sampling is not None:
            receipt["isorefine_sampling"] = isorefine_sampling
        out.mkdir(parents=True, exist_ok=False)
        gate._run_replay_runner(
            sys.executable, contract.SOURCE_ROOT / "src", Path(runner.__file__).resolve(), cli, out / "process",
        )
    _registration().products(out, ids, receipt, issuing=True)
    require(not (out / "release.json").exists(), "unexpected existing release")
    write(out / "release.json", receipt)
    return receipt


def score(panel: pl.DataFrame, support: pl.DataFrame, emitted: np.ndarray, empty: list[str]) -> dict:
    """Use canonical issued keys for rank. Padding and unreached truths contribute zero."""
    contract.validate_support(support, panel["id"].to_list(), empty)
    return _score_validated(panel, support, emitted, empty)


def _score_validated(panel, support, emitted, empty):
    ids = panel["id"].to_list()
    require(emitted.shape == (len(ids), 25), "wrong number of guesses")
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
    receipt = contract.load(raw)
    digest, report, support, rows, policy = _registration().products(root, panel["id"].to_list(), receipt)
    keys = (
        metric_keys(rows.explode(empty_as_null=False).to_list(), workers=grant())
        .astype("U14")
        .reshape(-1, 25)
    )
    result = _score_validated(panel, support, keys, digest["empty_support"])
    require((root / "release.json").read_bytes() == raw, "receipt changed while grading")
    result.update(
        checkpoint=receipt["checkpoint"],
        receipt=hashlib.sha256(raw).hexdigest(),
        policy=policy,
        training_proof=report["checkpoint_meta"].get("observations"),
        writer=receipt["writer"],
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
    extra = offers.join(base, on=cols, how="anti", maintain_order="left")
    # Number before filtering so interleaved additions cannot change tie order.
    slot = pl.int_range(pl.len()).over("id").alias("_slot")
    prefix = trial.with_columns(slot).join(extra, on=cols, how="anti", maintain_order="left")
    require(prefix.equals(base.with_columns(slot)), "writer displaced or changed a base candidate")
    actual = trial.join(extra, on=cols, how="semi", maintain_order="left")
    require(
        added == actual.height == extra.height
        and actual["is_c3"].all()
        and actual["source_key"].equals(actual["mk"])
        and actual.select(cols).equals(extra.select(cols)),
        "writer candidates missing, duplicated or treated as catalogue hits",
    )


def verify_pair(
    c: dict, t: dict, writer_treatment: bool, *, scan_treatment: bool = False, precursor_treatment: bool = False,
    isorefine_treatment: bool = False, ion_treatment: bool = False,
) -> str:
    """Check exactly one intervention and return its registered ledger label."""
    same_weights = c["checkpoint"] == t["checkpoint"]
    if same_weights:
        require(c.get("training_proof") == t.get("training_proof"), "changed training proof")
    if isorefine_treatment or precursor_treatment or scan_treatment or ion_treatment:
        policy, *inputs = c["policy"]
        if isorefine_treatment:
            label, name = "isorefine-acquisition-v1", "IsoRefine"
            before, after = ISOREFINE_POLICIES
            for arm, assigned in ((c, before), (t, after)):
                check_sampling(assigned, arm["policy"][0], arm, N)
            ci, ti = c["isorefine_sampling"], t["isorefine_sampling"]
            require(
                ci["queries"] == ti["queries"] and ci["inputs_sha256"] == ti["inputs_sha256"]
                and c.get("n_alt_pass1") == t.get("n_alt_pass1"),
                "IsoRefine intervention requires matched decoder inputs",
            )
            changed = dict(policy, isorefine_sampling=after)
        elif ion_treatment:
            label, name = "observed-ion-v1", "precursor physics"
            require(
                "precursor_physics" not in policy
                and policy.get("disable_alt_hyps") is False
                and all(type(run.get("n_alt_pass1")) is int and run["n_alt_pass1"] > 0 for run in (c, t)),
                "precursor physics requires a legacy control and alternatives in both arms",
            )
            changed = dict(policy, precursor_physics=label)
        elif precursor_treatment:
            label, name = "declared-only", "precursor"
            require(
                policy.get("disable_alt_hyps") is False
                and t["policy"][0].get("disable_alt_hyps") is True
                and type(c.get("n_alt_pass1")) is int and c["n_alt_pass1"] > 0
                and type(t.get("n_alt_pass1")) is int and t["n_alt_pass1"] == 0,
                "precursor intervention requires removing raw alternatives",
            )
            changed = dict(policy, disable_alt_hyps=True)
        else:
            label, name = "coverage-v1", "scan"
            require("scan_selection" not in policy, "scan intervention requires first-scans control")
            changed = dict(policy, scan_selection=label)
        require(
            sum((writer_treatment, scan_treatment, precursor_treatment, isorefine_treatment, ion_treatment)) == 1
            and same_weights and c["writer"] == t["writer"] and t["policy"] == (changed, *inputs),
            f"{name} intervention requires identical weights, writer, assets and all other policies",
        )
        return label
    require(c["policy"] == t["policy"], "different serving policies or assets")
    if writer_treatment:
        require(
            same_weights and c["writer"] is None and t["writer"] == WRITER_SHA
            and c.get("isorefine_sampling") == t.get("isorefine_sampling")
            and c.get("n_alt_pass1") == t.get("n_alt_pass1"),
            "writer intervention requires the same checkpoint and exactly one proposal change",
        )
        receipt = json.loads(checked(WRITER / "receipt.json", WRITER_SHA).read_bytes())
        file = checked(WRITER / "offers.parquet", receipt["outputs"]["offers.parquet"]["sha256"])
        offers = pl.read_parquet(file, columns=["molecule_id", "metric_key"]).rename(
            {"molecule_id": "id", "metric_key": "mk"}
        )
        check_expansion(c["support"], t["support"], offers, t["n_writer_added"])
        return "writer"
    require(
        not same_weights and c["writer"] == t["writer"],
        "checkpoint comparison requires different weights and identical proposal policy",
    )
    return "weights"


def compare(
    control: Path, trial: Path, *, writer_treatment: bool = False, scan_treatment: bool = False,
    precursor_treatment: bool = False, isorefine_treatment: bool = False, ion_treatment: bool = False,
) -> dict:
    data = Path("data")
    exact = population(data)
    releases = {"control": read_release(control, exact), "trial": read_release(trial, exact)}
    c, t = releases.values()
    intervention = verify_pair(
        c, t, writer_treatment, scan_treatment=scan_treatment, precursor_treatment=precursor_treatment,
        isorefine_treatment=isorefine_treatment, ion_treatment=ion_treatment,
    )
    panel, cells = roster(data)
    keep = cells["v13_C1C2"] | cells["c3"]
    by_id = {k: i for i, k in enumerate(exact["id"])}
    order = np.asarray([by_id[opaque(uid)] for uid in panel.filter(pl.Series(keep))["uid"]])
    families = panel["family"].to_numpy()[keep]
    masks = {k: mask[keep] for k, mask in cells.items()}
    require(np.array_equal(masks["c3"], masks["v13_C3"]), "wrong class mapping")
    results = {"intervention": intervention}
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
    if precursor_treatment or ion_treatment:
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
    run.add_argument("--precursor-physics", choices=("observed-ion-v1",))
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
        "--ion-treatment", action="store_true", help="Compare legacy and observed-ion-v1 on identical weights"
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
            disable_alt_hyps=args.disable_alt_hyps, precursor_physics=args.precursor_physics,
            isorefine_sampling=args.isorefine_sampling,
        )
    elif args.action == "compare":
        result = compare(
            args.control,
            args.trial,
            writer_treatment=args.writer_treatment,
            scan_treatment=args.scan_treatment,
            precursor_treatment=args.precursor_treatment, ion_treatment=args.ion_treatment,
            isorefine_treatment=args.isorefine_treatment,
        )
    else:
        result = verify()
    print(json.dumps(result, indent=2, allow_nan=False))
