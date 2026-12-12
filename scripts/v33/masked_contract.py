"""Raw development receipts. Registration and grading share the same contract."""

from __future__ import annotations

import hashlib
import json
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from casmi.eval.replay import require
from casmi.receipt import raw_file_identity
from casmi.retrieval.a1_context import check_context
from casmi.v33 import observations
from casmi.v33.isorefine_policy import check_sampling
from casmi.v33.precursor_policy import check_precursor_policy

VERSION = 2
SOURCE_ROOT = Path(__file__).resolve().parents[2]
STAGING_CKPT = "658d4cbbe5ac932845608634eff4e5011409bde87aba82e2043d33f2b91b18b2"
FILES = ("digests.json", "report.json", "submission.csv", "digests.support.parquet")
OPTIONS = {"scan_selection", "disable_alt_hyps", "isorefine_sampling", "precursor_physics"}
# The runner already checks the signed catalogue against all identity arrays.
# These inputs also bind measurements, lookup contents, weights and sketches.
SINGLE = (
    "spec2fp_ckpt",
    "brics_index",
    "isorefine_ckpt",
    "isorefine_trunk_ckpt",
    "a1_priors",
    "curated_prior",
    "curated_missing",
)
INDEX = (
    "ik14",
    "key_rows",
    "key",
    "group_off",
    "group_mass",
    "group_formula",
    "flags",
    "smiles_off",
    "smiles_heap",
)
ASSETS = {*SINGLE, "isomers", "fp", "reflib_v2", "templates_store"}


def sha(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate receipt field")
    return obj


def load(raw: bytes) -> dict:
    return json.loads(raw, object_pairs_hook=_unique)


def _sources():
    root = SOURCE_ROOT
    paths = (
        root / "scripts/kaggle/run_v33_serve.py",
        root / "scripts/kaggle/run_v33_gate2_replay.py",
        root / "scripts/v33/masked_replay.py",
        root / "scripts/v33/masked_policy.py",
        Path(__file__).resolve(),
        *(root / "src/casmi").rglob("*.py"),
    )
    return {str(path.relative_to(root)): path for path in paths}


def _inputs(args):
    index = args.isomers_index_dir
    isomers = {name + ".npy": index / (name + ".npy") for name in INDEX}
    for path in (index / "np_likeness.npy", args.a1_priors.with_name("a1_priors_meta.json")):
        if path.is_file():
            isomers[path.name] = path
    assets = {key: {key: getattr(args, key)} for key in SINGLE}
    assets["fp"] = {"fp": args.isomers_morgan2_dir / "fp.npy"}
    assets["isomers"] = isomers
    for key in ("reflib_v2", "templates_store"):
        folder = getattr(args, key)
        assets[key] = {p.name: p for p in folder.iterdir() if p.is_file()}
        require(assets[key], f"empty serving store: {key}")
    # These files have their own pinned content hashes in the raw runner.
    pinned = [args.test_parquet, args.reference_exclusions, args.catalogue_exclusions]
    if args.writer_offers:
        pinned.extend(
            args.writer_offers / name for name in ("receipt.json", "counts.parquet", "offers.parquet")
        )
        pinned.append(args.writer_offers.parent / "raw-v5-features.npy")
    return dict(
        stack=_sources(),
        **assets,
        checkpoint={"checkpoint": args.joint_ckpt},
        pinned={str(i): path for i, path in enumerate(pinned)},
    )


def _identity(groups):
    return {
        (role, name): raw_file_identity(path)
        for role, files in groups.items()
        for name, path in files.items()
    }


@contextmanager
def inventory(args):
    """Hash once, then restat the entire namespace to catch edits and new optional inputs."""
    inputs = _inputs(args)
    before = _identity(inputs)

    def fingerprint(role):
        files = inputs[role]
        if role in (*SINGLE, "fp", "checkpoint"):
            return sha(files[role])
        return observations.digest({name: sha(path) for name, path in files.items()})

    checkpoint = fingerprint("checkpoint")
    require(checkpoint != STAGING_CKPT, "the staging fixture is untrained")
    yield dict(
        checkpoint=checkpoint,
        stack=fingerprint("stack"),
        assets={role: fingerprint(role) for role in sorted(ASSETS)},
    )
    require(_identity(_inputs(args)) == before, "serving inputs changed")


def check_header(receipt):
    fixed = {"version", "stack", "assets", "checkpoint", "files", "writer"}
    require(
        isinstance(receipt, dict)
        and set(receipt) - OPTIONS == fixed
        and type(receipt["version"]) is int
        and receipt["version"] == VERSION
        and receipt["checkpoint"] != STAGING_CKPT
        and isinstance(receipt["files"], dict)
        and set(receipt["files"]) == set(FILES)
        and isinstance(receipt["assets"], dict)
        and set(receipt["assets"]) == ASSETS
        and all(
            isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)
            for value in (
                receipt["stack"],
                receipt["checkpoint"],
                *receipt["assets"].values(),
                *receipt["files"].values(),
            )
        ),
        "incomplete release, malformed fingerprints or unregistered assets",
    )
    options = {key: receipt[key] for key in OPTIONS & receipt.keys()}
    require(all(value is not None and value is not False for value in options.values()), "invalid assignment")
    return options


def conditions(digest, report, assets):
    """Bind effective runtime modes chosen by the checkpoint or host, outside the CLI policy."""
    meta = report["checkpoint_meta"]
    context = meta.get("a1_context")
    check_context(context)
    require(
        digest.get("a1_context") == context
        and ("a1_context" in digest) == ("a1_context" in meta) == (context is not None),
        "A1 context differs from checkpoint",
    )
    trained = meta.get("observations")
    binding = None
    if trained is not None:
        observations.verify_training_proof(trained)
        prov = digest["provenance"]
        policy = prov["policy"]
        binding = observations.binding(
            prov,
            training=False,
            disable_alt_hyps=policy["disable_alt_hyps"],
            precursor_physics=policy.get("precursor_physics"),
            scan_selection=policy.get("scan_selection"),
        )
        observations.verify_recipe(binding, trained)
        require(
            assets is not None
            and binding["spec2fp"] == assets["spec2fp_ckpt"]
            and binding["reference"] == assets["reflib_v2"],
            "changed observation assets",
        )
    require(
        observations.digest(digest.get("observations")) == observations.digest(binding)
        and ("observations" in digest) == ("observations" in meta) == (trained is not None),
        "unmatched observation proof",
    )
    # The lightweight metadata check can be used before a release exists.
    if assets is None:
        return None
    require(
        type(meta.get("max_scans_per_bag")) is int
        and meta["max_scans_per_bag"] > 0
        and (trained is None or meta["max_scans_per_bag"] == 4)
        and type(meta.get("max_templates")) is int
        and meta["max_templates"] > 0
        and all(isinstance(report.get(k), str) and report[k] for k in ("device", "amp_dtype")),
        "incomplete replay conditions",
    )
    return (
        context,
        binding,
        meta["max_scans_per_bag"],
        meta["max_templates"],
        report["device"],
        report["amp_dtype"],
    )


def validate_support(support, ids, empty):
    require(
        dict(support.schema)
        == {"id": pl.String, "source_key": pl.String, "mk": pl.String, "is_c3": pl.Boolean},
        "invalid proposal schema",
    )
    missing = set(empty)
    require(empty == [uid for uid in ids if uid in missing], "invalid empty support")
    runs = support["id"].rle().struct
    require(
        not any(support.null_count().row(0))
        and runs.field("value").to_list() == [i for i in ids if i not in missing],
        "empty or missing proposal bag",
    )
    require(
        support.n_unique(["id", "source_key"]) == support.height
        and all(support[k].str.contains("^[A-Z]{14}$").all() for k in ("mk", "source_key")),
        "invalid proposal identities",
    )
    return runs.field("len").max() or 0


@dataclass(frozen=True)
class Registration:
    """Known inputs are external to both arms, never inferred from a release."""

    size: int
    pins: dict[str, str]
    writer_sha: str

    def validate(
        self,
        digest: dict,
        report: dict,
        ids: list[str],
        ckpt_sha: str,
        *,
        scan_selection: str | None = None,
        disable_alt_hyps: bool = False,
        precursor_physics: str | None = None,
        isorefine_sampling: str | None = None,
        assets: dict | None = None,
    ):
        p = digest["provenance"]
        require(p.get("writer_offers_sha256") in (None, self.writer_sha), "unregistered writer")
        require(all(p[k] == v for k, v in self.pins.items()), "changed raw acquisitions or exclusions")
        require(p["checkpoint_sha256"] == ckpt_sha, "checkpoint changed")
        require(
            type(digest["version"]) is int
            and digest["version"] == 1
            and digest["assembly_only"] is False
            and "training_cache" not in digest,
            "incomplete scoring",
        )
        require(
            digest["roster"] == list(digest["digests"]) == ids
            and len(set(ids)) == self.size
            and all(re.fullmatch("[0-9a-f]{64}", v) for v in digest["digests"].values()),
            "changed or incomplete query roster",
        )
        cfg = p["policy"]
        check_precursor_policy(disable_alt_hyps, cfg, report, precursor_physics=precursor_physics)
        require(
            digest.get("precursor_physics") == precursor_physics
            and ("precursor_physics" in digest) == (precursor_physics is not None)
            and report["checkpoint_meta"].get("precursor_physics", precursor_physics) == precursor_physics,
            "different precursor physics in digest or trained checkpoint",
        )
        check_sampling(isorefine_sampling, cfg, report, len(ids))
        require(
            scan_selection in (None, "coverage-v1")
            and cfg.get("scan_selection") == report.get("scan_selection") == scan_selection
            and ("scan_selection" in cfg) == ("scan_selection" in report) == (scan_selection is not None),
            "different scan selection",
        )
        require(
            cfg["strict_no_failsafe"] is True
            and cfg["pin_ppm_cal"] is True
            and cfg["no_ema"] is False
            and cfg["max_queries"] is None
            and cfg["max_candidates"] == 608
            and cfg["isorefine_max_candidates"] == 32,
            "different serving recipe",
        )
        meta = report["checkpoint_meta"]
        require(
            meta["used_ema"] is True
            and type(meta["step"]) is int
            and meta["step"] > 0
            and type(meta["effective_k_total"]) is int
            and meta["effective_k_total"] >= 640,
            "require a trained full-slate EMA",
        )
        require(
            type(report["n_queries"]) is int
            and report["n_queries"] == len(ids)
            and type(report["n_templates_total"]) is int
            and report["n_templates_total"] > 0
            and report["assembly_only"] is False
            and report["errors"] == []
            and all(
                type(report[k]) is int and report[k] == 0
                for k in ("n_deadline_skips", "n_fallbacks", "n_fp32_fallbacks")
            ),
            "degraded inference",
        )
        return conditions(digest, report, assets)

    def products(self, root, ids, receipt, *, issuing=False):
        """Validate the full unlabeled output before publication and again at grading."""
        paths = {name: root / name for name in FILES}
        before = {k: raw_file_identity(p) for k, p in paths.items()}
        files = {k: sha(p) for k, p in paths.items()}
        if issuing:
            receipt["files"] = files
        options = check_header(receipt)
        require(files == receipt["files"], "protocol input changed")
        digest = load(paths["digests.json"].read_bytes())
        report = load(paths["report.json"].read_bytes())
        runtime = self.validate(
            digest, report, ids, receipt["checkpoint"], assets=receipt["assets"], **options
        )
        require(
            digest["provenance"].get("writer_offers_sha256") == receipt["writer"]
            and ("n_writer_added" in report) == (receipt["writer"] is not None)
            and type(report.get("n_writer_added", 0)) is int
            and 0 <= report.get("n_writer_added", 0) <= report["n_c3_total"],
            "unexpected writer assignment",
        )
        policy = digest["provenance"]["policy"]
        require(
            type(policy.get("disable_alt_hyps")) is bool and type(report.get("n_alt_pass1")) is int,
            "missing precursor evidence",
        )
        require(digest["support_sha256"] == files["digests.support.parquet"], "changed proposal census")
        support = pl.read_parquet(paths["digests.support.parquet"])
        largest = validate_support(support, ids, digest["empty_support"])
        require(
            all(
                type(report[k]) is int
                for k in ("n_cands_total", "n_c3_total", "n_empty_support", "max_slate_size")
            )
            and support.height == report["n_cands_total"]
            and support["is_c3"].sum() == report["n_c3_total"]
            and report["n_empty_support"] == len(digest["empty_support"])
            and largest == report["max_slate_size"]
            and report["max_slate_size"] <= report["checkpoint_meta"]["effective_k_total"],
            "proposal census and report disagree",
        )
        csv = pl.read_csv(paths["submission.csv"], infer_schema=False)
        require(
            csv.columns == ["molecule_id", "smiles"] and csv["molecule_id"].to_list() == ids,
            "wrong CSV roster",
        )
        rows = csv["smiles"].str.split(";")
        require(
            rows.null_count() == 0
            and (rows.list.len() == 25).all()
            and (rows.explode(empty_as_null=False).str.len_bytes() > 0).all(),
            "wrong CSV width",
        )
        require(
            before == {k: raw_file_identity(p) for k, p in paths.items()},
            "products changed during validation",
        )
        return digest, report, support, rows, (policy, receipt["stack"], receipt["assets"], runtime)
