"""Re-qualify the realized V4 joint tape against the full PathIon exposure embargo."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.compile_cache import grant
from casmi.forward.refit import signed
from casmi.omni import data as odata
from casmi.omni import startup, train
from scripts.omni_np.assemble import recipe
from scripts.omni_np.fitrows import CORPUS_KEYS, CORPUS_KEYS_SHA, SCAN_META, bound
from scripts.omni_np.v4_corpus import V4_SCOPE
from scripts.omni_np.v4_plan_audit import JOINT_OVERLAP
from scripts.simdata.prepare import DEV, H1, NP500, protected_drawings

FORMAT = "path-ion-v4-guard-v1"
ROOT = Path("data/tmp/omni_np_v4_20261125")
AUDIT_SHA = "62b926d8a4e9c0ae04c734fc5103f8a3d66e8aa764bd58ae91374018b1346a65"
STEP_SHA = "efaed6389b5cfaf07d14a8537885f9716e06ed90776dd8fbf8ae0d89f6049820"


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def open_archive(archive_path, plan_digest, steps_digest):
    """Open the exact prepacked tape with the original plan and file-identity checks."""
    archive = read(signed(archive_path, plan_digest))
    plan = startup.load_plan(archive_path.parent, archive)
    directory = archive_path.parent / "steps-0"
    layout = read(signed(directory / "manifest.json", steps_digest))
    if (layout["plan_key"] != archive_path.parent.name or layout["codec"] != list(startup.STEP_CODEC)
            or layout["first"] != 0 or layout["stop"] != len(plan.comb_bucket)
            or set(layout["identity"]) != {"steps.bin", "index.npz"}):
        raise ValueError("the prepacked joint steps do not bind the rank plan")
    for name, identity in layout["identity"].items():
        if startup.file_identity(directory / name) != identity:
            raise ValueError(f"changed physical joint tape file: {directory / name}")
    with np.load(directory / "index.npz", allow_pickle=False) as index:
        offsets, buckets, sizes = (index[k] for k in ("offsets", "bucket", "nbytes"))
    expected_sizes = np.array([shape.layout()[1] for shape in plan.comb_shapes], dtype=np.int64)[plan.comb_bucket]
    if (len(offsets) != layout["stop"] + 1 or offsets[0] != 0 or not (np.diff(offsets) > 0).all()
            or offsets[-1] != (directory / "steps.bin").stat().st_size
            or not np.array_equal(buckets, plan.comb_bucket) or not np.array_equal(sizes, expected_sizes)):
        raise ValueError("joint tape byte offsets, shapes or bucket ownership differ from the signed plan")
    return plan, startup.Steps(directory, layout["first"], layout["stop"], offsets, buckets, sizes)


def open_fit(path: Path):
    """Reopen the guarded batch stream without loading a model checkpoint."""
    guard = read(path)
    if (guard["format"] != FORMAT or guard["initializer"] is not None or set(guard["overlap"]) != {
        "copy_scans", "positive_keys", "negative_keys", "wrong_owner", "wrong_source", "admissibility", "outer_keys",
    } or any(guard["overlap"].values())):
        raise ValueError("PathIon requires its completed zero-exposure fit receipt")
    audit_path = bound(ROOT / "joint-plan-audit.json", AUDIT_SHA)
    audit = read(audit_path)
    if (guard["joint_plan_audit"] != receipt.file_digest(audit_path)
            or guard["archive_path"] != audit["archive_path"] or guard["archive"] != audit["archive"]
            or guard["step_layout"]["sha256"] != STEP_SHA or guard["steps"] != audit["steps"]):
        raise ValueError("PathIon admission does not bind the audited V4 archive")
    plan, steps = open_archive(Path(guard["archive_path"]), guard["archive"], guard["step_layout"])
    if steps.stop != guard["steps"]:
        raise ValueError("sealed PathIon step count changed")
    return plan, steps


def panel_keys(data: Path, base: dict, blocked: pl.Series):
    panels, reports = [], {}
    for name, relative, field, count in (("w1", DEV, "smiles", 2750), ("np500", NP500, "smiles", 500),
                                         ("h1", H1, "drawing", 156)):
        path = signed(data / relative, base["inputs"][str(relative)])
        truths = protected_drawings(path, field, count, grant())
        keys = pl.concat([truths["metric_key"], truths["key"].rename("metric_key")]).unique()
        if name == "h1":
            family = pl.read_parquet(path, columns=["strict_family"])["strict_family"].drop_nulls().unique()
            keys = pl.concat([keys, family.rename("metric_key")]).unique()
        if (keys.str.len_bytes() != 14).any() or not keys.is_in(blocked.implode()).all():
            raise ValueError(f"a full-scope {name} answer key escaped the V4 structural embargo")
        reports[name] = {"owners": count, "metric_keys": truths["metric_key"].n_unique(),
                         "veto_keys_with_aliases": len(keys), "source": receipt.file_digest(path)}
        panels.append(keys)
    return pl.concat(panels).unique(), reports


def realized_roles(plan, cfg, blocked: pl.Series, forbidden: np.ndarray, meta: pl.DataFrame, keys: pl.DataFrame):
    """Reconstruct the realized graph and scan roles from packed row and stream ordinals."""
    groups, listed = train.training_lists(cfg)
    if listed is None or plan.nll is None or plan.rank is None or plan.rank.matched is None:
        raise ValueError("the guarded archive requires all V4 objective lanes")
    solo, rank = plan.nll, plan.rank
    spectra = np.concatenate((solo.spec, rank.spec))
    admit = np.zeros(len(meta), dtype=bool)
    admit[groups.spec] = True
    if not admit[spectra].all() or np.isin(spectra, forbidden).any():
        raise ValueError("a realized acquisition is outside the independent V4 copy-closed fit")
    physical_owner = meta["mol_id"].to_numpy()
    physical_e180 = (meta["lib"] == "enveda-180").to_numpy()
    nll_members = np.searchsorted(groups.mol_id, physical_owner[solo.spec])
    rank_members = np.repeat(rank.member, np.diff(rank.spec_off))
    if (not np.array_equal(groups.mol_id[nll_members], physical_owner[solo.spec])
            or not np.array_equal(groups.row[nll_members], np.repeat(solo.item, np.diff(solo.spec_off)))
            or not np.array_equal(groups.mol_id[rank_members], physical_owner[rank.spec])):
        raise ValueError("a realized measured scan points to a different owner or packed drawing")
    if (not np.array_equal(groups.e180[nll_members], physical_e180[solo.spec])
            or not np.array_equal(groups.e180[rank_members], physical_e180[rank.spec])):
        raise ValueError("a realized measured scan differs from its signed source class")
    target = rank.col[np.repeat(rank.c_off[:-1], rank.k) + rank.truth]
    if ((listed.kind[target] != odata.TRUTH).any()
            or not np.array_equal(listed.owner[target], groups.mol_id[rank.member])):
        raise ValueError("a realized comparative target does not bind its physical measured truth")

    used = np.unique(rank.col)
    measured = listed.owner[used[listed.kind[used] == odata.TRUTH]]
    positives = np.unique(np.r_[physical_owner[spectra], measured])
    positive_keys = keys["metric_key"].gather(positives)
    if positive_keys.null_count() or (positive_keys.str.len_bytes() != 14).any():
        raise ValueError("a realized positive lacks a corrected metric key")
    if positive_keys.is_in(blocked.implode()).any():
        raise ValueError("a realized positive or same-formula donor is an outer metric key")

    negative = used[listed.kind[used] != odata.TRUTH]
    group = np.repeat(np.arange(len(listed.g_off) - 1), np.diff(listed.g_off))
    physical = pl.DataFrame({"group": group[negative], "row": listed.row[negative]})
    known = pl.read_parquet(cfg.mined, columns=["group", "row", "key"])
    negative_keys = physical.join(known, on=["group", "row"], how="left", validate="1:1")
    actual = negative_keys["key"]
    if (actual.null_count() or (actual.str.len_bytes() != 14).any()
            or actual.is_in(blocked.implode()).any()):
        raise ValueError("a realized rival is embargoed or lacks a unique drawing key certificate")
    if negative_keys.group_by("row").agg(pl.col("key").n_unique()).filter(pl.col("key") != 1).height:
        raise ValueError("a packed rival row has inconsistent metric-key certificates")
    return {"solo_scan_draws": len(solo.spec), "rank_scan_draws": len(rank.spec),
            "distinct_acquisitions": len(np.unique(spectra)), "positive_owners": len(positives),
            "distinct_positive_keys": positive_keys.n_unique(), "negative_roles": len(negative),
            "negative_rows": negative_keys["row"].n_unique(), "negative_keys": actual.n_unique(),
            "rank_units": len(rank.group), "matched_units": int(rank.matched.sum())}


def build():
    audit_path = bound(ROOT / "joint-plan-audit.json", AUDIT_SHA)
    audit = read(audit_path)
    if audit["format"] != "omni-v4-joint-plan-v1" or audit["overlap"] != JOINT_OVERLAP:
        raise ValueError("missing original realized V4 role audit")
    for name, digest in audit["inputs"].items():
        signed(Path(name), digest)
    joint = signed(ROOT / "joint/manifest.json", audit["fit_binding"])
    recipe_path = ROOT / "joint-donors/recipe.json"
    cfg = recipe(recipe_path)
    if not Path(cfg.sealed_fit).samefile(joint) or train.fit_binding(cfg) != audit["fit_binding"]:
        raise ValueError("the V4 graph and acquisition generations differ from their original role proof")
    corpus = ROOT / "corpus"
    corpus_path = signed(corpus / "manifest.json", audit["parent_corpus"])
    v4 = read(corpus_path)
    if (v4["format"] != 3 or v4["scope"] != V4_SCOPE or not v4["report"]["series_scope"]
            or not v4["report"]["final_owner_mirror_closure"]
            or not v4["report"]["overlap"] or any(v4["report"]["overlap"].values())):
        raise ValueError("the V4 corpus does not certify series and acquisition-copy embargoes")
    rivals_path = signed(ROOT / "rivals/manifest.json", read(joint)["inputs"]["rivals"])
    rivals = read(rivals_path)
    if (rivals["fitrows"] != audit["parent_corpus"] or not rivals["overlap"] or any(rivals["overlap"].values())
            or rivals["outputs"]["lists.parquet"] != receipt.file_digest(Path(cfg.mined))):
        raise ValueError("the negative roles lack the V4 drawing/series certificate")
    base_path = signed(Path("data/tmp/simdata_20261124/guard-v2/manifest.json"), v4["inputs"]["guard"])
    blocked_path = signed(corpus / "blocked-keys.parquet", v4["outputs"]["blocked-keys.parquet"])
    blocked = pl.read_parquet(blocked_path)["metric_key"]
    outer, panels = panel_keys(Path("data"), read(base_path), blocked)
    veto_path = signed(corpus / "blocked-copy-scans.npy", v4["outputs"]["blocked-copy-scans.npy"])
    forbidden = np.load(veto_path, allow_pickle=False)
    archive_path = Path(audit["archive_path"])
    step_layout = receipt.file_digest(bound(archive_path.parent / "steps-0/manifest.json", STEP_SHA))
    plan, steps = open_archive(archive_path, audit["archive"], step_layout)
    if steps.stop != audit["steps"] or steps.stop != len(plan.rank.ends) or steps.stop != len(plan.nll.ends):
        raise ValueError("native objective lanes do not span the exact audited step count")
    keys = pl.read_parquet(bound(Path("data") / CORPUS_KEYS, CORPUS_KEYS_SHA), columns=["mol_id", "metric_key"])
    meta = pl.read_parquet(Path("data") / SCAN_META, columns=["mol_id", "lib"])
    if not np.array_equal(keys["mol_id"], np.arange(len(keys))) or meta["mol_id"].max() >= len(keys):
        raise ValueError("physical spectra do not bind to the corrected corpus owner keys")
    found = realized_roles(plan, cfg, blocked, forbidden, meta, keys)
    for name in ("solo_scans", "rank_scans", "matched_units", "negative_roles"):
        if found[name.replace("_scans", "_scan_draws")] != audit[name]:
            raise ValueError(f"reconstructed joint roles differ from the original {name} count")
    return {
        "format": FORMAT, "initializer": None, "steps": steps.stop, "archive_path": str(archive_path),
        "archive": audit["archive"], "step_layout": step_layout, "joint_plan_audit": receipt.file_digest(audit_path),
        "overlap": JOINT_OVERLAP | {"admissibility": 0, "outer_keys": 0},
        "exposure": found | {"blocked_keys": len(blocked), "rekeyed_outer_keys": len(outer),
                             "blocked_copy_scans": len(forbidden), "panels": panels,
                             "series_scope": v4["report"]["series_scope"]},
        "inputs": {"positive": audit["parent_corpus"], "rivals": receipt.file_digest(rivals_path),
                   "joint": audit["fit_binding"], "blocked_keys": receipt.file_digest(blocked_path),
                   "blocked_copy_scans": receipt.file_digest(veto_path)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with usage.Scope() as scope:
        value = build()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    receipt.write(args.out, value | {"usage": scope.report()})
    print(json.dumps(value["exposure"]), flush=True)


if __name__ == "__main__":
    main()
