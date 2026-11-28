"""Replay the frozen v7-fix Stage 2 with the signed H1 clean Writer K16 append.

The native shortlist stays fixed. Only new metric keys enter, with legacy
generated-row metadata and the existing reader channels. This is a held
Stage-2 comparison before the C2 placement policy.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import polars as pl

FORMAT = "casmi-v7fix-h1-clean-append-v1"
H1 = "tmp/lead/h1e2e/run"
PANEL = "h1-k128"
ARCHIVE = "stage2/3308800-0.parquet"
POOL = "tree/writer/work/ranked.parquet"
SUBMISSION = "work/submission.csv"
OVERLAY = "kaggle/casmi-overlay-s2o-nbl-mk-em1-safe-fix"
KEYS = ("qid", "ik14")
METRIC = ("qid", "metric_key")
H1_QUERIES = 154
H1_SCANS = 1997
H1_ROWS = 76619
PEAK_FILES = ("cands.parquet", "queries.parquet", "dens.npy", "desc.npy", "w.npy", "max_peaks.txt")
# CUDA index_add_ in the archived readout accumulates candidate peaks in
# a variable order. The measured H1 repeat diverged by 2.29e-4 on 49
# raw inputs at the tighter tolerance, before scoring any writer rows.
READOUT_ATOL = 5e-4
PINNED = {
    ARCHIVE: "da49de8971a273c2856ae20fe19732fcddf8490dbdb874fd41217e50b06c2190",
    POOL: "e2895275a61da1c83c186e791faf4fe84a717b3867947e7da04ea11afcd3e2b6",
    SUBMISSION: "aef428deee8774b9b9b68adb8f0314319136adfc87ff1ada7fbf6b32819679a4",
    "tree/data/test/queries.parquet": "6512693c38417cb3e590fe95f306ffe808530b2240adfa42e26b6a1c5f8321f4",
    "tree/data/test/work/analogs.parquet": "1faf773727279587bf2933754ee383a5a087055fe76974d733f698b5001d7370",
    "tree/src/casmi/rank.py": "5d57b1cb330136582d35dac106d7727f942ce16cbf44b6c96df3fda03bdd16f5",
    "tree/src/casmi/submit.py": "9f5bcc5514d895441d0a84c583b43df41957a93fc22a2495e8bb86253ba5fe2d",
    "tree/data/models/forward.pt": "e8a7d6f43cea866c33f735410274ab9a4eeb45ce1d763ea49ad31e02c0171a74",
    "tree/data/models/inverse.pt": "844936b437742a5db9aa3fc191ade000964e5b0de919f25af34a3d274da803f7",
    "tree/data/models/readout.pt": "5c4078a7f3bb976f5a50e01949706ab6823e2aed56fb6ba678901efae5badec5",
    "tree/data/models/omni/ema_2822.pt": "a8080551edb8dbe8f2802fd99456336f1a5f770794d8fd44c3cbda50ebff8b52",
}
GENERATED_DEFAULTS = {
    "in_pubchem": False, "in_coconut": False, "in_lotus": False, "in_library": False,
    "pc_n_cids": 0, "pc_literature": 0., "pc_patents": 0., "pc_synonyms": 0,
    "generated": True, "n_routes": 1, "guided": False, "guided_routes": 0,
}


def _match_novel(pool: Path, base: pl.DataFrame, offers: pl.DataFrame, workers: int) -> tuple[pl.DataFrame, int, int]:
    from casmi.chem import hill, keys_sharing, parse_formula

    offers = offers.select(*METRIC, "smiles", "formula").cast({"qid": base.schema["qid"]})
    stored = pl.scan_parquet(pool).select(*KEYS, "formula", "smiles")
    formulas = sorted(set(stored.select("formula").unique().collect()["formula"]) | set(offers["formula"]))
    # InChI14 keeps heavy-atom connectivity but ignores a protonation-only
    # difference. Prefilter on heavy composition, treating unsupported
    # formula text as unknown rather than silently losing a possible match.
    def heavy(formula: str) -> str | None:
        try:
            return hill({el: n for el, n in parse_formula(formula).items() if el not in ("H", "D", "T")})
        except ValueError:
            return None

    mapping = pl.DataFrame({"formula": formulas, "heavy": [heavy(f) for f in formulas]})
    target = offers.join(mapping, on="formula", validate="m:1").select("qid", "heavy").unique()
    ids = pl.concat([
        target.filter(pl.col("heavy").is_not_null()),
        target.filter(pl.col("heavy").is_null()).select("qid").join(mapping.select("heavy").unique(), how="cross"),
    ]).unique()
    near = (stored.join(mapping.lazy(), on="formula")
            .join(ids.lazy(), on=("qid", "heavy"), how="semi")
            .collect(engine="streaming"))
    unknown = (stored.filter(pl.col("formula").is_in(mapping.filter(pl.col("heavy").is_null())["formula"].implode()))
               .collect(engine="streaming"))
    near = pl.concat([near.select(*KEYS, "smiles"), unknown.select(*KEYS, "smiles")])
    found = keys_sharing(near["smiles"], offers["smiles"], workers,
                         groups=near["qid"], target_groups=offers["qid"])
    matches = (near.select(*KEYS).with_columns(metric_key=pl.Series(np.char.decode(found, "ascii")))
               .filter(pl.col("metric_key") != ""))
    known = offers.select(METRIC).join(matches.select(METRIC).unique(), on=METRIC, how="semi")
    in_base = known.join(matches.join(base.select(KEYS), on=KEYS, how="semi").select(METRIC).unique(),
                         on=METRIC, how="semi")
    novel = offers.join(known, on=METRIC, how="anti", maintain_order="left")
    return novel, len(in_base), len(known) - len(in_base)


def _generated(base: pl.DataFrame, offers: pl.DataFrame, workers: int) -> pl.DataFrame:
    from casmi.cache import cached_values
    from casmi.chem import parse_formula
    from casmi.generate.pipeline import IDENTITY_CACHE, _identities

    structures = offers.select("smiles", "formula").unique()
    identities = cached_values(IDENTITY_CACHE, structures["smiles"].unique().sort().to_list(), _identities,
                               {"ik14": pl.String, "formula": pl.String, "mono": pl.Float64}, workers,
                               chunk=256)
    exact = structures.join(identities.rename({"formula": "literal_formula"}), on="smiles", validate="m:1")
    formulas = {formula: parse_formula(formula)
                for formula in set(exact["formula"]) | set(exact["literal_formula"].drop_nulls())}
    if (len(exact) != len(structures) or exact["ik14"].null_count() or not exact["mono"].is_finite().all()
            or any(formulas.get(actual) != formulas[issued]
                   for actual, issued in exact.select("literal_formula", "formula").iter_rows())):
        raise ValueError("a signed clean Writer drawing changed literal identity or formula")
    exact = exact.drop("literal_formula")
    masses = base.select("qid", "query_mass").unique()
    if masses["qid"].is_duplicated().any() or not masses["query_mass"].is_finite().all():
        raise ValueError("legacy H1 requires one finite original query mass")
    novel = (offers.join(exact, on=("smiles", "formula"), validate="m:1")
             .join(masses, on="qid", validate="m:1")
             .with_columns(pl.lit(value).cast(base.schema[name]).alias(name)
                           for name, value in GENERATED_DEFAULTS.items())
             .with_columns(lib_mol_id=pl.lit(None, dtype=base.schema["lib_mol_id"])).sort(KEYS))
    if (len(novel) != len(offers) or novel.select(KEYS).is_duplicated().any()
            or novel.join(base.select(KEYS), on=KEYS, how="semi").height):
        raise ValueError("clean K16 append changed ownership or collided with a native literal")
    return novel


def _bind(data: Path, inputs):
    from scripts.kaggle.stage_clean_v5 import CHECKPOINT_SHA256, DECODE_SHA256
    from scripts.specworld.evaluate_clean_writer import DECODE_FORMAT, ISSUE_FORMAT, ROLES, SCORE_SHA
    from scripts.specworld.fit_clean_writer_incumbent import ISSUE, ISSUE_SHA
    from scripts.specworld.formula_picker_panels import open_score_panel
    from scripts.specworld.read_union_incumbent import _artifact, _read
    from scripts.specworld.score_clean_writer_incumbent import issued_prefix

    run = data / H1
    tree = run / "tree"
    for name, expected in PINNED.items():
        inputs.bind(run / name, expected)
    stage = _read(inputs, run / ARCHIVE.replace(".parquet", ".json"))
    if (stage["rows"] != H1_ROWS or Path(stage["ranker"]).resolve() != (tree / "data/models/ranker_s2").resolve()
            or Path(stage["module"]).resolve() != (tree / "src/casmi/submit.py").resolve()):
        raise ValueError("the legacy shortlist is not the original H1 Stage-2 dump")

    overlay = data / OVERLAY
    header = _read(inputs, overlay / "casmi-overlay.json")["stage2_omni"]
    contract = _read(inputs, tree / "data/models/ranker_s2/contract.json")
    features = contract["features"]
    if (len(features) != 184 or header["features"] != len(features) or any("pc_sids" in n for n in features)
            or not header["withheld_analogs"]):
        raise ValueError("expected the frozen 184-feature v7-fix contract")
    for name, sha in header["folds"].items():
        inputs.bind(tree / "data/models/ranker_s2" / name, sha)
    if set(header["folds"]) != {f"fold{i}.txt" for i in range(5)}:
        raise ValueError("incorrect Stage-2 fold roster")
    for name in ("omni.json", "ema_2822.pt"):
        inputs.bind(overlay / "data/models/omni" / name)
    if inputs.digests[str((overlay / "data/models/omni/ema_2822.pt").resolve())]["sha256"] != PINNED[
        "tree/data/models/omni/ema_2822.pt"
    ]:
        raise ValueError("archived and staged Omni checkpoint bytes disagree")
    for name in PEAK_FILES:
        inputs.bind(tree / "data/test/work/peaks" / name)

    score_home = data / ROLES.relative_to("data") / "score"
    physical = _read(inputs, score_home / "manifest.json", SCORE_SHA)["panels"][PANEL]
    tape, raw = open_score_panel(score_home, PANEL)
    if raw.resolve() != (tree / "data/test/spectra_store").resolve():
        raise ValueError("blind issuance and v7-fix use different physical SpectrumStores")
    for p in sorted(raw.iterdir()):
        if p.is_file():
            inputs.bind(p)
    q_tape = _artifact(inputs, tape.parent, physical, "queries.parquet")
    scans_tape = _artifact(inputs, tape.parent, physical, "scans.parquet")
    signed = pl.read_parquet(q_tape).sort("qid")
    queries = (pl.read_parquet(tree / "data/test/queries.parquet")
               .rename({"mol_id": "qid"}).sort("qid"))
    query_scans = queries.select("qid", "spectra").cast({"qid": pl.Int64, "spectra": pl.List(pl.Int64)})
    if (len(queries) != H1_QUERIES or query_scans["spectra"].list.len().sum() != H1_SCANS
            or not query_scans.equals(signed.select("qid", "spectra"))):
        raise ValueError("blind Writer and v7-fix H1 physical acquisitions differ")

    holder = data / ISSUE
    issue = _read(inputs, holder / "issue.json", ISSUE_SHA)
    decode_path = inputs.bind(holder.with_name("outer-decode") / "decode.json", DECODE_SHA256)
    decode = json.loads(decode_path.read_text())
    if (decode["format"] != DECODE_FORMAT or issue["format"] != ISSUE_FORMAT
            or issue["decode"] != inputs.digests[str(decode_path)]
            or issue["checkpoint"] != decode["checkpoint"]
            or issue["checkpoint"]["sha256"] != CHECKPOINT_SHA256
            or any(decode["inputs"][str(p)] != inputs.digests[str(p)] for p in (q_tape, scans_tape))):
        raise ValueError("expected the clean checkpoint's exact blind issue and physical decode")
    owners = pl.read_parquet(_artifact(inputs, holder, issue, f"{PANEL}/queries.parquet")).sort("qid")
    if not owners.select("qid", "bag_id").equals(signed.select("qid", "bag_id")):
        raise ValueError("clean issue owners differ from the signed H1 acquisitions")
    offers = issued_prefix(pl.read_parquet(_artifact(inputs, holder, issue, f"{PANEL}/offers.parquet")), owners)
    analogs = pl.read_parquet(tree / "data/test/work/analogs.parquet")
    if (len(analogs) != 25 * H1_QUERIES or not analogs["qid"].unique().sort().equals(queries["qid"])
            or analogs.group_by("qid").len()["len"].n_unique() != 1):
        raise ValueError("expected the frozen 25-slot H1 analog search")

    base = pl.scan_parquet(run / ARCHIVE).select(pl.exclude("pc_sids", "is_true")).collect()
    if (len(base) != H1_ROWS or base.select(KEYS).is_duplicated().any() or not base["stage2_score"].is_finite().all()
            or base.group_by("qid").len()["len"].min() < 100
            or not base["qid"].unique().sort().equals(queries["qid"])):
        raise ValueError("native shortlist identity, roster or baseline scores differed")
    return run, tree, overlay, features, base, queries, offers


def _prepare(data: Path, out: Path, workers: int) -> None:
    from casmi import disk, receipt, usage
    from casmi.specworld.data import check_unsealed
    from scripts.frag_physics.roster import Inputs

    data, out = map(check_unsealed, (data, out))
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    inputs = Inputs()
    with usage.Scope() as scope, TemporaryDirectory(prefix=".v7fix-h1-", dir=out.parent) as tmp:
        pending = Path(tmp) / "ready"
        pending.mkdir()
        run, tree, overlay, features, base, queries, offers = _bind(data, inputs)
        offered_novel, in_base, in_tail = _match_novel(run / POOL, base, offers, workers)
        novel = _generated(base, offered_novel, workers)
        mirror = pending / "frozen"
        mirror.mkdir()
        disk.clone(tree / "src", mirror / "src")
        (mirror / "data").mkdir()
        for name in ("analog_reference", "corpus", "db", "models", "test"):
            (mirror / "data" / name).symlink_to(tree / "data" / name, target_is_directory=True)
        disk.clone(tree / "data/cache", mirror / "data/cache")
        # The cloned cache may contain a lock pointing at the staged archive.
        for lock in (mirror / "data/cache").rglob("lock"):
            if lock.is_symlink():
                lock.unlink()
        artifacts = {"base.parquet": base, "queries.parquet": queries, "novel.parquet": novel}
        for name, frame in artifacts.items():
            frame.write_parquet(pending / name)
        receipt.write(pending / "plan.json", {
            "format": FORMAT, "run": str(run), "overlay": str(overlay), "features": features,
            "queries": len(queries), "scans": H1_SCANS, "original_drawings": len(base),
            "offered": len(offers), "new_drawings": len(novel), "excluded_native_keys": in_base,
            "excluded_tail_keys": in_tail,
            "new_physical_pairs": int(novel.join(queries.select("qid", pl.col("spectra").list.len()), on="qid",
                                                 validate="m:1")["spectra"].sum()),
            "source": receipt.file_digest(Path(__file__)), "inputs": inputs.digests,
            "outputs": {name: receipt.file_digest(pending / name) for name in artifacts}, "usage": scope.report(),
        })
        pending.rename(out)
    print((out / "plan.json").read_text())


def _splice_peaks(old: Path, new: Path, target: Path) -> None:
    a, b = (pl.read_parquet(root / "queries.parquet").sort("qid") for root in (old, new))
    cross = b.join(a, on="qid", how="left", validate="1:1", suffix="_old")
    if ((old / "max_peaks.txt").read_bytes() != (new / "max_peaks.txt").read_bytes()
            or cross["n_peaks_old"].null_count()
            or not cross["n_peaks"].equals(cross["n_peaks_old"])):
        raise ValueError("old and novel Forward peak layouts differ")
    for name in ("desc.npy", "w.npy"):
        x, y = (np.load(root / name, mmap_mode="r") for root in (old, new))
        for start, native, n in cross.select("peak_off", "peak_off_old", "n_peaks").iter_rows():
            if x.dtype != y.dtype or not np.array_equal(x[native:native + n], y[start:start + n], equal_nan=True):
                raise ValueError(f"old and novel Forward peak values differ: {name}")
    target.mkdir()
    for name in ("desc.npy", "w.npy", "queries.parquet", "max_peaks.txt"):
        (target / name).symlink_to(old / name)
    d, e = (np.load(root / "dens.npy", mmap_mode="r") for root in (old, new))
    if d.ndim != 1 or e.ndim != 1 or d.dtype != e.dtype:
        raise ValueError("old and novel Forward density stores have different layouts")
    dst = np.lib.format.open_memmap(target / "dens.npy", mode="w+", dtype=d.dtype, shape=(len(d) + len(e),))
    dst[:len(d)], dst[len(d):] = d, e
    dst.flush()
    layout = pl.concat([
        pl.read_parquet(old / "cands.parquet"),
        pl.read_parquet(new / "cands.parquet").with_columns(pl.col("peak_off") + len(d)),
    ]).sort(KEYS)
    if layout.select(KEYS).is_duplicated().any():
        raise ValueError("old and novel peak layouts overlap")
    layout.write_parquet(target / "cands.parquet")


def _frozen_score(prepared: Path, out: Path, workers: int) -> None:
    # This process imports only the archived source tree. The parent verifies
    # the inputs and binds the resulting predictions with current receipts.
    import lightgbm as lgb
    import torch

    from casmi import rank, submit
    from casmi.cuda_graph import use_expandable_segments
    from casmi.forward.readout import readout_scores
    from casmi.forward.score import forward_scores
    from casmi.spectra import SpectrumStore

    if not os.environ.get("MLQ_JOB_ID"):
        raise ValueError("frozen Stage-2 readers require mlq and gpuscope admission")
    plan = json.loads((prepared / "plan.json").read_text())
    mirror = prepared / "frozen"
    if submit.ROOT != mirror.resolve():
        raise ValueError("v7-fix stage loaded from the wrong source root")
    models = mirror / "data/models"
    depot = Path(plan["overlay"]) / "data/models/omni"
    header = json.loads((depot / "omni.json").read_text())
    ckpt = torch.load(depot / header["ckpt"], map_location="cpu", mmap=True, weights_only=False)
    if (header["precision"] != "fp16" or ckpt["omni"].get("readout_list") is not False
            or ckpt["omni"].get("inverse") is not False or ckpt["omni"].get("prior") != "none"):
        raise ValueError("novel-only Omni reading requires the frozen pointwise checkpoint")
    del ckpt
    ranker = models / "ranker_s2"
    for fold in sorted(ranker.glob("fold*.txt")):
        if lgb.Booster(model_file=str(fold)).feature_name() != plan["features"]:
            raise ValueError("v7-fix fold's feature contract changed")

    raw = pl.read_parquet(prepared / "base.parquet")
    base = raw.drop("stage2_score")
    queries = pl.read_parquet(prepared / "queries.parquet")
    novel = pl.read_parquet(prepared / "novel.parquet")
    reference = rank.predict(ranker, base)
    if not np.array_equal(reference, raw["stage2_score"].to_numpy()):
        raise ValueError("frozen fold mean did not reproduce all native H1 Stage-2 scores")

    use_expandable_segments()
    qstore = SpectrumStore(mirror / "data/test/spectra_store")
    analogs = pl.read_parquet(mirror / "data/test/work/analogs.parquet")
    out.mkdir()
    stamps = {}
    started = perf_counter()
    old_peaks = Path(plan["run"]) / "tree/data/test/work/peaks"
    ref_fwd = base.select(*KEYS, "fwd_ll")
    readout = models / "readout.pt"
    again = base.select(*KEYS, "fwd_readout").join(
        readout_scores(readout, old_peaks, ref_fwd).rename({"fwd_readout": "replay"}),
        on=KEYS, validate="1:1", maintain_order="left",
    )
    saved, replay = (again[name].to_numpy() for name in ("fwd_readout", "replay"))
    if not np.array_equal(np.isfinite(replay), np.isfinite(saved)):
        raise ValueError("the native Forward readout replay changed coverage")
    np.testing.assert_allclose(replay, saved, rtol=0, atol=READOUT_ATOL, equal_nan=True)
    readout_error = float(np.nanmax(np.abs(saved - replay)))
    replay_prediction = rank.predict(ranker, base.with_columns(fwd_readout=pl.Series(replay, nan_to_null=True)))
    top = []
    for scores in (reference, replay_prediction):
        top.append(base.select(*KEYS).with_columns(score=pl.Series(scores))
                   .sort("qid", "score", "ik14", descending=[False, True, False])
                   .group_by("qid").agg(pl.col("ik14").head(25)).sort("qid"))
    replay_changed_queries = top[0].filter(top[0]["ik14"] != top[1]["ik14"]).height
    print(f"historical readout repeat: max raw error {readout_error:.6g}, "
          f"{replay_changed_queries} changed raw top-25 lists", flush=True)
    stamps["control_readout_seconds"] = perf_counter() - started

    started = perf_counter()
    point, _ = submit.stage1_evidence(
        novel, queries, qstore, {None: models / "inverse.pt"}, submit.unseen_lib_default(),
        out / "stage1", workers, lambda msg: print(msg, flush=True), analogs=analogs,
    )
    if not point.select(KEYS).equals(novel.select(KEYS)):
        raise ValueError("legacy Stage-1 evidence changed the novel drawing order")
    stamps["new_stage1_seconds"] = perf_counter() - started

    started = perf_counter()
    new_peaks = out / "new_peak_density"
    new_fwd = forward_scores(models / "forward.pt", novel.select(*KEYS, "smiles"),
                             dict(queries.select("qid", "spectra").iter_rows()), qstore, workers,
                             peaks=new_peaks)
    if not new_fwd.select(KEYS).equals(novel.select(KEYS)):
        raise ValueError("legacy raw Forward changed the novel drawing order")
    stamps["new_forward_seconds"] = perf_counter() - started
    started = perf_counter()
    union_peaks = out / "union_peak_density"
    _splice_peaks(old_peaks, new_peaks, union_peaks)
    union_readout = readout_scores(readout, union_peaks, pl.concat([ref_fwd, new_fwd.select(*KEYS, "fwd_ll")]).sort(KEYS))
    stamps["union_readout_seconds"] = perf_counter() - started

    started = perf_counter()
    omni = submit.omni_channels(depot, novel.select(*KEYS, "smiles"), queries, qstore, workers, out / "omni")
    if not omni.select(KEYS).equals(novel.select(KEYS)):
        raise ValueError("legacy Omni evidence changed the novel drawing order")
    stamps["new_omni_seconds"] = perf_counter() - started
    started = perf_counter()
    held_keys = novel.select(*KEYS, "metric_key")
    scored_new = novel.drop("metric_key").join(point, on=KEYS, how="left", validate="1:1", maintain_order="left")
    scored_new = scored_new.join(new_fwd, on=KEYS, how="left", validate="1:1", maintain_order="left")
    scored_new = scored_new.join(omni, on=KEYS, how="left", validate="1:1", maintain_order="left")
    without_readout = base.drop("fwd_readout")
    union = pl.concat([without_readout, scored_new], how="diagonal_relaxed").sort(KEYS)
    union = union.join(union_readout, on=KEYS, how="left", validate="1:1", maintain_order="left")
    if set(union.columns) != set(base.columns) or len(union) != len(base) + len(novel):
        raise ValueError("new candidates must use the unchanged legacy feature schema")
    untouched = union.join(base.select(KEYS), on=KEYS, how="semi").select(without_readout.columns)
    if not untouched.equals(without_readout.sort(KEYS)):
        raise ValueError("an invariant archived Stage-2 input was modified")
    prediction = rank.predict(ranker, union)
    if not np.isfinite(prediction).all():
        raise ValueError("the frozen 184-feature model returned nonfinite scores")
    ranked = union.select(*KEYS, "smiles", "formula").with_columns(score=pl.Series(prediction))
    ranked.join(held_keys, on=KEYS, how="left", validate="1:1", maintain_order="left").write_parquet(out / "append-ranks.parquet")
    raw.select(*KEYS, "smiles", "formula", score="stage2_score").write_parquet(out / "base-ranks.parquet")
    for name, frame in (("base", raw.with_columns(score="stage2_score")), ("append", ranked)):
        submit.top_answers(frame.with_columns(is_true=pl.lit(False)), "score", workers).write_parquet(
            out / f"{name}-answers.parquet")
    stamps["rank_and_answers_seconds"] = perf_counter() - started
    (out / "scored.json").write_text(json.dumps({
        "original_score_parity": True, "readout_control_max_abs_delta": readout_error,
        "readout_control_atol": READOUT_ATOL, "readout_control_top25_changed_queries": replay_changed_queries,
        "rows": len(union), "new_rows": len(novel), "feature_count": len(plan["features"]),
        "times": stamps, "torch": torch.__version__, "device": torch.cuda.get_device_name(0),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }, indent=2) + "\n")


def _score(prepared: Path, workers: int) -> None:
    from casmi import receipt, usage
    from casmi.specworld.data import check_unsealed
    from scripts.frag_physics.roster import Inputs

    if not os.environ.get("MLQ_JOB_ID"):
        raise ValueError("frozen Stage-2 readers require mlq and gpuscope admission")
    prepared = check_unsealed(prepared)
    plan = json.loads((prepared / "plan.json").read_text())
    if plan["format"] != FORMAT or plan["source"] != receipt.file_digest(Path(__file__)):
        raise ValueError("prepared Stage-2 append uses another runner")
    out = prepared / "scores"
    if out.exists():
        raise FileExistsError(out)
    inputs = Inputs()
    for path, digest in plan["inputs"].items():
        inputs.bind(Path(path), digest)
    for name, digest in plan["outputs"].items():
        inputs.bind(prepared / name, digest)
    run = Path(plan["run"])
    mirror = prepared / "frozen"
    historical_python = run / "venv/bin/python"
    env = {**os.environ, "PYTHONPATH": str(mirror / "src"), "CASMI_SRC": str(mirror / "src"),
           "PYTHONDONTWRITEBYTECODE": "1"}
    for override in ("CASMI_INVERSE_DOMAIN", "CASMI_OMNI_DOMAIN", "CASMI_INVERSE_CATALOGUE",
                     "CASMI_INVERSE_CATALOGUE_SHA256"):
        env.pop(override, None)
    with usage.Scope() as scope, TemporaryDirectory(prefix=".v7fix-h1-score-", dir=prepared) as tmp:
        staged = Path(tmp) / "scores"
        subprocess.run([str(historical_python), str(Path(__file__).resolve()), "_frozen_score",
                        "--out", str(prepared), "--stage", str(staged), "--workers", str(workers)],
                       env=env, cwd=mirror, check=True)
        result = json.loads((staged / "scored.json").read_text())
        output_names = ["scored.json", "base-ranks.parquet", "append-ranks.parquet",
                        "base-answers.parquet", "append-answers.parquet"]
        results = {name: receipt.file_digest(staged / name) for name in output_names}
        # Publish only the candidate and answer tapes. Peak buffers stay in job scratch.
        published = Path(tmp) / "ready"
        published.mkdir()
        for name in output_names:
            (staged / name).rename(published / name)
        receipt.write(published / "manifest.json", {
            "format": FORMAT, "plan": receipt.file_digest(prepared / "plan.json"), "stats": result,
            "outputs": results, "usage": scope.report(),
        })
        published.rename(out)


def _read(data: Path, prepared: Path, workers: int) -> None:
    from casmi import receipt, usage
    from casmi.chem import metric_keys
    from casmi.specworld.data import check_unsealed
    from scripts.frag_physics.roster import Inputs
    from scripts.iso_unified.evaluate import paired
    from scripts.specworld.read_clean_writer_formula_held import SHELVES
    from scripts.specworld.read_union_incumbent import ROOT, _artifact, _read as read_receipt

    data, prepared = map(check_unsealed, (data, prepared))
    inputs = Inputs()
    out = prepared / "paired"
    if out.exists():
        raise FileExistsError(out)
    with usage.Scope() as scope, TemporaryDirectory(prefix=".v7fix-h1-paired-", dir=prepared) as tmp:
        plans = inputs.bind(prepared / "plan.json")
        plan = json.loads(plans.read_text())
        scored = read_receipt(inputs, prepared / "scores/manifest.json")
        if scored["format"] != FORMAT or scored["plan"] != inputs.digests[str(plans)]:
            raise ValueError("score receipt did not bind the exact Stage-2 append plan")
        roster = pl.read_parquet(_artifact(inputs, prepared, plan, "queries.parquet")).select("qid", "molecule_id")
        truth = pl.read_parquet(inputs.bind(data / "tmp/kaggle_v8_20261128/h1/truths.parquet"))
        shelf = data / ROOT / "incumbent-plus/h1-shelf"
        guard = read_receipt(inputs, shelf / "manifest.json", SHELVES["h1"])
        family = pl.read_parquet(_artifact(inputs, shelf, guard, "queries.parquet"), columns=["qid", "family", "truth_key"])
        owners = roster.join(truth, on="molecule_id", validate="1:1").join(
            family, on=("qid", "truth_key"), validate="1:1").sort("qid")
        if len(owners) != H1_QUERIES:
            raise ValueError("unpaired H1 truth and family denominator")
        answer = {arm: pl.read_parquet(_artifact(inputs, prepared / "scores", scored, f"{arm}-answers.parquet"))
                  for arm in ("base", "append")}
        issued = pl.read_csv(inputs.bind(Path(plan["run"]) / SUBMISSION, PINNED[SUBMISSION]), infer_schema=False)
        issued = roster.join(issued, on="molecule_id", validate="1:1").select(
            "qid", pl.col("smiles").str.split(";")).sort("qid")
        if len(issued) != H1_QUERIES or issued["smiles"].null_count():
            raise ValueError("missing archived pre-writer H1 issued answers")
        answer["archived"] = issued
        all_smiles = sorted({s for part in answer.values() for bag in part["smiles"] for s in bag})
        keys = {s: k.decode("ascii") for s, k in zip(all_smiles, metric_keys(all_smiles, workers), strict=True)}
        for arm in ("base", "archived"):
            if not answer[arm].sort("qid")["qid"].equals(owners["qid"]):
                raise ValueError(f"{arm} did not issue the original H1 roster")
        def key_sequences(part: pl.DataFrame) -> list[list[str]]:
            return [list(dict.fromkeys(keys[s] for s in bag[:25] if keys[s]))
                    for bag in part.sort("qid")["smiles"]]

        if key_sequences(answer["base"]) != key_sequences(answer.pop("archived")):
            raise ValueError("reissued native H1 control list differs from the archived issued key sequence")
        for arm, part in answer.items():
            joined = owners.select("qid", "truth_key").join(part, on="qid", how="left", validate="1:1").sort("qid")
            rr = []
            for goal, bag in joined.select("truth_key", "smiles").iter_rows():
                # H1's original issued-list read counted only the first
                # occurrence of a recognized metric key in the 25 guesses.
                guesses = list(dict.fromkeys(keys[s] for s in bag or [] if keys[s]))
                rr.append(1 / (guesses.index(goal) + 1) if goal in guesses else 0.)
            owners = owners.with_columns(pl.Series(f"{arm}_rr", rr))
        old, new = (owners[col].to_numpy() for col in ("base_rr", "append_rr"))
        if round(float(old.mean()), 4) != .5272:
            raise ValueError(f"reissued native H1 control differs from the archived .5272 convention: {old.mean():.6f}")
        stage = Path(tmp) / "paired"
        stage.mkdir()
        owners.write_parquet(stage / "paired-rr.parquet")
        compare = paired(new - old, owners["family"].to_numpy(), draws=5000)
        report = {
            "format": FORMAT, "scope": "154 H1 queries on the native v7-fix Stage-2 shortlist, before C2 placement",
            "queries": len(owners), "base": float(old.mean()), "append": float(new.mean()), **compare,
            "noninferior": bool(compare["ci95"][0] > -.01), "release_qualified": False, "issued_parity": True,
            "inputs": inputs.digests, "outputs": {"paired-rr.parquet": receipt.file_digest(stage / "paired-rr.parquet")},
            "usage": scope.report(),
        }
        receipt.write(stage / "manifest.json", report)
        stage.rename(out)
    print(report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "score", "read", "_frozen_score"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, required=True, help="prepared scratch root for all phases")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stage", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.workers < 1 or args.workers > len(os.sched_getaffinity(0)):
        parser.error("--workers must fit the admitted CPU affinity")
    if args.phase == "prepare":
        _prepare(args.data, args.out, args.workers)
    elif args.phase == "score":
        _score(args.out, args.workers)
    elif args.phase == "read":
        _read(args.data, args.out, args.workers)
    else:
        _frozen_score(args.out, args.stage, args.workers)


if __name__ == "__main__":
    main()
