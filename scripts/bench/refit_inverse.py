"""Prepare and run the fresh guarded W1 inverse recipe in resumable leases."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import sys
import tempfile
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt, usage
from casmi.inverse.provenance import file_digest, file_stat, verify_data_inputs

WORKTREE = Path(__file__).resolve().parents[2]
AUDIT = Path("tmp/inverse_architecture_packed_v1/audit")
BASE_SHA = "982205f37e734fa39361068eecdacfdc3ab5b1844936e112b447f144148cf5f2"
CORPUS_KEYS_SHA = "9e194dab95839da17b5dd011f35d22fc2cf996489b19d719cf7b31c77e0a5ca5"
RECIPE_SHA = "3ec35797cb838a0a9f739ebe42d5c83f6fdfee7a032cb5421a3f27811b217a49"
ZENODO = Path("splits/panel_enveda_ext_frozen.parquet")
ZENODO_SHA = "36e61d184bb2d7cc8ae1785b61437c55f6b028a1ea03f5647a85c869f854441a"
WHOLE_SOURCE_RECEIPT = Path("bench/series-guard/wfsr-tuebingen-v2/manifest.json")
SOURCES = ("decoys", "foreign", "hard")


def bound(path: Path, sha256: str) -> Path:
    if file_digest(path) != sha256:
        raise ValueError(f"frozen input changed: {path}")
    return path


def record(path: Path, published: Path | None = None) -> dict:
    return {"path": str(published or path), "sha256": file_digest(path)}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def normalized_formula(formula: str | None) -> tuple[tuple[str, int], ...] | None:
    from casmi.chem import parse_formula

    try:
        return tuple(sorted((element, count) for element, count in parse_formula(formula).items() if count))
    except (TypeError, ValueError):
        return None


def split_arrays(legacy_owners: np.ndarray, legacy_scans: np.ndarray, val: np.ndarray,
                 owners: np.ndarray, scans: np.ndarray, owner_at: np.ndarray) -> dict:
    """Keep the legacy train embargo and withhold protected owners and scans from selection."""
    bad_owners = np.isin(owner_at, owners)
    protected = scans | bad_owners
    return {
        "train_excluded_mols.npy": np.union1d(legacy_owners, owners),
        "train_excluded_spectra.npy": np.union1d(legacy_scans, np.flatnonzero(protected)),
        "val_spectra.npy": val[~protected[val]],
    }


def protected_population(data: Path) -> tuple[pl.Series, set, set, np.ndarray, np.ndarray, np.ndarray]:
    from casmi.data.held_panels import CLEAN_SERIES, exclusion
    from casmi.inverse.exclusions import heavy_composition

    held = exclusion(CLEAN_SERIES, corpus=data / "corpus", bench=data / "bench")
    zenodo = pl.read_parquet(bound(data / ZENODO, ZENODO_SHA), columns=["key", "formula"]).unique()
    if zenodo["key"].n_unique() != 110 or zenodo["formula"].n_unique() != 109:
        raise ValueError("unexpected Zenodo confirmation population")
    external_signatures = {normalized_formula(f) for f in zenodo["formula"]}
    if None in external_signatures:
        raise ValueError("a Zenodo confirmation formula could not be interpreted")
    owners = pl.read_parquet(data / "corpus/structures.parquet", columns=["mol_id", "smiles", "key", "formula"])
    archived = pl.read_parquet(bound(data / AUDIT / "corrected_corpus_metric_keys.parquet", CORPUS_KEYS_SHA))
    if not owners.equals(archived.select(owners.columns)) or not np.array_equal(
            owners["mol_id"].to_numpy(), np.arange(len(owners))):
        raise ValueError("the exact corpus key audit describes a different physical owner store")
    registered = pl.concat([held.keys, zenodo["key"]]).unique()
    protected = archived.filter(pl.col("mol_id").is_in(pl.Series(held.mols).implode())
                                | pl.col("key").is_in(registered.implode()))
    # The registered keys include non-corpus measured owners. Include their aliases when the
    # previously audited canonical spelling of a corpus owner differs from its stored key.
    keys = pl.concat([registered, protected["metric_key"].drop_nulls()]).unique().alias("key")
    formulas = pl.read_parquet(data / "library/structures.parquet", columns=["key", "formula"])
    measured = formulas.filter(pl.col("key").is_in(keys.implode()))["formula"]
    # Whole-source formula strings narrow the search for matching keys and do
    # not exclude other structures carrying those formulas.
    known_formulas = pl.concat([measured, protected["formula"], zenodo["formula"], held.identity_formulas]).unique()
    heavy = {heavy_composition(f) for f in known_formulas}
    same_external_formula = [f for f in owners["formula"].unique() if normalized_formula(f) in external_signatures]
    owner_mask = archived.filter(pl.col("mol_id").is_in(pl.Series(held.mols).implode())
                                 | pl.col("key").is_in(keys.implode())
                                 | pl.col("metric_key").is_in(keys.implode())
                                 | pl.col("formula").is_in(same_external_formula))["mol_id"]
    spec_owners = pl.read_parquet(data / "corpus/spectra_store/meta.parquet", columns=["mol_id"])
    return (keys, heavy, external_signatures, np.sort(owner_mask.to_numpy()), held.spectra,
            spec_owners["mol_id"].to_numpy())


def scaffold_veto(con, work: Path, guard, workers: int) -> dict:
    """Classify reachable multicycle drawings using the shared ranker Murcko cache."""
    import pyarrow.parquet as pq

    from casmi.cache import cached_values
    from scripts.bench.refit_rank_data import structure_chunk

    con.register("measured_scaffolds", guard.measured.select("smiles", "scaffold").to_arrow())
    con.register("held_scaffolds", guard.core_held.rename("scaffold").to_frame().to_arrow())
    all_sources = " UNION ".join(f"SELECT smiles FROM source_{name}" for name in SOURCES)
    con.execute("""CREATE TEMP TABLE scaffold_veto AS
        SELECT smiles FROM measured_scaffolds m SEMI JOIN held_scaffolds h USING (scaffold)""")
    con.execute("CREATE TEMP TABLE reachable_drawings AS " + all_sources)
    # Every signed core has at least two independent cycles. Each ring closure in
    # a valid SMILES appears twice outside bracket atoms, including %nn and %(nnn).
    con.execute(r"""CREATE TEMP TABLE scaffold_work AS
        SELECT s.smiles FROM reachable_drawings s
        LEFT JOIN measured_scaffolds m USING (smiles)
        WHERE m.scaffold IS NULL AND s.smiles IS NOT NULL AND array_length(regexp_extract_all(
            regexp_replace(s.smiles, '\[[^\]]*\]', '', 'g'), '%\([0-9]+\)|%[0-9]{2}|[0-9]')) >= 4""")
    candidate_path = work / "scaffold-work.parquet"
    con.execute("COPY (SELECT smiles FROM scaffold_work ORDER BY smiles) TO ? (FORMAT PARQUET)", [str(candidate_path)])
    wanted = pq.ParquetFile(candidate_path)
    cache = guard.cache / "murcko_stereo_free_v1"
    schema = {"parsed_scaffold": pl.String, "parsed_hill": pl.String}
    unresolved = matched = 0
    for batch in wanted.iter_batches(batch_size=1 << 18, use_threads=False):
        fields = cached_values(cache, batch.column("smiles").to_pylist(), structure_chunk, schema, workers)
        if fields.height != batch.num_rows:
            raise ValueError("a reachable candidate still needs typed scaffold classification")
        unresolved += fields["parsed_scaffold"].null_count()
        selected = fields.filter(pl.col("parsed_scaffold").is_null()
                                 | pl.col("parsed_scaffold").is_in(guard.core_held.implode()))
        matched += selected.height - selected["parsed_scaffold"].null_count()
        con.register("new_scaffold_veto", selected.select("smiles").to_arrow())
        con.execute("INSERT INTO scaffold_veto SELECT smiles FROM new_scaffold_veto")
        con.unregister("new_scaffold_veto")
    return {"cache": str(cache), "parser": receipt.file_digest(Path(sys.modules[structure_chunk.__module__].__file__)),
            "unmeasured_multicycle_literals": wanted.metadata.num_rows, "unmeasured_core_matches": matched,
            "unresolved_veto_literals": unresolved, "specific_held_cores": guard.core_held.len()}


def negative_masks(data: Path, out: Path, published: Path, base: dict, keys: pl.Series, heavy: set,
                   external_signatures: set, workers: int, *, ordinary_formulas: list[str] | None = None,
                   selection_owners: np.ndarray | None = None, scaffold_guard=None, prior: dict | None = None) -> dict:
    from casmi.chem import MetricKeys
    from casmi.eval.candidates import metric_keys
    from casmi.inverse.exclusions import heavy_composition
    from scripts.bench.key_fill import _db, _parts, cache_root

    root = data.parent
    sources, counts = {}, {}
    cache = cache_root(data)
    with tempfile.TemporaryDirectory(dir=out, prefix=".decoy-audit-") as scratch:
        work = Path(scratch)
        with _db(work / "labels.duckdb", work / "spill") as con:
            con.execute("CREATE TABLE wanted(smiles VARCHAR)")
            con.register("protected", keys.to_frame().to_arrow())
            for name in SOURCES:
                signed = base["sources"][name]["table"]
                path = bound(root / signed["path"], signed["sha256"])
                formulas = pl.scan_parquet(path).select("formula").unique().collect(engine="streaming")["formula"]
                possible = [f for f in formulas if (h := heavy_composition(f)) in heavy or h is None]
                external = [f for f in formulas if normalized_formula(f) in external_signatures]
                if name == "decoys" and ordinary_formulas is not None:
                    needed = set(ordinary_formulas)
                    possible = [f for f in possible if f in needed]
                    external = [f for f in external if f in needed]
                clauses = []
                params = [external, possible, str(path)]
                if scaffold_guard is None:
                    clauses.append("(formula IN (SELECT unnest(?)) OR formula IS NULL)")
                    params.append(possible)
                elif name == "decoys" and ordinary_formulas is not None:
                    clauses.append("formula IN (SELECT unnest(?))")
                    params.append(ordinary_formulas)
                if name != "decoys" and selection_owners is not None:
                    clauses.append("mol_id IN (SELECT unnest(?))")
                    params.append(selection_owners.tolist())
                scope_filter = "WHERE " + " AND ".join(clauses) if clauses else ""
                con.execute(f"""CREATE TABLE source_{name} AS
                    SELECT file_row_number AS row, smiles,
                           coalesce(formula IN (SELECT unnest(?)), false) AS confirmation_formula,
                           formula IS NULL OR coalesce(formula IN (SELECT unnest(?)), false) AS key_candidate
                    FROM read_parquet(?, file_row_number=true) {scope_filter}""",
                            params)
                counts[name] = con.execute(f"SELECT count(*) FROM source_{name} WHERE key_candidate").fetchone()[0]
                con.execute(f"INSERT INTO wanted SELECT DISTINCT smiles FROM source_{name} "
                            "WHERE smiles IS NOT NULL AND key_candidate AND NOT confirmation_formula")
            con.execute("CREATE TABLE distinct_wanted AS SELECT DISTINCT smiles FROM wanted")
            con.execute("DROP TABLE wanted")
            parts = _parts(cache)
            if not parts:
                raise ValueError("the registered literal key cache is unavailable")
            con.execute("""CREATE TABLE checked AS
                SELECT c.smiles, min(c.key) AS key, count(DISTINCT c.key) AS identities,
                       bool_or(c.key IS NULL) AS keyless
                FROM read_parquet(?) c SEMI JOIN distinct_wanted w USING (smiles) GROUP BY c.smiles""",
                        [[str(p) for p in parts]])
            if con.execute("SELECT count(*) FROM checked WHERE identities > 1 OR (identities > 0 AND keyless)"
                           ).fetchone()[0]:
                raise ValueError("conflicting registered metric keys for the same exact drawing")
            missing = con.execute("SELECT smiles FROM distinct_wanted ANTI JOIN checked USING (smiles)"
                                  " ORDER BY smiles").fetchnumpy()["smiles"].tolist()
            print(f"{len(missing):,} distinct candidate labels absent from the shared metric-key cache", flush=True)
            if missing:
                # The legacy parts are read as registered; keys they lack come from the shared key store beside them.
                fresh = metric_keys(missing, workers, store=cache.parent / MetricKeys.NAME)
                if len(fresh) != len(missing):
                    raise RuntimeError("metric key audit did not resolve every requested drawing")
                con.register("fresh", fresh.to_arrow())
                con.execute("INSERT INTO checked SELECT smiles,key,CASE WHEN key IS NULL THEN 0 ELSE 1 END,"
                            " key IS NULL FROM fresh")
            total = con.execute("SELECT count(*) FROM distinct_wanted").fetchone()[0]
            scaffolds = scaffold_veto(con, work, scaffold_guard, workers) if scaffold_guard is not None else None
            scaffold_filter = ("OR EXISTS (SELECT 1 FROM scaffold_veto s WHERE s.smiles=t.smiles)"
                               if scaffolds is not None else "")
            for name in SOURCES:
                legacy = base["sources"][name]
                physical = con.execute(f"""SELECT t.row FROM source_{name} t
                    WHERE t.confirmation_formula {scaffold_filter} OR EXISTS (
                        SELECT 1 FROM checked c JOIN protected p USING(key) WHERE c.smiles=t.smiles)
                    """).fetchnumpy()["row"]
                inherited = legacy if prior is None else prior["sources"][name]
                if inherited["table"] != legacy["table"] or inherited["rows"] != legacy["rows"]:
                    raise ValueError(f"earlier negative mask addresses another source table: {name}")
                old = inherited["corrected_exclusion_mask"]
                train = np.load(bound(root / old["path"], old["sha256"]))
                if train.dtype != bool or train.shape != (legacy["rows"],):
                    raise ValueError(f"legacy negative mask has wrong row space: {name}")
                if prior is None:
                    select = np.zeros(legacy["rows"], bool)
                else:
                    old_selection = inherited["selection_exclusion_mask"]
                    select = np.load(bound(root / old_selection["path"], old_selection["sha256"]))
                    if select.dtype != bool or select.shape != train.shape:
                        raise ValueError(f"earlier selection mask has wrong row space: {name}")
                select[physical] = True
                train |= select
                for prefix, values in (("train", train), ("selection", select)):
                    np.save(out / f"{name}-{prefix}.npy", values)
                sources[name] = {
                    "rows": legacy["rows"], "table": legacy["table"],
                    "corrected_exclusion_mask": record(out / f"{name}-train.npy", published / f"{name}-train.npy"),
                    "selection_exclusion_mask": record(out / f"{name}-selection.npy", published / f"{name}-selection.npy"),
                    "composition_candidates": counts[name], "selection_veto": int(select.sum()),
                    "training_veto": int(train.sum()),
                }
    return {"sources": sources, "distinct_literals": total, "initial_missing_literals": len(missing),
            "scaffolds": scaffolds}


def prepare(data: Path, recipe: Path, run: Path, out: Path, published: Path, workers: int,
            reuse: Path | None = None, loader_workers: int | None = None) -> dict:
    from casmi.holdout import SPLIT_FILES
    from casmi.inverse.train import FP_STORES
    from scripts.bench.refit_rank_data import CandidateGuard

    base_path = bound(data / AUDIT / "negative_identity_audit.json", BASE_SHA)
    base = read_json(base_path)
    cfg = read_json(bound(recipe, RECIPE_SHA))
    cfg.pop("shape")
    if any(cfg.get(k) for k in ("init_tower", "init_model", "init_common", "evaluate", "hard", "foreign", "mined")):
        raise ValueError("guarded v3_frag requires fresh weights and ordinary training decoys")
    keys, heavy, external, owners, scans, spectrum_owner = protected_population(data)
    whole_source = receipt.file_digest(data / WHOLE_SOURCE_RECEIPT)
    previous = None
    if reuse is not None:
        binding = check_prepared(reuse)
        previous = binding["negative"]
        if (binding["data"] != str(data) or binding["recipe"] != receipt.file_digest(recipe)
                or previous["baseline"] != record(base_path) or not previous.get("scaffolds")
                or binding["protected"]["zenodo"] != ZENODO_SHA or binding["protected"].get("whole_source")):
            raise ValueError("reused masks need the earlier typed series and Zenodo preparation on this release")
    splits = out / "splits"
    splits.mkdir()
    signed_base = {}
    for name in SPLIT_FILES:
        old = base["corrected_splits"][name]
        signed_base[name] = bound(data.parent / old["path"], old["sha256"])
        bound(data / "splits" / name, old["sha256"])
    values = split_arrays(*(np.load(signed_base[name]) for name in SPLIT_FILES[:3]), owners, scans, spectrum_owner)
    if not len(values["val_spectra.npy"]):
        raise ValueError("the prospective guard left no checkpoint-selection scans")
    for name, rows in values.items():
        np.save(splits / name, rows)
    shutil.copyfile(signed_base["queries.parquet"], splits / "queries.parquet")
    corrected = {name: record(splits / name, published / "splits" / name) for name in SPLIT_FILES}
    selection_owners = np.unique(spectrum_owner[values["val_spectra.npy"]])
    train_scans = np.ones(len(spectrum_owner), bool)
    train_scans[values["train_excluded_spectra.npy"]] = False
    train_owners = np.setdiff1d(np.unique(spectrum_owner[train_scans]), values["train_excluded_mols.npy"])
    ordinary_owners = np.union1d(train_owners, selection_owners)
    formula_table = pl.read_parquet(data / "corpus/structures.parquet", columns=["formula"])["formula"]
    ordinary_formulas = formula_table.gather(ordinary_owners).unique().to_list()
    if previous is not None:
        def old_rows(name: str) -> np.ndarray:
            return np.load(reuse / "splits" / name)

        if (np.setdiff1d(old_rows(SPLIT_FILES[0]), values[SPLIT_FILES[0]]).size
                or np.setdiff1d(old_rows(SPLIT_FILES[1]), values[SPLIT_FILES[1]]).size
                or np.setdiff1d(values[SPLIT_FILES[2]], old_rows(SPLIT_FILES[2])).size):
            raise ValueError("negative reuse would expand reachable training or selection rows")
    negative = negative_masks(data, out, published, base, keys, heavy, external, workers,
                              ordinary_formulas=ordinary_formulas, selection_owners=selection_owners,
                              scaffold_guard=CandidateGuard.read(data) if previous is None else None, prior=previous)
    if previous is not None:
        negative |= {"scaffolds": previous["scaffolds"], "prior_preparation": record(reuse / "manifest.json")}
    negative.update(corrected_splits=corrected, baseline=record(base_path),
                    protected_keys=keys.len(), scaffold_scope="signed corpus expansion and reachable candidate drawings",
                    whole_source=whole_source,
                    ordinary_reachable_formulas=len(ordinary_formulas), auxiliary_selection_owners=len(selection_owners))
    receipt.write(out / "negative-identity.json", negative)
    cfg.update(splits=str(published / "splits"), negative_exclusions=str(published / "negative-identity.json"),
               run_dir=str(run), workers=workers if loader_workers is None else loader_workers, checkpoint_minutes=4.0,
               session_minutes=12.5, session_eval_reserve_minutes=3.0)
    receipt.write(out / "config.json", cfg)
    runtime = out / "runtime"
    shutil.copytree(WORKTREE / "src", runtime / "src",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.nbc", "*.nbi"))
    (runtime / "data").symlink_to(data, target_is_directory=True)
    assets = list((data / "corpus/spectra_store").iterdir())
    for store in FP_STORES[:4]:
        assets.extend((data.parent / store).glob("*.npy"))
    assets.append(data / "corpus/structures.parquet")
    return {"data": str(data), "run": str(run), "recipe": receipt.file_digest(recipe),
            "driver": receipt.file_digest(Path(__file__)),
            "protected": {"keys": len(keys), "owners": len(owners), "listed_scans": int(scans.sum()),
                          "selection_scans": len(values["val_spectra.npy"]),
                          "zenodo": ZENODO_SHA, "whole_source": whole_source, "series_formula_veto": False},
            "negative": {k: v for k, v in negative.items() if k != "corrected_splits"},
            "files": {str(p.relative_to(out)): receipt.file_digest(p)
                      for p in sorted(out.rglob("*")) if p.is_file()},
            "data_inputs": {str(p.relative_to(data)): {"stat": file_stat(p)} for p in assets if p.is_file()}}


def check_prepared(path: Path, *, require_whole_source: bool = False) -> dict:
    binding = read_json(path / "manifest.json")
    for relative, expected in binding["files"].items():
        if receipt.file_digest(path / relative) != expected:
            raise ValueError(f"prepared inverse input changed: {relative}")
    data = Path(binding["data"])
    whole_source = binding["protected"].get("whole_source")
    if require_whole_source and whole_source is None:
        raise ValueError("new inverse fits require the WFSR/Tübingen whole-source veto")
    if whole_source is not None and (receipt.file_digest(data / WHOLE_SOURCE_RECEIPT) != whole_source
                                     or binding["negative"].get("whole_source") != whole_source):
        raise ValueError("the prepared inverse fit no longer binds the whole-source veto")
    if (path / "runtime/data").resolve() != data:
        raise ValueError("the prepared runtime mounts other corpus data")
    verify_data_inputs(data, binding["data_inputs"])
    return binding


def cpu_probe(prepared: Path, out: Path, published: Path, resume_workers: int | None = None) -> dict:
    import torch

    from casmi import inverse, optim
    from casmi.config import parse_config
    from casmi.inverse import train as native

    if Path(inverse.__file__).resolve().parents[2] != prepared / "runtime/src":
        raise ValueError("CPU preflight requires the same source snapshot as the GPU fit")
    cfg = parse_config(native.InverseTrainConfig(), ["--config", str(prepared / "config.json")])
    native.validate_objective_config(cfg)
    from casmi.inverse.collate import HostCollator
    from casmi.inverse.data import spectrum_sizes
    from casmi.spectra import SpectrumStore

    spectra = SpectrumStore()
    mols, pop = native.populations(cfg, spectra)
    train, val, groups = pop.train, pop.val, pop.groups
    production = native.contrastive_batches(
        cfg, mols, pop, lambda ids, drop=None: spectrum_sizes(spectra, np.asarray(ids, np.int64), cfg.max_peaks, drop),
        native.acquisition_population(spectra))
    production_shape = production.shape

    small = replace(cfg, batch_mols=2, decoys=3, val_spectra_per_mol=1, workers=0, run_dir=str(published),
                    model=replace(cfg.model, n_adducts=len(spectra.adducts),
                                  d_model=64, graph_d=64, d_embed=64, mol_hidden=128))
    ds = native.ContrastiveBatches(groups, mols, small, small.seed)
    slots = small.batch_mols * (small.decoys + 1)
    ds.shape = native.make_shape(small, slots * native.FP_DIM, small.batch_mols, slots)
    collator = HostCollator(ds.shape, spectra, mols)  # the GPU fit collates the same batches on the device
    item = ds.plan(0)
    training = ds.shape.views(ds.build(collator, *item))
    for row in val:
        owner = int(spectra.mol_id[row])
        if 0 < len(mols.decoy_rows(owner, train=False)) <= 12:
            break
    else:
        raise ValueError("no guarded validation scan has a small nonempty real candidate set")
    validation = native.IsomerEval(np.array([row]), spectra.mol_id, mols, collator, 1)

    torch.set_num_threads(1)
    torch.manual_seed(small.seed)
    model = native.InverseModel(small.model)
    model.spec.set_seen_libs(spectra.lib_id[train])
    opts = native.make_inverse_optimizers(model, small)
    # Use the native optimizer equations eagerly in this isolated CPU fixture.
    optim._normuon_step = optim._normuon_step.__wrapped__
    for group in opts[1].param_groups:
        group.update(fused=False, capturable=False, lr=float(group["lr"]))
    ema = native.EMA(list(model.parameters()), native.ema_decay(small, len(ds)))
    hook = native.AutoCullHook({small.select: native.MetricSpec("max", 0.003)},
                              warmup_evaluations=small.cull_warmup, patience_evaluations=small.cull_patience)
    loss, _ = native.contrastive_loss(model(training), model.scale(), training, small.cross_weight)
    if not torch.isfinite(loss):
        raise ValueError("the real CPU inverse fixture returned a nonfinite loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if not torch.isfinite(norm) or norm <= 0:
        raise ValueError("the real CPU inverse fixture did not backpropagate a finite update")
    for opt in opts:
        opt.step()
    ema.update()

    model.eval()
    metrics = validation(lambda buf: model(ds.shape.views(buf)), model.scale().item(), torch.device("cpu"))
    best = metrics[small.select]
    hook(**{small.select: best})
    binding = native.kept_from(small)
    native.save_atomic({"model": model.state_dict(), "config": asdict(small), "step": 1, "weights": "raw",
                        "selection": small.select, "selection_value": best, "metrics": metrics,
                        "split_binding": binding}, out / "best.pt")
    progress = {"step": 1, "best": best, "epoch": 0, "in_epoch": 1, "attempt": "cpu-fixture"}
    last = out / "last.pt"
    checkpoint = native.Checkpointer(last, lambda: native.training_checkpoint(
        model, opts, hook, ema, small, ds.shape, binding, progress), small.checkpoint_minutes)
    checkpoint.maybe_save(force=True)
    checkpoint.close()
    native.write_run_state(out, "paused", 1, 2, best)
    following = replace(small, workers=resume_workers) if resume_workers is not None else small
    resumed = native.restore_training_checkpoint(last, model, opts, hook, ema, following, ds.shape, binding)
    if resumed != progress:
        raise ValueError("the real CPU inverse fixture did not restore its cursor")
    ds.epoch = resumed["epoch"]
    if next(ds.batches(collator, resumed["in_epoch"], resumed["in_epoch"] + 1))[0] != resumed["in_epoch"]:
        raise ValueError("the real CPU inverse fixture did not resume at the next guarded batch")
    best_state = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    if best_state["split_binding"] != binding or best_state["selection_value"] != best:
        raise ValueError("the real CPU inverse fixture did not seal its selection")
    return {"train_owners": len(groups), "train_scans": int(train.sum()),
            "production_updates": int(cfg.epochs * len(production)), "production_shape": production_shape.record(),
            "training_scan_rows": item[1], "selection_scan_row": int(row), "selection_rows": len(validation.cand_row),
            "selection_batches": len(validation), "fixture_shape": ds.shape.record(), "resume": resumed,
            "loss": loss.item(), "gradient_norm": norm.item(), "selection": metrics, "cpu_fixture_only": True,
            "resume_workers": following.workers}


def execute(prepared: Path, phase: str, out: Path | None = None, resume_workers: int | None = None) -> None:
    binding = check_prepared(prepared, require_whole_source=phase == "train")
    env = {**os.environ, "PYTHONPATH": str(prepared / "runtime/src"), "POLARS_MAX_THREADS": "2",
           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "TORCHINDUCTOR_COMPILE_THREADS": "2"}
    if phase == "preflight":
        env["CUDA_VISIBLE_DEVICES"] = ""
        args = [str(Path(__file__).resolve()), "_probe", "--prepared", str(prepared), "--out", str(out)]
        if resume_workers is not None:
            args.extend(["--resume-workers", str(resume_workers)])
    else:
        run = Path(binding["run"])
        run.mkdir(parents=True, exist_ok=True)
        lock = os.open(run / ".slice.lock", os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.set_inheritable(lock, True)
        state = run / "run_state.json"
        if state.exists() and read_json(state)["status"] in {"completed", "culled"}:
            raise ValueError("the guarded inverse fit already reached its terminal state")
        args = ["-m", "casmi.inverse.train", "--config", str(prepared / "config.json")]
    os.execve(sys.executable, [sys.executable, *args], env)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="phase", required=True)
    prep = sub.add_parser("prepare")
    for arg in ("data", "recipe", "run", "out"):
        prep.add_argument(f"--{arg}", required=True, type=Path)
    prep.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    prep.add_argument("--loader-workers", type=int, choices=range(1, 13))
    prep.add_argument("--reuse-prepared", type=Path, help="reuse reachable scaffold masks from the prior series preparation")
    for phase in ("preflight", "_probe", "train"):
        parser = sub.add_parser(phase)
        parser.add_argument("--prepared", type=Path, required=True)
        if phase != "train":
            parser.add_argument("--out", type=Path, required=True)
            parser.add_argument("--resume-workers", type=int, choices=range(1, 13))
    args = p.parse_args()
    if args.phase in {"preflight", "train"}:
        execute(args.prepared.resolve(), args.phase, args.out.resolve() if args.phase == "preflight" else None,
                getattr(args, "resume_workers", None))
    elif args.phase == "_probe":
        out = args.out.resolve()
        if out.exists():
            raise FileExistsError(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".inverse-preflight-", dir=out.parent) as scratch:
            staged = Path(scratch) / "output"
            staged.mkdir()
            with usage.Scope(whole=True) as meter:
                report = cpu_probe(args.prepared.resolve(), staged, out, args.resume_workers)
            report["usage"] = meter.report()
            report["prepared"] = receipt.file_digest(args.prepared / "manifest.json")
            report["driver"] = receipt.file_digest(Path(__file__))
            report["outputs"] = {p.name: receipt.file_digest(p) for p in staged.iterdir()}
            receipt.write(staged / "manifest.json", report)
            staged.rename(out)
        print(json.dumps(report, indent=2))
    else:
        out = args.out.resolve()
        if out.exists():
            raise FileExistsError(out)
        if args.run.resolve().exists():
            raise FileExistsError(args.run)
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".inverse-prepared-", dir=out.parent) as scratch:
            staged = Path(scratch) / "prepared"
            staged.mkdir()
            with usage.Scope(whole=True) as meter:
                report = prepare(args.data.resolve(), args.recipe.resolve(), args.run.resolve(),
                                 staged, out, args.workers,
                                 args.reuse_prepared.resolve() if args.reuse_prepared is not None else None,
                                 args.loader_workers)
            report["usage"] = meter.report()
            receipt.write(staged / "manifest.json", report)
            staged.rename(out)
        print(json.dumps({k: report[k] for k in ("protected", "negative", "usage")}, indent=2))


if __name__ == "__main__":
    main()
