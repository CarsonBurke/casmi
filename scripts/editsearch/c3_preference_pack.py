"""Stage guarded native fit slates and materialize writer evidence with signed rewards."""

from __future__ import annotations

import argparse
from dataclasses import replace
from functools import partial
from hashlib import blake2b
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import polars as pl
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from casmi import receipt, usage
from casmi.aligned.feedback_contract import (
    PREFERENCE_FORMAT,
    read_json,
    require_digest,
    verify_writer_release,
)
from casmi.aligned.pack import ROLE_TRAIN
from casmi.chem import ELEMENT_MASSES, metric_keys
from casmi.compile_cache import grant
from casmi.denovo.tokens import Vocab, stereo_free
from casmi.inverse.annotate import formula_counts

COHORT_FORMAT = "c3-preference-fit-cohort-v1"
GUARD = Path("tmp/simdata_20261124/guard-v2/manifest.json")
OMNI = Path("tmp/omni_np_20261124/fit-v3/manifest.json")
RAG = Path("tmp/iso_rag_20261124")
NATIVE = Path("tmp/iso_unified_20261124/lists-s3-strict/manifest.json")
ATLAS = Path("tmp/inverse_architecture_packed_v1/audit/corrected_corpus_metric_keys.parquet")
CORPUS = Path("corpus/spectra_store/meta.parquet")
PACK_ARRAYS = ("peak_off", "p_mz", "p_w", "p_n", "p_alt", "p_err", "p_kind", "s_adduct", "s_ce", "s_pmz")
SPELL_ARRAYS = ("m_sp", "sp_off", "sp_tok", "m_formula")
ANALOG_ARRAYS = ("adduct_carrier", "clean_lib", "cc_off", "cc_mz", "cc_w", "train_nb", "train_sim", "m_mass",
                 "m_e180", "m_canon_len")
CONTEXT_FIELDS = ("c_idx", "p_analog", "c_tok", "c_formula", "c_feat")
REWARD_KEY = ("qid", "row", "metric_key")
FIT_DEV_DIVISOR = 8


def load_array(path: Path) -> np.ndarray:
    return np.load(path, mmap_mode="r", allow_pickle=False)


def output_path(path: Path, manifest: dict, name: str) -> Path:
    return require_digest(path.parent / name, manifest["outputs"][name])


def array_identity(pack: Path, names: tuple[str, ...]) -> dict:
    """Identify the resident source files without streaming multi-GB unused peak rows."""
    result = {}
    for name in names:
        path = (pack / f"{name}.npy").resolve(strict=True)
        stat = path.stat()
        result[name] = {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                        "ctime_ns": stat.st_ctime_ns, "ino": stat.st_ino, "dev": stat.st_dev}
    return result


def writer_config(writer: dict, pack: Path):
    import torch

    from casmi.aligned.writer import config_of

    vocab = Vocab(tuple(read_json(pack / "vocab.json")["tokens"]))
    state = torch.load(writer["checkpoint"], map_location="cpu", mmap=True, weights_only=False)
    config = config_of(state["config"])
    if state.get("holdout") != writer["manifest"]["config"]["cohort_sha256"]:
        raise ValueError("Writer checkpoint does not bind its released fit cohort")
    if tuple(state["vocab"]) != vocab.tokens or not config.lossless or config.board:
        raise ValueError("Preference evidence requires the released lossless writer vocabulary and source pack")
    if getattr(config, "context", 0) != writer["manifest"]["config"]["context"]:
        raise ValueError("Install the writer runtime that matches the released analog context configuration")
    return config, vocab


def guarded_pack(pack: Path, fit_guard: Path) -> tuple[Path, Path]:
    guard = read_json(require_digest(pack / "fit_guard.json", receipt.file_digest(fit_guard)))
    return (require_digest(pack / "molecules.parquet", guard["overlays"]["molecules.parquet"]),
            require_digest(pack / "s_role.npy", guard["overlays"]["s_role.npy"]))


def physical_groups(data: Path, joint: dict, rag: dict) -> np.ndarray:
    from casmi.data.mirrors import groups, is_copy

    mirror = joint["outer_mirrors"]
    raw = require_digest(data / "library/spectra_store/meta.parquet", mirror["serving_meta"])
    count = pl.scan_parquet(raw).select(pl.len()).collect().item()
    generation = data.parent / mirror["generation"]
    pairs = {name: load_array(require_digest(generation / f"{name}.npy", stamp))
             for name, stamp in mirror["arrays"].items()}
    keep = is_copy(pairs, n_min=1)
    previous_path = data / RAG / "c1-fit/census.json"
    previous = read_json(require_digest(previous_path, rag["inputs"]["fit_copy_receipt"]))
    known = pl.concat([
        pl.read_parquet(output_path(previous_path, previous, "contained-copy-witnesses.parquet"),
                        columns=["query_row", "reference_row"]),
        pl.read_parquet(output_path(data / RAG / "fit-input/input.json", rag, "fit-copy-witnesses.parquet"),
                        columns=["query_row", "reference_row"]),
    ]).to_numpy()
    if len(known) and (known.min() < 0 or known.max() >= count):
        raise ValueError("A registered fit copy does not address the signed library")
    return groups(count, np.r_[pairs["a"][keep], known[:, 0]], np.r_[pairs["b"][keep], known[:, 1]])


def c3_key_scan_inputs(c3: Path) -> dict:
    manifest = read_json(c3)
    return {role: {field: manifest["outputs"][file][field] for field in ("bytes", "sha256")}
            for role, file in (("guard_keys", "guard_keys.parquet"), ("guard_rows", "guard_rows.npy"))}


def union_copy_groups(existing: np.ndarray, registered: np.ndarray) -> np.ndarray:
    from casmi.data.mirrors import groups

    if existing.shape != registered.shape or existing.ndim != 1:
        raise ValueError("Copy closures must use the same physical acquisition namespace")
    rows = np.arange(len(existing), dtype=np.int64)
    old, new = existing != rows, registered != rows
    return groups(len(rows), np.r_[rows[old], rows[new]], np.r_[existing[old], registered[new]])


def read_admission(data: Path, c3: Path, guards: dict, *, v3_copy: dict | None = None
                   ) -> tuple[dict, dict, pl.Series, np.ndarray, np.ndarray, np.ndarray, dict]:
    joint_path = data / GUARD
    joint = read_json(joint_path)
    native_path = data / NATIVE
    rag_path = data / RAG / "fit-input/input.json"
    rag = read_json(rag_path)
    omni_path = data / OMNI
    omni = read_json(omni_path)
    select_path = data / RAG / "selection/manifest.json"
    selection = read_json(select_path)
    guard_stamp, native_stamp = receipt.file_digest(joint_path), receipt.file_digest(native_path)
    if (joint.get("format") != 2 or rag.get("lane") != "fit" or rag["native_roster"] != native_stamp
            or rag["inputs"]["c3"] != receipt.file_digest(c3)
            or rag["inputs"]["guard"] != guard_stamp or omni["inputs"]["guard"] != guard_stamp
            or selection["inputs"]["guard"] != guard_stamp or selection["inputs"]["strict_slate"] != native_stamp):
        raise ValueError("The native fit slates and copy audits do not bind the released C3 and joint guards")

    guard_keys = require_digest(c3.parent / "guard_keys.parquet", guards["guard_keys"])
    guard_rows = require_digest(c3.parent / "guard_rows.npy", guards["guard_rows"])

    def keys(path: Path, column: str = "metric_key") -> pl.Series:
        return pl.read_parquet(path, columns=[column])[column].rename("metric_key")

    blocked = pl.concat([
        keys(guard_keys, "mkey"),
        keys(output_path(joint_path, joint, "synthetic-excluded-keys.parquet")),
        keys(output_path(joint_path, joint, "outer-keys.parquet")),
        keys(output_path(omni_path, omni, "blocked-keys.parquet")),
        keys(output_path(select_path, selection, "inherited-veto-keys.parquet")),
        keys(output_path(select_path, selection, "reserved-keys.parquet")),
    ]).unique().sort()
    if blocked.null_count() or (blocked.str.len_bytes() != 14).any():
        raise ValueError("A held key is unresolved")
    held_rows = np.unique(np.concatenate([
        load_array(guard_rows),
        load_array(output_path(select_path, selection, "reserved-copy-rows.npy")),
        pl.read_parquet(output_path(rag_path, rag, "held-copy-witnesses.parquet"), columns=["fit_row"])["fit_row"].to_numpy(),
    ]))
    fit = load_array(output_path(joint_path, joint, "fit-scans.npy"))
    copies = physical_groups(data, joint, rag)
    if v3_copy is not None:
        from scripts.editsearch.c3_mixed_pack import copy_guard

        registered, blocked_roots, proof = copy_guard(data, c3)
        if proof != v3_copy:
            raise ValueError("The preference copy closure differs from the released writer")
        copies = union_copy_groups(copies, registered)
        held_rows = np.r_[held_rows, np.flatnonzero(np.isin(registered, blocked_roots, kind="table"))]
    if not len(held_rows) or held_rows.min() < 0 or held_rows.max() >= len(copies):
        raise ValueError("A held scan does not address the signed serving library")
    fit = fit[~np.isin(copies[fit], np.unique(copies[held_rows]), kind="table")]
    blocked_owners = load_array(output_path(omni_path, omni, "blocked-owners.npy"))
    return joint, rag, blocked, fit, blocked_owners, copies, {
        **guards,
        "native_roster": native_stamp, "iso_rag_input": receipt.file_digest(rag_path), "joint_guard": guard_stamp,
        "omni_owner_guard": receipt.file_digest(omni_path), "selection_guard": receipt.file_digest(select_path),
        **({"v3_copy_closure": v3_copy} if v3_copy is not None else {}),
    }


def admit_bags(bags: pl.DataFrame, scans: pl.DataFrame, owners: pl.DataFrame, blocked: pl.Series,
               fit: np.ndarray, blocked_owners: np.ndarray, max_spectra: int) -> pl.DataFrame:
    """Keep entire native bags whose acquisitions can be used by both the verifier and writer."""
    queries = (bags.filter((pl.col("split") == "fit") & (pl.col("spectra").list.len() > 0)
                           & (pl.col("spectra").list.len() <= max_spectra))
               .join(owners, on="mol_id", validate="m:1")
               .filter((pl.col("truth_key") == pl.col("metric_key")) & (pl.col("truth_formula") == pl.col("formula"))
                       & ~pl.col("metric_key").is_in(blocked.implode())
                       & ~pl.col("mol_id").is_in(pl.Series(blocked_owners).implode())))
    # WPack's spec_id is a physical corpus ordinal; pack_row addresses its evidence arrays.
    requests = (queries.select("bag_id", "mol_id", "pack_mol", "spectra")
                .explode("spectra", empty_as_null=False).with_row_index("scan_order"))
    if requests.select("bag_id", "spectra").n_unique() != len(requests):
        raise ValueError("A native fit bag repeats an acquisition")
    active = scans.filter(((pl.col("role") & ROLE_TRAIN) != 0) & pl.col("spectra").is_in(pl.Series(fit).implode()))
    admitted = (requests.join(active, on=["pack_mol", "spectra"], validate="m:1")
                .sort("scan_order").group_by("bag_id").agg(wpack_rows=pl.col("pack_row").cast(pl.Int64)))
    return (queries.join(admitted, on="bag_id", validate="1:1")
            .filter(pl.col("spectra").list.len() == pl.col("wpack_rows").list.len())
            .select("qid", "bag_id", "mol_id", "pack_mol", "metric_key", "formula", "spectra", "wpack_rows"))


def _encode_drawing(drawing: str, vocab: Vocab, max_len: int) -> tuple[str | None, str | None, np.ndarray | None]:
    mol = Chem.MolFromSmiles(drawing)
    if mol is None:
        return None, None, None
    smiles = Chem.MolToSmiles(stereo_free(mol))
    tokens = vocab.encode(smiles)
    if tokens is None or len(tokens) > max_len:
        return None, None, None
    return smiles, CalcMolFormula(mol), tokens


def lock_menu(queries: pl.DataFrame, menu: pl.DataFrame, drawings: pl.DataFrame, blocked: pl.Series,
              vocab: Vocab, max_len: int, max_queries: int, max_candidates: int,
              workers: int) -> tuple[pl.DataFrame, pl.DataFrame, np.ndarray, dict]:
    menu = (menu.join(queries.select("bag_id", "qid", expected="formula"), on="bag_id", validate="m:1")
            .filter(pl.col("formula") == pl.col("expected")).drop("expected"))
    enough = menu.group_by("bag_id").len().filter(pl.col("len") >= 2).select("bag_id")
    queries = (queries.join(enough, on="bag_id", how="semi")
               .with_columns(scan_count=pl.col("spectra").list.len())
               .sort(["metric_key", "scan_count", "bag_id"], descending=[False, True, False])
               .unique("metric_key", keep="first", maintain_order=True).drop("scan_count"))
    queries = (queries.with_columns(sample_order=pl.col("metric_key").hash(seed=20261125))
               .sort("sample_order", "bag_id").head(max_queries).drop("sample_order"))
    selected = (menu.join(queries.select("bag_id"), on="bag_id", how="semi")
                .sort("bag_id", "rank", "row").group_by("bag_id", maintain_order=True).head(2 * max_candidates))
    physical = selected.select("row").unique().join(drawings, on="row", how="left", validate="1:1").sort("row")
    if physical["graph_smiles"].null_count():
        raise ValueError("A signed menu row has no native drawing")
    raw = physical["graph_smiles"].unique().sort()
    exact = np.char.decode(metric_keys(raw, workers), "ascii")
    traits = raw.to_frame().with_columns(pl.Series("metric_key", exact)).filter(
        (pl.col("metric_key").str.len_bytes() == 14) & ~pl.col("metric_key").is_in(blocked.implode()))
    encode = partial(_encode_drawing, vocab=vocab, max_len=max_len)
    if workers > 1 and traits.height >= 256:
        with get_context("forkserver").Pool(workers) as pool:
            made = list(pool.imap(encode, traits["graph_smiles"], chunksize=128))
    else:
        made = list(map(encode, traits["graph_smiles"]))
    physical = physical.join(
        traits.with_row_index("token_row").with_columns(
            pl.Series("smiles", [smiles for smiles, _, _ in made], dtype=pl.String),
            pl.Series("graph_formula", [formula for _, formula, _ in made], dtype=pl.String),
        ).filter(pl.col("smiles").is_not_null()), on="graph_smiles", validate="m:1")
    checked = selected.join(physical, on="row", validate="m:1")
    exact_formula = checked.filter(pl.col("formula") == pl.col("graph_formula")).drop("graph_formula")
    candidates = (exact_formula.sort("qid", "rank", "row").unique(["qid", "metric_key"], keep="first", maintain_order=True)
                  .group_by("qid", maintain_order=True).head(max_candidates).filter(pl.len().over("qid") >= 2)
                  .sort("qid", "rank", "row"))
    queries = queries.join(candidates.select("qid").unique(), on="qid", how="semi").sort("qid")
    if not len(queries) or queries["qid"].n_unique() != len(queries) or queries["mol_id"].n_unique() != len(queries):
        raise ValueError("The guarded preference menus have no unique owner cohort")
    spelling = [made[i][2] for i in candidates["token_row"]]
    tokens = np.full((len(candidates), max(map(len, spelling))), vocab.pad, np.int16)
    for row, ids in zip(tokens, spelling, strict=True):
        row[:len(ids)] = ids
    return queries, candidates.drop("token_row"), tokens, {
        "selected_rows_before_exclusions": len(selected), "distinct_native_drawings": len(raw),
        "distinct_drawings_admitted_by_key": len(traits),
        "rows_filtered_for_drawn_formula": len(checked) - len(exact_formula), "rows_with_changed_metric_key":
            int((candidates["key"] != candidates["metric_key"]).sum()),
    }


def analog_sources(path: Path, pack: Path, guards: dict, cohort_sha256: str) -> tuple[Path, dict]:
    meta = read_json(path)
    audit = meta["audit"]
    if (meta["version"] != "v4_clean_self_contained_modcos_modent"
            or Path(meta["pack"]).resolve() != pack.resolve()
            or meta["pack_cohort_sha256"] != cohort_sha256
            or any(meta[f"{role}_sha256"] != guards[role]["sha256"] for role in ("guard_keys", "guard_rows"))
            or audit["legacy_v1_v2_used"] is not False
            or any(audit[field] != 0 for field in ("guarded_train_scans_in_cc", "forbidden_keys_in_clean_lib",
                                                  "train_nb_embargo_hits", "eval_analogs_embargo_hits"))):
        raise ValueError("The analog store does not bind the guarded writer's physical and metric-key cohort")
    return path.parent, {"meta": receipt.file_digest(path), "bank": array_identity(path.parent, ANALOG_ARRAYS),
                         "spelling": array_identity(pack, SPELL_ARRAYS)}


def choose_donors(query: tuple, ids: np.ndarray, sims: np.ndarray, eligible: dict,
                  copy_group: np.ndarray, cap: int) -> list[tuple]:
    qid, key, spectra = query
    used = {key}
    components = set(copy_group[spectra])
    keep = []
    for mol, (cosine, entropy) in zip(ids, sims, strict=True):
        donor = eligible.get(int(mol))
        if donor is None:
            continue
        donor_key, donor_components = donor
        if donor_key in used or not components.isdisjoint(donor_components):
            continue
        if not np.isfinite(cosine) or not np.isfinite(entropy):
            raise ValueError("A guarded writer analog has nonfinite similarity")
        keep.append((qid, len(keep), int(mol), donor_key, cosine, entropy))
        used.add(donor_key)
        if len(keep) == cap:
            break
    return keep


def analog_slates(queries: pl.DataFrame, pack: Path, bank: Path, mol_path: Path, roles: np.ndarray,
                  atlas: pl.DataFrame, blocked: pl.Series, fit: np.ndarray, denied_mols: np.ndarray,
                  copy_group: np.ndarray, physical_owner: pl.Series, config) -> pl.DataFrame:
    from casmi.aligned.writer import context_len

    nb, sim = load_array(bank / "train_nb.npy"), load_array(bank / "train_sim.npy")
    owners = pl.read_parquet(mol_path, columns=["mol_id", "train", "canonical"]).with_row_index("pack_mol")
    if len(owners) != len(nb) or sim.shape != (*nb.shape, 2):
        raise ValueError("Native analog IDs do not address the signed writer owner table")
    qmol = queries["pack_mol"].to_numpy()
    chosen = np.unique(nb[qmol])
    if len(chosen) and (chosen[0] < -1 or chosen[-1] >= len(owners)):
        raise ValueError("The signed writer analog bank contains an invalid owner ordinal")
    chosen = chosen[chosen >= 0]
    clean, sizes = (load_array(bank / f"{name}.npy") for name in ("clean_lib", "m_canon_len"))
    chosen = chosen[clean[chosen] & (sizes[chosen] > 0) & (sizes[chosen] <= context_len(config.max_len))]
    admitted = (owners[chosen].join(atlas, on="mol_id", validate="1:1")
                .filter(pl.col("train") & pl.col("canonical") & ~pl.col("metric_key").is_in(blocked.implode())
                        & ~pl.col("mol_id").is_in(pl.Series(denied_mols).implode())))
    scans = wpack_scans(pack, roles, "pack_mol", admitted["pack_mol"]).filter((pl.col("role") & ROLE_TRAIN) != 0)
    scans = scans.join(admitted.select("pack_mol", "mol_id"), on="pack_mol", validate="m:1")
    physical = scans["spectra"].to_numpy()
    if (len(physical) and (physical.min() < 0 or physical.max() >= len(physical_owner))) or not np.array_equal(
            physical_owner.gather(physical), scans["mol_id"]):
        raise ValueError("An analog contributes a scan outside its guarded physical corpus owner")
    scans = scans.with_columns(pl.Series("within_fit", np.isin(physical, fit, kind="table")))
    by_owner = (scans.group_by("pack_mol").agg(pl.col("within_fit").all(), pl.col("spectra"))
                .filter("within_fit").join(admitted.select("pack_mol", "metric_key"), on="pack_mol", validate="1:1"))
    eligible = {mol: (key, set(copy_group[physical]))
                for mol, key, physical in by_owner.select("pack_mol", "metric_key", "spectra").iter_rows()}
    result = [row for query, i in zip(queries.select("qid", "metric_key", "spectra").iter_rows(), qmol, strict=True)
              for row in choose_donors(query, nb[i], sim[i], eligible, copy_group, config.context)]
    return pl.DataFrame(result, schema={"qid": pl.Int64, "slot": pl.UInt8, "pack_mol": pl.UInt32, "metric_key": pl.String,
                                        "modcos": pl.Float32, "modent": pl.Float32}, orient="row")


def wpack_scans(pack: Path, roles: np.ndarray, column: str, selected: pl.Series) -> pl.DataFrame:
    scans = (pl.scan_parquet(pack / "spectra.parquet").with_row_index("pack_row")
             .select("pack_row", pack_mol=pl.col("mol").cast(pl.UInt32), spectra=pl.col("spec_id").cast(pl.Int64))
             .filter(pl.col(column).is_in(selected.implode())).collect())
    return scans.with_columns(pl.Series("role", roles[scans["pack_row"].to_numpy()]))


def native_inputs(data: Path, pack: Path, c3: Path, fit_guard: Path, max_scans: int) -> SimpleNamespace:
    guards = c3_key_scan_inputs(c3)
    guard = read_json(fit_guard)
    if any(guards[name] != {field: guard["inputs"][name][field] for field in ("bytes", "sha256")} for name in guards):
        raise ValueError("The guarded writer pack does not bind the C3 key/scan exclusions")
    joint, rag, blocked, fit, blocked_owners, copies, inputs = read_admission(
        data, c3, guards, v3_copy=guard["inputs"].get("v3_copy_closure"))
    mol_path, role_path = guarded_pack(pack, fit_guard)
    roles = load_array(role_path)

    native_path = data / NATIVE
    native = read_json(native_path)
    bags_path = output_path(native_path, native, "bags.parquet")
    menu_path = output_path(native_path, native, "lists_s3.parquet")
    drawing_path = output_path(data / RAG / "fit-input/input.json", rag, "drawings.parquet")
    if (receipt.file_digest(bags_path) != rag["tables"]["bags"]["digest"]
            or receipt.file_digest(menu_path) != rag["tables"]["candidates"]["digest"]):
        raise ValueError("Native copies and menu receipts refer to different fit lists")
    refused = pl.read_parquet(output_path(data / RAG / "fit-input/input.json", rag, "blocked-fit-bags.parquet"))
    bags = pl.read_parquet(bags_path).join(refused, on="bag_id", how="anti")
    atlas = pl.read_parquet(require_digest(data / ATLAS, joint["inputs"][str(ATLAS)]), columns=["mol_id", "metric_key"])
    owners = (pl.read_parquet(mol_path, columns=["mol_id", "formula", "train"]).with_row_index("pack_mol")
              .filter(pl.col("train")).join(atlas, on="mol_id", validate="1:1").with_columns(pl.col("mol_id").cast(pl.Int64)))
    scan_path = pack / "spectra.parquet"
    scans = wpack_scans(pack, roles, "spectra", bags["spectra"].explode(empty_as_null=False).drop_nulls().unique())
    queries = admit_bags(bags, scans, owners, blocked, fit, blocked_owners, max_scans)
    spec_meta = require_digest(data / CORPUS, joint["inputs"][str(CORPUS)])
    meta = pl.read_parquet(spec_meta, columns=["mol_id"])["mol_id"]
    acquisitions = queries.select("mol_id", "spectra").explode("spectra", empty_as_null=False)
    physical = acquisitions["spectra"].to_numpy()
    if (not len(physical) or physical.min() < 0 or physical.max() >= len(meta)
            or not np.isin(physical, fit, kind="table").all()
            or not np.array_equal(meta.gather(physical), acquisitions["mol_id"])):
        raise ValueError("The native fit roster does not retain guarded physical acquisition owners")
    return SimpleNamespace(queries=queries, meta=meta, meta_path=spec_meta, atlas=atlas, blocked=blocked, fit=fit,
                           blocked_owners=blocked_owners, copies=copies, inputs=inputs, scans=scan_path, mols=mol_path,
                           roles=roles, roles_file=role_path, menu=menu_path, drawings=drawing_path)


def audit(data: Path, pack: Path, c3: Path, analog_guard: Path | None, max_scans: int) -> dict:
    """Census signed input roles and native menu shape without a model or any reward."""
    fit_guard = pack / "fit_guard.json"
    native = native_inputs(data, pack, c3, fit_guard, max_scans)
    q = native.queries
    same_formula = (pl.scan_parquet(native.menu).select("bag_id", "row", "formula")
                    .join(q.select("bag_id", "formula").lazy(), on=["bag_id", "formula"], how="semi")
                    .group_by("bag_id").agg(pl.col("row").n_unique()).filter(pl.col("row") > 1).collect())
    eligible = q.join(same_formula.select("bag_id"), on="bag_id", how="semi")
    inputs = native.inputs | {"c3": receipt.file_digest(c3), "fit_guard": receipt.file_digest(fit_guard),
                              "corpus_meta": receipt.file_digest(native.meta_path),
                              "pack_spectra": receipt.file_digest(native.scans), "pack_molecules": receipt.file_digest(native.mols),
                              "roles": receipt.file_digest(native.roles_file)}
    counts = {"admitted_bags": len(q), "admitted_owners": q["metric_key"].n_unique(),
              "admitted_bags_with_native_choices": len(eligible),
              "admitted_owners_with_native_choices": eligible["metric_key"].n_unique(),
              "fit_physical_acquisitions": len(native.fit), "guard_metric_keys": len(native.blocked)}
    if analog_guard is not None:
        bank, analog = analog_sources(analog_guard, pack, c3_key_scan_inputs(c3), read_json(fit_guard)["cohort_sha256"])
        neighbors = load_array(bank / "train_nb.npy")[eligible["pack_mol"].to_numpy()]
        counts["eligible_bags_with_raw_analog_candidates"] = int((neighbors >= 0).any(axis=1).sum())
        inputs["analog_source"] = analog
    return {"format": "c3-preference-source-audit-v1", "config": {"scope": "source-audit", "max_scans": max_scans},
            "inputs": inputs, "counts": counts, "sources": receipt.source_digests()}


def split_fit(queries: pl.DataFrame, copies: np.ndarray) -> pl.DataFrame:
    """Reserve complete components of queries joined by any acquisition copy."""
    from casmi.data.mirrors import groups

    queries = queries.sort("qid")
    sizes = queries["spectra"].list.len().to_numpy()
    spectra = queries["spectra"].explode(empty_as_null=False).to_numpy()
    if (not len(spectra) or not (sizes > 0).all() or (spectra < 0).any() or (spectra >= len(copies)).any()
            or queries["qid"].n_unique() != len(queries)):
        raise ValueError("Fit development requires distinct queries with physical acquisitions")
    roots = copies[spectra]
    owner = np.repeat(np.arange(len(queries)), sizes)
    order = np.argsort(roots, kind="stable")
    consecutive = roots[order[1:]] == roots[order[:-1]]
    groups_of_queries = groups(len(queries), owner[order[:-1][consecutive]], owner[order[1:][consecutive]])
    components = np.unique(groups_of_queries)
    if len(components) < 2:
        raise ValueError("Fit development requires at least two independent acquisition components")
    qids = queries["qid"].to_numpy()

    def priority(component: int) -> tuple[bytes, int]:
        qid = int(qids[component])
        return blake2b(str(qid).encode("ascii"), digest_size=8, person=b"c3-fit-dev").digest(), qid

    n_dev = max(1, (len(components) + FIT_DEV_DIVISOR // 2) // FIT_DEV_DIVISOR)
    dev = sorted(components, key=priority)[:n_dev]
    fit_dev = np.isin(groups_of_queries, dev)
    is_dev_scan = fit_dev[owner]
    if np.intersect1d(roots[is_dev_scan], roots[~is_dev_scan]).size:
        raise ValueError("An acquisition copy component crosses the fit and development roles")
    return queries.with_columns(pl.Series("fit_dev", fit_dev),
                                pl.Series("fit_copy_group", qids[groups_of_queries]))


def fit_role_counts(queries: pl.DataFrame) -> dict:
    if (queries.schema.get("fit_dev") != pl.Boolean or "fit_copy_group" not in queries.columns
            or queries.select("fit_dev", "fit_copy_group").null_count().row(0) != (0, 0)):
        raise ValueError("The preference roster has no complete signed development roles")
    dev, train = queries.filter("fit_dev"), queries.filter(~pl.col("fit_dev"))
    if not len(dev) or not len(train):
        raise ValueError("Preference data requires both fit and development queries with support")
    if dev["fit_copy_group"].is_in(train["fit_copy_group"].implode()).any():
        raise ValueError("The signed acquisition component crosses fit and development")
    return {"fit_train_queries": len(train), "fit_dev_queries": len(dev),
            "fit_train_copy_components": train["fit_copy_group"].n_unique(),
            "fit_dev_copy_components": dev["fit_copy_group"].n_unique()}


def preference_panels(c3: Path) -> Path:
    panels = c3.with_name("panels.json")
    refs = [stamp for name, stamp in read_json(c3)["inputs"].items() if Path(name).name == panels.name]
    if len(refs) != 1:
        raise ValueError("Writer release must bind exactly one physical C3 panel")
    return require_digest(panels, refs[0])


def stage(data: Path, pack: Path, release: Path, out: Path, max_queries: int, max_candidates: int, workers: int) -> dict:
    writer = verify_writer_release(release)
    config, vocab = writer_config(writer, pack)
    panels = preference_panels(writer["c3"])
    native = native_inputs(data, pack, panels, writer["fit_guard"], config.spectra)
    for role in ("guard_keys", "guard_rows"):
        if native.inputs[role] != writer["manifest"]["inputs"][role]:
            raise ValueError(f"Native fit cohort uses a different {role}")
    menu = pl.read_parquet(native.menu, columns=["bag_id", "row", "key", "formula", "rank", "origin"])
    drawings = pl.read_parquet(native.drawings).rename({"smiles": "graph_smiles"})
    queries, candidates, tokens, counts = lock_menu(
        native.queries, menu, drawings, native.blocked, vocab, config.max_len, max_queries, max_candidates, workers,
    )
    acquisitions = queries.select("mol_id", "spectra").explode("spectra", empty_as_null=False)
    physical = acquisitions["spectra"].to_numpy()
    if (not np.isin(physical, native.fit, kind="table").all()
            or not np.array_equal(native.meta.gather(physical), acquisitions["mol_id"])
            or queries["metric_key"].is_in(native.blocked.implode()).any()
            or candidates["metric_key"].is_in(native.blocked.implode()).any()):
        raise ValueError("Preference cohort failed its final physical-owner or held-identity check")
    queries = split_fit(queries, native.copies)
    counts |= fit_role_counts(queries)
    truth_rows = (candidates.select("qid", "metric_key")
                  .join(queries.select("qid", "metric_key"), on=["qid", "metric_key"], how="semi"))
    queries.write_parquet(out / "queries.parquet")
    candidates.write_parquet(out / "candidates.parquet")
    np.save(out / "tokens.npy", tokens, allow_pickle=False)
    inputs = native.inputs
    if getattr(config, "context", 0):
        bank, inputs["analog_source"] = analog_sources(writer["analog_guard"], pack, native.inputs,
                                                       writer["manifest"]["config"]["cohort_sha256"])
        slates = analog_slates(queries, pack, bank, native.mols, native.roles, native.atlas, native.blocked, native.fit,
                               native.blocked_owners, native.copies, native.meta, config)
        slates.write_parquet(out / "analogs.parquet")
        counts |= {"queries_with_analogs": slates["qid"].n_unique(), "donor_slots": len(slates)}
    return {"format": COHORT_FORMAT,
            "config": {"scope": "fit", "max_queries": max_queries, "max_candidates": max_candidates,
                       "fit_dev_component_divisor": FIT_DEV_DIVISOR},
            "inputs": inputs | {"writer_release": receipt.file_digest(release), "corpus_meta": receipt.file_digest(native.meta_path),
                                "pack_spectra": receipt.file_digest(native.scans), "pack_molecules": receipt.file_digest(native.mols),
                                "vocab": receipt.file_digest(pack / "vocab.json"), "evidence_source": array_identity(pack, PACK_ARRAYS),
                                "roles": receipt.file_digest(native.roles_file)},
            "outputs": {file.name: receipt.file_digest(file) for file in sorted(out.iterdir())},
            "counts": counts | {"queries": len(queries), "candidates": len(candidates), "physical_scans": len(physical),
                                "guard_metric_keys": len(native.blocked), "queries_with_native_truth": len(truth_rows)},
            "sources": receipt.source_digests()}


def join_rewards(candidates: pl.DataFrame, rewards: pl.DataFrame) -> pl.DataFrame:
    columns = list(REWARD_KEY)
    keys = candidates.select(columns)
    if rewards.join(keys, on=columns, how="anti").height:
        raise ValueError("Verifier returned a reward outside the frozen query/drawing keys")
    values = rewards.select(*columns, pl.col("reward").cast(pl.Float32))
    if not np.isfinite(values["reward"].to_numpy()).all():
        raise ValueError("Verifier returned a nonfinite reward")
    return (keys.with_row_index("candidate_at").join(values, on=columns, validate="1:1", maintain_order="left")
            .filter(pl.len().over("qid") >= 2))


def add_analog_evidence(evidence: dict, pack: Path, vocab: Vocab, config, formulas: np.ndarray,
                        queries: pl.DataFrame, slates: pl.DataFrame, bank: Path) -> None:
    try:
        from casmi.aligned.analog_store import AnalogStore
        from casmi.aligned.wdata import Bucket, fill_analog_slots
    except ImportError as exc:
        raise ValueError("Install the admitted writer runtime to pack its analog context arrays") from exc

    analog = AnalogStore(bank)
    fields = Bucket(config.max_len, len(queries), 0).fields(config)
    context = {name: np.zeros(fields[name][1], fields[name][0]) for name in CONTEXT_FIELDS}
    context["c_tok"].fill(vocab.pad)
    context["c_idx"][:] = np.arange(len(queries))
    m_sp, sp_off, sp_tok, m_formula = (load_array(pack / f"{name}.npy") for name in SPELL_ARRAYS)
    if not np.array_equal(m_formula[queries["pack_mol"].to_numpy()], formulas):
        raise ValueError("Analog evidence points at a different writer formula roster")
    layout = context | evidence
    by_query = slates.sort("qid", "slot").partition_by("qid", as_dict=True)
    masses = formulas.astype(np.float64) @ ELEMENT_MASSES
    for row, qid in enumerate(queries["qid"]):
        group = by_query.get((qid,))
        if group is None:
            continue
        nb = group["pack_mol"].to_numpy()
        first = m_sp[nb]
        length = sp_off[first + 1] - sp_off[first]
        if (len(nb) > config.context or (m_sp[nb + 1] <= first).any() or (length <= 0).any()
                or (length > context["c_tok"].shape[-1]).any()):
            raise ValueError("A donor's canonical tokens differ from the guarded context selection")
        fill_analog_slots(layout, row, row, masses[row], nb, group.select("modcos", "modent").to_numpy(),
                          m_sp, sp_off, sp_tok, m_formula, analog)
    context.pop("c_idx")
    evidence.update(context)


def attach(pack: Path, release: Path, cohort: Path, verifier: Path, out: Path) -> dict:
    from casmi.aligned.wdata import evidence_rows
    from casmi.aligned.writer import evidence_fields

    writer = verify_writer_release(release)
    fit, scored = read_json(cohort), read_json(verifier)
    release_stamp, fit_stamp = receipt.file_digest(release), receipt.file_digest(cohort)
    if (fit.get("format") != COHORT_FORMAT or fit["config"]["scope"] != "fit" or scored["config"]["scope"] != "fit"
            or scored["config"].get("independent") is not True or fit["inputs"]["writer_release"] != release_stamp or scored["inputs"]["fit_cohort"] != fit_stamp):
        raise ValueError("The writer, cohort and verifier receipts do not bind the same fit data")
    for role in ("guard_keys", "guard_rows"):
        if fit["inputs"][role] != writer["manifest"]["inputs"][role]:
            raise ValueError(f"Preference cohort has a different {role}")
    closure = read_json(writer["fit_guard"])["inputs"].get("v3_copy_closure")
    if fit["inputs"].get("v3_copy_closure") != closure:
        raise ValueError("Preference fit and development split must bind the full writer copy closure")
    for file, role in (("spectra.parquet", "pack_spectra"), ("molecules.parquet", "pack_molecules"), ("vocab.json", "vocab")):
        require_digest(pack / file, fit["inputs"][role])
    for name in ("queries.parquet", "candidates.parquet"):
        if scored["inputs"].get(name) != fit["outputs"][name]:
            raise ValueError(f"Verifier used a different {name}")
    _, role_path = guarded_pack(pack, writer["fit_guard"])
    require_digest(role_path, fit["inputs"]["roles"])
    if array_identity(pack, PACK_ARRAYS) != fit["inputs"]["evidence_source"]:
        raise ValueError("The writer evidence arrays differ from the staged fit cohort")
    config, vocab = writer_config(writer, pack)
    queries = pl.read_parquet(output_path(cohort, fit, "queries.parquet"))
    candidates = pl.read_parquet(output_path(cohort, fit, "candidates.parquet"))
    tokens = load_array(output_path(cohort, fit, "tokens.npy"))
    reward_rows = pl.read_parquet(output_path(verifier, scored, "rewards.parquet"))
    supported = join_rewards(candidates, reward_rows).filter(pl.col("reward").n_unique().over("qid") > 1)
    n_queries, n_candidates = len(queries), len(candidates)
    if len(tokens) != n_candidates or not len(supported):
        raise ValueError("Preference pack lacks aligned candidate tokens or an informative finite reward group")
    expected_roles = fit_role_counts(queries)
    if any(fit["counts"].get(role) != n for role, n in expected_roles.items()):
        raise ValueError("Staged fit and development roles do not match the cohort receipt")
    queries = queries.join(supported.select("qid").unique(), on="qid", how="semi", maintain_order="left")
    retained_roles = fit_role_counts(queries)
    owner = (supported.select("qid").join(queries.select("qid").with_row_index("owner"), on="qid", how="left",
                                         validate="m:1", maintain_order="left")["owner"])
    if owner.null_count():
        raise ValueError("A candidate reward does not address the signed query cohort")
    groups = [np.asarray(rows, np.int64) for rows in queries["wpack_rows"]]
    context = SimpleNamespace(vocab=vocab, **{name: load_array(pack / f"{name}.npy") for name in PACK_ARRAYS})
    with_analogs = bool(getattr(config, "context", 0))
    base_config = replace(config, context=0) if with_analogs else config
    evidence = evidence_rows(context, base_config, groups)
    if set(evidence) != set(evidence_fields(base_config)):
        raise ValueError("Preference evidence fields differ from the writer architecture")
    formulas = formula_counts(queries["formula"].to_list())
    if with_analogs:
        bank, inputs = analog_sources(writer["analog_guard"], pack, fit["inputs"],
                                      writer["manifest"]["config"]["cohort_sha256"])
        if inputs != fit["inputs"]["analog_source"]:
            raise ValueError("The writer analog store differs from the staged fit cohort")
        slates = pl.read_parquet(output_path(cohort, fit, "analogs.parquet"))
        add_analog_evidence(evidence, pack, vocab, config, formulas, queries, slates, bank)
    arrays = {
        "tokens": tokens[supported["candidate_at"].to_numpy()], "owner": owner.to_numpy().astype(np.int32),
        "reward": supported["reward"].to_numpy(), "formula": formulas,
        "qid": queries["qid"].to_numpy(), "fit_dev": queries["fit_dev"].to_numpy(),
        "query_metric_key": np.asarray(queries["metric_key"], dtype="S14"),
        "metric_key": np.asarray(supported["metric_key"], dtype="S14"),
        "spectrum_rows": queries["spectra"].explode(empty_as_null=False).to_numpy().astype(np.int64),
        "spectrum_offsets": np.r_[0, np.cumsum(queries["spectra"].list.len().to_numpy(), dtype=np.int64)],
    }
    np.savez(out / "packed.npz", **arrays, **evidence)
    analog_counts = {"queries_with_analogs": int((evidence["c_tok"] != vocab.pad).any(axis=(1, 2)).sum())} if with_analogs else {}
    return {"format": PREFERENCE_FORMAT, "config": {"scope": "fit"},
            "inputs": {"writer_release": release_stamp, "fit_cohort": fit_stamp, "verifier_receipt": receipt.file_digest(verifier)},
            "paths": {"fit_cohort": str(cohort.resolve()), "verifier_receipt": str(verifier.resolve())},
            "outputs": {"packed.npz": receipt.file_digest(out / "packed.npz")},
            "counts": {"staged_queries": n_queries, "staged_candidates": n_candidates, "finite_rewards": len(reward_rows),
                       "queries": len(queries), "candidates": len(supported),
                       "unequal_reward_queries": supported.group_by("qid").agg(pl.col("reward").n_unique())
                       .filter(pl.col("reward") > 1).height} | retained_roles | analog_counts, "sources": receipt.source_digests()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    stage_parser, attach_parser = commands.add_parser("stage"), commands.add_parser("attach")
    audit_parser = commands.add_parser("audit")
    for command in (stage_parser, attach_parser):
        command.add_argument("--pack", required=True, type=Path)
        command.add_argument("--writer-release", required=True, type=Path)
        command.add_argument("--out", required=True, type=Path)
    for sub in (stage_parser, audit_parser):
        sub.add_argument("--data", type=Path, default=Path("data"))
    audit_parser.add_argument("--pack", required=True, type=Path)
    audit_parser.add_argument("--c3", required=True, type=Path)
    audit_parser.add_argument("--analog-guard", type=Path)
    audit_parser.add_argument("--max-scans", type=int, default=9)
    audit_parser.add_argument("--out", required=True, type=Path)
    stage_parser.add_argument("--queries", type=int, default=512)
    stage_parser.add_argument("--candidates", type=int, default=24)
    attach_parser.add_argument("--cohort", required=True, type=Path)
    attach_parser.add_argument("--verifier", required=True, type=Path)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise ValueError(f"Output already exists: {args.out}")
    with TemporaryDirectory(dir=args.out.parent, prefix=".preference-") as tmp:
        staged = Path(tmp) / "result"
        staged.mkdir()
        with usage.Scope() as scope:
            if args.command == "stage":
                if args.queries <= 0 or args.candidates < 2:
                    stage_parser.error("Require positive queries and at least two candidates per query")
                result = stage(args.data.resolve(), args.pack, args.writer_release, staged, args.queries, args.candidates, grant())
                manifest = "fit-cohort.json"
            elif args.command == "audit":
                if args.max_scans <= 0:
                    audit_parser.error("Require positive scan width")
                result = audit(args.data.resolve(), args.pack, args.c3, args.analog_guard, args.max_scans)
                manifest = "audit.json"
            else:
                result = attach(args.pack, args.writer_release, args.cohort, args.verifier, staged)
                manifest = "pack.json"
        result["usage"] = scope.report()
        receipt.write(staged / manifest, result)
        staged.rename(args.out)
    print(result["counts"], flush=True)


if __name__ == "__main__":
    main()
