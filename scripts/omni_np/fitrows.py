"""Project the signed joint holdout and NP source mixture onto kgroups training members."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import pyarrow as pa

from casmi import receipt, usage
from casmi.cache import CACHE, ValueStore, _imap, file_arrays
from casmi.chem import metric_keys
from casmi.compile_cache import grant
from casmi.data.held_panels import BENCH, CLEAN_SERIES, PANELS, SCAFFOLDS, exclusion
from casmi.e2s.isomers import COCONUT, LOTUS
from casmi.forward.refit import selection_copy_mask, signed
from scripts.bench.refit_inverse import AUDIT, CORPUS_KEYS_SHA, bound
from scripts.simdata.prepare import CORE_FEATURES, CORE_STORE, GUARD_FORMAT, NOVEL, NOVEL_SHA, key_union

GROUPS = Path("e2s/kgroups")
S2 = Path("e2s/ksel/s2.parquet")
CORPUS = Path("corpus/structures.parquet")
SCAN_META = Path("corpus/spectra_store/meta.parquet")
CORPUS_KEYS = AUDIT / "corrected_corpus_metric_keys.parquet"
ISOMERS = Path("e2s/isomers")
GUARD_FILES = ("fit-scans.npy", "held-owners.npy", "outer-keys.parquet", "synthetic-excluded-keys.parquet")
E180_LIB = "enveda-180"
SECOND_SCAN_SHARE = .20
MAX_E180_SHARE = .25
SEED = 0


CUT_CORES = "exchange-cut-cores-v1"
CUT_SCHEMA = {"known": pl.Boolean, "core": pl.List(pl.String)}
CUT_COMMIT = 1 << 13


def cut_cores_chunk(drawings: list[str]) -> list[tuple[bool, list[str]]]:
    """Registered canonical single cuts, keeping only the distinct marked cores."""
    from rdkit import RDLogger

    from casmi.generate.products import cuts

    RDLogger.DisableLog("rdApp.*")
    rows = []
    for drawing in drawings:
        key, made = cuts(drawing)
        rows.append((key is not None, sorted({core for core, _, _, _ in made})))
    return rows


def cut_holds(cores: pl.DataFrame, wanted: pl.Series) -> pl.DataFrame:
    return cores.select("smiles", "known",
                        held=pl.col("core").list.eval(pl.element().is_in(wanted.implode())).list.any())


def extension_holds(drawings: pl.Series, wanted: pl.Series) -> pl.DataFrame:
    """Read and append missing drawings to the shared exact cut store in bounded commits."""
    store = ValueStore(CACHE / CUT_CORES, CUT_SCHEMA)
    reports, todo = [], []
    for start in range(0, len(drawings), CUT_COMMIT):
        chunk = drawings.slice(start, CUT_COMMIT)
        got = store.get(chunk)
        reports.append(cut_holds(got, wanted))
        todo.extend(chunk.filter(~chunk.is_in(got["smiles"].implode())).to_list())
    print(f"{CUT_CORES}: {len(drawings) - len(todo):,} cached, {len(todo):,} distinct drawings to cut", flush=True)
    # Each worker emits a small ordered chunk. Commit periodically so an interrupted job retains the cut work
    # that completed, and the host need not hold millions of strings from the whole missing population.
    pending, start = [], 0
    for rows in _imap(cut_cores_chunk, todo, grant(), 128, CUT_CORES):
        pending.extend(rows)
        if len(pending) >= CUT_COMMIT or start + len(pending) == len(todo):
            keys = todo[start:start + len(pending)]
            table = pl.DataFrame(pending, schema=CUT_SCHEMA, orient="row")
            store.put(keys, table)
            reports.append(cut_holds(table.with_columns(smiles=pl.Series(keys)), wanted))
            start += len(pending)
            pending.clear()
    if reports:
        return pl.concat(reports)
    return pl.DataFrame(schema={"smiles": pl.String, "known": pl.Boolean, "held": pl.Boolean})


def half_core_holds(data: Path, candidates: pl.DataFrame) -> tuple[pl.Series, int, list[Path]]:
    """Check distinct actual drawings by the simdata half-core rule plus exact cuts of missing spellings."""
    candidates = candidates.select("smiles", "metric_key").unique()
    if candidates["smiles"].null_count():
        raise ValueError("a half-core check needs the actual packed SMILES")
    novel = pl.read_parquet(bound(data / NOVEL, NOVEL_SHA))
    clean = novel.filter((pl.col("kind") == "structure") & (pl.col("cell") == "z") & ~pl.col("series_train"))
    features = pl.read_parquet(data / CORE_FEATURES, columns=["mol_id", "cores"]).cast({"mol_id": pl.Int64})
    features = clean.select("mol_id").join(features, on="mol_id", how="left", validate="1:1")
    if features["cores"].null_count():
        raise ValueError("clean-z half-core index is incomplete")
    wanted = features["cores"].explode(empty_as_null=False).drop_nulls().unique()
    paths = sorted((data / CORE_STORE).glob("cuts_*.parquet"))
    if not paths:
        raise ValueError("the registered single-cut store is unavailable")
    legacy = (pl.scan_parquet(paths).select("smiles", "key", "core")
              .join(candidates.select("smiles").lazy(), on="smiles", how="semi")
              .select("smiles", known=pl.col("key").is_not_null(),
                      held=pl.col("core").list.eval(pl.element().is_in(wanted.implode())).list.any())
              .group_by("smiles").agg(pl.col("known").all(), pl.col("held").any()).collect(engine="streaming"))
    drawings = candidates["smiles"].unique()
    absent = drawings.filter(~drawings.is_in(legacy["smiles"].implode()))
    print(f"half-core lookup: {len(legacy):,} registered cut rows, {len(absent):,} outside registered coverage", flush=True)
    cuts = pl.concat([legacy, extension_holds(absent, wanted)])
    joined = candidates.join(cuts, on="smiles", how="left", validate="m:1")
    unknown = ~pl.col("known").fill_null(False)
    return joined.filter(unknown | pl.col("held"))["metric_key"].unique(), joined.filter(unknown).height, paths


def packed_keys(path: Path) -> pl.DataFrame:
    """Reuse ktrain's shared row-key cache with a worker count bounded by the CPU lease on a cache miss."""
    def compute() -> dict[str, np.ndarray]:
        drawings = pl.read_parquet(path)
        return {"row": drawings["row"].to_numpy(),
                "key": metric_keys(drawings["smiles"], grant())}

    arrays = file_arrays(CACHE / "kgroups_list_keys", path, compute)
    return pl.DataFrame({"row": arrays["row"], "packed_key": arrays["key"].astype(str)})


def signed_scope(data: Path, guard: Path) -> tuple[dict, dict[str, Path]]:
    path = guard / "manifest.json"
    base = json.loads(path.read_text())
    if base["format"] != GUARD_FORMAT:
        raise ValueError("fit requires the signed acquisition-copy guard")
    for name, digest in base["inputs"].items():
        signed(data / name, digest)
    files = {name: signed(guard / name, base["outputs"][name]) for name in GUARD_FILES}
    if base["inputs"][str(CORPUS_KEYS)]["sha256"] != CORPUS_KEYS_SHA:
        raise ValueError("the fit guard must use the corrected corpus metric key release")
    return base, files


def choose_members(group: np.ndarray, e180: np.ndarray, n_scans: np.ndarray, share: float) -> np.ndarray:
    """Keep all allowed public owners, then admit a repeatable sequence of intact synthetic group cohorts."""
    if not 0 < share <= MAX_E180_SHARE:
        raise ValueError("e180 share must be positive and at most 25%")
    public = ~e180 & (n_scans > 0)
    synthetic = e180 & (n_scans > 0)
    if not public.any() or not synthetic.any():
        raise ValueError("the guarded fit needs both public and synthetic sources")
    n_public = n_scans[public]
    if public.sum() < 3:
        raise ValueError("too few public owners to bound one-to-two-scan exposure")
    # Keep a whole e180 subset of each chosen group so the existing donor loss can still sample siblings.
    # Match the nominal share for both the physical pool and 4:1 single/double draws. The final bound uses
    # worst-case public single draws and all available synthetic second draws over one full population pass.
    choices, inverse = np.unique(group[synthetic], return_inverse=True)
    order = np.random.default_rng(SEED).permutation(len(choices))
    n_synthetic = n_scans[synthetic]
    capped = np.minimum(n_synthetic, 2)
    expected = 1 + SECOND_SCAN_SHARE * (capped == 2)
    public_expected = np.sum(1 + SECOND_SCAN_SHARE * (n_public >= 2))
    nominal = share / (1 - share)
    worst = MAX_E180_SHARE / (1 - MAX_E180_SHARE)
    allowed = np.ones(len(order), bool)
    for quantity, budget in ((n_synthetic, n_public.sum() * nominal),
                             (expected, public_expected * nominal),
                             (capped, public.sum() * worst)):
        per_group = np.bincount(inverse, weights=quantity, minlength=len(choices))
        allowed &= np.cumsum(per_group[order]) <= budget
    admitted = np.isin(group, choices[order[allowed]])
    if not (synthetic & admitted).any():
        raise ValueError("no synthetic cohort fits the exposure budget")
    return public | (synthetic & admitted)


def scan_rows(members: pl.DataFrame, scan_meta: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return physical scan rows and their member positions, with exact owner parity."""
    counts = members["spectra"].list.len().to_numpy()
    rows = members["spectra"].explode(empty_as_null=False).to_numpy()
    member_position = np.repeat(np.arange(len(members)), counts)
    if (len(rows) != len(member_position) or rows.dtype.kind not in "iu"
            or np.any(rows < 0) or np.any(rows >= len(scan_meta))
            or not np.array_equal(scan_meta["mol_id"].to_numpy()[rows],
                                  members["mol_id"].to_numpy()[member_position])):
        raise ValueError("packed member spectra disagree with physical corpus owners")
    return rows, member_position


def spectrum_lists(scans: np.ndarray, counts: np.ndarray) -> pl.Series:
    """Build one physical scan list per owner, preserving the existing member and scan order."""
    offsets = pa.array(np.r_[0, np.cumsum(counts)], type=pa.int64())
    return pl.from_arrow(pa.LargeListArray.from_arrays(offsets, pa.array(scans))).alias("spectra")


def close_owner_copies(data: Path, scan_meta: pl.DataFrame, held: np.ndarray, base: dict) -> tuple[np.ndarray, dict]:
    """Close the final exact-key and series owner embargo over the already signed mirror graph."""
    origin = held[scan_meta["mol_id"].to_numpy()]
    copied, binding = selection_copy_mask(data, scan_meta, np.flatnonzero(origin))
    expected = base["outer_mirrors"]
    if any(binding[field] != expected[field] for field in ("n_min", "serving_meta", "arrays")):
        raise ValueError("the final acquisition closure uses a different registered mirror graph")
    if Path(binding["generation"]).resolve() != Path(expected["generation"]).resolve():
        raise ValueError("the final acquisition closure uses a different mirror generation")
    if not copied[origin].all():
        raise ValueError("an embargoed owner's own acquisition escaped mirror closure")
    return copied, binding | {"origin_scans": int(origin.sum()),
                              "additional_corpus_scans": int((copied & ~origin).sum())}


def registered_inputs(data: Path) -> dict[str, dict]:
    paths = [SCAFFOLDS[0].relative_to(BENCH.parent)]
    for name in CLEAN_SERIES:
        entry = PANELS[name]
        paths.extend(path.relative_to(BENCH.parent) for path, _ in
                     (*entry.corpus, *entry.scans, *entry.scaffolds, *entry.keys, *entry.identity_formulas))
        if entry.manifest:
            paths.append(entry.manifest[0].relative_to(BENCH.parent))
    return {str(path): receipt.file_digest(data / path) for path in paths}


def strata(members: pl.DataFrame, count: np.ndarray) -> list[dict]:
    return (members.select("e180", "np_member", "mass_band").with_columns(scans=pl.Series(count))
            .filter(pl.col("scans") > 0).group_by("e180", "np_member", "mass_band")
            .agg(owners=pl.len(), scans=pl.col("scans").sum())
            .sort("e180", "np_member", "mass_band").to_dicts())


def projection(data: Path, guard: Path, stage: Path, share: float | None, *,
               extra_keys: pl.Series | None = None,
               close_copies: Callable[[Path, pl.DataFrame, np.ndarray, dict], tuple[np.ndarray, dict]] = close_owner_copies) -> dict:
    """Project every safe member when share is None, or preserve the original pure-source cohort policy."""
    base, files = signed_scope(data, guard)
    corpus = pl.read_parquet(data / CORPUS, columns=["mol_id", "smiles", "key", "formula", "mass", "libs"])
    corrected = pl.read_parquet(data / CORPUS_KEYS)
    if (not corpus.select("mol_id", "smiles", "key", "formula").equals(corrected.drop("metric_key"))
            or not np.array_equal(corpus["mol_id"], np.arange(len(corpus)))
            or (corrected["metric_key"].str.len_bytes().fill_null(0) != 14).any()):
        raise ValueError("corrected metric keys do not bind this physical corpus")
    owner_key = corrected["metric_key"]
    scopes = exclusion(CLEAN_SERIES, corpus=data / "corpus", bench=data / "bench")
    novel = pl.read_parquet(data / NOVEL, columns=["key", "mol_id", "kind"])
    release_held = novel.filter(pl.col("kind").is_in(["structure", "twin"]))
    z_owner = release_held["mol_id"].to_numpy()
    if np.any(z_owner < 0) or np.any(z_owner >= len(corpus)) or not release_held["key"].equals(corpus[z_owner]["key"]):
        raise ValueError("novel-z held owner/key mismatch")

    existing_held = np.load(files["held-owners.npy"], allow_pickle=False)
    outer = pl.read_parquet(files["outer-keys.parquet"])["metric_key"]
    synth = pl.read_parquet(files["synthetic-excluded-keys.parquet"])["metric_key"]
    if np.any(existing_held < 0) or np.any(existing_held >= len(corpus)):
        raise ValueError("guard owner is outside the corpus")
    groups = data / GROUPS
    mm = pl.read_parquet(groups / "members.parquet")
    m = mm.with_columns(
        metric_key=owner_key.gather(mm["mol_id"]),
        mass=corpus["mass"].gather(mm["mol_id"]),
        owner_smiles=corpus["smiles"].gather(mm["mol_id"]),
    )
    if not m["mol_id"].is_unique().all() or not m["formula"].equals(corpus["formula"].gather(m["mol_id"])):
        raise ValueError("kgroups member owners or molecular formulae changed")
    drawn = packed_keys(groups / "smiles.parquet")
    if not drawn["row"].is_unique().all():
        raise ValueError("the packed drawing key cache contains duplicate rows")
    m = (m.join(drawn, on="row", how="left", validate="m:1", maintain_order="left")
         .join(drawn.rename({"row": "list_row", "packed_key": "list_key"}),
               on="list_row", how="left", validate="m:1", maintain_order="left"))

    s2 = pl.read_parquet(data / S2, columns=["mol_id", "group"])
    s2_groups = s2["group"].unique().implode()
    s2_members = m.filter(pl.col("group").is_in(s2_groups))
    if not s2.join(s2_members.select("mol_id", "group"), on=["mol_id", "group"], how="anti").is_empty():
        raise ValueError("S2 owner grouping differs from the original kgroups roster")
    blocked = key_union(outer, synth, scopes.keys, owner_key.gather(scopes.mols),
                        owner_key.gather(existing_held), novel["key"], owner_key.gather(z_owner),
                        s2_members["metric_key"], s2_members["packed_key"], s2_members["list_key"])
    if extra_keys is not None:
        blocked = key_union(blocked, extra_keys)
    alias_held = (corpus["key"].is_in(blocked.implode()) | owner_key.is_in(blocked.implode())).to_numpy()
    if np.any(~alias_held[s2_members["mol_id"].to_numpy()]):
        raise ValueError("the current S2 metric key closure is incomplete")

    scan_meta = pl.read_parquet(data / SCAN_META, columns=["spec_id", "mol_id", "lib"])
    scan_owner = scan_meta["mol_id"].to_numpy()
    if np.any(scan_owner >= len(corpus)):
        raise ValueError("a physical spectrum has no corrected owner key")
    allow = np.load(files["fit-scans.npy"], allow_pickle=False)
    if len(allow) != base["fit_scans"] or allow[0] < 0 or allow[-1] >= len(scan_meta) or np.any(np.diff(allow) <= 0):
        raise ValueError("guard fit scan ordinals are invalid")
    if scopes.spectra[allow].any():
        raise ValueError("signed guard includes registered series acquisitions")
    allowed = np.zeros(len(scan_meta), bool)
    allowed[allow] = True
    rows, position = scan_rows(m, scan_meta)
    raw_n = np.bincount(position, minlength=len(m))
    safe_scans = allowed[rows]
    pre_core_n = np.bincount(position[safe_scans], minlength=len(m))
    mismatched = ((pl.col("metric_key") != pl.col("packed_key")) | (pl.col("metric_key") != pl.col("list_key")))
    wrong_drawing = m.select(mismatched.fill_null(True)).to_series().to_numpy()
    pre_core = (pre_core_n > 0) & ~alias_held[m["mol_id"].to_numpy()] & ~wrong_drawing

    relevant = m.filter(pl.Series(pre_core))
    smiles = pl.read_parquet(groups / "smiles.parquet", columns=["row", "smiles"])
    base_drawings = pl.concat([relevant["row"], relevant["list_row"]]).unique()
    include = smiles.filter(pl.col("row").is_in(base_drawings.implode()))
    if include.height != len(base_drawings):
        raise ValueError("packed spelling ledger lacks positive group rows")
    refs = pl.concat([relevant.select("owner_smiles", "metric_key").rename({"owner_smiles": "smiles"}),
                      include.join(drawn, on="row", validate="1:1").select("smiles", metric_key="packed_key")])
    veto_core, unknown_drawings, core_paths = half_core_holds(data, refs)
    blocked = key_union(blocked, veto_core)
    held = (corpus["key"].is_in(blocked.implode()) | owner_key.is_in(blocked.implode())).to_numpy()
    protected = held[m["mol_id"].to_numpy()]
    e180 = m["e180"].to_numpy()
    libs = corpus["libs"].gather(m["mol_id"])
    if not np.array_equal(e180, ((libs.list.len() == 1) & (libs.list.first() == E180_LIB)).fill_null(False).to_numpy()):
        raise ValueError("the source class of packed owners changed")
    del corpus, corrected, owner_key, refs, relevant, include, smiles, drawn, libs, s2_members
    m = m.select("mol_id", "group", "e180", "mass", "packed_key", "list_key")
    copy_guard, copy_report = close_copies(data, scan_meta, held, base)
    np_member = membership(data, base, m)
    pop = m.select("e180", "mass").with_columns(np_member=pl.Series(np_member), mass_band=(
        pl.when(pl.col("mass") >= 650).then(pl.lit(">=650"))
        .when(pl.col("mass") >= 500).then(pl.lit("500-650")).otherwise(pl.lit("<500"))))

    eligible_members = pre_core & ~protected
    synthetic_scan = (scan_meta["lib"] == E180_LIB).to_numpy()[rows]
    # A mixed-source owner may contribute its independent public scans. Enveda-180 acquisitions count only in the
    # synthetic class, which the unit sampler already uses to keep donor cells within source.
    safe_scans &= eligible_members[position]
    if share is not None:
        safe_scans &= synthetic_scan == e180[position]
    copy_veto = safe_scans & copy_guard[rows]
    copy_report |= {"eligible_scans_removed": int(copy_veto.sum()),
                    "eligible_owners_affected": int(len(np.unique(position[copy_veto])))}
    safe_scans &= ~copy_veto
    eligible_n = np.bincount(position[safe_scans], minlength=len(m))
    take = safe_scans
    if share is not None:
        sampled = choose_members(m["group"].to_numpy(), e180, eligible_n, share)
        take = safe_scans & sampled[position]
    after_n = np.bincount(position[take], minlength=len(m))
    train_rows = rows[take]
    train_owners = position[take]
    overlap = {
        "non_fit_scans": int((~allowed[train_rows]).sum()),
        "registry_scans": int(scopes.spectra[train_rows].sum()),
        "final_owner_mirror_scans": int(copy_guard[train_rows].sum()),
        "held_owner_acquisitions": int(held[scan_owner[train_rows]].sum()),
        "held_actual_packed_drawings": int(
            m.filter(pl.Series(after_n > 0) &
                     (pl.col("packed_key").is_in(blocked.implode()) | pl.col("list_key").is_in(blocked.implode())).fill_null(True)).height
        ),
        "s2_members": int(m.filter(pl.Series(after_n > 0) & pl.col("group").is_in(s2_groups)).height),
        "wrong_positive_key": int(wrong_drawing[train_owners].sum()),
    }
    if any(overlap.values()) or len(train_rows) == 0 or len(np.unique(train_rows)) != len(train_rows):
        raise ValueError(f"guarded training overlap, empty fit or duplicate scans: {overlap}")

    public_np = (after_n > 0) & ~e180 & np_member
    mass = m["mass"].to_numpy()
    repeats = np.ones(len(mm), dtype=np.int16)
    repeats[public_np & (mass >= 500)] = 2
    repeats[public_np & (mass >= 650)] = 3
    mm.with_columns(spectrum_lists(train_rows, after_n), likelihood_repeats=pl.Series(repeats)).write_parquet(
        stage / "members.parquet")
    blocked.to_frame().write_parquet(stage / "blocked-keys.parquet")
    np.save(stage / "blocked-owners.npy", np.flatnonzero(held), allow_pickle=False)
    report = {
        "eligible_scans": int(eligible_n.sum()), "fit_scans": len(train_rows), "fit_owners": int((after_n > 0).sum()),
        "e180_scan_share": float(synthetic_scan[take].mean()),
        "likelihood_repeats": {
            "fit_owners_by_repeat": {str(i): int(((after_n > 0) & (repeats == i)).sum()) for i in (1, 2, 3)},
            "extra_sparse_views_per_epoch": int((repeats - 1).sum()),
        },
        "blocked_keys": len(blocked), "blocked_owners": int(held.sum()), "s2_groups": len(s2_groups[0]),
        "unknown_or_mismatched_key_owners": int(((pre_core_n > 0) & wrong_drawing).sum()),
        "clean_z_unknown_positive_drawings": int(unknown_drawings),
        "clean_z_core_veto_keys": len(veto_core),
        "clean_z_extra_veto_owners": int((pre_core & protected).sum()),
        "overlap": overlap, "legacy": strata(pop, raw_n), "eligible": strata(pop, eligible_n),
        "fit": strata(pop, after_n),
        "series_scope": [*CLEAN_SERIES, "novel_z v3 registered structures/twins/auxiliary keys and clean-z half-cores"],
        "cut_cache": CUT_CORES,
        "final_owner_mirror_closure": copy_report,
    }
    inputs = {
        str(GROUPS / "members.parquet"): receipt.file_digest(groups / "members.parquet"),
        str(GROUPS / "smiles.parquet"): receipt.file_digest(groups / "smiles.parquet"),
        str(GROUPS / "smiles.json"): receipt.file_digest(groups / "smiles.json"),
        str(GROUPS / "build.json"): receipt.file_digest(groups / "build.json"),
        str(S2): receipt.file_digest(data / S2),
        "guard": receipt.file_digest(guard / "manifest.json"),
        **{str(path.relative_to(data)): receipt.file_digest(path) for path in [data / CORE_FEATURES, *core_paths]},
        **registered_inputs(data),
    }
    for role in (ISOMERS / "anchors/manifest.json", ISOMERS / "flags.npy", ISOMERS / "meta.json"):
        inputs[str(role)] = receipt.file_digest(data / role)
    return {"format": 3, "inputs": inputs, "source": receipt.source_digests(),
            "config": {"e180_nominal": share, "e180_max": MAX_E180_SHARE if share is not None else None,
                       "second_scan_share": SECOND_SCAN_SHARE, "seed": SEED},
            "report": report}


def membership(data: Path, guard: dict, members: pl.DataFrame) -> np.ndarray:
    catalogue, anchor_dir = data / ISOMERS, data / ISOMERS / "anchors"
    a_manifest = json.loads((anchor_dir / "manifest.json").read_text())
    cat_meta = json.loads((catalogue / "meta.json").read_text())
    if a_manifest["corpus"] != guard["inputs"][str(CORPUS)] or a_manifest["build"] != cat_meta["build"]:
        raise ValueError("NP anchor membership addresses another build")
    own = np.load(anchor_dir / "own.npy", mmap_mode="r")[members["mol_id"].to_numpy()]
    flags = np.load(catalogue / "flags.npy", mmap_mode="r")
    return (own >= 0) & ((flags[np.maximum(own, 0)] & (COCONUT | LOTUS)) != 0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--guard", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--e180-share", type=float, default=.22)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"an immutable fit already exists at {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        stage = Path(tmp) / "fit"
        stage.mkdir()
        with usage.Scope() as scope:
            report = projection(args.data, args.guard, stage, args.e180_share)
            report["outputs"] = {path.name: receipt.file_digest(path) for path in sorted(stage.iterdir())}
        receipt.write(stage / "manifest.json", report | {"usage": scope.report()})
        stage.rename(args.out)


if __name__ == "__main__":
    main()
