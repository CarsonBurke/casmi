"""Import C5's recorded own-spectrum draws on the exact training bags that produced them."""

from __future__ import annotations

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from casmi import chem
from casmi.cache import locked, write_part
from casmi.hardneg import with_bag_ids
from casmi.receipt import file_digest
from casmi.usage import Scope, process

DATA = Path("data")
PACK = DATA / "aligned/wpack2"
ARCHIVE = DATA / "aligned/contests/own"
SPLITS = DATA / "splits"
CORPUS = DATA / "corpus"
OWNERS = DATA / "aligned/contests/reach_rows/owners.parquet"
CLEAN_Z = DATA / "aligned/holdouts/novel_z.parquet"
DEFAULT_OUT = DATA / "tmp/hardneg_20261120/own"
BUILDER = "0fe7d99d258cf8251de4525c12d0f1f1bd8b472e"
SPARSE = DATA / "tmp/toys_20261119/astra/challenge_sparse_copies/census/pairs.parquet"


def require(value, message):
    if not value:
        raise ValueError(message)


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


GNPS_WITHHELD = DATA / "tmp/gnps_ext_20261120/panel/withheld.json"


def mirror_groups():
    source = (DATA / "library/spectra_store/mz.npy").resolve()
    version = f"mz.npy.{source.stat().st_size}.{source.stat().st_mtime_ns}"
    path = DATA / "library/mirrors/v1_build0.005_tol0.001_icos0.99_n4_prec1.5" / version
    require((path / "source.txt").read_text() == str(source), "wrong mirror index")
    return path / "group.npy"


def checkpoint(meta):
    import torch

    path = Path(meta["run"]) / "best.pt"
    state = torch.load(path, map_location="meta", mmap=True, weights_only=False)
    require(state["step"] == meta["step"] and state["step"] == 3000, "wrong checkpoint step")
    require(
        meta["kind"] == "measured" and meta["source"] == "own" and meta["draws"] == 32, "wrong proposal law"
    )
    return path, state["config"]


def masks(chem, spectra, packed, mols):
    ev = pl.read_parquet(DATA / "eval_lists/v1/queries.parquet", columns=["key", "spectra", "q_spectra"])
    query = pl.read_parquet(PACK / "queries.parquet", columns=["mol", "spectra"])
    # Packed query rows and corpus rows are distinct integer namespaces.
    packed_q = np.array(query["spectra"].explode().drop_nulls(), dtype=np.int64)
    held_mols = np.load(SPLITS / "train_excluded_mols.npy")
    protected = [
        chem.filter(pl.col("mol_id").is_in(held_mols))["key"],
        mols.filter(pl.col("mol").is_in(query["mol"].implode()))["key"],
        ev["key"],
        pl.read_parquet(SPLITS / "queries.parquet", columns=["key"])["key"],
        pl.read_parquet(SPLITS / "panel_policy_fresh.parquet", columns=["key"])["key"],
        pl.read_parquet(SPLITS / "panel_gnps_fresh.parquet", columns=["key"])["key"],
        pl.read_parquet(CLEAN_Z, columns=["key", "kind"]).filter(
            pl.col("kind").is_in(["structure", "twin", "prior_variant"])
        )["key"],
    ]
    keys = pl.concat(protected).drop_nulls().unique().sort().rename("metric_key").to_frame()
    # Include every acquisition assigned to a protected key, then its registered copies even under another key.
    protected_mols = chem.join(keys, left_on="key", right_on="metric_key", how="semi")["mol_id"]
    # Confirm the independently witnessed physical rows against the raw accessions and library names.
    mapping = json.loads(GNPS_WITHHELD.read_text())[str((DATA / "library").resolve())]
    gnps_rows = mapping["rows"]
    mapped = spectra[gnps_rows]
    require(
        mapped["source_spec_id"].to_list() == mapping["spec_ids"]
        and mapped["lib"].to_list() == mapping["libs"],
        "external GNPS veto no longer names these measured acquisitions",
    )
    initial = np.unique(
        np.concatenate(
            [
                np.asarray(gnps_rows, dtype=np.int64),
                np.load(SPLITS / "train_excluded_spectra.npy"),
                np.load(SPLITS / "val_spectra.npy"),
                ev["spectra"].explode().drop_nulls().to_numpy(),
                ev["q_spectra"].explode().drop_nulls().to_numpy(),
                packed["spec_id"].to_numpy()[packed_q],
                spectra.filter(pl.col("mol_id").is_in(protected_mols.implode()))["spec_id"].to_numpy(),
            ]
        )
    )
    group = np.load(mirror_groups(), mmap_mode="r")
    keep_out = np.isin(group, np.unique(group[initial]))
    # The sparse ledger records direct ambiguous pairs. One neighbor of a protected acquisition is withheld;
    # never take a transitive closure through otherwise indistinguishable one-ion measurements.
    edges = pl.read_parquet(SPARSE).filter(pl.col("intensity_match") & (pl.col("dprec") <= 1.5))
    a, b = edges["a"].to_numpy(), edges["b"].to_numpy()
    neighbors = np.union1d(a[keep_out[b]], b[keep_out[a]])
    keep_out[neighbors] = True
    scans = np.flatnonzero(keep_out[: len(spectra)]).astype(np.uint32)
    return (
        keys,
        pl.DataFrame({"spectrum_row": scans}),
        {
            "protected_keys": len(keys),
            "initial_corpus_scans": len(initial),
            "corpus_scans_after_copy_veto": len(scans),
            "sparse_direct_neighbor_store_rows": len(neighbors),
        },
    )


def peak_witness(rows):
    """Replay original pack.top_peaks on physical views. Include acquisitions with truncation and several slots."""
    raw = CORPUS / "spectra_store"

    def load(src, name):
        return np.load(src / (name + ".npy"), mmap_mode="r")

    off, mz, intensity = [load(raw, s) for s in ("peak_off", "mz", "intensity")]
    pack_off, pack_mz, pack_w = [load(PACK, s) for s in ("peak_off", "p_mz", "p_w")]
    raw_ce, pack_ce = load(raw, "ce"), load(PACK, "s_ce")
    hashes = [hashlib.sha256(), hashlib.sha256()]
    measured_error = []
    for pr, cr in rows.select("pack_row", "spec_id").gather_every(max(1, len(rows) // 256)).iter_rows():
        a, b = off[cr : cr + 2]
        c, d = pack_off[pr : pr + 2]
        x = intensity[a:b]
        pick = np.sort(np.argsort(-x, kind="stable")[:64])
        raw_mz = np.asarray(mz[a:b][pick], dtype="<f4")
        require(np.array_equal(raw_mz, pack_mz[c:d]), f"mass mismatch on real corpus row {cr}")
        raw_w = np.sqrt(np.maximum(x[pick], 0) / x.max()) if x.max() > 0 else np.zeros_like(x[pick])
        delta = np.max(np.abs(raw_w - pack_w[c:d]))
        require(delta <= 2e-7, f"intensity mismatch on real corpus row {cr}")
        require(np.array_equal(raw_ce[cr], pack_ce[pr], equal_nan=True), f"collision-energy mismatch on {cr}")
        measured_error.append(float(delta))
        for digest, values in zip(hashes, (raw_mz, pack_mz[c:d]), strict=True):
            digest.update(np.asarray([cr, len(values)], dtype="<u4").tobytes())
            digest.update(np.asarray(values, dtype="<f4").tobytes())
    require(hashes[0].digest() == hashes[1].digest(), "acquisition hashes disagree")
    return {
        "views": len(measured_error),
        "mz_sha256": hashes[0].hexdigest(),
        "max_abs_weight_error": max(measured_error),
    }


def bags(out):
    meta = json.loads((ARCHIVE / "meta.json").read_text())
    ckpt, cfg = checkpoint(meta)
    require(cfg["spectra"] == 9 and cfg["peaks"] == 118, "unexpected C5 evidence shape")
    table = pl.read_parquet(ARCHIVE / "table.parquet")
    owner = np.load(ARCHIVE / "owner.npy")
    first = np.load(ARCHIVE / "first.npy")
    off = np.load(ARCHIVE / "off.npy")
    tok = np.load(ARCHIVE / "tok.npy", mmap_mode="r")
    require(
        off[0] == 0 and len(off) == len(table) + 1 and np.all(np.diff(off) > 0) and off[-1] == len(tok),
        "broken token CSR",
    )
    require(
        np.array_equal(first, np.r_[np.flatnonzero(table["is_true"]), len(table)]),
        "truth/archive rows disagree",
    )
    require(np.array_equal(table["mol"].to_numpy(), np.repeat(owner, np.diff(first))), "wrong archived owner")
    require(
        np.array_equal(table["contest"].to_numpy(), np.repeat(np.arange(len(owner)), np.diff(first))),
        "wrong contest",
    )
    truth = table.filter("is_true").select(
        pl.col("mol").cast(pl.UInt32), "contest", truth_key=pl.col("ik14").str.strip_prefix("t:")
    )
    roster = pl.read_parquet(OWNERS)
    chosen = pl.concat(
        [part.head(6000) for part in (roster.filter("e180"), roster.filter(~pl.col("e180")))]
    ).sort("mol")
    require(chosen.select("mol").equals(truth.select("mol")), "archive differs from original owner draw")
    mols = pl.read_parquet(PACK / "molecules.parquet").with_row_index("mol")
    chem = pl.read_parquet(CORPUS / "structures.parquet", columns=["mol_id", "smiles", "formula", "key"])
    packed = pl.read_parquet(PACK / "spectra.parquet", columns=["spec_id", "role", "mol"]).with_row_index(
        "pack_row"
    )
    # Packed spec_id is a *physical store row*. Corpus meta.spec_id is the raw library accession ID.
    spectra = (
        pl.read_parquet(CORPUS / "spectra_store/meta.parquet", columns=["mol_id", "lib", "spec_id"])
        .rename({"spec_id": "source_spec_id"})
        .with_row_index("spec_id")
    )
    require(np.array_equal(packed["mol"], np.load(PACK / "s_mol.npy", mmap_mode="r")), "s_mol mismatch")
    require(np.array_equal(packed["role"], np.load(PACK / "s_role.npy", mmap_mode="r")), "s_role mismatch")
    keys, scans, counters = masks(chem, spectra, packed, mols)
    owners = truth.join(chosen.select("mol", "mol_id", "key"), on="mol", validate="1:1")
    owners = owners.join(
        mols.select(
            "mol", pl.col("mol_id").alias("pack_mol_id"), pl.col("key").alias("pack_key"), "formula", "train"
        ),
        on="mol",
        validate="1:1",
    )
    owners = owners.join(
        chem.rename({"smiles": "truth_smiles", "key": "corpus_key", "formula": "corpus_formula"}),
        on="mol_id",
        validate="1:1",
    )
    require(
        len(owners) == meta["contests"]
        and owners.select(
            pl.all_horizontal(
                pl.col("train"),
                pl.col("mol_id") == pl.col("pack_mol_id"),
                pl.col("key") == pl.col("pack_key"),
                pl.col("key") == pl.col("truth_key"),
                pl.col("key") == pl.col("corpus_key"),
                pl.col("formula") == pl.col("corpus_formula"),
            ).all()
        ).item(),
        "owner provenance mismatch",
    )
    spelled = np.diff(np.load(PACK / "m_sp.npy", mmap_mode="r")) > 0
    require(spelled[owner].all(), "unspelled target in train draw")
    rows = (
        packed.filter((pl.col("role") & 1) == 1)
        .join(owners.select("mol", "mol_id"), on="mol", how="inner")
        .sort("mol", "pack_row")
        .group_by("mol", maintain_order=True)
        .head(cfg["spectra"])
        .with_columns(pl.col("spec_id").cast(pl.UInt32))
        .join(spectra, on="spec_id", how="left", validate="m:1")
    )
    require(
        rows.select((pl.col("mol_id") == pl.col("mol_id_right")).fill_null(False).all()).item(),
        "corpus scans disagree with target",
    )
    forbidden_libs = rows.filter(
        pl.col("lib").str.to_lowercase().str.contains("nist")
        & (pl.col("lib").str.to_lowercase() != "gnps-nist14-matches")
    )
    require(not len(forbidden_libs), "a prohibited source entered the packed rows")
    packed_bags = (
        rows.sort("mol", "pack_row")
        .group_by("mol", maintain_order=True)
        .agg(
            pl.col("pack_row").alias("pack_rows"),
            pl.col("spec_id").alias("spectra"),
            pl.col("lib").unique().sort().str.join("+").alias("lib"),
        )
    )
    cohort = owners.select("mol", "mol_id", "contest", "truth_key", "truth_smiles", "formula").join(
        packed_bags, on="mol", validate="1:1"
    )
    require(len(cohort) == len(owners), "missing writer evidence")
    by_key = cohort.join(keys, left_on="truth_key", right_on="metric_key", how="semi")
    by_scan = rows.join(scans, left_on="spec_id", right_on="spectrum_row", how="semi").select("mol").unique()
    clean = (
        cohort.join(by_key.select("mol"), on="mol", how="anti")
        .join(by_scan, on="mol", how="anti")
        .sort("contest")
    )
    result = with_bag_ids(clean)
    for name, frame in [("excluded_keys", keys), ("excluded_spectra", scans), ("bags", result)]:
        write_part(frame, out / f"{name}.parquet")
    inputs = [
        ckpt,
        OWNERS,
        CLEAN_Z,
        SPARSE,
        GNPS_WITHHELD,
        mirror_groups(),
        CORPUS / "structures.parquet",
        CORPUS / "spectra_store/meta.parquet",
        DATA / "eval_lists/v1/queries.parquet",
        *[
            PACK / s
            for s in [
                "queries.parquet",
                "molecules.parquet",
                "spectra.parquet",
                "s_role.npy",
                "s_mol.npy",
                "m_sp.npy",
                "vocab.json",
            ]
        ],
        *[
            SPLITS / s
            for s in [
                "train_excluded_mols.npy",
                "train_excluded_spectra.npy",
                "val_spectra.npy",
                "queries.parquet",
                "panel_policy_fresh.parquet",
                "panel_gnps_fresh.parquet",
            ]
        ],
        *[
            ARCHIVE / s
            for s in ["meta.json", "table.parquet", "off.npy", "tok.npy", "owner.npy", "first.npy"]
        ],
    ]
    hashes = {str(p): file_digest(p) for p in inputs}
    producer = f"c5:{hashes[str(ckpt)]['sha256']}/own:{hashes[str(ARCHIVE / 'table.parquet')]['sha256']}"
    return {
        "producer": producer,
        "provenance_note": "Positives are teacher-forced reads. Candidate ranks are native archived C5 canonical score order; their source rows do not retain draw multiplicity or raw draw order. C5 predates the clean-z holdout.",
        "original_builder": BUILDER,
        "step": meta["step"],
        "draws": meta["draws"],
        "temperature": 1,
        "max_views": cfg["spectra"],
        "peak_budget": cfg["peaks"],
        "sample_seed": 0,
        "file_inputs": hashes,
        **counters,
        "archived_bags": len(cohort),
        "protected_key_bags": len(by_key),
        "protected_scan_bags": len(by_scan),
        "removed_bags_any": len(cohort) - len(result),
        "bags": len(result),
        "spectra": result["spectra"].list.len().sum(),
        "peak_witness": peak_witness(rows.join(result.select("mol"), on="mol", how="semi")),
    }


def projection_keys(unique):
    """Physical spelling only. Original prior normalized keys address corpus row order, never erow or ik14."""
    tables = []
    for path, key in [
        (DATA / "eval_lists/v1/structures.parquet", "metric_key"),
        (CORPUS / "structures.parquet", "key"),
        (DATA / "library/structures.parquet", "key"),
    ]:
        tables.append(
            pl.scan_parquet(path)
            .select("smiles", pl.col(key).alias("key"))
            .join(unique.lazy(), on="smiles", how="semi")
            .drop_nulls("key")
            .unique()
            .collect()
        )
    existing = pl.concat(tables).unique()
    need = unique.join(existing, on="smiles", how="anti")
    corpus = DATA / "denovo/corpus/corpus.parquet"
    archive = DATA / "tmp/v13/execution_root_v4/arrays"
    manifest = json.loads((archive / "manifest.json").read_text())
    require(
        file_digest(corpus)["sha256"] == manifest["inputs"]["corpus.parquet"], "writer prior rows changed"
    )
    require(
        file_digest(archive / "keys.npy")["sha256"] == manifest["outputs"]["keys.npy"],
        "writer key array changed",
    )
    prior = (
        pl.scan_parquet(corpus)
        .select("smiles")
        .with_row_index("prior_row")
        .join(need.lazy(), on="smiles", how="semi")
        .collect(engine="streaming")
    )
    normalized = np.load(archive / "keys.npy", mmap_mode="r")[prior["prior_row"].to_numpy()].astype(str)
    prior = (
        prior.select("smiles").with_columns(key=pl.Series(normalized)).filter(pl.col("key") != "").unique()
    )
    return pl.concat([existing, prior]).unique()


def scored_drawings(rows):
    vocabulary = json.loads((PACK / "vocab.json").read_text())["tokens"]
    require(vocabulary[:3] == ["<pad>", "<bos>", "<eos>"], "unexpected token vocabulary")
    raw = np.load(ARCHIVE / "tok.npy", mmap_mode="r")
    offsets = np.load(ARCHIVE / "off.npy", mmap_mode="r")
    vocab = tuple(vocabulary).__getitem__
    scored = []
    for row in rows["archive_row"]:
        start, stop = offsets[row : row + 2]
        token = raw[start:stop]
        require(token[0] == 1 and token[-1] == 2, f"invalid token boundaries for {row}")
        scored.append("".join(map(vocab, token[1:-1].tolist())))
    return rows.with_columns(scored_smiles=pl.Series(scored))


def key_chunk(drawings, usage_dir):
    from casmi.chem import metric_key

    keys = [(metric_key(smiles),) for smiles in drawings]
    used = process()
    write_json(Path(usage_dir) / (str(used["pid"]) + ".json"), used)
    return keys


def resolve_keys(drawings, workers, out):
    from casmi.cache import cached_values
    from casmi.eval.candidates import LEGACY_KEY_CACHE as KEY_CACHE
    from casmi.usage import Workers

    with TemporaryDirectory(prefix=".workers-", dir=out) as tmp:
        keys = cached_values(
            KEY_CACHE, drawings, partial(key_chunk, usage_dir=tmp), {"key": pl.String}, workers, chunk=16
        )
        used = Workers()
        for path in Path(tmp).glob("*.json"):
            used.add(json.loads(path.read_text()))
        return keys, used.report()


def observations(out, workers, bag_info):
    bags = pl.read_parquet(
        out / ("selected_bags.parquet" if "pilot_per_stratum" in bag_info else "bags.parquet")
    )
    blocked = pl.read_parquet(out / "excluded_keys.parquet")
    table = pl.read_parquet(ARCHIVE / "table.parquet").with_row_index("archive_row")
    ranked = (
        table.join(
            bags.select("contest", "bag_id", "truth_key", "truth_smiles", "formula"),
            on="contest",
            how="inner",
        )
        .sort("archive_row")
        .with_columns((pl.col("archive_row") - pl.col("archive_row").min().over("contest")).alias("rank"))
    )
    drawn = ranked.filter(~pl.col("is_true"))
    require(drawn["ik14"].str.starts_with("s:").all(), "missing decoded SMILES")
    drawn = drawn.with_columns(smiles=pl.col("ik14").str.slice(2))
    drawn = scored_drawings(drawn)
    positive = scored_drawings(
        ranked.filter("is_true").with_columns(smiles=pl.col("truth_smiles"), metric_key=pl.col("truth_key"))
    )
    require(
        positive["scored_smiles"].equals(positive["smiles"]),
        "positive scored drawing differs from registered corpus drawing",
    )
    unique = pl.concat([drawn.select("smiles"), drawn.select(smiles="scored_smiles")]).unique().sort("smiles")
    existing = projection_keys(unique)
    need = unique.join(existing, on="smiles", how="anti")
    resolved, pool_usage = resolve_keys(need["smiles"].to_list(), workers, out)
    keys = pl.concat([existing, resolved]).unique().rename({"key": "metric_key"})
    require(
        len(keys) == len(unique) and keys["smiles"].n_unique() == len(keys), "candidate identity ambiguity"
    )
    changed = (
        drawn.filter(pl.col("scored_smiles") != pl.col("smiles"))
        .join(keys, on="smiles")
        .join(keys.rename({"smiles": "scored_smiles", "metric_key": "score_key"}), on="scored_smiles")
    )
    require(
        changed.select((pl.col("metric_key") == pl.col("score_key")).fill_null(False).all()).item(),
        "scored graph differs from emitted graph",
    )
    require(
        positive.select((pl.col("ik14") == pl.lit("t:") + pl.col("truth_key")).all()).item(),
        "positive provenance mismatch",
    )
    source_rows = pl.concat([positive, drawn.join(keys, on="smiles", validate="m:1")], how="diagonal").sort(
        "archive_row"
    )
    keep = source_rows.filter(
        ~pl.col("is_true")
        & pl.col("metric_key").is_not_null()
        & (pl.col("metric_key") != pl.col("truth_key"))
    ).join(blocked, on="metric_key", how="anti")
    # A candidate can have several drawings under one competition identity. The archive ranked by conditional
    # log likelihood, so use its first spelling. Positive rows are teacher-forced truth reads, never assumed draws.
    kept = keep.sort("archive_row").unique(["bag_id", "metric_key"], keep="first", maintain_order=True)
    neg = kept.join(positive.select("bag_id", truth_canon="canon"), on="bag_id", validate="m:1").select(
        "bag_id",
        "metric_key",
        "smiles",
        "rank",
        source=pl.lit("own_write"),
        producer=pl.lit(bag_info["producer"]),
        score_margin=pl.col("canon") - pl.col("truth_canon"),
        candidate_formula="formula",
        native_hypothesis_formula="formula",
    )
    columns = [
        "archive_row",
        "mol",
        "contest",
        "bag_id",
        "is_true",
        "metric_key",
        "smiles",
        "scored_smiles",
        "rank",
        "canon",
        "prior",
        pl.col("formula").alias("candidate_formula"),
        pl.col("formula").alias("native_hypothesis_formula"),
    ]
    active = pl.concat([positive.select(columns), kept.select(columns)]).sort("archive_row")
    write_part(active, out / "source_rows.parquet")
    write_part(neg, out / "observations.parquet")
    return {
        "source": "own",
        "source_rows": len(active),
        "historical_builder_git": BUILDER,
        "source_semantics": "Positives are teacher-forced reads, own negatives are native samples drawn with replacement after formula validation. Rank/score are from the archived canonical reread. Raw draw order and multiplicities were not saved.",
        "producer_script": file_digest(Path(__file__)),
        "metric_implementation": file_digest(Path(chem.__file__)),
        "identity_sources": {
            str(p): file_digest(p)
            for p in [
                DATA / "tmp/v13/execution_root_v4/arrays/manifest.json",
                DATA / "library/structures.parquet",
                CORPUS / "structures.parquet",
                DATA / "eval_lists/v1/structures.parquet",
            ]
        },
        "observations": len(neg),
        "bags_with_own_negatives": neg["bag_id"].n_unique(),
        "eligible_draw_rows": len(drawn),
        "distinct_drawings": len(unique),
        "registered_key_matches": len(existing),
        "key_workers": pool_usage,
        "alternate_scored_drawings": len(changed),
        "unresolved_rows": source_rows["metric_key"].null_count(),
        "truth_alias_rows": len(
            source_rows.filter(~pl.col("is_true") & (pl.col("metric_key") == pl.col("truth_key")))
        ),
        "protected_candidate_rows": len(
            drawn.join(keys, on="smiles").join(blocked, on="metric_key", how="semi")
        ),
        "duplicate_identity_rows": len(keep) - len(kept),
    }


def clean_registry(base):
    """Seal a successor without changing any published files of the parent roster."""
    out = base / "registry_v2"
    info = json.loads((base / "bag_binding.json").read_text())
    for n, digest in info["guards_and_bags"].items():
        require(file_digest(base / f"{n}.parquet") == digest, f"staged {n} changed")
    with locked(base / ".registry_v2.lock"):
        if out.exists():
            stored = json.loads((out / "bag_binding.json").read_text())
            require(
                stored["parent_ledger"] == file_digest(base / "bag_binding.json"), "registry parent changed"
            )
            return out, stored
        bags = pl.read_parquet(base / "bags.parquet")
        views = bags.select("mol", "truth_key", "spectra").explode("spectra", empty_as_null=False)
        group = np.load(mirror_groups(), mmap_mode="r")
        views = views.with_columns(mirror_group=pl.Series(group[views["spectra"].to_numpy()]))
        conflict = (
            views.group_by("mirror_group")
            .agg(pl.col("truth_key").n_unique().alias("keys"))
            .filter(pl.col("keys") > 1)
            .select("mirror_group")
        )
        pairs = views.join(conflict, on="mirror_group", how="semi").sort("mirror_group", "spectra")
        removed = pairs.select("mol").unique()
        allowed = bags.join(removed, on="mol", how="anti").sort("contest")
        # Quarantine every corpus copy of the conflicting acquisitions in future bag reads.
        n_corpus = pl.scan_parquet(CORPUS / "spectra_store/meta.parquet").select(pl.len()).collect().item()
        conflict_scans = np.flatnonzero(
            np.isin(group[:n_corpus], conflict["mirror_group"].to_numpy())
        ).astype(np.uint32)
        banned = (
            pl.concat(
                [
                    pl.read_parquet(base / "excluded_spectra.parquet"),
                    pl.DataFrame({"spectrum_row": conflict_scans}),
                ]
            )
            .unique()
            .sort("spectrum_row")
        )
        tmp = base / ".registry_v2.partial"
        tmp.mkdir(exist_ok=True)
        write_part(allowed, tmp / "bags.parquet")
        write_part(banned, tmp / "excluded_spectra.parquet")
        key_path = tmp / "excluded_keys.parquet"
        if not key_path.exists():
            key_path.hardlink_to(base / "excluded_keys.parquet")
        write_part(pairs, tmp / "conflicting_views.parquet")
        info |= {
            "parent_ledger": file_digest(base / "bag_binding.json"),
            "denial_rule": "complete native bags whose >=4-peak mirror group is assigned to different admitted TRAIN truth keys",
            "conflicting_training_bags": len(removed),
            "conflicting_view_groups": len(conflict),
            "conflicting_bag_rows": removed["mol"].sort().to_list(),
            "conflict_manifest": file_digest(tmp / "conflicting_views.parquet"),
            "bags": len(allowed),
            "spectra": allowed["spectra"].list.len().sum(),
            "removed_bags_any": info["archived_bags"] - len(allowed),
            "corpus_scans_after_copy_veto": len(banned),
            "guards_and_bags": {
                n: file_digest(tmp / f"{n}.parquet") for n in ("bags", "excluded_keys", "excluded_spectra")
            },
        }
        write_json(tmp / "bag_binding.json", info)
        tmp.rename(out)
    return out, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["bags", "registry", "observations", "all"])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    parser.add_argument(
        "--pilot",
        type=int,
        help="fixed balanced pilot bags per native e180/other stratum, all their retained drawings",
    )
    args = parser.parse_args()
    require(
        not args.pilot or args.stage == "observations" and args.pilot > 0, "--pilot applies to observations"
    )
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    with Scope(whole=True) as scope:
        if args.stage in ("bags", "all"):
            bag_info = bags(out)
            bag_info["guards_and_bags"] = {
                n: file_digest(out / f"{n}.parquet") for n in ("bags", "excluded_keys", "excluded_spectra")
            }
            write_json(out / "bag_binding.json", bag_info)
        else:
            bag_info = json.loads((out / "bag_binding.json").read_text())
            for name, digest in bag_info["guards_and_bags"].items():
                require(digest == file_digest(out / f"{name}.parquet"), f"staged {name} changed")
            for name in ("table.parquet", "off.npy", "tok.npy"):
                path = ARCHIVE / name
                require(
                    file_digest(path) == bag_info["file_inputs"][str(path)], f"source archive changed: {name}"
                )
        if args.stage in ("registry", "observations", "all"):
            parent, bag_info = clean_registry(out)
            if not args.pilot:
                out = parent
        if args.pilot:
            out = out / f"pilot_{args.pilot}"
            out.mkdir(exist_ok=True)
            for n in ("bags", "excluded_keys", "excluded_spectra"):
                path = out / f"{n}.parquet"
                if not path.exists():
                    path.hardlink_to(parent / path.name)
                require(file_digest(path) == file_digest(parent / path.name), "pilot exclusions differ")
            # Exactly the retrieval producer's score-independent complete-roster subset; the subsequent
            # training guard can remove bags but never refill the stratum with a different query.
            native = (
                pl.read_parquet(ARCHIVE / "table.parquet", columns=["mol", "e180", "is_true"])
                .filter("is_true")
                .select(pl.col("mol").cast(pl.UInt32), "e180")
            )
            native = (
                native.sort(pl.col("mol").cast(pl.Int64).hash(seed=447601), "mol")
                .group_by("e180")
                .head(args.pilot)
            )
            origin = pl.read_parquet(parent / "bags.parquet")
            selected = origin.join(native, on="mol", how="semi").sort("contest")
            write_part(selected, out / "selected_bags.parquet")
            bag_info = bag_info | {
                "eligible_all_bags": bag_info["bags"],
                "selected_bags": len(selected),
                "selected_bags_digest": file_digest(out / "selected_bags.parquet"),
                "pilot_per_stratum": args.pilot,
                "pilot_selection": "retrieval native mol hash seed 447601 within e180/other, before guard veto",
            }
        if args.stage in ("observations", "all"):
            observed = observations(out, args.workers, bag_info)
    result = {"stage": args.stage, "process": process(), "scope": scope.report()}
    if args.stage in ("observations", "all"):
        outputs = {
            n: file_digest(out / f"{n}.parquet")
            for n in ("bags", "excluded_keys", "excluded_spectra", "source_rows", "observations")
        }
        write_json(out / "binding.json", bag_info | observed | {"outputs": outputs, "usage": result})
        print(observed, flush=True)
    else:
        print({k: v for k, v in bag_info.items() if k != "file_inputs"}, flush=True)
    write_json(out / f"{args.stage}_usage.json", result)


if __name__ == "__main__":
    main()
