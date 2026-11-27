"""Compare the exact positive-fit chemistry around the 143 clean W1 NP pairs."""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit, prange
from scipy.stats import rankdata

from casmi import receipt, usage
from casmi.chem import MORGAN_BITS, morgan_cache
from casmi.forward.resident_data import sealed_stamp
from scripts.bench.incumbent_reference import _popcount, pack_morgan
from scripts.frag_physics.roster import V2, WIDE, Inputs, read
from scripts.fwd_gap.analyze import LEGACY, LL, contrast, wins
from scripts.fwd_gap.exposure import CHECKPOINT

CORPUS = Path("corpus/structures.parquet")
KEYS = Path("tmp/inverse_architecture_packed_v1/audit/corrected_corpus_metric_keys.parquet")
DONORS = Path("tmp/omni_np_v4_20261125/corpus/donor-members.parquet")
GUARD = Path("tmp/path_ion_full_20261126/audit.json")
FINAL_V31 = Path("tmp/forward_v31_20261126/peak-mono-report/report.json")
ROSTER = Path("tmp/frag_physics_20261126/roster.json")
CUTS = (.60, .70, .80)
LANES = ("v2", "v31", "v31_same_spelling", "v2_only_owner", "v31_only_owner",
         "v2_shared_owner", "v31_shared_owner")
READS = {
    "native": (LEGACY, LL),
    "same_gate": ("fwd_v2_v31gate_margin", "v31_replayed_margin"),
    "conditional": ("fwd_v2_common4_conditional_margin", "v31_common4_conditional_margin"),
    "common_kernel_free": ("common_v2_flat", "common_v31_flat"),
}


def signed_np(autopsy, inputs):
    report = read(inputs.bind(autopsy / "report.json"))
    return pl.scan_parquet(inputs.bind(autopsy / "pairs.parquet", report["outputs"]["pairs.parquet"])).filter(
        scope="W1_both_cleared", pool="np"
    ).collect().sort("bag_id")


def common_kernel(pairs, path, inputs):
    report = read(inputs.bind(path / "report.json"))
    identity = ("panel", "bag_id", "qid", "truth_ik14", "truth_row", "rival_ik14", "rival_row", "family_component")
    scores = pl.read_parquet(inputs.bind(path / "pairs.parquet", report["outputs"]["pairs.parquet"]),
                             columns=[*identity, *READS["common_kernel_free"]])
    merged = pairs.join(scores, on=identity, validate="1:1", maintain_order="left")
    if len(merged) != len(pairs) or len(scores) != len(pairs):
        raise ValueError("kernel-free replay and density pairs differ")
    return merged


def load_corpora(data, inputs):
    roster = read(inputs.bind(data / ROSTER))
    seal = read(inputs.bind(data / V2 / "receipt.json", roster["inputs"][str((data / V2 / "receipt.json").resolve())]))
    train = read(inputs.bind(data / V2 / "training/receipt.json", seal["source_hashes"][str(V2 / "training/receipt.json")]))
    if (train["selected_step"] != 5180
            or train["hashes"]["runs/forward/v2/best.pt"] != roster["fwd_exposure"]["checkpoint_sha256"]):
        raise ValueError("legacy replay and fixed-pair checkpoints disagree")
    mask_path = V2 / "training/exposure.npz"
    with np.load(inputs.bind(data / mask_path, seal["source_hashes"][str(mask_path)]), allow_pickle=False) as saved:
        old = saved["graph_used_by_step5180"] > 0
    corpus = pl.read_parquet(inputs.bind(data / CORPUS, seal["source_hashes"][str(CORPUS)]),
                             columns=["mol_id", "smiles", "key"])
    if len(old) != len(corpus) or old.sum() != 263236 or not np.array_equal(corpus["mol_id"], np.arange(len(old))):
        raise ValueError("legacy fit mask fails physical corpus alignment")

    checkpoint = read(inputs.bind(data / FINAL_V31))
    guard = read(inputs.bind(data / GUARD, checkpoint["fit"]["guard"]))
    if (checkpoint["fit"]["checkpoint"]["sha256"] != CHECKPOINT
            or sum(checkpoint["fit"]["epoch_draws"]) != 9 * 1601698
            or any(guard["overlap"].values()) or any(guard["fit_binding"]["overlap"].values())):
        raise ValueError("guarded fit checkpoint or strict embargo changed")
    inputs.bind(data / CORPUS, guard["inputs"][f"data/{CORPUS}"])
    corrected = pl.read_parquet(inputs.bind(data / KEYS, guard["inputs"][f"data/{KEYS}"]),
                                columns=["mol_id", "metric_key"])
    epoch = Path(guard["epoch"]["path"])
    manifest = read(inputs.bind(epoch / "manifest.json", guard["epoch"]["manifest"]))
    if manifest["source"]["corpus"] != guard["fit_binding"]:
        raise ValueError("guarded epoch materialized a different positive corpus")
    instances = np.load(inputs.bind(epoch / "roster.npy", guard["epoch"]["roster"]),
                        mmap_mode="r", allow_pickle=False)
    scan_path = Path("corpus/spectra_store/meta.parquet")
    scan_owner = pl.read_parquet(inputs.bind(data / scan_path, guard["inputs"][f"data/{scan_path}"]),
                                 columns=["mol_id"])["mol_id"].to_numpy()
    instance_schema = {"row": pl.Int64, "mol_id": pl.UInt32}
    instances = pl.DataFrame({"row": instances[:, 0], "mol_id": scan_owner[instances[:, 1]]},
                             schema=instance_schema).unique()
    donors = (pl.read_parquet(inputs.bind(data / DONORS, guard["inputs"][f"data/{DONORS}"]),
                              columns=["mol_id", "row"]).cast(instance_schema))
    if (len(instances) != 240400 or instances["mol_id"].n_unique() != len(instances)
            or instances["row"].n_unique() != len(instances)
            or instances.join(donors, on=["mol_id", "row"], how="anti").height):
        raise ValueError("guarded epoch drawing-owner crosswalk changed")
    kgroups = data / "e2s/kgroups"
    pack = kgroups / "packed/packed.json"
    packed = read(inputs.bind(pack))
    layout = guard["fit_binding"]["layout"]
    if (packed["molecules"] != layout["base_records"] or str(pack.parent.resolve()) != layout["pack"]
            or sealed_stamp(pack) != layout["packed_files"]["packed.json"]):
        raise ValueError("kgroups drawings belong to different packed graph rows")
    inputs.bind(kgroups / "smiles.json")
    spelled = (pl.scan_parquet(inputs.bind(kgroups / "smiles.parquet"))
               .filter(pl.col("row").is_in(instances["row"].implode())).collect())
    inventory = (corpus.with_columns(old=pl.Series(old)).join(instances, on="mol_id", how="left", validate="1:1")
                 .join(spelled.rename({"smiles": "draw"}), on="row", how="left", validate="m:1")
                 .join(corrected, on="mol_id", how="left", validate="1:1").sort("mol_id"))
    if inventory.filter(pl.col("row").is_not_null() & pl.col("draw").is_null()).height:
        raise ValueError("missing exact guarded drawing spelling")
    return inventory.with_columns(new=pl.col("row").is_not_null()), roster


def held_draws(data, pairs, roster, inputs):
    if (len(pairs) != 143 or not pairs["both_endpoint_clean"].all() or not pairs["fwd_pair_clean"].all()
            or pairs["bag_id"].n_unique() != len(pairs)):
        raise ValueError("expected the 143 distinct clean W1 NP bags")
    stage = data / WIDE / "w1-input"
    manifest_path = stage / "input.json"
    manifest = read(inputs.bind(manifest_path, roster["inputs"][str(manifest_path.resolve())]))

    def opened(name):
        entry = manifest["tables"][name]
        return pl.scan_parquet(inputs.bind(stage / entry["path"], entry["digest"]))

    canonical = ["bag_id", "qid", "row", "ik14", "key"]
    endpoints = pl.concat([
        pairs.select("bag_id", "qid", row=f"{role}_row", ik14=f"{role}_ik14", key=f"{role}_key",
                     other_key=f"{other}_key", role=pl.lit(role))
        for role, other in (("truth", "rival"), ("rival", "truth"))
    ])
    native = opened("candidates").select(*canonical).join(
        endpoints.select(canonical).lazy(), on=canonical, how="semi",
    ).collect()
    if not native.sort(canonical).equals(endpoints.select(canonical).sort(canonical)):
        raise ValueError("NP needle does not identify an exact held drawing")
    names = (opened("drawings").filter(pl.col("row").is_in(endpoints["row"].implode())).collect())
    frame = endpoints.join(names, on="row", validate="m:1", maintain_order="left")
    if len(frame) != len(endpoints) or frame["smiles"].null_count():
        raise ValueError("missing exact held NP drawing")
    return frame


def cached_bits(smiles, cache):
    found = cache.found(smiles).unique("smiles")
    ordered = smiles.to_frame("smiles").join(found, on="smiles", validate="m:1", how="left", maintain_order="left")
    if ordered["row"].null_count():
        raise ValueError(f"registered fingerprint cache lacks {ordered['row'].null_count()} exact drawings")
    idx, _, offsets = cache.arrays()
    return pack_morgan(idx, offsets, ordered["row"].to_numpy())


def gather_bits(data, inventory, held, inputs):
    """Read both archived spelling conventions without generating descriptors."""
    base = data / "e2s/isomers"
    info = read(inputs.bind(base / "meta.json"))
    anchors = base / "anchors"
    anchor = read(inputs.bind(anchors / "manifest.json"))
    if info["build"] != anchor["build"] or info["fingerprint"] != "morgan2-2048 bits":
        raise ValueError("unexpected registered corpus fingerprint convention")
    inputs.bind(data / CORPUS, anchor["corpus"])
    files = {name: path for name, path in (
        ("anchor_fp", anchors / "fp.npy"), ("anchor_own", anchors / "own.npy"), ("database_fp", base / "fp.npy"),
        ("database_smiles_off", base / "smiles_off.npy"), ("database_smiles_heap", base / "smiles_heap.npy"),
    )}
    identities = {name: sealed_stamp(path) for name, path in files.items()}
    anchor_fp, own, database_fp, off, heap = (np.load(p, mmap_mode="r", allow_pickle=False) for p in files.values())
    # Sorted probes still visit a small fraction of these multi-GiB assets.
    # Only fault the pages holding the selected catalogue rows.
    for sparse in (database_fp, off, heap):
        sparse._mmap.madvise(mmap.MADV_RANDOM)
    cache = morgan_cache()

    selected = inventory.filter(pl.col("old") | pl.col("new"))
    owner = selected["mol_id"].to_numpy()
    old, new = selected["old"].to_numpy(), selected["new"].to_numpy()
    if (anchor_fp.shape != (len(inventory), MORGAN_BITS // 64) or own.shape != (len(inventory),)
            or anchor_fp.dtype != np.uint64 or database_fp.dtype != np.uint64):
        raise ValueError("archived Morgan physical axes changed")
    base_fp = np.asarray(anchor_fp[owner])
    empty = ~base_fp.any(axis=1)
    base_fp[empty] = cached_bits(selected["smiles"].filter(pl.Series(empty)), cache)
    ids = np.flatnonzero(new)
    changed = ids[selected["draw"][ids].to_numpy() != selected["smiles"][ids].to_numpy()]
    # The kgroups build uses an owner's registered catalogue draw whenever
    # available. Check its exact recorded string before reusing that DB row.
    own_changed = own[owner[changed]]
    has_db = own_changed >= 0
    if (own_changed[has_db] >= len(database_fp)).any():
        raise ValueError("guarded draw points outside the Morgan catalogue")
    db_positions = np.flatnonzero(has_db)
    db_positions = db_positions[np.argsort(own_changed[db_positions])]
    db_ids = own_changed[db_positions]
    db_strings = [heap[off[i]:off[i + 1]].tobytes().decode() for i in db_ids]
    exact_db = np.zeros(len(changed), dtype=bool)
    exact_db[db_positions] = np.asarray(db_strings, dtype=object) == selected["draw"][changed[db_positions]].to_numpy()
    projected = np.empty((len(changed), MORGAN_BITS // 64), dtype=np.uint64)
    db_positions = db_positions[exact_db[db_positions]]
    projected[db_positions] = database_fp[own_changed[db_positions]]
    if not exact_db.all():
        projected[~exact_db] = cached_bits(selected["draw"][changed[~exact_db]], cache)
    flip = (projected != base_fp[changed]).any(axis=1)
    variants = changed[flip]
    extra_fp = projected[flip]
    same_fp = new.copy()
    same_fp[variants] = False
    base_lanes = np.column_stack((old, same_fp, new, old & ~new, same_fp & ~old, old & new, same_fp & old))
    extra_lanes = np.column_stack((np.zeros(len(variants), bool), np.ones(len(variants), bool),
                                   np.zeros(len(variants), bool), np.zeros(len(variants), bool),
                                   ~old[variants], np.zeros(len(variants), bool), old[variants]))
    ref = np.concatenate((base_fp, extra_fp))
    positions = np.concatenate((np.arange(len(owner)), variants))
    query = cached_bits(held["smiles"], cache)
    if not query.any(axis=1).all() or not ref.any(axis=1).all():
        raise ValueError("a selected model drawing has an empty Morgan representation")
    if any(identities[name] != sealed_stamp(path) for name, path in files.items()):
        raise ValueError("a registered fingerprint asset changed during the gather")
    source = {
        "files": identities, "morgan_cache": str(cache.root), "morgan_generation": cache.generation(),
        "needle_sha256": hashlib.sha256(memoryview(query)).hexdigest(),
        "positive_fp_sha256": hashlib.sha256(memoryview(ref)).hexdigest(),
        "union_owners": len(owner), "shared_owners": int((old & new).sum()), "v2_only_owners": int((old & ~new).sum()),
        "v31_only_owners": int((new & ~old).sum()), "guarded_spellings_changed": len(changed),
        "guarded_fingerprints_changed": len(variants), "guarded_spellings_exact_catalogue_rows": int(exact_db.sum()),
        "empty_anchor_fps_recovered_from_cache": int(empty.sum()),
    }
    return query, ref, selected[positions], np.vstack((base_lanes, extra_lanes)), source


def keys(labels, needles):
    """Use the same codebook for historical and corrected keys on both sides."""
    all_keys = {k for series in (labels["key"], labels["metric_key"], needles["key"], needles["other_key"])
                for k in series.unique().drop_nulls()}
    code = {k: i + 1 for i, k in enumerate(sorted(all_keys))}
    return tuple(np.asarray([code.get(k, 0) for k in series], dtype=np.int32)
                 for series in (labels["key"], labels["metric_key"], needles["key"], needles["other_key"]))


@njit(cache=True, parallel=True)
def neighbours(query, reference, qbits, rbits, owner, lanes, legacy, corrected, key, other, cuts):
    shape = len(query), lanes.shape[1]
    best = np.zeros(shape, np.float64)
    nearest = np.full(shape, -1, np.int64)
    counts = np.zeros((len(query), lanes.shape[1], len(cuts)), np.int64)
    excluded = np.zeros(shape, np.int64)
    for i in prange(len(query)):
        for j in range(len(reference)):
            if legacy[j] == key[i] or corrected[j] == key[i] or legacy[j] == other[i] or corrected[j] == other[i]:
                for lane in range(lanes.shape[1]):
                    excluded[i, lane] += lanes[j, lane]
                continue
            overlap = 0
            for word in range(query.shape[1]):
                overlap += _popcount(query[i, word] & reference[j, word])
            sim = overlap / (qbits[i] + rbits[j] - overlap)
            for lane in range(lanes.shape[1]):
                if not lanes[j, lane]:
                    continue
                previous = best[i, lane]
                if sim > previous or (sim == previous and nearest[i, lane] > owner[j]):
                    best[i, lane] = sim
                    nearest[i, lane] = owner[j]
                for k in range(len(cuts)):
                    counts[i, lane, k] += sim >= cuts[k]
    return best, nearest, counts, excluded


def attach_density(pairs, held, ref_labels, query, ref, flags):
    def pop(fp):
        return np.bitwise_count(fp).sum(axis=1, dtype=np.int32)

    best, nearest, counts, excluded = neighbours(
        query, ref, pop(query), pop(ref), ref_labels["mol_id"].to_numpy(), flags, *keys(ref_labels, held), np.array(CUTS),
    )
    values = {}
    for idx, lane in enumerate(LANES):
        values[f"{lane}_nearest"] = best[:, idx]
        values[f"{lane}_nearest_owner"] = nearest[:, idx]
        values[f"{lane}_exact_key_veto"] = excluded[:, idx]
        for j, t in enumerate(CUTS):
            values[f"{lane}_n{round(100 * t)}"] = counts[:, idx, j]
    by_role = held.select("bag_id", "role").with_columns(**values)
    for role in ("truth", "rival"):
        selected = by_role.filter(role=role).drop("role")
        pairs = pairs.join(selected.rename({k: f"{role}_{k}" for k in values}), on="bag_id", validate="1:1")
    for role in ("truth", "rival"):
        for label in ("nearest", "n60", "n70", "n80"):
            a, b = (pl.col(f"{role}_{lane}_{label}") for lane in ("v2", "v31"))
            delta = a - b if label == "nearest" else a.log1p() - b.log1p()
            pairs = pairs.with_columns(delta.alias(f"{role}_{label}_adv"))
    return pairs.with_columns([
        (pl.col(f"truth_{label}_adv") - pl.col(f"rival_{label}_adv")).alias(f"pair_{label}_adv")
        for label in ("nearest", "n60", "n70", "n80")
    ])


def correlation(x, y):
    a, b = rankdata(x), rankdata(y)
    a, b = a - a.mean(), b - b.mean()
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / norm) if norm > 0 else np.nan


def associated(frame, descriptor, cols):
    selected = frame.filter(pl.col(cols[0]).is_finite() & pl.col(cols[1]).is_finite())
    x = selected[descriptor].to_numpy()
    y = wins(selected[cols[0]].to_numpy()) - wins(selected[cols[1]].to_numpy())
    if not len(x):
        return {}
    groups = [g["_i"].to_numpy() for g in selected.with_row_index("_i").partition_by("family_component")]
    draws = np.random.default_rng(0).integers(len(groups), size=(2000, len(groups)), dtype=np.int32)
    rhos = np.empty(len(draws))
    for j, draw in enumerate(draws):
        sample = np.concatenate([groups[i] for i in draw])
        rhos[j] = correlation(x[sample], y[sample])
    rho = correlation(x, y)
    cut = np.isfinite(rhos)
    return {"n": len(x), "families": len(groups), "rho": rho if np.isfinite(rho) else None,
            "rho95": np.quantile(rhos[cut], (.025, .975)).tolist() if cut.any() else None}


def describe(pairs):
    neighbours = {}
    for role in ("truth", "rival"):
        neighbours[role] = {}
        for lane in LANES:
            cols = {c: pairs[f"{role}_{lane}_{c}"].to_numpy() for c in ("nearest", "n60", "n70", "n80", "exact_key_veto")}
            neighbours[role][lane] = {
                k: {"mean": float(v.mean()), "p25_p50_p75": np.quantile(v, (.25, .5, .75)).tolist()}
                for k, v in cols.items()
            }
    relationships = {}
    for label in ("nearest", "n70"):
        for role in ("truth", "rival", "pair"):
            name = f"{role}_{label}_adv"
            v = pl.col(name)
            relationships[name] = {
                "cuts": {tag: {arm: contrast(pairs.filter(cond), *cols) for arm, cols in READS.items()}
                         for tag, cond in (("v2_advantage", v > 1e-12), ("equal", v.abs() <= 1e-12),
                                           ("v31_advantage", v < -1e-12))},
                "association": {arm: associated(pairs, name, cols) for arm, cols in READS.items()},
            }
    return {"neighbour_density": neighbours, "relationships": relationships}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--autopsy", type=Path, default=Path("data/tmp/codex_fwd_gap_20261126/autopsy"))
    cli.add_argument("--kernel", type=Path, default=Path("data/tmp/codex_fwd_gap_20261126/np-kernel-exact"))
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    inputs = Inputs()
    with usage.Scope() as scope:
        pairs = common_kernel(signed_np(args.autopsy, inputs), args.kernel, inputs)
        inventory, roster = load_corpora(args.data, inputs)
        endpoints = held_draws(args.data, pairs, roster, inputs)
        qfp, rfp, labels, flags, source = gather_bits(args.data, inventory, endpoints, inputs)
        pairs = attach_density(pairs, endpoints, labels, qfp, rfp, flags)
        metrics = describe(pairs)
        args.out.mkdir(exist_ok=False, parents=True)
        pairs.write_parquet(args.out / "pairs.parquet")
    report = {"pairs": len(pairs), "metrics": metrics, "fingerprint": source, "inputs": inputs.digests,
              "usage": scope.report(), "outputs": {"pairs.parquet": receipt.file_digest(args.out / "pairs.parquet")}}
    receipt.write(args.out / "report.json", report)
    print(json.dumps({"pairs": len(pairs), "source": source, "usage": report["usage"]}), flush=True)


if __name__ == "__main__":
    main()
