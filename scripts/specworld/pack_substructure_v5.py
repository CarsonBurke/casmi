"""Compile signed same-formula rivals and fast within-batch spectrum swaps."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
from numba import njit

from casmi import receipt
from casmi.chem import MORGAN_BITS, morgan_cache, pack_morgan
from casmi.fingerprint_bits import _popcount
from casmi.inverse.fingerprint import fp_cache
from casmi.specworld.data import check_unsealed
from scripts.neuralms.fitdata import SEED, V4_CORPUS, open_signed_fit
from scripts.specworld.analog_stage1 import FitAnalogs
from scripts.specworld.evaluate_stage1 import FormulaCatalogue
from scripts.specworld.pack_substructure_v2 import role_rows
from scripts.specworld.substructure_families import EXTRA_BITS, ExtraCatalogue, pack_presence

K = 17
BATCH = 192
FILES = ("rival", "fp_off", "fp_idx", "visit", "swap")


def rival_roles(members, rivals, bag_size=K):
    """Mine hard same-group lists and fill from distinct signed measured owners of the exact formula."""
    owner = members["mol_id"].to_numpy()
    key = members["key"].to_list()
    formula = members["formula"].to_list()
    groups = members["group"].to_numpy()
    by_formula = {}
    for i, f in enumerate(formula):
        by_formula.setdefault(f, []).append(i)
    by_group, near, by_formula_rivals = {}, {}, {}
    wider = bag_size > K
    for group, f, row, k, n in rivals.select("group", "formula", "row", "key", "near").iter_rows():
        by_group.setdefault((group, f), []).append((k, row))
        if n >= 0:
            near.setdefault((group, f, n), []).append((k, row))
        if wider:
            by_formula_rivals.setdefault(f, {}).setdefault(k, row)
    ranked = np.full((len(owner), bag_size), -1, np.int64)
    ranked[:, 0] = np.arange(len(owner))
    pos = np.empty(len(owner), np.int64)
    for v in by_formula.values():
        pos[v] = np.arange(len(v))
    for i in range(len(owner)):
        f, group = formula[i], int(groups[i])
        f_members = by_formula[f]
        # Measured representatives supplement structurally hard mined draws in every group.
        seen = {key[i]}
        fill = 1
        measured = len(f_members) if wider else min(len(f_members), K)
        for j in range(1, measured):
            m = f_members[(pos[i] + j) % len(f_members)]
            if key[m] not in seen:
                seen.add(key[m])
                ranked[i, fill] = m
                fill += 1
                if fill == 9:
                    break
        for pool in (near.get((group, f, owner[i]), ()), by_group.get((group, f), ())):
            for k, row in pool:
                if fill == bag_size:
                    break
                if k not in seen:
                    seen.add(k)
                    ranked[i, fill] = len(owner) + row
                    fill += 1
        for j in range(1, measured):
            if fill == bag_size:
                break
            m = f_members[(pos[i] + j) % len(f_members)]
            if key[m] not in seen:
                seen.add(key[m])
                ranked[i, fill] = m
                fill += 1
        if wider and fill < bag_size:
            for k, row in by_formula_rivals.get(f, {}).items():
                if k in seen:
                    continue
                ranked[i, fill] = len(owner) + row
                fill += 1
                if fill == bag_size:
                    break
    return ranked


def cached_rows(smiles, morgan, inverse):
    df = smiles.to_frame("smiles")
    a = df.join(morgan.found(smiles), on="smiles", how="left", maintain_order="left", validate="m:1")["row"]
    b = df.join(inverse.found(smiles), on="smiles", how="left", maintain_order="left", validate="m:1")["row"]
    return a.fill_null(-1).to_numpy(), b.fill_null(-1).to_numpy()


def mined_drawings(packed_rows, proof):
    base_path = Path("data/e2s/kgroups/smiles.parquet")
    pool_path = Path("data/e2s/kmine2/pool.parquet")
    for path in (base_path, pool_path):
        expected = proof["inputs"].get(str(path))
        if expected is None or receipt.file_digest(path) != expected:
            raise ValueError(f"missing signed packed-drawing source: {path}")
    rows = pl.DataFrame({"row": packed_rows})
    base = (pl.scan_parquet(base_path).select("row", "smiles").join(rows.lazy(), on="row", how="semi")
            .collect(engine="streaming"))
    pool = (pl.scan_parquet(pool_path).select("row", "smiles", "prow").filter(pl.col("prow") >= 0)
            .join(rows.lazy(), on="row", how="semi").unique().collect(engine="streaming"))
    drawing = pool.group_by("row").agg(
        pool_smiles=pl.col("smiles").first(), n_smiles=pl.col("smiles").n_unique(),
        prow=pl.col("prow").first(), n_prow=pl.col("prow").n_unique(),
    )
    return (rows.join(base, on="row", how="left", maintain_order="left", validate="1:1")
            .join(drawing, on="row", how="left", maintain_order="left", validate="1:1")
            .with_columns(spelling=pl.coalesce("smiles", pl.when(pl.col("n_smiles") == 1).then("pool_smiles"))))


def mined_locations(packed_rows, proof, store, *, drawings=None):
    chosen = mined_drawings(packed_rows, proof) if drawings is None else drawings
    if not np.array_equal(chosen["row"].to_numpy(), packed_rows):
        raise ValueError("signed drawings do not address the expected mined rows")
    m, inv = morgan_cache(), fp_cache()
    ms, es = cached_rows(chosen["spelling"].fill_null(""), m, inv)
    _, _, moff = m.arrays()
    _, _, eoff = inv.arrays()
    exact = ((ms >= 0) & (es >= 0) & (moff[ms.clip(min=0) + 1] > moff[ms.clip(min=0)])
             & (eoff[es.clip(min=0) + 1] > eoff[es.clip(min=0)]))
    direct = chosen.with_columns(pl.Series("_missing", ~exact)).with_row_index("_at").filter(
        pl.col("_missing") & (pl.col("n_prow") == 1) & (pl.col("spelling") == pl.col("pool_smiles"))
    )
    physical = direct["prow"].to_numpy()
    if len(physical) and (physical.min() < 0 or physical.max() >= len(store)):
        raise ValueError("mined mapping addresses another catalogue")
    ok = np.asarray(store.smiles(physical)) == np.asarray(direct["spelling"].to_list()) if len(physical) else np.zeros(0, bool)
    mapped = direct["_at"].to_numpy()[ok]
    physical = physical[ok]
    catalogue_rows = np.full(len(exact), -1, np.int64)
    catalogue_rows[mapped] = physical
    return np.where(exact, ms, -1), es, catalogue_rows


def pack_mined(ms, es, catalogue_rows, store):
    mid, _, moff = morgan_cache().arrays()
    ei, _, eoff = fp_cache().arrays()
    packed = np.empty((len(ms), (MORGAN_BITS + EXTRA_BITS) // 8), np.uint8)
    exact = np.flatnonzero(ms >= 0)
    # Each mmap is much larger than the job's page cache. Gather by its
    # own physical order, then scatter to the original signed row order.
    for columns, cache_rows, indices, offsets, pack in (
        (slice(None, MORGAN_BITS // 8), ms, mid, moff, pack_morgan),
        (slice(MORGAN_BITS // 8, None), es, ei, eoff, pack_presence),
    ):
        order = exact[np.argsort(cache_rows[exact], kind="stable")]
        for start in range(0, len(order), 8192):
            keep = order[start:start + 8192]
            packed[keep, columns] = pack(indices, offsets, cache_rows[keep]).view(np.uint8)
    mapped = np.flatnonzero(catalogue_rows >= 0)
    if len(mapped):
        staged = ExtraCatalogue(store)
        physical = catalogue_rows[mapped]
        by_physical = np.argsort(physical, kind="stable")
        packed[mapped[by_physical], :MORGAN_BITS // 8] = store.fp[physical[by_physical]].view(np.uint8)
        db = store.db_row[physical]
        which = np.searchsorted(staged.ends, db, side="right")
        for shard in np.unique(which):
            at = np.flatnonzero(which == shard)
            at = at[np.argsort(db[at], kind="stable")]
            cols = staged.columns(shard)
            base = staged.ends[shard - 1] if shard else 0
            ids = mapped[at]
            packed[ids, MORGAN_BITS // 8:] = pack_presence(cols["idx"], cols["off"], db[at].astype(np.int64) - base)
    return packed


@njit(cache=True, nogil=True)
def write_indices(packed, offsets, destination):
    for i, row in enumerate(packed):
        j = offsets[i]
        for k, word in enumerate(row):
            while word:
                n = _popcount((word - np.uint64(1)) & ~word)
                destination[j] = (64 * k + n) ^ np.uint64(7)
                word &= word - np.uint64(1)
                j += 1


def write_csr(positive, extra, mined, out):
    widths = [np.bitwise_count(x).sum(1, dtype=np.int32) for x in (positive, extra, mined)]
    offsets = np.r_[0, np.cumsum(np.r_[widths[0] + widths[1], widths[2]], dtype=np.int64)]
    indices = np.lib.format.open_memmap(out / "fp_idx.npy", mode="w+", dtype=np.int16, shape=(int(offsets[-1]),))
    n = len(positive)
    for i in range(0, n, 8192):
        tail = min(i + 8192, n)
        words = np.concatenate((positive[i:tail], extra[i:tail]), axis=-1).view(np.uint64)
        write_indices(words, offsets[i:tail], indices)
    write_indices(mined.view(np.uint64), offsets[n:-1], indices)
    indices.flush()
    np.save(out / "fp_off.npy", offsets, allow_pickle=False)
    return int(np.diff(offsets).max())


@njit(cache=True, nogil=True)
def safe_pair(a, b, key, formula, roots, donor_roots, donor_keys):
    if key[a] == key[b] or formula[a] == formula[b]:
        return False
    for j in range(donor_keys.shape[1]):
        if donor_keys[a, j] == key[b] or donor_keys[b, j] == key[a]:
            return False
    for i in range(roots.shape[1]):
        x, y = roots[a, i], roots[b, i]
        for j in range(roots.shape[1]):
            if x >= 0 and x == roots[b, j]:
                return False
        for j in range(donor_roots.shape[1]):
            if (x >= 0 and x == donor_roots[b, j]) or (y >= 0 and y == donor_roots[a, j]):
                return False
    return True


@njit(cache=True, nogil=True)
def match_pairs(order, strata, key, formula, roots, donor_roots, donor_keys):
    matched = np.full(len(order), -1, np.int32)
    for i in range(len(order)):
        a = order[i]
        if matched[a] >= 0:
            continue
        for j in range(i + 1, min(len(order), i + 65)):
            b = order[j]
            if strata[b] != strata[a]:
                break
            if matched[b] < 0 and safe_pair(a, b, key, formula, roots, donor_roots, donor_keys):
                matched[a], matched[b] = b, a
                break
    return matched


def pack_array(pack, name, meta=None):
    path = pack / f"{name}.npy"
    if meta is not None and receipt.file_digest(path) != meta["files"][name]:
        raise ValueError(f"resident acquisition role changed: {name}")
    return np.load(path, mmap_mode="r", allow_pickle=False)


def acquisition_data(fit, meta, scan_ids):
    """Rebind the original guarded donor nominations to the shared physical peak ordinals."""
    members = fit.members
    owners, rows, keys = (members[k].to_numpy() for k in ("mol_id", "row", "key"))
    counts = members["spectra"].list.len().to_numpy().astype(np.int64)
    starts = np.r_[0, counts.cumsum()[:-1]]
    scans = members["spectra"].explode(empty_as_null=False).to_numpy()
    if not np.array_equal(scan_ids[1:], np.sort(scans)):
        raise ValueError("resident scan ordinals differ from signed acquisition inventory")
    local = np.zeros(len(fit.raw), np.int32)
    local[scan_ids[1:]] = np.arange(1, len(scan_ids), dtype=np.int32)
    scan_member = np.full(len(fit.raw), -1, np.int32)
    positions = np.arange(len(owners), dtype=np.int32)
    scan_member[scans] = np.repeat(positions, counts)
    data = SimpleNamespace(raw=fit.raw, binding=fit.binding, vocab=meta["vocab"], owners=owners,
                           rows=rows, keys=keys, scan_counts=counts, scan_starts=starts,
                           scans=scans, scan_member=scan_member)
    data.analogs = FitAnalogs(data)
    if data.analogs.binding != meta["binding"]["analogs"]:
        raise ValueError("fresh analog roles differ from the resident guarded sources")
    return data, local


def extend_acquisition_roles(fit, pack, meta, passes):
    """Append newly visited owner scans without repacking the resident peak bank."""
    current = meta["passes"]
    if passes <= current:
        raise ValueError(f"extended plan must exceed the resident {current} passes")
    views, donors = (pack_array(pack, name, meta) for name in ("views", "donors"))
    data, local = acquisition_data(fit, meta, pack_array(pack, "scan_ids", meta))
    counts, starts, scans = data.scan_counts, data.scan_starts, data.scans
    positions = np.arange(len(data.owners), dtype=np.int32)
    offsets = np.random.default_rng(SEED).integers(counts)
    last_primary = scans[starts + (offsets + current - 1) % counts]
    if not np.array_equal(local[last_primary], views[-1, :, 0]):
        raise ValueError("resident primary visits differ from the signed owner cycle")
    data.analogs.rng = np.random.default_rng(SEED + 21 + current)
    new = [role_rows(data, positions, scans[starts + (offsets + epoch) % counts], local, dropout=True)
           for epoch in range(current, passes)]
    extra_views, extra_donors = zip(*new, strict=True)
    return np.concatenate((views, np.stack(extra_views))), np.concatenate((donors, np.stack(extra_donors)))


def visit_plans(fit, pack, meta, acquisition=None):
    def read(key):
        return pack_array(pack, key, meta if acquisition is not None else None)
    scan = read("scan_ids")
    owner = read("owner")
    origins, analog = acquisition if acquisition is not None else (read("views"), read("donors"))
    receipt_path = V4_CORPUS / "copy-components.npz"
    expected = meta["binding"]["analogs"]["v4_copy_groups"]
    if receipt.file_digest(receipt_path) != expected:
        raise ValueError("signed copy closure differs from resident acquisition plan")
    roots = np.full(len(fit.raw), -1, np.int64)
    with np.load(receipt_path, allow_pickle=False) as proof:
        roots[proof["scan"]] = proof["root"]
    bank_roots = np.r_[-1, roots[scan[1:]]]
    key = np.unique(fit.members["key"].to_numpy(), return_inverse=True)[1]
    formula = np.unique(fit.members["formula"].to_numpy(), return_inverse=True)[1]
    donor_key = np.r_[-1, key[owner[1:]]]
    n = len(key)
    rng = np.random.default_rng(SEED + 5)
    visits, swaps, audit = [], [], []
    width = math.ceil(n / BATCH) * BATCH
    ar = np.arange(n)
    for epoch, (views, donors) in enumerate(zip(origins, analog, strict=True)):
        phys = scan[views[:, 0]]
        pmz = fit.raw.precursor_mz[phys]
        strata = fit.raw.adduct_id[phys].astype(np.int64) * 256 + fit.raw.domain_id[phys]
        order = np.lexsort((pmz, strata))
        partner = match_pairs(order, strata, key, formula, bank_roots[views], bank_roots[donors], donor_key[donors])
        first = np.flatnonzero(partner > ar)
        singles = np.flatnonzero(partner < 0).reshape(-1, 2)
        blocks = np.vstack((np.column_stack((first, partner[first])), singles))
        shuffle = rng.permutation(len(blocks))
        ordered = blocks[shuffle].ravel()
        if len(np.unique(ordered)) != n or (partner[partner[first]] != first).any():
            raise ValueError("signed adjacent pairing does not visit each owner exactly once")
        tape = np.full(width, -1, np.int32)
        tape[:n] = ordered + epoch * n
        allowed = np.zeros(width, bool)
        allowed[:n] = partner[ordered] >= 0
        local = np.tile(np.arange(BATCH, dtype=np.int16) ^ 1, width // BATCH)
        visits.append(tape.reshape(-1, BATCH))
        swaps.append(np.where(allowed, local, -1).reshape(-1, BATCH))
        gaps = np.abs(pmz[first] - pmz[partner[first]])
        audit.append({"epoch": epoch + 1, "swapped": 2 * len(first), "gap_median_da": float(np.median(gaps)),
                      "gap_p95_da": float(np.quantile(gaps, .95))})
    return np.concatenate(visits), np.concatenate(swaps), audit


def build(pack, targets, out, *, bag_size=K, passes=None):
    from scripts.frag_physics.roster import Inputs

    fit = open_signed_fit()
    meta = json.loads((pack / "pack.json").read_text())
    more = json.loads((targets / "extra.json").read_text())
    if meta["binding"]["corpus"] != fit.binding["corpus"] or more["scan_corpus"] != fit.binding["corpus"]:
        raise ValueError("resident targets and mined roles address different V4 owners")
    source = V4_CORPUS.parent / "rivals/manifest.json"
    if receipt.file_digest(source) != fit.binding["rival_archive"]:
        raise ValueError("signed rival manifest address changed")
    n = len(fit.members)
    rivals = fit.candidates
    if bag_size == K:
        candidates = rival_roles(fit.members, rivals)
        masked = candidates >= n
        miners = np.unique(candidates[masked] - n)
    else:
        miners = rivals["row"].unique().sort().to_numpy()
    store = FormulaCatalogue(Inputs()).store
    ms, es, catalogue_rows = mined_locations(miners, json.loads(source.read_text()), store)
    usable = (ms >= 0) | (catalogue_rows >= 0)
    if bag_size != K:
        cached = pl.DataFrame({"row": miners[usable]})
        admitted = rivals.join(cached, on="row", how="semi").sort("group", "row", "key", "near")
        candidates = rival_roles(fit.members, admitted, bag_size)
        masked = candidates >= n
    nominated = np.searchsorted(miners, candidates[masked] - n)
    chosen = np.unique(nominated[usable[nominated]])
    rows = np.full(len(miners), -1, np.int32)
    rows[chosen] = np.arange(len(chosen), dtype=np.int32)
    decoded = rows[nominated]
    candidates[masked] = np.where(decoded >= 0, n + decoded, -1)
    cover = {"mined_requested": len(miners), "cache_exact": int((ms >= 0).sum()),
             "catalogue_physical": int((catalogue_rows >= 0).sum()), "uncached": int((~usable).sum())}

    out.mkdir(parents=True, exist_ok=True)
    positive = np.load(pack / "target.npy", mmap_mode="r", allow_pickle=False)
    plus = np.load(targets / "extra-targets.npy", mmap_mode="r", allow_pickle=False)
    if receipt.file_digest(targets / "extra-targets.npy") != more["file"]:
        raise ValueError("expanded fit positives changed")
    packed = pack_mined(ms[chosen], es[chosen], catalogue_rows[chosen], store)
    maximum = write_csr(positive, plus, packed, out)
    del packed
    paths = FILES
    acquisition = extend_acquisition_roles(fit, pack, meta, passes) if passes is not None else None
    visits, swaps, audit = visit_plans(fit, pack, meta, acquisition)
    if acquisition is not None:
        paths += ("views", "donors")
        for name, value in zip(paths[-2:], acquisition, strict=True):
            np.save(out / f"{name}.npy", value, allow_pickle=False)
    np.save(out / "rival.npy", candidates.astype(np.int32), allow_pickle=False)
    np.save(out / "visit.npy", visits, allow_pickle=False)
    np.save(out / "swap.npy", swaps, allow_pickle=False)
    count = (candidates >= 0).sum(-1)
    counts = {"competitive": int((count > 1).sum()), f"k{bag_size}": int((count == bag_size).sum()),
              "owners": n, "k_median": float(np.median(count)), "max_bits": maximum,
              **cover, "swaps": audit}
    if bag_size != K:
        counts["packed_mined"] = len(chosen)
        counts["bag_histogram"] = np.bincount(count, minlength=bag_size + 1).tolist()
        for stats, plan, partner in zip(audit, np.split(visits, len(audit)), np.split(swaps, len(audit)), strict=True):
            live = count[plan[partner >= 0] % n]
            active = live[live >= 3]
            stats["pearson_rows"] = len(active)
            stats["pearson_chance_sq"] = float(np.mean(1 / (active - 1))) if len(active) else None
    if acquisition is not None:
        additive = acquisition[0][meta["passes"]:, :, 0]
        former = acquisition[0][:meta["passes"], :, 0]
        counts["distinct_primary_scans"] = int(np.unique(acquisition[0][..., 0]).size)
        counts["new_primary_scans"] = int(np.setdiff1d(additive, former).size)
    manifest = {"format": 1, "binding": fit.binding["corpus"], "pack_sha": receipt.file_digest(pack / "pack.json"),
                "expanded_sha": more["file"], "counts": counts,
                "bag_size": bag_size, "passes": len(audit),
                "files": {k: receipt.file_digest(out / f"{k}.npy") for k in paths}}
    (out / "roles.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pack", "targets", "out"):
        parser.add_argument("--" + key, required=True, type=lambda s: check_unsealed(Path(s)))
    parser.add_argument("--bag-size", type=int, choices=(K, 32), default=K)
    parser.add_argument("--passes", type=int, choices=(6, 8))
    args = parser.parse_args()
    build(args.pack, args.targets, args.out, bag_size=args.bag_size, passes=args.passes)
