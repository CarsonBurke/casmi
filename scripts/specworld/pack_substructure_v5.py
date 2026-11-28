"""Compile signed same-formula rivals and fast within-batch spectrum swaps."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

from casmi import receipt
from casmi.chem import MORGAN_BITS, morgan_cache, pack_morgan
from casmi.fingerprint_bits import _popcount
from casmi.inverse.fingerprint import fp_cache
from casmi.specworld.data import check_unsealed
from scripts.neuralms.fitdata import SEED, V4_CORPUS, open_signed_fit
from scripts.specworld.evaluate_stage1 import FormulaCatalogue
from scripts.specworld.substructure_families import EXTRA_BITS, ExtraCatalogue, pack_presence

K = 17
BATCH = 192
FILES = ("rival", "fp_off", "fp_idx", "visit", "swap")


def rival_roles(members, rivals):
    """Mine hard same-group lists and fill from distinct signed measured owners of the exact formula."""
    owner = members["mol_id"].to_numpy()
    key = members["key"].to_list()
    formula = members["formula"].to_list()
    groups = members["group"].to_numpy()
    by_formula = {}
    for i, f in enumerate(formula):
        by_formula.setdefault(f, []).append(i)
    by_group, near = {}, {}
    for group, f, row, k, n in rivals.select("group", "formula", "row", "key", "near").iter_rows():
        by_group.setdefault((group, f), []).append((k, row))
        if n >= 0:
            near.setdefault((group, f, n), []).append((k, row))
    ranked = np.full((len(owner), K), -1, np.int64)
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
        for j in range(1, min(len(f_members), K)):
            m = f_members[(pos[i] + j) % len(f_members)]
            if key[m] not in seen:
                seen.add(key[m])
                ranked[i, fill] = m
                fill += 1
                if fill == 9:
                    break
        for pool in (near.get((group, f, owner[i]), ()), by_group.get((group, f), ())):
            for k, row in pool:
                if fill == K:
                    break
                if k not in seen:
                    seen.add(k)
                    ranked[i, fill] = len(owner) + row
                    fill += 1
        for j in range(1, min(len(f_members), K)):
            if fill == K:
                break
            m = f_members[(pos[i] + j) % len(f_members)]
            if key[m] not in seen:
                seen.add(key[m])
                ranked[i, fill] = m
                fill += 1
    return ranked


def cached_rows(smiles, morgan, inverse):
    df = smiles.to_frame("smiles")
    a = df.join(morgan.found(smiles), on="smiles", how="left", maintain_order="left", validate="m:1")["row"]
    b = df.join(inverse.found(smiles), on="smiles", how="left", maintain_order="left", validate="m:1")["row"]
    return a.fill_null(-1).to_numpy(), b.fill_null(-1).to_numpy()


def resolve_mined(packed_rows, proof, catalogue):
    base_path = Path("data/e2s/kgroups/smiles.parquet")
    pool_path = Path("data/e2s/kmine2/pool.parquet")
    for path in (base_path, pool_path):
        expected = proof["inputs"].get(str(path))
        if expected is None or receipt.file_digest(path) != expected:
            raise ValueError(f"missing signed packed-drawing source: {path}")
    base = pl.read_parquet(base_path, columns=["row", "smiles"])
    rows = pl.DataFrame({"row": packed_rows})
    pool = (pl.scan_parquet(pool_path).select("row", "smiles", "prow").filter(pl.col("prow") >= 0)
            .join(rows.lazy(), on="row", how="semi").unique().collect(engine="streaming"))
    drawing = pool.group_by("row").agg(
        pool_smiles=pl.col("smiles").first(), n_smiles=pl.col("smiles").n_unique(),
        prow=pl.col("prow").first(), n_prow=pl.col("prow").n_unique(),
    )
    chosen = (rows.join(base, on="row", how="left", maintain_order="left", validate="1:1")
              .join(drawing, on="row", how="left", maintain_order="left", validate="1:1")
              .with_columns(spelling=pl.coalesce("smiles", pl.when(pl.col("n_smiles") == 1).then("pool_smiles"))))
    m, inv = morgan_cache(), fp_cache()
    ms, es = cached_rows(chosen["spelling"].fill_null(""), m, inv)
    mid, _, moff = m.arrays()
    ei, _, eoff = inv.arrays()
    exact = ((ms >= 0) & (es >= 0) & (moff[ms.clip(min=0) + 1] > moff[ms.clip(min=0)])
             & (eoff[es.clip(min=0) + 1] > eoff[es.clip(min=0)]))
    direct = chosen.with_columns(pl.Series("_missing", ~exact)).with_row_index("_at").filter(
        pl.col("_missing") & (pl.col("n_prow") == 1) & (pl.col("spelling") == pl.col("pool_smiles"))
    )
    store = catalogue.store
    physical = direct["prow"].to_numpy()
    if len(physical) and (physical.min() < 0 or physical.max() >= len(store)):
        raise ValueError("mined mapping addresses another catalogue")
    ok = np.asarray(store.smiles(physical)) == np.asarray(direct["spelling"].to_list()) if len(physical) else np.zeros(0, bool)
    mapped = direct["_at"].to_numpy()[ok]
    physical = physical[ok]
    good = exact.copy()
    good[mapped] = True
    lookup = np.full(len(good), -1, np.int32)
    lookup[good] = np.arange(int(good.sum()), dtype=np.int32)
    packed = np.empty((int(good.sum()), (MORGAN_BITS + EXTRA_BITS) // 8), np.uint8)
    for i in range(0, len(good), 8192):
        end = min(i + 8192, len(good))
        keep = np.flatnonzero(exact[i:end]) + i
        packed[lookup[keep], :MORGAN_BITS // 8] = pack_morgan(mid, moff, ms[keep]).view(np.uint8)
        packed[lookup[keep], MORGAN_BITS // 8:] = pack_presence(ei, eoff, es[keep])
    if len(mapped):
        staged = ExtraCatalogue(store)
        db = store.db_row[physical]
        which = np.searchsorted(staged.ends, db, side="right")
        for shard in np.unique(which):
            at = np.flatnonzero(which == shard)
            cols = staged.columns(shard)
            base = staged.ends[shard - 1] if shard else 0
            ids = lookup[mapped[at]]
            packed[ids, :MORGAN_BITS // 8] = store.fp[physical[at]].view(np.uint8)
            packed[ids, MORGAN_BITS // 8:] = pack_presence(cols["idx"], cols["off"], db[at].astype(np.int64) - base)
    return packed, lookup, {"mined_requested": len(lookup), "cache_exact": int(exact.sum()),
                            "catalogue_physical": len(mapped), "uncached": int((~good).sum())}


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


def visit_plans(fit, pack, meta):
    def read(key):
        return np.load(pack / f"{key}.npy", mmap_mode="r", allow_pickle=False)
    scan = read("scan_ids")
    owner = read("owner")
    origins, analog = read("views"), read("donors")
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


def build(pack, targets, out):
    from scripts.frag_physics.roster import Inputs

    fit = open_signed_fit()
    meta = json.loads((pack / "pack.json").read_text())
    more = json.loads((targets / "extra.json").read_text())
    if meta["binding"]["corpus"] != fit.binding["corpus"] or more["scan_corpus"] != fit.binding["corpus"]:
        raise ValueError("resident targets and mined roles address different V4 owners")
    source = V4_CORPUS.parent / "rivals/manifest.json"
    if receipt.file_digest(source) != fit.binding["rival_archive"]:
        raise ValueError("signed rival manifest address changed")
    candidates = rival_roles(fit.members, fit.candidates)
    n = len(fit.members)
    masked = candidates >= n
    miners = np.unique(candidates[masked] - n)
    packed, rows, cover = resolve_mined(miners, json.loads(source.read_text()), FormulaCatalogue(Inputs()))
    decoded = rows[np.searchsorted(miners, candidates[masked] - n)]
    candidates[masked] = np.where(decoded >= 0, n + decoded, -1)

    out.mkdir(parents=True, exist_ok=True)
    positive = np.load(pack / "target.npy", mmap_mode="r", allow_pickle=False)
    plus = np.load(targets / "extra-targets.npy", mmap_mode="r", allow_pickle=False)
    if receipt.file_digest(targets / "extra-targets.npy") != more["file"]:
        raise ValueError("expanded fit positives changed")
    maximum = write_csr(positive, plus, packed, out)
    del packed
    visits, swaps, audit = visit_plans(fit, pack, meta)
    np.save(out / "rival.npy", candidates.astype(np.int32), allow_pickle=False)
    np.save(out / "visit.npy", visits, allow_pickle=False)
    np.save(out / "swap.npy", swaps, allow_pickle=False)
    count = (candidates >= 0).sum(-1)
    counts = {"competitive": int((count > 1).sum()), "k17": int((count == 17).sum()),
              "owners": n, "k_median": float(np.median(count)), "max_bits": maximum,
              **cover, "swaps": audit}
    manifest = {"format": 1, "binding": fit.binding["corpus"], "pack_sha": receipt.file_digest(pack / "pack.json"),
                "expanded_sha": more["file"], "counts": counts,
                "files": {k: receipt.file_digest(out / f"{k}.npy") for k in FILES}}
    (out / "roles.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pack", "targets", "out"):
        parser.add_argument("--" + key, required=True, type=lambda s: check_unsealed(Path(s)))
    args = parser.parse_args()
    build(args.pack, args.targets, args.out)
