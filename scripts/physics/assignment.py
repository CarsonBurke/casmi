"""Train/read a typed fragment adapter on disjoint measured formula assignments."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from numpy.lib.format import open_memmap

from casmi import usage
from casmi.data.mirrors import Mirrors
from casmi.e2s.explain import CONTACT_WIDTH, PEAK_WIDTH, FragmentExplanation, scan_peaks
from casmi.e2s.kpack import PackedSpectra, PackedStore, ranges
from casmi.receipt import file_digest
from casmi.spectra import LIBS
from scripts.physics.matched_panel import KG, S2, pair_scans

EVAL = Path("data/tmp/physics_20261119/matched_panel/pairs.parquet")
CELLS = ("aa", "ab", "ba", "bb")
FRESH = Path("data/splits/panel_policy_fresh.parquet")


def train_pairs(groups, eval_pairs, spectra, store):
    """Freeze formula-disjoint training before any model scores are read."""
    members = pl.read_parquet(KG / "members.parquet", columns=["mol_id", "group", "formula", "list_row", "spectra"])
    member_keys = (pl.scan_parquet(KG / "cands.parquet").filter(pl.col("kind") == 0)
                   .select("group", "key", mol_id="owner").collect())
    held = members.join(pl.read_parquet(S2, columns=["mol_id", "group"]), on=["mol_id", "group"], how="semi")
    copies = Mirrors.open().group
    held_scans = held["spectra"].explode(empty_as_null=False).to_numpy()
    known = held["formula"].unique()
    # Also exclude the chosen outer panels' measured identity formulas where present in the corpus.
    outer = pl.read_parquet("data/eval_lists/v1/queries.parquet", columns=["formula"])["formula"].drop_nulls().unique()
    known = pl.concat([known, outer]).unique()
    candidates = members.join(member_keys, on=["mol_id", "group"], validate="1:1").filter(
        ~pl.col("formula").is_in(known.implode()))
    safe = ~np.isin(copies, np.unique(copies[held_scans]))
    subset = (candidates.select("group").unique().with_columns(h=pl.col("group").hash(17))
              .sort("h", "group").head(groups)["group"])
    rows = []
    for (group, formula), part in candidates.filter(pl.col("group").is_in(subset.implode())).sort("mol_id").group_by("group", "formula"):
        scans = (
            ((mol, row, key), [s for s in ids if safe[s]])
            for mol, row, key, ids in part.select("mol_id", "list_row", "key", "spectra").iter_rows()
            if store.status[row] == 0 and key
        )
        rows.extend((group, formula, *match) for match in pair_scans(scans, spectra, copies))
    result = pl.DataFrame(rows, schema=["group", "formula", "m1", "m2", "row1", "row2", "key1", "key2", "s1", "s2",
                                         "ce_count", "ce_error"], orient="row").sort("group", "m1", "m2")
    assert set(result["formula"]).isdisjoint(eval_pairs["formula"])
    return result.with_columns(
        lib=pl.Series([LIBS[i] for i in spectra.lib_id[result["s1"].to_numpy()]]),
        known_ce=pl.col("ce_count") > 0,
    )


def bind_cells(pair, store):
    """Use one row per physical drawing/scan. Drop incomplete training quartets upstream."""
    row1, row2, s1, s2 = (pair[name].to_numpy() for name in ("row1", "row2", "s1", "s2"))
    n = len(pair)
    rows = np.stack([row1, row2, row1, row2], axis=1)
    scans = np.stack([s1, s1, s2, s2], axis=1)
    observed = (store.status[rows] == 0)
    keys = ((rows.astype(np.uint64) << 32) | scans.astype(np.uint64))
    unique, inverse = np.unique(keys[observed], return_inverse=True)
    cells = np.full((n, 4), -1, dtype=np.int64)
    cells[observed] = inverse
    return unique, pair.with_columns(pl.Series(name, cells[:, i]) for i, name in enumerate(CELLS))


def prepare(out, train_groups):
    spectrum = PackedSpectra.load(KG / "spectra")
    store = PackedStore(KG / "packed")
    test = pl.read_parquet(EVAL).with_columns(split=pl.lit("test"))
    train = train_pairs(train_groups, test, spectrum, store).with_columns(split=pl.lit("train"))
    unique, pairs = bind_cells(pl.concat([train, test], how="diagonal_relaxed"), store)
    scan_ids, dense = np.unique((unique & (2**32 - 1)).astype(np.int64), return_inverse=True)
    draws = (unique >> 32).astype(np.int64)
    scan_off = np.zeros(len(scan_ids) + 1, np.int64)
    # One pass over spectrum coordinates; writing contiguous cached features avoids repeating observations per graph.
    scans = [scan_peaks(spectrum, spec) for spec in scan_ids]
    scan_off[1:] = [len(mz) for mz, _, _ in scans]
    np.cumsum(scan_off, out=scan_off)
    query = open_memmap(out / "query.npy", mode="w+", dtype=np.float16, shape=(scan_off[-1], PEAK_WIDTH + 1))
    for i, (_, data, weight) in enumerate(scans):
        lo, hi = scan_off[i:i + 2]
        query[lo:hi, :PEAK_WIDTH] = data
        query[lo:hi, PEAK_WIDTH] = weight
    mz_rows = [mz for mz, _, _ in scans]
    del scans
    inst_off = np.r_[0, np.cumsum(np.diff(scan_off)[dense])]
    contact = open_memmap(out / "contact.npy", mode="w+", dtype=np.float16, shape=(inst_off[-1], CONTACT_WIDTH))
    boundaries = np.r_[0, np.flatnonzero(draws[1:] != draws[:-1]) + 1, len(draws)]
    start = time.monotonic()
    for g, (a, b) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
        if g % 256 == 0:  # the next 256 drawings' records, the maps advised random (`MolStore.read_ahead`)
            store.read_ahead(draws[boundaries[g:min(g + 256, len(boundaries) - 1)]])
        expl = FragmentExplanation(store, int(draws[a]))
        for i in range(a, b):
            spec = scan_ids[dense[i]]
            values = expl.match(mz_rows[dense[i]], spectrum.precursor_mz[spec], spectrum.charge[spec],
                                spectrum.carrier_mass[spec], spectrum.carrier_h[spec], spectrum.adduct_id[spec])
            contact[inst_off[i]:inst_off[i + 1]] = values
    query.flush()
    contact.flush()
    for name, values in {"scan_off": scan_off, "inst_off": inst_off, "dense_scan": dense, "instance_key": unique,
                         "spectrum_row": scan_ids}.items():
        np.save(out / f"{name}.npy", values)
    pairs.write_parquet(out / "pairs.parquet")
    return {
        "instances": len(unique), "match_wall_s": time.monotonic() - start, "distinct_spectra": len(scan_ids), "matched_peak_rows": int(inst_off[-1]),
        "query_peak_rows": int(scan_off[-1]), "train_pairs": train.height, "test_pairs": test.height,
        "train_groups": train["group"].n_unique(), "train_formulas": train["formula"].n_unique(),
        "files": {str(p): file_digest(p) for p in (EVAL, S2, KG / "build.json")},
    }


def layout(scan_off, inst_off, dense_scan, instances, *, sham):
    """Flatten a batch without padding. The sham rotates only the contact rows within each scan."""
    contact, length = ranges(inst_off, instances)
    if sham:
        start = np.repeat(np.cumsum(length) - length, length)
        width = np.repeat(length, length)
        offset = (np.arange(len(contact)) - start + width // 2) % width
        contact = np.repeat(inst_off[instances], length) + offset
    query, scan_length = ranges(scan_off, dense_scan[instances])
    assert np.array_equal(length, scan_length)
    return contact, query, np.repeat(np.arange(len(instances)), length)


def batched_inputs(offsets, instances, device):
    """Freeze equal aligned/sham work and shared query gathers outside each training slice."""
    import torch

    c, q, owners = layout(*offsets, instances, sham=False)
    rotated, _, _ = layout(*offsets, instances, sham=True)
    index = lambda x: torch.from_numpy(x.astype(np.int32)).to(device)
    return (index(c), index(rotated)), index(q), torch.from_numpy(owners).to(device), len(instances)


def fit(out, epochs, batch, readout, base_path=None):
    import torch
    from torch.nn.functional import softplus

    from casmi.e2s.explain import PeakExplanationHead, assignment_margin

    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    pairs = pl.read_parquet(out / "pairs.parquet")
    fresh = pl.read_parquet(FRESH, columns=["formula"])["formula"].drop_nulls().unique()
    ids = pairs.select(CELLS).to_numpy()
    supported = (ids >= 0).all(axis=1)
    eligible = ~pairs["formula"].is_in(fresh.implode()).to_numpy()
    train = np.flatnonzero((pairs["split"].to_numpy() == "train") & supported & eligible)
    test = np.flatnonzero((pairs["split"].to_numpy() == "test") & supported & eligible)
    if not len(train) or not len(test):
        raise ValueError("Both train and test require complete assignment quartets")
    source = lambda name: np.load(out / f"{name}.npy", mmap_mode="r")
    query, contact = (torch.from_numpy(np.array(source(name))).to(device) for name in ("query", "contact"))
    offsets = tuple(source(name) for name in ("scan_off", "inst_off", "dense_scan"))
    rng = np.random.default_rng(0)
    order = rng.permutation(train)
    batches = []
    for a in range(0, len(order), batch):
        quartets = ids[order[a:a + batch]]
        unique, inverse = np.unique(quartets, return_inverse=True)
        local = torch.from_numpy(inverse.reshape(quartets.shape)).to(device)
        batches.append((batched_inputs(offsets, unique, device), local))
    test_instances = np.unique(ids[test])
    requests = [(x, batched_inputs(offsets, x, device)) for x in
                (test_instances[a:a + batch] for a in range(0, len(test_instances), batch))]

    def scores(head, inputs, sham):
        contacts, q, owner, n_instances = inputs
        peaks = query[q].float()
        return head(peaks[:, :PEAK_WIDTH], contact[contacts[sham]].float(), peaks[:, PEAK_WIDTH], owner, n_instances)

    outputs, timings, physical = [], {}, {}
    if base_path is not None:
        f = pl.read_parquet(base_path, columns=["row", "spectrum_row", "score"])
        key = source("instance_key")
        req = pl.DataFrame({"row": (key >> 32).astype(np.int64), "spectrum_row": (key & (2**32 - 1)).astype(np.int64)})
        base = req.join(f, on=["row", "spectrum_row"], how="left", validate="m:1", maintain_order="left")["score"].to_numpy()
        values = base[ids[test]]
        base_margin = np.full(len(ids), np.nan)
        base_margin[test] = values[:, 0] + values[:, 3] - values[:, 1] - values[:, 2]
        outputs.append(pl.Series("base", base_margin).fill_nan(None))
    batch_order = [rng.permutation(len(batches)) for _ in range(epochs)]
    for name, sham in (("physics", 0), ("sham", 1)):
        torch.manual_seed(0)
        head = PeakExplanationHead().to(device)
        optim = torch.optim.AdamW(head.parameters(), lr=.002, fused=True)
        torch.cuda.synchronize()
        start = time.monotonic()
        for order in batch_order:
            for i in order:
                inputs, local = batches[i]
                margin = assignment_margin(scores(head, inputs, sham)[local])
                loss = softplus(-margin).mean()
                optim.zero_grad(set_to_none=True)
                loss.backward()
                optim.step()
        torch.cuda.synchronize()
        timings[f"{name}_train_s"] = time.monotonic() - start
        head.eval()
        result = np.full(len(offsets[1]) - 1, np.nan, np.float32)
        with torch.no_grad():
            for group, inputs in requests:
                result[group] = scores(head, inputs, sham).cpu().numpy()
        values = result[ids[test]]
        all_margins = np.full(len(ids), np.nan, np.float32)
        all_margins[test] = values[:, 0] + values[:, 3] - values[:, 1] - values[:, 2]
        outputs.append(pl.Series(name, all_margins).fill_nan(None))
        physical[name] = result[test_instances]
        torch.save(head.state_dict(), readout / f"{name}.pt")
    test_pairs = pairs.with_columns(outputs).filter(pl.col("split") == "test")
    test_pairs.write_parquet(readout / "assignment.parquet")
    keys = source("instance_key")[test_instances]
    pl.DataFrame({"row": keys >> 32, "spectrum_row": keys & (2**32 - 1), **physical}).write_parquet(
        readout / "physical_scores.parquet")
    paired_uncertainty(test_pairs, [x.name for x in outputs]).write_csv(readout / "formula_clusters.tsv", separator="\t")
    arms = [x.name for x in outputs]
    summary = (test_pairs.group_by("source", "known_ce", "band").agg(
        pairs=pl.len(), **{f"{name}_n": pl.col(name).count() for name in arms},
        **{name: (pl.col(name).sign().mean() + 1) / 2 for name in arms},
    ).sort("source", "known_ce", "band"))
    summary.write_csv(readout / "assignment.tsv", separator="\t")
    return {"train_pairs": len(train), "test_supported": len(test), "epochs": epochs, "batch": batch,
            "fresh_train_exclusions": int((~eligible & (pairs["split"].to_numpy() == "train")).sum()),
            "fresh_test_exclusions": int((~eligible & (pairs["split"].to_numpy() == "test")).sum()),
            "fresh_panel_sha256": file_digest(FRESH)["sha256"],
            "pack_binding": file_digest(out / "usage.json"),
            "base_binding": file_digest(base_path) if base_path is not None else None,
            "peak_device_gib": torch.cuda.max_memory_allocated() / 2**30, **timings}



def paired_uncertainty(pairs, arms):
    """Equal-formula paired win-rate contrasts with formula-cluster bootstrap intervals."""
    rows = []
    rng = np.random.default_rng(0)
    slices = {
        "all": pl.lit(True),
        "e180": pl.col("source") == "e180",
        "other known": (pl.col("source") == "other") & pl.col("known_ce"),
        "other known far": (pl.col("source") == "other") & pl.col("known_ce") & (pl.col("band") == "<.5"),
    }
    for label, selection in slices.items():
        for arm in arms:
            if arm == "physics":
                continue
            subset = pairs.filter(selection).drop_nulls(["physics", arm])
            delta = (pl.col("physics").sign() - pl.col(arm).sign()) / 2
            values = subset.group_by("formula").agg(delta=delta.mean()).sort("formula")["delta"].to_numpy()
            if not len(values):
                continue
            bootstrap = np.empty(4096)
            for i in range(len(bootstrap)):
                bootstrap[i] = values[rng.integers(len(values), size=len(values))].mean()
            lo, hi = np.quantile(bootstrap, [.025, .975])
            rows.append((label, arm, subset.height, len(values), values.mean(), lo, hi))
    return pl.DataFrame(rows, schema=["panel", "against", "pairs", "formulas", "delta", "lo", "hi"], orient="row")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "fit"))
    parser.add_argument("pack", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--train-groups", type=int, default=3000)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--base", type=Path, help="frozen base scores on exact packed row and spectrum_row")
    args = parser.parse_args()
    out = args.out if args.mode == "fit" else args.pack
    if out is None:
        parser.error("--out is required for fit")
    out.mkdir(parents=True, exist_ok=True)
    with usage.Scope() as scope:
        result = (prepare(args.pack, args.train_groups) if args.mode == "prepare"
                  else fit(args.pack, args.epochs, args.batch, out, args.base))
    result.update(scope=scope.report(), main=usage.process())
    (out / "usage.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
