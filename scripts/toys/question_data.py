"""Read the measured bags, v3 split and literal keys scored by the holdout writer and f0."""

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize

AGENTS = Path("tmp/aligned_20261116/agents")
HOLDOUT = "0dd228c5a627d31e4a41eba951837e7188504938d6cd03b67b58c9f9d3d1f0c6"
BINS = 20_001  # 0.05 Da bins through 1000 Da


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def mapped(path, name):
    return np.asarray(np.load(path / (name + ".npy"), mmap_mode="r"))


@njit(cache=True)
def bag_channels(bags, peak_off, mz, weight, precursor, charge):
    # Upper bound on nonzeros before pooling coincident channels.
    capacity = 0
    for rows in bags:
        for s in rows:
            if s >= 0:
                capacity += 2 * (peak_off[s + 1] - peak_off[s])
    ix, val = np.empty(capacity, np.int32), np.empty(capacity, np.float32)
    ptr = np.zeros(len(bags) + 1, np.int64)
    k = 0
    for i, rows in enumerate(bags):
        for s in rows:
            if s < 0:
                continue
            offset = 2 * BINS if charge[s] < 0 else 0
            for j in range(peak_off[s], peak_off[s + 1]):
                loss = precursor[s] - mz[j]
                if loss < 1.6:
                    continue
                for part in range(2):
                    value = mz[j] if part == 0 else loss
                    bin_id = int(np.rint(value * 20))
                    if 0 <= bin_id < BINS:
                        ix[k] = offset + part * BINS + bin_id
                        val[k] = weight[j]
                        k += 1
        ptr[i + 1] = k
    return val[:k], ix[:k], ptr


def bags_and_labels(data, queries):
    pack = data / "aligned/wpack2"
    held = data / "aligned/holdouts/novel_z.parquet"
    assert digest(held) == HOLDOUT
    exclude = pl.read_parquet(held).filter(pl.col("kind").is_in(["structure", "twin"]))["key"]
    mol = pl.read_parquet(pack / "molecules.parquet")
    allowed = (mol["train"] & ~mol["key"].is_in(exclude.implode())).to_numpy()
    mids = mol["mol_id"].to_numpy()
    m, dom, role, adduct = [mapped(pack, name) for name in ("s_mol", "s_domain", "s_role", "s_adduct")]
    spec_id = pl.read_parquet(pack / "spectra.parquet", columns=["spec_id"])["spec_id"].to_numpy()
    libmeta = pl.read_parquet(data / "corpus/spectra_store/meta.parquet", columns=["mol_id", "lib_id"])
    # spec_id in wpack is the corpus STORE ROW. Its metadata's own spec_id has gaps.
    assert np.array_equal(libmeta["mol_id"].to_numpy()[spec_id], mids[m])
    lib = libmeta["lib_id"].to_numpy()[spec_id]
    train = np.flatnonzero(((role & 1) != 0) & allowed[m])
    order = train[np.argsort(m[train], kind="stable")]
    valid_fp = mapped(data / "e2s/isomers/anchors", "status")[mids] == 0
    unique = np.unique(m[order])
    unique = unique[valid_fp[unique]]
    rng = np.random.default_rng(20261119)
    e180 = mol["e180"].to_numpy()
    groups = [rng.permutation(unique[e180[unique] == flag])[:16_384] for flag in (True, False)]
    assert min(map(len, groups)) == 16_384
    picks = np.column_stack(groups).ravel()
    assert not np.isin(mids[picks], queries["qid"].to_numpy()).any()
    bounds = np.searchsorted(m[order], np.arange(len(mol) + 1))

    def train_rows(i):
        return order[bounds[i] : bounds[i + 1]]

    def one_domain(i):
        rows = train_rows(i)
        d = np.bincount(dom[rows]).argmax()
        rows = rows[dom[rows] == d]
        return rows[np.linspace(0, len(rows) - 1, min(len(rows), 4), dtype=int)]

    train_bags = [one_domain(i) for i in picks]
    actual, swaps, swap_mols = [], [], []
    # A placebo spectrum comes from another molecule that the toy never fits.
    # Index by formula, library and adduct, then match collision energy within molecule.
    donor_mask = np.ones(len(mol), bool)
    donor_mask[picks] = False
    fids = mol["formula"].to_physical().to_list()
    eligible_formulas = set(mol.filter(pl.col("mol_id").is_in(queries["qid"].implode()))["formula"])
    by_cell = {}
    for i in unique[donor_mask[unique]]:
        if fids[i] in eligible_formulas:
            rows = train_rows(i)
            for source, ad, domain in set(
                zip(lib[rows].tolist(), adduct[rows].tolist(), dom[rows].tolist(), strict=True)
            ):
                by_cell.setdefault((fids[i], source, ad, domain), []).append(i)
    ce = mapped(pack, "s_ce")[:, 0]
    id_to_mol = dict(zip(mids.tolist(), range(len(mol)), strict=True))
    for qid, ids in queries.select("qid", "spec_id").iter_rows():
        rows = np.searchsorted(spec_id, ids)
        i = id_to_mol[qid]
        assert np.array_equal(spec_id[rows], ids) and np.all(m[rows] == i)
        actual.append(rows)
        cells = [(fids[i], lib[s], adduct[s], dom[s]) for s in rows]
        candidates = set(by_cell.get(cells[0], ()))
        for cell in cells[1:]:
            candidates.intersection_update(by_cell.get(cell, ()))
        bag, donor_id = [], -1
        for donor in sorted(candidates):
            r = train_rows(donor)
            matched = []
            for s in rows:
                matches = r[(adduct[r] == adduct[s]) & (lib[r] == lib[s]) & (dom[r] == dom[s])]
                matches = matches[~np.isin(matches, matched)]
                if not len(matches):
                    break
                dist = np.where(
                    np.isfinite(ce[s]) & np.isfinite(ce[matches]),
                    abs(ce[matches] - ce[s]),
                    np.where(np.isnan(ce[s]) == np.isnan(ce[matches]), 0.0, np.inf),
                )
                matched.append(matches[np.argmin(dist)])
            if len(matched) == len(rows):
                bag, donor_id = matched, int(mids[donor])
                break
        swaps.append(bag)
        swap_mols.append(donor_id)
    all_bags = [*train_bags, *actual, *swaps]
    padded = np.full((len(all_bags), max(map(len, all_bags))), -1, np.int64)
    for i, rows in enumerate(all_bags):
        padded[i, : len(rows)] = rows
    x = csr_matrix(
        bag_channels(padded, *[mapped(pack, k) for k in ("peak_off", "p_mz", "p_w", "s_pmz", "s_charge")]),
        shape=(len(padded), 4 * BINS),
    )
    x.sum_duplicates()
    normalize(x, norm="l2", copy=False)
    # Freeze the spectral vocabulary and kernel references using fit identities of the smallest prefix.
    small = np.flatnonzero(np.arange(4096) % 5 != 0)
    hist = np.bincount(x[small].indices, minlength=x.shape[1])
    channels = np.argsort(-hist, kind="stable")[:1280]
    landmarks = small[np.linspace(0, len(small) - 1, 256, dtype=int)]
    kern = (x @ x[landmarks].T).toarray() ** 2
    features = np.column_stack((x[:, channels].toarray(), kern))
    fp = mapped(data / "e2s/isomers/anchors", "fp")
    train_record = pl.DataFrame(
        {
            "mol_id": mids[picks],
            "pack_rows": [x.tolist() for x in train_bags],
            "calibration": np.arange(len(picks)) % 5 == 0,
        }
    )
    sources = [int(lib[r[0]]) for r in actual]
    swap_ids = [spec_id[np.asarray(b, dtype=int)].tolist() for b in swaps]
    return features, fp[mids[picks]], train_record, sources, swap_mols, swap_ids


def panel(data, runs):
    agents = data / AGENTS
    q = (
        pl.read_parquet(agents / "objective/k1b_rows.parquet", columns=["qid", "pool"])
        .join(pl.read_parquet(agents / "forward/k1/queries.parquet", columns=["qid", "spec_id"]), on="qid")
        .sort("qid")
        .with_columns(pl.col("qid").cast(pl.UInt32))
    )
    h = pl.read_parquet(data / "aligned/holdouts/novel_z.parquet")
    confirm = h.filter(
        (pl.col("cell") == "z_mate") & (pl.col("db_skel") == 0) & ~pl.col("series_train")
    ).select(
        pl.col("mol_id").cast(pl.UInt32).alias("qid"),
        pool=pl.when("np_like").then(pl.lit("mate_np")).otherwise(pl.lit("mate_other")),
    )
    nkeys = (
        pl.scan_parquet(data / "aligned/cands_holdout/table.parquet")
        .group_by("qid")
        .len()
        .filter(pl.col("len") >= 2)
        .select("qid")
        .collect()
    )
    bag_ids = pl.read_parquet(agents / "forward/k1/queries.parquet", columns=["qid", "spec_id"]).cast(
        {"qid": pl.UInt32}
    )
    confirm = (
        confirm.join(nkeys, on="qid").join(bag_ids, on="qid").filter(~pl.col("qid").is_in([80061, 219757]))
    )
    q = pl.concat([q, confirm.select(q.columns)]).sort("qid")
    assert q["qid"].n_unique() == len(q)
    ids = q["qid"].implode()
    score = runs / "aligned/ab/novel-z/holdout_bucket/scores"
    assert json.loads((score / "writer.json").read_text())["trained_holdout"] == HOLDOUT
    bucket = data / "aligned/cands_holdout"
    assert json.loads((bucket / "build.json").read_text())["lists_sha256"] == HOLDOUT

    def scan(path, cols):
        return pl.scan_parquet(path).filter(pl.col("qid").is_in(ids)).select(cols).collect()

    tab = scan(bucket / "table.parquet", ["qid", "ik14", "is_true", "row", "bucket"])
    for name, path in [
        ("F", runs / "one/forward/f0/holdout_bucket/scores/f_ll.parquet"),
        ("writer", score / "writer_canon.parquet"),
        ("PMI", score / "writer_pmi.parquet"),
    ]:
        col = scan(path, ["qid", "ik14", "score"])
        assert col.select("qid", "ik14").equals(tab.select("qid", "ik14"))
        tab = tab.with_columns(col["score"].fill_null(-np.inf).fill_nan(-np.inf).alias(name))
    assert tab.select((pl.col("bucket") | pl.col("is_true")).all()).item()
    ref = (
        pl.read_parquet(agents / "objective/ref_feats_k1.parquet")
        .filter(pl.col("cond").is_in(["C1", "rival"]))
        .select("qid", "ik14", "s_max")
    )
    tab = tab.join(ref, on=["qid", "ik14"], how="left", validate="m:1", maintain_order="left")
    return q, tab
