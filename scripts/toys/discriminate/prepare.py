"""Toy T-B read set: queries, annotated peaks, folds, candidate lists, and a compact candidate pack.

    python scripts/toys/discriminate/prepare.py        # CPU, after domain.py; <= 8 workers

Queries. One per truth: its positive [M+H]+ spectra (corpus). The read spectra (`read`) are the spectra of the
truth's most frequent library (ties: the lowest name), the first `MAX_READ` by spec_id: one acquisition campaign, as
a hidden query is. Training may draw any of a training truth's spectra (`spectra`).

Peaks. Every peak of every used spectrum (no cap), annotated against the truth's formula
(`casmi.inverse.annotate.annotate`, protonation only, 20 ppm / 2 mDa): its best neutral subformula (heavy counts
and H) or unmatched. Intensities are as stored. Peaks are grouped per query into formula tokens later (train.py).

Folds (domain D only). Connected components of D truths at Morgan r2/2048 Tanimoto >= .9 (the novel_z series_nn),
dealt into 5 folds; `nn_train` is a truth's nearest Tanimoto to D truths of the other folds.

Candidates. Per truth: every representative row of its formula's group in the isomer store, the truth marked by its
identity row; a truth the store lacks is added by its corpus drawing (row -1, flagged). Candidates are drawn as the
store draws them (the truth too, when the store holds it), so no drawing tells the truth apart.

Pack (`pack/`). Per distinct candidate: its drawn graph (molstore atom/bond features; record from the shared
`molstore_k3` cache, extended for rows it lacks) and the bond-cleavage fragments (k <= 3) whose heavy-atom formula
is one some read or training peak of its group carries (`heavy` id in the group's dictionary), with each kept
fragment's H count, cut count and atom mask. The masks of fragments no peak can match are never read by a model.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from numba import njit

ROOT = Path("/home/marvin/Documents/repositories/casmi")
OUT = ROOT / "data/tmp/toys_20261119/discriminate"
MAX_READ = 16
FOLDS = 5
SERIES = 0.9
P_SAMPLE = 400  # widening tier P is read on a seeded sample of its truths
SEED = 20261119


def tanimoto_matrix(bits_a: np.ndarray, bits_b: np.ndarray) -> np.ndarray:
    a, b = bits_a.astype(np.float32), bits_b.astype(np.float32)
    inter = a @ b.T
    return inter / (a.sum(1)[:, None] + b.sum(1)[None] - inter)


def fingerprints(t: pl.DataFrame) -> np.ndarray:
    """(n, 2048) bits: the store's Morgan r2/2048 for rows it holds, RDKit for the rest (a handful)."""
    from casmi.chem import morgan_fingerprints

    fp = np.load(ROOT / "data/e2s/isomers/fp.npy", mmap_mode="r")
    row = t["row"].to_numpy()
    out = np.zeros((len(t), 2048), np.uint8)
    have = row >= 0
    out[have] = np.unpackbits(np.asarray(fp[row[have]]).view(np.uint8), axis=1, bitorder="little")
    if (~have).any():
        missing = morgan_fingerprints(t.filter(~pl.Series(have))["smiles"].to_list())
        out[~have] = np.unpackbits(np.asarray(missing).view(np.uint8), axis=1, bitorder="little")
    return out


def folds(t: pl.DataFrame) -> pl.DataFrame:
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    bits = fingerprints(t)
    sim = tanimoto_matrix(bits, bits)
    np.fill_diagonal(sim, 0)
    n, comp = connected_components(csr_matrix(sim >= SERIES), directed=False)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(n)
    sizes = np.bincount(comp, minlength=n)
    load = np.zeros(FOLDS)
    fold_of = np.zeros(n, np.int64)
    for c in order[np.argsort(-sizes[order], kind="stable")]:
        f = int(np.argmin(load))
        fold_of[c] = f
        load[f] += sizes[c]
    fold = fold_of[comp]
    nn = np.array([sim[i, fold != fold[i]].max() for i in range(len(t))])
    return t.with_columns(fold=pl.Series(fold.astype(np.int8)), series=pl.Series(comp.astype(np.int32)),
                          nn_train=pl.Series(nn.astype(np.float32)))


def queries(t: pl.DataFrame) -> pl.DataFrame:
    meta = (pl.scan_parquet(ROOT / "data/corpus/spectra.parquet")
            .select("spec_id", "mol_id", "lib", "adduct", "mode", "ce_units", "instrument", "n_peaks")
            .filter((pl.col("adduct") == "[M+H]+") & (pl.col("mode") == "positive") & (pl.col("n_peaks") > 0))
            .join(t.select(pl.col("mol_id").cast(pl.UInt32)).lazy(), on="mol_id", how="semi").collect())
    top = (meta.group_by("mol_id", "lib").len().sort(["mol_id", "len", "lib"], descending=[False, True, False])
           .unique("mol_id", keep="first", maintain_order=True).select("mol_id", read_lib="lib"))
    meta = meta.sort("spec_id").join(top, on="mol_id")
    read = (meta.filter(pl.col("lib") == pl.col("read_lib")).group_by("mol_id", maintain_order=True)
            .agg(read=pl.col("spec_id").head(MAX_READ)))
    allsp = meta.group_by("mol_id", maintain_order=True).agg(spectra=pl.col("spec_id"))
    q = t.with_columns(pl.col("mol_id").cast(pl.UInt32)).join(top, on="mol_id").join(read, on="mol_id").join(allsp, on="mol_id")
    return q, meta


@njit
def _heavy_key(v: np.ndarray, h_index: int) -> np.int64:
    k = np.int64(0)
    for e in range(len(v)):
        if e != h_index:
            k = k * np.int64(131) + np.int64(v[e])
    return k


@njit
def heavy_keys(vs: np.ndarray, h_index: int) -> np.ndarray:
    out = np.empty(len(vs), np.int64)
    for i in range(len(vs)):
        out[i] = _heavy_key(vs[i], h_index)
    return out


def annotate_peaks(meta: pl.DataFrame, q: pl.DataFrame) -> dict[str, np.ndarray]:
    """Every peak of every spectrum in `meta`, against its truth's formula."""
    from casmi.chem import ELEMENT_INDEX
    from casmi.inverse.annotate import A_MATCHED, N_ANN, N_ELEMENTS, PROTON, annotate
    from casmi.inverse.annotate import formula_counts
    from casmi.spectra import SpectrumStore

    store = SpectrumStore()
    pos = np.full(int(store.meta["spec_id"].max()) + 1, -1, np.int64)
    pos[store.meta["spec_id"].to_numpy()] = np.arange(len(store))
    formula_of = dict(zip(q["mol_id"].to_list(), formula_counts(q["formula"].to_list()), strict=True))
    spec = meta["spec_id"].to_numpy()
    mol = meta["mol_id"].to_numpy()
    deltas = np.array([PROTON, np.nan])
    offs, mzs, ints, subs, matched = [0], [], [], [], []
    ce = np.asarray(store.ce[pos[spec]])
    prec = store.precursor_mz[pos[spec]]
    for s, m in zip(pos[spec].tolist(), mol.tolist(), strict=True):
        mz, it = store.peaks(s)
        out = np.zeros((len(mz), N_ANN), np.int16)
        annotate(formula_of[m].astype(np.int64), np.asarray(mz, np.float64), deltas, out)
        mzs.append(np.asarray(mz, np.float32))
        ints.append(np.asarray(it, np.float32))
        subs.append(out[:, :N_ELEMENTS])
        matched.append(out[:, A_MATCHED].astype(bool))
        offs.append(offs[-1] + len(mz))
    sub = np.concatenate(subs)
    return {"spec_id": spec.astype(np.int64), "peak_off": np.asarray(offs, np.int64), "mz": np.concatenate(mzs),
            "intensity": np.concatenate(ints), "sub": sub, "matched": np.concatenate(matched),
            "heavy": heavy_keys(sub.astype(np.int64), ELEMENT_INDEX["H"]), "ce": ce.astype(np.float32),
            "precursor_mz": prec.astype(np.float64)}


@njit
def _keep(frag_off, frag_formula, formula_off, formulas, frag_lo, frag_hi, frag_cuts, recs, groups, dict_off, dict_keys,
          h_index, out_off):
    """Pass 1 (count, out arrays None) / pass 2: per candidate the fragments whose heavy formula is in its group's
    dictionary."""
    n = 0
    for i in range(len(recs)):
        r = recs[i]
        g = groups[i]
        keys = dict_keys[dict_off[g]:dict_off[g + 1]]
        f0 = formula_off[r]
        for j in range(frag_off[r], frag_off[r + 1]):
            v = formulas[f0 + frag_formula[j]]
            k = _heavy_key(v, h_index)
            at = np.searchsorted(keys, k)
            if at < len(keys) and keys[at] == k:
                n += 1
        out_off[i + 1] = n
    return n


@njit
def _fill(frag_off, frag_formula, formula_off, formulas, frag_lo, frag_hi, frag_cuts, recs, groups, dict_off, dict_keys,
          h_index, out_off, o_heavy, o_h, o_cuts, o_lo, o_hi):
    for i in range(len(recs)):
        r = recs[i]
        g = groups[i]
        keys = dict_keys[dict_off[g]:dict_off[g + 1]]
        f0 = formula_off[r]
        n = out_off[i]
        for j in range(frag_off[r], frag_off[r + 1]):
            v = formulas[f0 + frag_formula[j]]
            k = _heavy_key(v, h_index)
            at = np.searchsorted(keys, k)
            if at < len(keys) and keys[at] == k:
                o_heavy[n] = dict_off[g] + at  # global dictionary id
                o_h[n] = v[h_index]
                o_cuts[n] = frag_cuts[j]
                o_lo[n] = frag_lo[j]
                o_hi[n] = frag_hi[j]
                n += 1


def _runs(starts: np.ndarray, stops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sorted ranges merged where one ends where the next starts (one madvise a run, not a record)."""
    new = np.concatenate([[True], starts[1:] != stops[:-1]])
    first = np.flatnonzero(new)
    last = np.concatenate([first[1:] - 1, [len(starts) - 1]])
    return starts[first], stops[last]


PACK_CHUNK = 32768  # candidates a pass: their record ranges are announced, then read (~1 GB of fragments)


def prefetch(cols: dict, recs: np.ndarray, names: tuple[str, ...]) -> None:
    """Columns `names` of records `recs` (sorted): random access (a fault reads its page alone, no readahead into
    records between them), with the records' own ranges announced (MADV_WILLNEED)."""
    from casmi.cache import random_access, read_ahead
    from casmi.molstore import GROUPS

    for group, columns in GROUPS.items():
        wanted = [c for c in columns if c in names]
        if group is None or not wanted:
            continue
        off = np.asarray(cols[group])
        a, b = _runs(off[recs], off[recs + 1])
        for name in wanted:
            random_access(cols[name])
            read_ahead(cols[name], a, b)


def pack_fragments(cols: dict, recs: np.ndarray, cg: np.ndarray, dict_off: np.ndarray, dict_keys: np.ndarray,
                   h_index: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """`_keep` / `_fill` over chunks of candidates (records ascending), each chunk's ranges read ahead first."""
    names = ("frag_formula", "formulas", "frag_lo", "frag_hi", "frag_cuts")
    parts, counts = [], []
    for i in range(0, len(recs), PACK_CHUNK):
        r, g = recs[i:i + PACK_CHUNK], cg[i:i + PACK_CHUNK]
        prefetch(cols, r, names)
        off = np.zeros(len(r) + 1, np.int64)
        args = (np.asarray(cols["frag_off"]), np.asarray(cols["frag_formula"]), np.asarray(cols["formula_off"]),
                np.asarray(cols["formulas"]), np.asarray(cols["frag_lo"]), np.asarray(cols["frag_hi"]),
                np.asarray(cols["frag_cuts"]), r, g, dict_off, dict_keys, h_index, off)
        n = _keep(*args)
        o = {"heavy": np.zeros(n, np.int32), "h": np.zeros(n, np.int8), "cuts": np.zeros(n, np.int8),
             "lo": np.zeros(n, np.uint64), "hi": np.zeros(n, np.uint64)}
        _fill(*args, o["heavy"], o["h"], o["cuts"], o["lo"], o["hi"])
        parts.append(o)
        counts.append(np.diff(off))
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return out, np.concatenate([[0], np.cumsum(np.concatenate(counts))])


def main() -> None:
    from casmi import usage
    from casmi.chem import ELEMENT_INDEX
    from casmi.e2s.isomers import IsomerStore
    from casmi.molstore import mol_cache

    start = time.monotonic()
    report: dict = {}
    with usage.Scope() as scope:
        t = pl.read_parquet(OUT / "truths.parquet")
        p = t.filter(pl.col("tier") == "P")
        p = p.sample(min(P_SAMPLE, len(p)), seed=SEED)
        t = pl.concat([t.filter(pl.col("tier") != "P"), p]).filter(pl.col("group") >= 0).sort("mol_id")
        q, meta = queries(t)
        d = folds(q.filter(pl.col("tier") == "D"))
        q = q.join(d.select("mol_id", "fold", "series", "nn_train"), on="mol_id", how="left")
        # widening truths: nearest Tanimoto to any D truth (all D trains in the widening read)
        bits_all, bits_d = fingerprints(q), fingerprints(q.filter(pl.col("tier") == "D"))
        nn_d = tanimoto_matrix(bits_all, bits_d)
        nn_d[nn_d > 0.9999] = 0  # a D truth itself
        q = q.with_columns(nn_D=pl.Series(nn_d.max(1).astype(np.float32))).with_row_index("qid")
        report["queries"] = q.group_by("tier").len().sort("tier").rows()
        report["folds"] = q.filter(pl.col("tier") == "D").group_by("fold").len().sort("fold").rows()
        peaks = annotate_peaks(meta, q)
        np.savez(OUT / "peaks.npz", **peaks)
        report["spectra"], report["peaks"] = len(peaks["spec_id"]), len(peaks["mz"])
        w = np.sqrt(peaks["intensity"])
        report["matched_sqrt_share"] = float((w * peaks["matched"]).sum() / w.sum())
        q.write_parquet(OUT / "queries.parquet")

        # candidate lists
        store = IsomerStore.open(unmasked=True)
        lists = []
        for qid, g, row, smiles in q.select("qid", "group", "row", "smiles").iter_rows():
            rows = np.arange(store.group_off[g], store.group_off[g] + store.group_rep[g], dtype=np.int64)
            part = pl.DataFrame({"qid": np.full(len(rows), qid, np.uint32), "row": rows, "is_true": rows == row})
            if row < 0:
                part = pl.concat([part, pl.DataFrame({"qid": [qid], "row": [-1 - qid], "is_true": [True]},
                                                     schema=part.schema)])
            lists.append(part)
        lists = pl.concat(lists)
        cands = lists.select("row").unique().sort("row")
        smiles = [None] * len(cands)
        db = cands["row"].to_numpy()
        db_smiles = store.smiles(db[db >= 0])
        extra = dict(zip((-1 - q.filter(pl.col("row") < 0)["qid"].cast(pl.Int64)).to_list(),
                         q.filter(pl.col("row") < 0)["smiles"].to_list(), strict=True))
        smiles = [extra[r] for r in db[db < 0].tolist()] + db_smiles  # rows sorted: negatives first
        cands = cands.with_columns(smiles=pl.Series(smiles, dtype=pl.String),
                                   group=pl.Series(np.where(db >= 0, store.group_of(np.maximum(db, 0)), -1)))
        # a truth outside the store: its group is its query's
        fix = dict(zip((-1 - q.filter(pl.col("row") < 0)["qid"].cast(pl.Int64)).to_list(),
                       q.filter(pl.col("row") < 0)["group"].to_list(), strict=True))
        cands = cands.with_columns(group=pl.when(pl.col("row") < 0).then(pl.col("row").replace_strict(fix, default=-1))
                                   .otherwise(pl.col("group")))
        report["lists_rows"], report["candidates"] = len(lists), len(cands)
        t0 = time.monotonic()
        cache = mol_cache()
        recs = cache.rows(cands["smiles"], workers=8)
        report["records_seconds"] = time.monotonic() - t0
        # candidates in record order: every pass below then reads the record store front to back
        cands = cands.with_columns(rec=pl.Series(recs)).sort("rec")
        recs = cands["rec"].to_numpy()
        cands.write_parquet(OUT / "cands.parquet")
        lists.join(cands.select("row", pl.int_range(pl.len()).alias("cand")), on="row").sort("qid", "row").write_parquet(OUT / "lists.parquet")

        # group dictionaries of heavy formulas from every annotated peak of the group's truths
        sp_q = dict(zip(meta["spec_id"].to_list(), meta["mol_id"].to_list(), strict=True))
        group_of_mol = dict(zip(q["mol_id"].to_list(), q["group"].to_list(), strict=True))
        pk_spec = np.repeat(np.arange(len(peaks["spec_id"])), np.diff(peaks["peak_off"]))
        pk_group = np.array([group_of_mol[sp_q[s]] for s in peaks["spec_id"].tolist()], np.int64)[pk_spec]
        keep = peaks["matched"]
        gk = pl.DataFrame({"group": pk_group[keep], "heavy": peaks["heavy"][keep]}).unique().sort("group", "heavy")
        groups = np.unique(cands["group"].to_numpy())
        gidx = {g: i for i, g in enumerate(groups.tolist())}
        counts = gk.group_by("group").len()
        cnt = np.zeros(len(groups), np.int64)
        for g, n in counts.iter_rows():
            cnt[gidx[g]] = n
        dict_off = np.concatenate([[0], np.cumsum(cnt)])
        dict_keys = np.zeros(dict_off[-1], np.int64)
        for (g,), part in gk.group_by(["group"], maintain_order=True):
            i = gidx[g]
            dict_keys[dict_off[i]:dict_off[i + 1]] = part["heavy"].to_numpy()
        cols = cache.columns()
        cg = np.array([gidx[g] for g in cands["group"].to_list()], np.int64)
        recs = recs.astype(np.int64)
        o, out_off = pack_fragments(cols, recs, cg, dict_off, dict_keys, ELEMENT_INDEX["H"])
        n = int(out_off[-1])
        a_off, b_off = np.asarray(cols["atom_off"]), np.asarray(cols["bond_off"])
        a_len, b_len = a_off[recs + 1] - a_off[recs], b_off[recs + 1] - b_off[recs]
        atom_off = np.concatenate([[0], np.cumsum(a_len)])
        bond_off = np.concatenate([[0], np.cumsum(b_len)])
        a_idx = np.concatenate([np.arange(a_off[r], a_off[r + 1]) for r in recs.tolist()])
        b_idx = np.concatenate([np.arange(b_off[r], b_off[r + 1]) for r in recs.tolist()])
        pack = OUT / "pack"
        pack.mkdir(exist_ok=True)
        np.save(pack / "atom_off.npy", atom_off)
        np.save(pack / "atom_feat.npy", np.asarray(cols["atom_feat"][a_idx]))
        np.save(pack / "bond_off.npy", bond_off)
        np.save(pack / "bonds.npy", np.asarray(cols["bonds"][b_idx]))
        np.save(pack / "bond_feat.npy", np.asarray(cols["bond_feat"][b_idx]))
        np.save(pack / "frag_off.npy", out_off)
        for k, v in o.items():
            np.save(pack / f"frag_{k}.npy", v)
        np.save(pack / "status.npy", np.asarray(cols["status"][recs]))
        np.save(pack / "group_ids.npy", groups)
        np.save(pack / "dict_off.npy", dict_off)
        np.save(pack / "dict_keys.npy", dict_keys)
        report.update(kept_fragments=int(n), atoms=int(atom_off[-1]), bad_status=int((np.asarray(cols["status"][recs]) == 2).sum()),
                      seconds=time.monotonic() - start, main=usage.process())
    report["scope"] = scope.report()
    (OUT / "prepare.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
