"""T1: do the existing readers associate measured spectra with their own structure among measured same-formula isomers?

Pairs (A, B): A is a non-C1 eval query's truth (its metric-key IK14 row in the c2-rank group), B a measured corpus
molecule of the same formula whose spectra form one of the query's background bags (c2-rank `background/`: adduct-
matched, tier 1 same adduct per slot, tier 2 polarity) and whose IK14 is a row of the same group. Cells s(S_X, G)
for X, G in {A, B} come from the cached scores of that run (writer = c2's served reader, fwd_ll = F v2's summed
log-likelihood over the bag's spectra); no re-encoding.

Readouts per pair (ties count .5):
- row_A   AA > AB  (rank the truth over the measured rival on the query spectrum: what serving needs)
- row_B   BB > BA
- col_A   AA > BA  (A prefers its own spectrum: what a column term trains; free of any structure offset b(G))
- inter   AA + BB > AB + BA  (free of both b(G) and a(S); the 2x2 assignment)
Raw and centred readers differ only in the rows: centring subtracts a per-(query, structure) normaliser (c2-rank's
background mean `-mean` or log-mean-exp `-lme`, or c2's own prior head for `pmi`), which cancels in col and inter.
A column-trained readout needs a trained head (T2, GPU): not available here, so T1 cannot yet separate my design
from Astra's on the column arm; it reads the offset-free capacity the existing readers already have.

References on the same pairs:
- spectral similarity `ref`: s(S, G) = max entropy similarity (0.01 Da) of S's spectra to G's other corpus spectra,
  excluding S_A and S_B and every mirror copy of them (casmi.data.mirrors group map, rule n>=4, m/z 1e-3,
  icos .99). A library lookup reader; defined when both A and B have such spectra.
- metadata probe `meta`: s(S, G) = share of S's spectra whose library holds another (non-copy) spectrum of G.
  Reads acquisition provenance only; an inter well above .5 means the 2x2 is partly readable without the peaks.

Strata: pool; clean (B is an eval molecule: neither cell of B was trained on) vs train-B (S_B and B were in c2/F
training, so BB and BA are contaminated; row_A and col_A's AA stay on held-out S_A, but AB / BA involve a trained
structure); copy (any spectrum of S_A or S_B has a mirror copy anywhere in the library store); Morgan Tanimoto band.
Weights: each query 1 split over its pairs (N_eff reported), CIs by formula-cluster bootstrap (1,000 draws).

Predictions (written before running) [G]:
- Pairs: non-C1 with B in group ~3.9k (pub ~3.0k, e180 ~1.0k), clean ~200 (pub ~190, e180 8, np ~0-10).
- writer: inter .85, col_A .80, row_A raw .70, row_A -mean .55, pmi .65 (clean pub). At Tanimoto >= .5, inter <= .70
  (DESIGN P1).
- fwd_ll: inter .75, row_A raw .60.
- ref: coverage of both ~.5 of clean pairs; inter .85, row_A .80. meta inter .55-.65.
- Decision (DESIGN T1): writer inter within .05 of ref -> spectrum reading is not the bottleneck on measured pairs
  (the gap is transport to unmeasured rivals); writer inter near .5 -> spectrum reading is missing.
Run 2 (red team): query weights were computed before splitting into cells, down-weighting a query's clean pairs by
its train-B bags (fixed: each query weighs 1 within its cell); `ref` counts same-library references, which read
provenance (added `xref`, other libraries only); B a C1 eval molecule is clean for c2 but not for F (split `clean-c2`).
Cost: ~3-5 CPU-min (similarities: ~1e5 entropy calls), no GPU. Peak RSS ~0.8 GB (score cells filtered per file;
minimum ~0.3 GB: the needed cells, the bags, the spectrum store's offsets and meta).
"""

import glob
import json

import numpy as np
import polars as pl

from casmi.chem import morgan_cache
from casmi.spectra import SpectrumStore
from casmi.spectral import entropy_similarity
from casmi.usage import Scope, process

ROOT = "/home/marvin/Documents/repositories/casmi"
BG = f"{ROOT}/data/tmp/c2rank_20261119/background"
OUT = f"{ROOT}/data/tmp/rethink_20261120"
MIRROR = glob.glob(f"{ROOT}/data/library/mirrors/v1_build0.005_tol0.001_icos0.99_n4_prec1.5/mz.npy.*/group.npy")[0]
READERS = ["writer", "fwd_ll"]


def packed(smiles: list[str]) -> np.ndarray:
    cache = morgan_cache()
    rows = cache.rows(pl.Series(smiles), workers=8)
    idx, _, off = cache.arrays()
    out = np.zeros((len(rows), 32), np.uint64)
    for i, r in enumerate(rows):
        b = idx[off[r]:off[r + 1]].astype(np.int64)
        np.bitwise_or.at(out[i], b >> 6, np.left_shift(np.uint64(1), (b & 63).astype(np.uint64)))
    return out


def cells(pairs: pl.DataFrame) -> pl.DataFrame:
    """Raw reader values for the four cells of every pair (only the needed (bid, ik14) rows are read)."""
    need = pl.concat([pairs.select(bid="bid0", ik14="A"), pairs.select(bid="bid0", ik14="B"),
                      pairs.select(bid="bid", ik14="A"), pairs.select(bid="bid", ik14="B")]).unique()
    parts = [pl.scan_parquet(p).join(need.lazy(), on=["bid", "ik14"], how="semi").collect()
             for p in sorted(glob.glob(f"{BG}/scores_*.parquet"))]
    sc = pl.concat(parts).unique(["bid", "ik14"])
    out = pairs
    for tag, bid, g in (("AA", "bid0", "A"), ("AB", "bid0", "B"), ("BA", "bid", "A"), ("BB", "bid", "B")):
        out = out.join(sc.select(pl.col("bid").alias(bid), pl.col("ik14").alias(g),
                                 *[pl.col(r).alias(f"{r}_{tag}") for r in READERS]), on=[bid, g], how="left")
    return out


def references(pairs: pl.DataFrame, st: SpectrumStore, group: np.ndarray) -> pl.DataFrame:
    """ref and meta cells: S's spectra against G's other non-copy corpus spectra."""
    gsize = np.bincount(group, minlength=len(group))
    by_mol = (pl.DataFrame({"mol": st.mol_id}).with_row_index("sid").group_by("mol").agg("sid"))
    spec_of = dict(zip(by_mol["mol"].to_list(), by_mol["sid"].to_list(), strict=True))
    sim_cache: dict[tuple[int, int], float] = {}

    def sim(a: int, b: int) -> float:
        k = (a, b) if a < b else (b, a)
        if k not in sim_cache:
            ma, ia = st.peaks(a)
            mb, ib = st.peaks(b)
            sim_cache[k] = entropy_similarity(np.asarray(ma), np.asarray(ia), np.asarray(mb), np.asarray(ib), tol_da=0.01)
        return sim_cache[k]

    rec = []
    for sa, sb, ma, mb in pairs.select("SA", "SB", "molA", "molB").iter_rows():
        used = np.asarray(sa + sb, np.int64)
        banned = set(group[used].tolist())  # copy groups of S_A and S_B: a member is the same deposit
        copy = bool((gsize[group[used]] > 1).any())
        ref = {g: [s for s in spec_of.get(mol, []) if group[s] not in banned] for g, mol in (("A", ma), ("B", mb))}
        row = {"copy": copy, "nrefA": len(ref["A"]), "nrefB": len(ref["B"])}
        for x, S in (("A", sa), ("B", sb)):
            for g in ("A", "B"):
                R = ref[g]
                row[f"ref_{x}{g}"] = max((sim(s, r) for s in S for r in R), default=None) if R else None
                # cross-library only: a molecule's other spectra in the query's own library are often one deposit
                # at other energies or replicates (not caught by the copy rule) and read as provenance
                row[f"xref_{x}{g}"] = max((sim(s, r) for s in S for r in R if st.lib_id[r] != st.lib_id[s]), default=None)
                libs = set(st.lib_id[R].tolist())
                row[f"meta_{x}{g}"] = float(np.mean([st.lib_id[s] in libs for s in S]))
        rec.append(row)
    return pairs.hstack(pl.DataFrame(rec, infer_schema_length=None))


def readouts(t: pl.DataFrame) -> pl.DataFrame:
    def gt(a: pl.Expr, b: pl.Expr) -> pl.Expr:
        return pl.when(a.is_null() | b.is_null()).then(None).when(a > b).then(1.0).when(a == b).then(0.5).otherwise(0.0)

    ex = {}
    for r in READERS + ["ref", "xref", "meta"]:
        AA, AB, BA, BB = (pl.col(f"{r}_{c}") for c in ("AA", "AB", "BA", "BB"))
        ex[f"{r}.inter"] = gt(AA + BB, AB + BA)
        ex[f"{r}.col_A"] = gt(AA, BA)
        ex[f"{r}.row_A"] = gt(AA, AB)
        ex[f"{r}.row_B"] = gt(BB, BA)
    for r in READERS:
        AA, AB, BA, BB = (pl.col(f"{r}_{c}") for c in ("AA", "AB", "BA", "BB"))
        for c in ("mean", "lme"):
            nA, nB = pl.col(f"n_{r}-{c}_A"), pl.col(f"n_{r}-{c}_B")
            ex[f"{r}-{c}.row_A"] = gt(AA - nA, AB - nB)
            ex[f"{r}-{c}.row_B"] = gt(BB - nB, BA - nA)
    ex["writer-pmi.row_A"] = gt(pl.col("writer_AA") - pl.col("prior_A"), pl.col("writer_AB") - pl.col("prior_B"))
    ex["writer-pmi.row_B"] = gt(pl.col("writer_BB") - pl.col("prior_B"), pl.col("writer_BA") - pl.col("prior_A"))
    return t.with_columns(**ex)


def summarise(t: pl.DataFrame, cols: list[str], by: list[str], rng: np.random.Generator) -> pl.DataFrame:
    out = []
    for key, g in t.group_by(by, maintain_order=True):
        g = g.with_columns(w=1.0 / pl.len().over("qid"))  # each query weighs 1 within the cell
        w = g["w"].to_numpy()
        fam = g["tf"].to_numpy()
        uf, inv = np.unique(fam, return_inverse=True)
        row = dict(zip(by, key, strict=True)) | {
            "pairs": g.height, "queries": g["qid"].n_unique(), "mol_pairs": g.select(pl.min_horizontal("molA", "molB").alias("lo"),
                                                                                       pl.max_horizontal("molA", "molB").alias("hi")).n_unique(),
            "formulas": len(uf), "n_eff": round(float(w.sum() ** 2 / (w ** 2).sum()), 1)}
        draws = rng.integers(0, len(uf), size=(1000, len(uf)))
        counts = np.stack([np.bincount(d, minlength=len(uf)) for d in draws])  # (1000, families)
        for c in cols:
            v = g[c].to_numpy().astype(np.float64)
            ok = np.isfinite(v)
            if ok.sum() == 0:
                row[c] = None
                continue
            m = float((w[ok] * v[ok]).sum() / w[ok].sum())
            fw = np.bincount(inv[ok], weights=w[ok], minlength=len(uf))
            fv = np.bincount(inv[ok], weights=w[ok] * v[ok], minlength=len(uf))
            bw, bv = counts @ fw, counts @ fv
            lo, hi = np.quantile(bv[bw > 0] / bw[bw > 0], [0.05, 0.95])
            row[c] = f"{m:.3f} [{lo:.2f},{hi:.2f}] n{int(ok.sum())}"
        out.append(row)
    return pl.DataFrame(out).sort(by)


def main() -> None:
    scope = Scope()
    q = (pl.read_parquet(f"{ROOT}/data/splits/queries.parquet", columns=["mol_id", "pool", "cls", "key", "spectra", "formula"])
         .with_row_index("qid").select(pl.col("qid").cast(pl.Int64), "pool", "cls", A=pl.col("key").str.slice(0, 14),
                                       molA="mol_id", tf="formula"))
    c1_mols = q.filter(pl.col("cls") == "C1")["molA"].unique().implode()
    bags = pl.read_parquet(f"{BG}/bags.parquet")
    rows = pl.read_parquet(f"{BG}/rows.parquet", columns=["qid", "ik14", "smiles", "c2_prior"]).with_columns(pl.col("qid").cast(pl.Int64))
    cen = pl.read_parquet(f"{BG}/centred.parquet", columns=["qid", "ik14"] + [f"{r}{s}" for r in READERS for s in ("", "-mean", "-lme")])
    norm = cen.select(pl.col("qid").cast(pl.Int64), "ik14",
                      *[(pl.col(r) - pl.col(f"{r}-{c}")).alias(f"n_{r}-{c}") for r in READERS for c in ("mean", "lme")])
    own = bags.filter(pl.col("bag") == 0).select("qid", bid0="bid", SA="spectra")
    pairs = (bags.filter(pl.col("bag") > 0).select("qid", "bid", "tier", "eval_mol", B="bag_ik14", molB="mol_id", SB="spectra")
             .join(q, on="qid").filter(pl.col("cls") != "C1").join(own, on="qid")
             .join(rows.select("qid", A="ik14"), on=["qid", "A"], how="semi")
             .join(rows.select("qid", B="ik14"), on=["qid", "B"], how="semi"))
    print("pairs", pairs.height, process(), flush=True)
    t = cells(pairs)
    for g in ("A", "B"):
        t = t.join(norm.rename({c: f"{c}_{g}" for c in norm.columns if c.startswith("n_")}).rename({"ik14": g}), on=["qid", g], how="left")
        t = t.join(rows.select("qid", pl.col("ik14").alias(g), pl.col("c2_prior").alias(f"prior_{g}"),
                               pl.col("smiles").alias(f"smi_{g}")), on=["qid", g], how="left")
    print("cells", t.height, process(), flush=True)
    st = SpectrumStore()
    group = np.load(MIRROR, mmap_mode="r")
    t = references(t, st, np.asarray(group))
    print("references", process(), flush=True)
    fa, fb = packed(t["smi_A"].to_list()), packed(t["smi_B"].to_list())
    inter = np.bitwise_count(fa & fb).sum(1)
    tan = inter / np.maximum(np.bitwise_count(fa).sum(1) + np.bitwise_count(fb).sum(1) - inter, 1)
    t = readouts(t.with_columns(tan=pl.Series(tan))).with_columns(
        band=pl.col("tan").cut([0.5, 0.7], labels=["<.5", ".5-.7", ">=.7"]).cast(pl.String),
        # a C1 eval molecule's structure (and its non-query spectra) stay in F's training; c2 holds every query key out
        split=pl.when(pl.col("eval_mol") & ~pl.col("molB").is_in(c1_mols)).then(pl.lit("clean"))
        .when("eval_mol").then(pl.lit("clean-c2")).otherwise(pl.lit("train-B")),
        refs=(pl.col("nrefA") > 0) & (pl.col("nrefB") > 0))
    t.drop("SA", "SB").write_parquet(f"{OUT}/t1_pairs.parquet")
    rng = np.random.default_rng(0)
    pl.Config.set_tbl_rows(100)
    pl.Config.set_tbl_cols(40)
    pl.Config.set_tbl_width_chars(400)
    pl.Config.set_fmt_str_lengths(40)
    main_cols = ["writer.inter", "writer.col_A", "writer.row_A", "writer-mean.row_A", "writer-lme.row_A", "writer-pmi.row_A",
                 "fwd_ll.inter", "fwd_ll.col_A", "fwd_ll.row_A", "fwd_ll-mean.row_A", "ref.inter", "ref.row_A", "xref.inter", "xref.row_A",
                 "meta.inter", "meta.row_A"]
    res = {}
    for name, f, by in (("by split x pool", pl.lit(True), ["split", "pool"]),
                        ("no-copy pairs, by split x pool", ~pl.col("copy"), ["split", "pool"]),
                        ("pairs with references for A and B, by split x pool", pl.col("refs"), ["split", "pool"]),
                        ("by split x Tanimoto band", pl.lit(True), ["split", "band"]),
                        ("pairs with a cross-library reference, by split x band", pl.col("xref.inter").is_not_null(), ["split", "band"]),
                        ("pairs with a cross-library reference, by split x pool", pl.col("xref.inter").is_not_null(), ["split", "pool"]),
                        ("by split x tier", pl.lit(True), ["split", "tier"])):
        s = summarise(t.filter(f), main_cols, by, rng)
        print(name)
        print(s)
        res[name] = s.to_dicts()
    row_b = ["writer.row_B", "writer-mean.row_B", "writer-pmi.row_B", "fwd_ll.row_B", "fwd_ll-mean.row_B", "ref.row_B", "xref.row_B", "meta.row_B"]
    s = summarise(t, row_b, ["split", "pool"], rng)
    print("row_B (rank B over A on S_B)")
    print(s)
    res["row_B"] = s.to_dicts()
    rep = scope.report()
    print(process(), rep)
    with open(f"{OUT}/t1.json", "w") as f:
        json.dump({"tables": res, "scope": rep}, f, indent=1, default=str)


if __name__ == "__main__":
    main()
