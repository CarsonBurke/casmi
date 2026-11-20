"""The two ceilings of piece assembly on the series-held-out panel (hold-out v3, `data/aligned/holdouts/novel_z.parquet`).

1. Piece coverage: cut each held-out truth at its eligible bonds (`casmi.structure.pieces`); is each piece held by
   some vocabulary structure (the isomer store's 90.8M database rows, plus the writer's training molecules under
   the hold-out) outside the truth's series? `scan` records, per (piece, truth), the vocabulary rows holding the
   piece by their Morgan Tanimoto to the truth and whether they share its skeleton, so "outside the series" is read
   at every threshold afterwards.
2. Attachment ambiguity (`attach`): the distinct metric keys the valid one-bond joins of the true pieces make, and
   the truth's RR among them, uniform and under a spectrum-free site prior fitted on training joins (`prior`).

    python -m casmi.studies.assembly_ceiling targets            # truths' pieces, the target tables (CPU, minutes)
    python -m casmi.studies.assembly_ceiling scan --part db     # the database rows (8 numba threads)
    python -m casmi.studies.assembly_ceiling scan --part train  # training molecules that are no database row
    python -m casmi.studies.assembly_ceiling profile --rows 200000
    python -m casmi.studies.assembly_ceiling cover              # held flags per cut and per truth
    python -m casmi.studies.assembly_ceiling attach             # every join of the true pieces (8 workers)
    python -m casmi.studies.assembly_ceiling prior_data         # training joins for the site prior (8 workers)
    python -m casmi.studies.assembly_ceiling prior              # fit the site prior (torch, CPU)
    python -m casmi.studies.assembly_ceiling combine            # held x RR per query, hidden translation

Every stage takes `--panel z|m4|m4db` (`use_panel`); M4's vocabulary scan is `scan --part world --panel m4`.

Scratch and outputs: `OUT` (data/tmp/assembly_20261119/).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data/tmp/assembly_20261119"
NOVEL_Z = ROOT / "data/aligned/holdouts/novel_z.parquet"
CORPUS = ROOT / "data/corpus/structures.parquet"
PACK_MOLECULES = ROOT / "data/aligned/wpack2/molecules.parquet"
ANCHOR_FP = ROOT / "data/e2s/isomers/anchors/fp.npy"
STORE = ROOT / "data/e2s/isomers"
READ_ROWS = ROOT / "data/tmp/aligned_20261116/agents/novel-read/read_rows.parquet"
# The realistic panel (`--panel m4`): natural products first reported after 2017 (mmp study's `target` group) against
# the 2017 world (the grammar's NP seed world, 324,191 structures), the macro audit's M4 set.
MMP = ROOT / "data/tmp/mmp_20261109"
PANEL = "z"
VOCAB_PARTS = {"z": ("db", "train"), "m4": ("world",), "m4db": ("db",)}


def use_panel(name: str) -> None:
    """Point every stage at a panel: clean z (`z`, outputs in OUT), M4 against the 2017 world (`m4`, OUT/m4) or
    M4 against the whole database (`m4db`, OUT/m4db: an upper bracket, since the database holds post-2017
    structures; only the series exclusion and the skeleton keep a truth's own relatives out)."""
    global OUT, PANEL
    PANEL, OUT = name, (ROOT / "data/tmp/assembly_20261119") / ("" if name == "z" else name)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _world() -> pl.DataFrame:
    return pl.read_parquet(MMP / "world/mols-*.parquet", columns=["key", "canonical"])


def truths() -> pl.DataFrame:
    return _truths_z() if PANEL == "z" else _truths_m4()  # m4, m4db


def _truths_m4() -> pl.DataFrame:
    """The 3,000 post-2017 NPs of the mmp sample, minus those whose key the 2017 world holds (14); SMILES are the
    standardised drawings the world is drawn in. `exchanged`: one marked exchange from a world structure."""
    s = pl.read_parquet(MMP / "sample.parquet").filter(pl.col("group") == "target")
    s = s.filter(~pl.col("key").is_in(_world()["key"].implode()))
    return (s.select(pl.col("id").cast(pl.Int64).alias("mol_id"), "key", pl.col("canonical").alias("smiles"),
                     pl.col("nn_tanimoto").cast(pl.Float64).alias("nn_world"), "exchanged", "cores", "heavy")
            .sort("mol_id").with_row_index("t"))


def _morgan(smiles: pl.Series) -> np.ndarray:
    """Packed Morgan r2/2048 bits of `smiles` (the isomer store's and `morgan_fingerprints`' layout) from the shared
    cache (`chem.morgan_cache`)."""
    from casmi.chem import morgan_cache, pack_morgan

    cache = morgan_cache()
    rows = cache.rows(smiles, workers=4)
    idx, _, off = cache.arrays()
    return pack_morgan(idx, off, rows.astype(np.int64))


def _corpus_smiles(mol_ids: pl.Series, extra: list[str] = ()) -> pl.DataFrame:
    """(mol_id, *extra, smiles) of corpus molecules `mol_ids`, read with the filter pushed into the scan."""
    ids = mol_ids.cast(pl.Int64).implode()
    return (pl.scan_parquet(CORPUS).select("mol_id", *extra, "smiles")
            .filter(pl.col("mol_id").cast(pl.Int64).is_in(ids)).collect()
            .with_columns(pl.col("mol_id").cast(mol_ids.dtype)))


def _truths_z() -> pl.DataFrame:
    """The hold-out's structures (1,647) with their corpus SMILES and metric key."""
    z = pl.read_parquet(NOVEL_Z).filter(pl.col("kind") == "structure")
    corpus = _corpus_smiles(z["mol_id"], ["key"]).rename({"key": "corpus_key"})
    t = z.join(corpus, on="mol_id", how="left", maintain_order="left").sort("mol_id")
    assert t["smiles"].null_count() == 0 and (t["key"] == t["corpus_key"]).all()
    return t.drop("corpus_key").with_row_index("t")


def held_keys() -> set[str]:
    """Every key the hold-out removes from training: structures, twins, prior variants."""
    z = pl.read_parquet(NOVEL_Z).filter(pl.col("kind").is_in(["structure", "twin", "prior_variant"]))
    return set(z["key"].to_list())


def targets() -> dict:
    """Every piece of every truth (`truth_pieces.parquet`) and the scan's target tables (`targets.npz`)."""
    from casmi.structure.digests import ATOMIC_NUMBER
    from casmi.structure.pieces import bits_of, enumerate_pieces, graph_of

    OUT.mkdir(parents=True, exist_ok=True)
    t = truths()
    sid, skel = graph_rows(t["smiles"])
    cols = _columns()
    parts = []
    for i, r in enumerate(sid.tolist()):
        g = graph_of(cols, r)
        info, masks, mh, dig, rdig = enumerate_pieces(*g, 2, ATOMIC_NUMBER)
        n_atoms = (np.bitwise_count(masks[:, 0]) + np.bitwise_count(masks[:, 1])).astype(np.int16)
        parts.append(pl.DataFrame({"t": np.full(len(info), i, np.uint32), "piece": np.arange(len(info), dtype=np.uint32),
                                   "kind": info[:, 0].astype(np.int8), "b1": info[:, 1].astype(np.int16),
                                   "b2": info[:, 2].astype(np.int16), "c1": info[:, 3].astype(np.int16),
                                   "c2": info[:, 4].astype(np.int16), "heavy": n_atoms, "mask0": masks[:, 0],
                                   "mask1": masks[:, 1], "mh": mh, "dig": dig, "rdig": rdig,
                                   "n_mol": np.full(len(info), len(g[0]), np.int16)}))
    pieces = pl.concat(parts)
    pieces.write_parquet(OUT / "truth_pieces.parquet")
    t.with_columns(sid=pl.Series(sid), skel=pl.Series(skel)).write_parquet(OUT / "truths.parquet")
    # targets: unrooted digests of every piece (the whole truth too: a check, it must be absent), rooted of sides
    un = pieces.filter(pl.col("dig") != 0).select("dig", "mh", "t")
    ro = pieces.filter((pl.col("kind") == 1) & (pl.col("rdig") != 0)).select(pl.col("rdig").alias("dig"), "mh", "t")
    pairs = pl.concat([un, ro]).unique(["dig", "t"]).sort(["dig", "t"])
    dig = np.unique(pairs["dig"].to_numpy())
    poff = np.append(np.searchsorted(pairs["dig"].to_numpy(), dig), pairs.height).astype(np.int64)
    mh = np.unique(pairs["mh"].to_numpy())
    owner_fp = (np.ascontiguousarray(np.load(ANCHOR_FP, mmap_mode="r")[t["mol_id"].to_numpy()], np.uint64)
                if PANEL == "z" else _morgan(t["smiles"]))
    np.savez(OUT / "targets.npz", tgt_mh=mh, tgt_dig=dig, tgt_poff=poff, pair_owner=pairs["t"].to_numpy().astype(np.int64),
             pair_dig=pairs["dig"].to_numpy(), owner_fp=owner_fp, owner_bits=bits_of(owner_fp), owner_skel=skel)
    report = {"truths": t.height, "pieces": pieces.height, "refused_pieces": int((pieces["dig"] == 0).sum()),
              "digests": len(dig), "pairs": pairs.height, "multisets": len(mh),
              "by_kind": pieces.group_by("kind").len().sort("kind").rows()}
    (OUT / "targets.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


class Accumulator:
    """The scan's per-thread arrays for one target table."""

    def __init__(self, tg: dict, threads: int):
        from casmi.structure.pieces import N_BINS

        P, D = len(tg["pair_owner"]), len(tg["tgt_dig"])
        self.tg, self.threads = tg, threads
        self.hist = np.zeros((threads, P, 2, N_BINS), np.int32)
        self.total = np.zeros((threads, D), np.int64)
        self.sat = np.zeros((P, 2), np.bool_)
        self.witness = np.full(P, -1, np.int64)
        self.stamp_d = np.zeros((threads, D), np.int64)
        self.stamp_p = np.zeros((threads, P), np.int64)
        self.refused = np.zeros(threads, np.int64)
        self.certified = 0

    def open_multisets(self) -> np.ndarray:
        """The target multisets still worth certifying: those with a pair not yet held below the lowest edge by a
        one-cut piece. A settled multiset's later rows change no held flag (only `total`, then a lower bound)."""
        tg = self.tg
        if "pair_mh" not in tg:
            pieces = pl.read_parquet(OUT / "truth_pieces.parquet")
            dm = pl.concat([pieces.select("dig", "mh"), pieces.select(pl.col("rdig").alias("dig"), "mh")]).unique("dig")
            tg["pair_mh"] = pl.DataFrame({"dig": tg["pair_dig"]}).join(dm, on="dig", how="left")["mh"].to_numpy()
        return np.unique(tg["pair_mh"][~self.sat[:, 0]])

    def run(self, cols: dict, rows: np.ndarray, ids: np.ndarray, fps: np.ndarray, skels: np.ndarray,
            tgt_mh: np.ndarray | None = None) -> None:
        from casmi.structure.digests import ATOMIC_NUMBER
        from casmi.structure.pieces import scan

        tg = self.tg
        assert len(rows) == 0 or rows.max() < len(cols["atom_off"]) - 1, "rows past the graph store view"
        out = scan(cols["atom"], cols["atom_off"], cols["bond"], cols["bond_feat"], cols["bond_off"], rows, ids, fps, skels,
                   tg["tgt_mh"] if tgt_mh is None else tgt_mh, tg["tgt_dig"], tg["tgt_poff"], tg["pair_owner"], tg["owner_fp"], tg["owner_bits"],
                   tg["owner_skel"], self.hist, self.total, self.sat, self.witness, self.stamp_d, self.stamp_p,
                   self.refused, ATOMIC_NUMBER)
        self.certified += int(out.sum())

    def save(self, path: Path, extra: dict) -> None:
        np.savez(path, hist=self.hist.sum(0), total=self.total.sum(0), sat=self.sat, witness=self.witness,
                 refused=self.refused.sum(), certified=self.certified)
        path.with_suffix(".json").write_text(json.dumps(extra, indent=1) + "\n")


def _columns() -> dict:
    from casmi.structure.graph import graph_cache

    return {k: np.asarray(v) for k, v in graph_cache().columns().items()}


def _db_arrays() -> tuple[np.ndarray, np.ndarray, int]:
    fp = np.load(STORE / "fp.npy", mmap_mode="r")
    skel = np.load(STORE / "skel.npy", mmap_mode="r")
    return fp, skel, len(skel)


def graph_rows(smiles: pl.Series) -> tuple[np.ndarray, np.ndarray]:
    """Graph store rows (drawn, appended once for structures it lacks) and skeleton digests of `smiles`. The
    skeletons are read from the DigestStore where it holds the row, else computed here (`skeletons(extend=False)`):
    the study keeps no digest, and `sids` would digest every graph row below the largest id it returns."""
    from casmi.structure.digests import skeletons
    from casmi.structure.graph import graph_cache

    rows = graph_cache().rows(smiles, workers=4)
    return rows, skeletons(smiles.to_list(), workers=4, extend=False)


def training_rows() -> pl.DataFrame:
    """The writer's training molecules under the hold-out that are no database row by SMILES: (mol_id, sid, skel)."""
    held = held_keys()
    m = pl.read_parquet(PACK_MOLECULES, columns=["mol_id", "key", "train"]).filter(pl.col("train") & ~pl.col("key").is_in(list(held)))
    m = m.join(_corpus_smiles(m["mol_id"]), on="mol_id", how="left")
    assert m["smiles"].null_count() == 0
    sid, skel = graph_rows(m["smiles"])
    _, _, n_db = _db_arrays()
    return (m.with_columns(sid=pl.Series(sid), skel=pl.Series(skel)).filter(pl.col("sid") >= n_db)
            .select(pl.col("mol_id").cast(pl.Int64), "sid", "skel"))


def run_scan(part: str, chunk: int = 1 << 21, sample: int = 0) -> dict:
    import numba

    from casmi import usage

    threads = numba.config.NUMBA_NUM_THREADS
    tg = dict(np.load(OUT / "targets.npz"))
    acc = Accumulator(tg, threads)
    cols = _columns()
    start = time.time()
    with usage.Scope() as scope:
        if part == "db":
            fp, skel, n = _db_arrays()
            if sample:
                rows = np.sort(np.random.default_rng(0).choice(n, sample, replace=False)).astype(np.int64)
                acc.run(cols, rows, rows, np.ascontiguousarray(fp[rows]), np.ascontiguousarray(skel[rows]))
            else:
                for lo in range(0, n, chunk):
                    hi = min(lo + chunk, n)
                    rows = np.arange(lo, hi, dtype=np.int64)
                    open_mh = acc.open_multisets()
                    acc.run(cols, rows, rows, np.asarray(fp[lo:hi]), np.asarray(skel[lo:hi]), open_mh)
                    log(f"db rows {hi:,}/{n:,}  {time.time() - start:.0f} s  certified {acc.certified:,}  "
                        f"open multisets {len(open_mh):,}  "
                        f"held pairs {int((acc.hist.sum((0, 2, 3)) > 0).sum()):,}")
        elif part == "world":
            w = _world()
            sid, skels = graph_rows(w["canonical"])
            fps = _morgan(w["canonical"])
            cols = _columns()  # after graph_rows: it may have appended rows the earlier view lacks
            acc.run(cols, sid.astype(np.int64), np.arange(len(sid), dtype=np.int64), fps, skels.astype(np.uint64))
            log(f"world rows {len(sid):,}  {time.time() - start:.0f} s  certified {acc.certified:,}")
        else:
            tr = training_rows()
            cols = _columns()  # after graph_rows: it may have appended rows the earlier view lacks
            sid = tr["sid"].to_numpy().astype(np.int64)
            fps = np.ascontiguousarray(np.load(ANCHOR_FP, mmap_mode="r")[tr["mol_id"].to_numpy()], np.uint64)
            skels = tr["skel"].to_numpy().astype(np.uint64)
            # ids past every database row, so the stamps of the two parts never meet
            acc.run(cols, sid, sid, fps, skels)
            log(f"training rows {len(sid):,}  {time.time() - start:.0f} s  certified {acc.certified:,}")
        wall = time.time() - start
    rows_done = sample if sample else (n if part == "db" else len(sid))
    report = {"part": part, "rows": int(rows_done), "threads": threads, "wall_s": wall, "certified": acc.certified,
              "refused": int(acc.refused.sum()), "pairs_held": int((acc.hist.sum((0, 2, 3)) > 0).sum()),
              "scope": scope.report()}
    name = f"scan_{part}" + (f"_sample{sample}" if sample else "")
    acc.save(OUT / f"{name}.npz", report)
    return report


TAUS = ["0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "none"]  # series thresholds: rows at Tanimoto >= tau are the series


def held_pairs() -> np.ndarray:
    """(P, 2 vocabularies, 7 thresholds) bool: pair p's piece is held outside its owner's series by a vocabulary of
    pieces with at most one cut (index 0) or two (1), at each threshold of `TAUS` (the skeleton always counts as
    series)."""
    from casmi.structure.pieces import SKEL_BIN

    hist = sum(np.load(OUT / f"scan_{part}.npz")["hist"].astype(np.int64) for part in VOCAB_PARTS[PANEL])
    below = np.cumsum(hist[:, :, :SKEL_BIN], axis=2)  # rows below each edge: [:, :, b] = bins 0..b
    k1 = below[:, 0, :] > 0
    k2 = (below[:, 0, :] + below[:, 1, :]) > 0
    return np.stack([k1, k2], 1)


def bond_classes(mol, bonds: list[int]) -> list[str]:
    """Chemical class of each eligible bond: glycosidic (anomeric C to an exocyclic O/N), C-glycosidic (anomeric C to
    an exocyclic C; this also takes plain cyclic-ether C-C bonds), ester, amide, ether (other C-O), C-N, C-C, other."""
    from rdkit import Chem

    ri = mol.GetRingInfo()

    def anomeric(x, y) -> bool:
        """x is a sugar-like ring's anomeric carbon: sp3, in a 5- or 6-ring through a non-aromatic ring O, with y
        outside that ring."""
        if (x.GetSymbol() != "C" or x.GetIsAromatic() or x.GetHybridization() != Chem.HybridizationType.SP3
                or not (ri.IsAtomInRingOfSize(x.GetIdx(), 5) or ri.IsAtomInRingOfSize(x.GetIdx(), 6))):
            return False
        if y.IsInRing() and ri.AreAtomsInSameRing(x.GetIdx(), y.GetIdx()):
            return False
        return any(n.GetSymbol() == "O" and not n.GetIsAromatic() and n.IsInRing()
                   and ri.AreAtomsInSameRing(x.GetIdx(), n.GetIdx()) for n in x.GetNeighbors() if n.GetIdx() != y.GetIdx())

    def carbonyl(x) -> bool:
        return x.GetSymbol() == "C" and any(bb.GetBondTypeAsDouble() == 2 and bb.GetOtherAtom(x).GetSymbol() in "OS"
                                            for bb in x.GetBonds())

    out = []
    for b in bonds:
        bd = mol.GetBondWithIdx(b)
        a, c = bd.GetBeginAtom(), bd.GetEndAtom()
        pair = {a.GetSymbol(), c.GetSymbol()}
        carbon = a if a.GetSymbol() == "C" else c
        if (anomeric(a, c) and c.GetSymbol() in "ON") or (anomeric(c, a) and a.GetSymbol() in "ON"):
            out.append("glycosidic")
        elif (anomeric(a, c) and c.GetSymbol() == "C") or (anomeric(c, a) and a.GetSymbol() == "C"):
            out.append("C-glycosidic")
        elif pair == {"C", "O"}:
            out.append("ester" if carbonyl(carbon) else "ether")
        elif pair == {"C", "N"}:
            out.append("amide" if carbonyl(carbon) else "C-N")
        elif pair == {"C"}:
            out.append("C-C")
        else:
            out.append("other")
    return out


def cover() -> dict:
    """Per truth and eligible bond (`cuts.parquet`), and per truth (`cover.parquet`): whether the pieces are held,
    by vocabulary depth and series threshold; one cut (canonical balanced, any, any with the smaller piece >= 3 or
    >= 6 heavy atoms) and two cuts."""
    from rdkit import Chem

    t = pl.read_parquet(OUT / "truths.parquet")
    pieces = pl.read_parquet(OUT / "truth_pieces.parquet")
    tg = np.load(OUT / "targets.npz")
    pairs = pl.DataFrame({"dig": tg["pair_dig"], "t": tg["pair_owner"].astype(np.uint32)}).with_row_index("p")
    held = held_pairs()  # (P, 2, 7)
    ro = pairs.rename({"dig": "rdig", "p": "rp"})
    pieces = (pieces.join(pairs, on=["dig", "t"], how="left").join(ro, on=["rdig", "t"], how="left"))
    sides = pieces.filter(pl.col("kind") == 1)
    # per bond: its two sides (in row order: the first is the side of the bond's first atom)
    a = sides.group_by(["t", "b1"], maintain_order=True).agg(pl.col("p"), pl.col("rp"), pl.col("heavy"), pl.col("c1"),
                                                             pl.col("piece"))
    cuts = a.with_columns(pa=pl.col("p").list.get(0), pb=pl.col("p").list.get(1), ra=pl.col("rp").list.get(0),
                          rb=pl.col("rp").list.get(1), ha=pl.col("heavy").list.get(0), hb=pl.col("heavy").list.get(1),
                          ca=pl.col("c1").list.get(0), cb=pl.col("c1").list.get(1), ia=pl.col("piece").list.get(0),
                          ib=pl.col("piece").list.get(1)).drop("p", "rp", "heavy", "c1", "piece")
    cuts = cuts.with_columns(small=pl.min_horizontal("ha", "hb"))

    def held_of(col: pl.Series) -> np.ndarray:
        p = col.to_numpy()
        ok = ~np.isnan(p.astype(float)) if p.dtype.kind == "f" else np.ones(len(p), bool)
        out = np.zeros((len(p), 2, len(TAUS)), bool)
        out[ok] = held[p[ok].astype(np.int64)]
        return out

    both = held_of(cuts["pa"].fill_null(-1).replace(-1, None).fill_null(0)) & held_of(cuts["pb"].fill_null(0))
    nulls = (cuts["pa"].is_null() | cuts["pb"].is_null()).to_numpy()  # a refused piece: never held
    both[nulls] = False
    rooted = held_of(cuts["ra"].fill_null(0)) & held_of(cuts["rb"].fill_null(0))
    rooted[(cuts["ra"].is_null() | cuts["rb"].is_null()).to_numpy()] = False
    cols = {}
    for k in range(2):
        for j, tau in enumerate(TAUS):
            cols[f"k{k + 1}_t{tau}"] = both[:, k, j]
            cols[f"rooted_k{k + 1}_t{tau}"] = rooted[:, k, j]
    cuts = cuts.with_columns(**{c: pl.Series(v) for c, v in cols.items()})
    # chemical class and canonical tie-break of every bond, from the truth's parse (RDKit once a truth)
    cls, tie = [], []
    for row in t.select("t", "smiles").iter_rows(named=True):
        mol = Chem.MolFromSmiles(row["smiles"])
        ranks = list(Chem.CanonicalRankAtoms(mol))
        bonds = cuts.filter(pl.col("t") == row["t"])["b1"].to_list()
        for b, c in zip(bonds, bond_classes(mol, bonds), strict=True):
            bd = mol.GetBondWithIdx(b)
            cls.append((row["t"], b, c))
            tie.append(tuple(sorted((ranks[bd.GetBeginAtomIdx()], ranks[bd.GetEndAtomIdx()]))))
    ctab = pl.DataFrame({"t": [x[0] for x in cls], "b1": [x[1] for x in cls], "cls": [x[2] for x in cls],
                         "tie": [x[0] * 1000 + x[1] for x in tie]}, schema={"t": pl.UInt32, "b1": pl.Int16, "cls": pl.String, "tie": pl.Int64})
    cuts = cuts.join(ctab, on=["t", "b1"], how="left")
    canon = cuts.sort(["t", "small", "tie"], descending=[False, True, False]).group_by("t", maintain_order=True).first()
    cuts = cuts.with_columns(canonical=pl.struct("t", "b1").is_in(canon.select(pl.struct("t", "b1")).to_series().implode()))
    cuts.write_parquet(OUT / "cuts.parquet")
    # two cuts: middle and both outer sides held
    mids = pieces.filter(pl.col("kind") == 2).select("t", "b1", "b2", "c1", "c2", "p", "heavy")
    side_of = sides.select("t", "b1", "c1", pl.col("p").alias("ps"), pl.col("heavy").alias("hs"))
    # the outer side of b1: the side of b1 whose capped atom is not the middle's
    o1 = (mids.join(side_of, on=["t", "b1"]).filter(pl.col("c1") != pl.col("c1_right"))
          .select("t", "b1", "b2", pl.col("ps").alias("p1"), pl.col("hs").alias("h1")))
    side2 = side_of.rename({"b1": "b2", "c1": "cs"})
    o2 = (mids.join(side2, on=["t", "b2"]).filter(pl.col("c2") != pl.col("cs"))
          .select("t", "b1", "b2", pl.col("ps").alias("p2"), pl.col("hs").alias("h2")))
    two = mids.join(o1, on=["t", "b1", "b2"]).join(o2, on=["t", "b1", "b2"])
    ok = ~(two["p"].is_null() | two["p1"].is_null() | two["p2"].is_null()).to_numpy()
    h2 = np.zeros((two.height, 2, len(TAUS)), bool)
    h2[ok] = (held[two["p"].to_numpy()[ok].astype(np.int64)] & held[two["p1"].to_numpy()[ok].astype(np.int64)]
              & held[two["p2"].to_numpy()[ok].astype(np.int64)])
    two = two.with_columns(small3=pl.min_horizontal("heavy", "h1", "h2"),
                           **{f"k{k + 1}_t{tau}": pl.Series(h2[:, k, j]) for k in range(2) for j, tau in enumerate(TAUS)})
    two.drop("c1", "c2").write_parquet(OUT / "two_cuts.parquet")
    # per truth
    flags = [c for c in cuts.columns if c.startswith("k") or c.startswith("rooted_")]
    per = cuts.group_by("t").agg(
        n_bonds=pl.len(), best_small=pl.col("small").max(),
        **{f"any_{c}": pl.col(c).any() for c in flags},
        **{f"any3_{c}": (pl.col(c) & (pl.col("small") >= 3)).any() for c in flags if not c.startswith("rooted_")},
        **{f"any6_{c}": (pl.col(c) & (pl.col("small") >= 6)).any() for c in flags if not c.startswith("rooted_")},
        **{f"can_{c}": (pl.col(c) & pl.col("canonical")).any() for c in flags},
        can_small=pl.col("small").filter(pl.col("canonical")).first(),
        can_cls=pl.col("cls").filter(pl.col("canonical")).first())
    per2 = two.group_by("t").agg(**{f"two_{c}": pl.col(c).any() for c in two.columns if c.startswith("k")},
                                 **{f"two3_{c}": (pl.col(c) & (pl.col("small3") >= 3)).any() for c in two.columns if c.startswith("k")})
    out = (t.drop("sid", "skel")
           .join(per, on="t", how="left").join(per2, on="t", how="left"))
    fill = [c for c in out.columns if c.startswith(("any", "can_k", "can_rooted", "two"))]
    out = out.with_columns([pl.col(c).fill_null(False) for c in fill] + [pl.col("n_bonds").fill_null(0)])
    out.write_parquet(OUT / "cover.parquet")
    whole = pieces.filter(pl.col("kind") == 0)
    whole_held = held_of(whole["p"].fill_null(0))[:, 1, len(TAUS) - 1] & whole["p"].is_not_null().to_numpy()
    return {"truths": out.height, "cuts": cuts.height, "two_cuts": two.height,
            "whole_truth_held_as_a_piece_tau_none": int(whole_held.sum())}


# --- attachment: the joins of two pieces ------------------------------------------------------------------------

N_HASH = 1 << 18  # hashed atom environments of the site prior
SITE_TYPES = 11


def _site_type(a) -> int:
    """Coarse site class for the prior's pair term: sp3 C, carbonyl C, other aliphatic C, aromatic C, aliphatic N,
    aromatic N, O, S, P, halogen, other."""
    z = a.GetAtomicNum()
    if z == 6:
        if a.GetIsAromatic():
            return 3
        if any(b.GetBondTypeAsDouble() == 2 and b.GetOtherAtom(a).GetAtomicNum() in (8, 16) for b in a.GetBonds()):
            return 1
        return 0 if a.GetHybridization() == a.GetHybridization().SP3 else 2
    if z == 7:
        return 5 if a.GetIsAromatic() else 4
    return {8: 6, 16: 7, 15: 8, 9: 9, 17: 9, 35: 9, 53: 9}.get(z, 10)


def _r0(a) -> tuple:
    return (a.GetAtomicNum(), int(a.GetIsAromatic()), a.GetDegree(), a.GetTotalNumHs(), int(a.IsInRing()),
            a.GetFormalCharge())


def _site_features(m, atoms) -> list[tuple[int, int, int]]:
    """(r0 hash, r1 hash, site type) of atoms of a capped piece set `m`. Tuples of ints hash the same in every run."""
    out = []
    for i in atoms:
        a = m.GetAtomWithIdx(i)
        r0 = _r0(a)
        r1 = (r0, tuple(sorted((int(b.GetBondTypeAsDouble() * 2), _r0(b.GetOtherAtom(a))) for b in a.GetBonds())))
        out.append((hash(r0) % N_HASH, hash(r1) % N_HASH, _site_type(a)))
    return out


def _split(mol, bond: int):
    """The two H-capped pieces of `mol` cut at `bond`, in one molecule (atom indices kept; every H explicit), and
    the atoms of each piece (the first holding the bond's begin atom)."""
    from rdkit import Chem

    m = Chem.RWMol(mol)
    for a in m.GetAtoms():
        a.SetNumExplicitHs(a.GetTotalNumHs())
        a.SetNoImplicit(True)
    b = m.GetBondWithIdx(bond)
    u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
    m.RemoveBond(u, v)
    for x in (u, v):
        at = m.GetAtomWithIdx(x)
        at.SetNumExplicitHs(at.GetNumExplicitHs() + 1)
    Chem.SanitizeMol(m)
    frags = Chem.GetMolFrags(m)
    fa = next(f for f in frags if u in f)
    fb = next(f for f in frags if v in f)
    return m, u, v, fa, fb


def _classes(m, atoms) -> dict[int, list[int]]:
    """H-bearing atoms of `atoms` grouped by symmetry class (canonical rank without tie breaking)."""
    from rdkit import Chem

    ranks = list(Chem.CanonicalRankAtoms(m, breakTies=False))
    out: dict[int, list[int]] = {}
    for i in atoms:
        if m.GetAtomWithIdx(i).GetTotalNumHs() > 0:
            out.setdefault(ranks[i], []).append(i)
    return out


def _key14(mol) -> str | None:
    """Stereo-free InChIKey first block (no tautomer canonicalisation: see `attach`)."""
    from rdkit import Chem

    mol = Chem.Mol(mol)
    Chem.RemoveStereochemistry(mol)
    try:
        return Chem.MolToInchiKey(mol)[:14] or None
    except (ValueError, RuntimeError):
        return None


def _join(m, a: int, b: int):
    from rdkit import Chem

    p = Chem.RWMol(m)
    for x in (a, b):
        at = p.GetAtomWithIdx(x)
        at.SetNumExplicitHs(at.GetNumExplicitHs() - 1)
    p.AddBond(a, b, Chem.BondType.SINGLE)
    try:
        Chem.SanitizeMol(p)
    except Exception:  # noqa: BLE001 - an RDKit valence or kekulisation refusal: not a valid join
        return None
    return p


def _attach_task(task: tuple[int, str, list[int]]) -> tuple[list[tuple], list[tuple], dict]:
    """Every valid one-bond join of the two pieces of each cut of one truth: class-pair rows
    (t, bond, class a, class b, n_a, n_b, key, true) and site rows (t, bond, side, class, n, r0, r1, type)."""
    from rdkit import Chem, RDLogger

    from casmi import usage

    RDLogger.DisableLog("rdApp.*")
    t, smiles, bonds = task
    mol = Chem.MolFromSmiles(smiles)
    Chem.RemoveStereochemistry(mol)
    truth = _key14(mol)
    pairs, sites = [], []
    for bond in bonds:
        m, u, v, fa, fb = _split(mol, bond)
        ca, cb = _classes(m, fa), _classes(m, fb)
        ranks = list(Chem.CanonicalRankAtoms(m, breakTies=False))
        for side, cls in ((0, ca), (1, cb)):
            reps = [atoms[0] for atoms in cls.values()]
            for (r, atoms), f in zip(cls.items(), _site_features(m, reps), strict=True):
                sites.append((t, bond, side, r, len(atoms), *f))
        for ra, xa in ca.items():
            for rb, xb in cb.items():
                p = _join(m, xa[0], xb[0])
                key = _key14(p) if p is not None else None
                pairs.append((t, bond, ra, rb, len(xa), len(xb), key, ra == ranks[u] and rb == ranks[v]))
    return pairs, sites, {"t": t, "truth": truth, **usage.process()}


def attach(workers: int = 8) -> dict:
    """Class-pair joins (`joins.parquet`) and their site features (`sites.parquet`) of every cut of clean z truths
    whose two pieces are held at tau none by the depth-2 vocabulary (every threshold's held cuts) or that is the
    canonical cut. Products are identified by the stereo-free InChIKey first block, not the metric key: the
    metric key's tautomer canonicalisation costs ~20 ms a product; InChI's own mobile-H layer merges the common
    tautomers, so this splits a few keys the metric would merge (a lower RR: conservative)."""
    import multiprocessing as mp

    from casmi import usage

    cuts = pl.read_parquet(OUT / "cuts.parquet")
    t = pl.read_parquet(OUT / "truths.parquet")
    t = t.filter(pl.col("mol_id").is_in(population()["mol_id"].implode()))
    sel = cuts.filter(pl.col("t").is_in(t["t"].implode()) & (pl.col("canonical") | pl.col("k2_tnone")))
    by_t = sel.group_by("t").agg(pl.col("b1")).join(t.select("t", "smiles"), on="t")
    tasks = [(int(r["t"]), r["smiles"], [int(b) for b in r["b1"]]) for r in by_t.iter_rows(named=True)]
    tasks.sort(key=lambda x: -len(x[2]))  # longest first: no straggler at the end
    pairs, sites, truth_keys, readings = [], [], {}, usage.Workers()
    start = time.time()
    with usage.Scope() as scope, mp.get_context("forkserver").Pool(workers) as pool:
        for i, (pr, st, info) in enumerate(pool.imap_unordered(_attach_task, tasks)):
            pairs += pr
            sites += st
            truth_keys[info["t"]] = info["truth"]
            readings.add(info)
            if i % 100 == 0:
                log(f"attach {i}/{len(tasks)} truths  {len(pairs):,} joins  {time.time() - start:.0f} s")
    j = pl.DataFrame(pairs, schema={"t": pl.UInt32, "b1": pl.Int16, "ra": pl.Int32, "rb": pl.Int32, "na": pl.Int32,
                                    "nb": pl.Int32, "key": pl.String, "true": pl.Boolean}, orient="row")
    s = pl.DataFrame(sites, schema={"t": pl.UInt32, "b1": pl.Int16, "side": pl.Int8, "r": pl.Int32, "n": pl.Int32,
                                    "h0": pl.Int64, "h1": pl.Int64, "ty": pl.Int8}, orient="row")
    tk = pl.DataFrame({"t": list(truth_keys), "truth_key": list(truth_keys.values())},
                      schema={"t": pl.UInt32, "truth_key": pl.String})
    j = j.join(tk, on="t")
    j.write_parquet(OUT / "joins.parquet")
    s.write_parquet(OUT / "sites.parquet")
    true = j.filter("true")
    report = {"truths": len(tasks), "cuts": sel.height, "joins": j.height, "invalid_joins": int(j["key"].null_count()),
              "true_join_is_truth": float((true["key"] == true["truth_key"]).mean()),
              "cuts_without_true_join": sel.height - true.unique(["t", "b1"]).height,
              "wall_s": time.time() - start, "scope": scope.report(), "workers": readings.report()}
    (OUT / "attach.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def clean_reads() -> pl.DataFrame:
    """The headline population: clean z (pools z_np, z_other) with writer A's read (`READ_ROWS`, run novel-z at
    step 15000, the series-held-out SMILES writer; run scratch-energies is B, trained with the series)."""
    r = pl.read_parquet(READ_ROWS).filter((pl.col("run") == "novel-z") & pl.col("clean")
                                          & pl.col("pool").is_in(["z_np", "z_other"]))
    assert r["qid"].n_unique() == r.height
    return r.select(pl.col("qid").alias("mol_id"), "pool", "nn_train", "reach_rr", "reach_at25", "written")


def population() -> pl.DataFrame:
    """The panel's queries (mol_id, pool, reach_at25). M4 has no incumbent read: every query counts as a miss, and
    pools split it by whether one marked exchange from a 2017-world structure makes it (mmp `exchanged`: what an
    edit generator reaches)."""
    if PANEL == "z":
        return clean_reads()
    return truths().select("mol_id", pool=pl.when("exchanged").then(pl.lit("one_exchange")).otherwise(pl.lit("beyond")),
                           reach_at25=pl.lit(False), nn_train=pl.col("nn_world"))


# --- the spectrum-free site prior -------------------------------------------------------------------------------

def _eligible_bonds(mol) -> list[int]:
    return [b.GetIdx() for b in mol.GetBonds() if not b.IsInRing() and b.GetBondTypeAsDouble() == 1
            and b.GetBeginAtom().GetAtomicNum() > 1 and b.GetEndAtom().GetAtomicNum() > 1]


def _prior_task(task: tuple[int, list[tuple[int, str]]]) -> tuple[list[tuple], dict]:
    """Training joins of a chunk of molecules: per molecule its most balanced eligible cut and two uniform others;
    site rows (example, side, n, r0, r1, type, true)."""
    from rdkit import Chem, RDLogger

    from casmi import usage

    RDLogger.DisableLog("rdApp.*")
    seed, mols = task
    rng = np.random.default_rng(seed)
    rows = []
    for mol_id, smiles in mols:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()):
            continue
        Chem.RemoveStereochemistry(mol)
        bonds = _eligible_bonds(mol)
        if not bonds:
            continue
        sizes = []
        for b in bonds:
            m, u, v, fa, fb = _split(mol, b)
            sizes.append(min(len(fa), len(fb)))
        best = bonds[int(np.argmax(sizes))]
        others = [b for b in bonds if b != best]
        pick = [best] + list(rng.choice(others, min(2, len(others)), replace=False)) if others else [best]
        for b in pick:
            m, u, v, fa, fb = _split(mol, int(b))
            ranks = list(Chem.CanonicalRankAtoms(m, breakTies=False))
            ex = mol_id * 1000 + int(b)
            for side, (atoms, root) in enumerate(((fa, u), (fb, v))):
                cls = _classes(m, atoms)
                reps = [x[0] for x in cls.values()]
                for (r, x), f in zip(cls.items(), _site_features(m, reps), strict=True):
                    rows.append((ex, side, len(x), *f, r == ranks[root]))
    return rows, usage.process()


def prior_data(n_mol: int = 24_000, tau: float = 0.6, workers: int = 8) -> dict:
    """Training joins for the site prior (`prior_sites.parquet`): wpack2 training molecules, no hold-out key, below
    Tanimoto `tau` to every hold-out truth (outside every truth's series), `n_mol` sampled."""
    import multiprocessing as mp

    from casmi import usage

    held = held_keys()
    m = pl.read_parquet(PACK_MOLECULES, columns=["mol_id", "key", "train"]).filter(
        pl.col("train") & ~pl.col("key").is_in(list(held)))
    anchors = np.load(ANCHOR_FP, mmap_mode="r")
    tg = np.load(OUT / "targets.npz")
    owner_fp, owner_bits = tg["owner_fp"], tg["owner_bits"].astype(np.int64)
    ids = m["mol_id"].to_numpy().astype(np.int64)
    near = np.zeros(len(ids), bool)
    for lo in range(0, len(ids), 256):  # 256 x 1647 x 32 words: 108 MB a chunk
        f = np.asarray(anchors[ids[lo:lo + 256]])
        inter = np.bitwise_count(f[:, None, :] & owner_fp[None, :, :]).sum(2).astype(np.int64)
        bits = np.bitwise_count(f).sum(1).astype(np.int64)
        near[lo:lo + 256] = (inter / (bits[:, None] + owner_bits[None, :] - inter)).max(1) >= tau
    m = m.filter(pl.Series(~near))
    m = m.sample(min(n_mol, m.height), seed=0)
    m = m.join(_corpus_smiles(m["mol_id"]), on="mol_id", how="left")
    mols = list(zip(m["mol_id"].cast(pl.Int64).to_list(), m["smiles"].to_list(), strict=True))
    tasks = [(i, mols[lo:lo + 200]) for i, lo in enumerate(range(0, len(mols), 200))]
    rows, readings = [], usage.Workers()
    start = time.time()
    with usage.Scope() as scope, mp.get_context("forkserver").Pool(workers) as pool:
        for r, reading in pool.imap_unordered(_prior_task, tasks):
            rows += r
            readings.add(reading)
    d = pl.DataFrame(rows, schema={"ex": pl.Int64, "side": pl.Int8, "n": pl.Int32, "h0": pl.Int64, "h1": pl.Int64,
                                   "ty": pl.Int8, "true": pl.Boolean}, orient="row")
    d.write_parquet(OUT / "prior_sites.parquet")
    report = {"candidates": len(ids), "near_any_truth": int(near.sum()), "molecules": len(mols),
              "examples": d["ex"].n_unique(), "site_rows": d.height, "wall_s": time.time() - start,
              "scope": scope.report(), "workers": readings.report()}
    (OUT / "prior_data.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


class SitePrior:
    """Conditional logit over the class pairs of a join: score = s(a) + s(b) + W[type a, type b], s(x) = U[r0 hash]
    + V[r1 hash] + log(class size). Softmax over every class pair of the two pieces."""

    def __init__(self, U: np.ndarray, V: np.ndarray, W: np.ndarray):
        self.U, self.V, self.W = U, V, W

    @staticmethod
    def _tensors(d: pl.DataFrame):
        import torch

        d = d.sort(["ex", "side"], maintain_order=True)  # stable: a caller's order within a side is kept
        ex_codes = d["ex"].rank("dense").to_numpy().astype(np.int64) - 1
        return {"ex": torch.from_numpy(ex_codes), "side": torch.from_numpy(d["side"].to_numpy().astype(np.int64)),
                "h0": torch.from_numpy(d["h0"].to_numpy()), "h1": torch.from_numpy(d["h1"].to_numpy()),
                "ty": torch.from_numpy(d["ty"].to_numpy().astype(np.int64)),
                "logn": torch.from_numpy(np.log(d["n"].to_numpy().astype(np.float32))),
                "true": torch.from_numpy(d["true"].to_numpy()), "E": int(ex_codes.max()) + 1}

    @staticmethod
    def nll(U, V, W, x):
        """Mean negative log-probability of the true class pair."""
        return pair_nll(U[x["h0"]] + V[x["h1"]] + x["logn"], W, x)

    @classmethod
    def fit(cls, d: pl.DataFrame, l2: float, steps: int = 400):
        import torch

        x = cls._tensors(d)
        U = torch.zeros(N_HASH, requires_grad=True)
        V = torch.zeros(N_HASH, requires_grad=True)
        W = torch.zeros(SITE_TYPES, SITE_TYPES, requires_grad=True)
        opt = torch.optim.Adam([U, V, W], lr=0.05)
        for _ in range(steps):
            opt.zero_grad()
            loss = cls.nll(U, V, W, x) + l2 * (U.square().sum() + V.square().sum())
            loss.backward()
            opt.step()
        return cls(U.detach().numpy(), V.detach().numpy(), ((W + W.T) / 2).detach().numpy())

    def loss(self, d: pl.DataFrame) -> float:
        import torch

        return float(self.nll(torch.from_numpy(self.U), torch.from_numpy(self.V), torch.from_numpy(self.W),
                              self._tensors(d)))


def pair_nll(s, W, x):
    """Mean negative log-probability of the true class pair of each example, a pair's score being its two site
    scores `s` (one per site row of `SitePrior._tensors`' order) plus the symmetrised type term W."""
    import torch

    E = x["E"]
    slot = (x["ex"] * 2 + x["side"]) * SITE_TYPES + x["ty"]
    mx = torch.full((E * 2 * SITE_TYPES,), -torch.inf).scatter_reduce(0, slot, s.detach(), "amax")
    se = torch.zeros(E * 2 * SITE_TYPES).index_add(0, slot, torch.exp(s - mx[slot]))
    present = torch.isfinite(mx)
    lse = torch.where(present, torch.log(se.clamp_min(1e-30)) + torch.where(present, mx, 0.0), -1e4)
    lse = lse.view(E, 2, SITE_TYPES)  # -1e4 where a type is absent: no weight, no NaN gradient
    Ws = (W + W.T) / 2
    total = torch.logsumexp((lse[:, 0, :, None] + lse[:, 1, None, :] + Ws).view(E, -1), 1)
    tr = x["true"]
    st, et, sd, ty = s[tr], x["ex"][tr], x["side"][tr], x["ty"][tr]
    o = torch.argsort(et * 2 + sd)
    st, ty = st[o].view(E, 2), ty[o].view(E, 2)
    true = st[:, 0] + st[:, 1] + Ws[ty[:, 0], ty[:, 1]]
    return (total - true).mean()


def prior() -> dict:
    """Fit the site prior on `prior_sites.parquet`: 10% of molecules held out to choose the L2 weight, then refit
    on all; `prior.npz`. Each example must hold exactly one true class per side."""
    import torch

    torch.set_num_threads(8)
    d = pl.read_parquet(OUT / "prior_sites.parquet")
    per = d.group_by("ex", "side").agg(pl.col("true").sum())
    assert (per["true"] == 1).all(), per.filter(pl.col("true") != 1)
    mol = d["ex"] // 1000
    val = (mol.hash(seed=0) % 10 == 0).to_numpy()
    tr, va = d.filter(pl.Series(~val)), d.filter(pl.Series(val))
    zero = np.zeros(N_HASH, np.float32)
    uniform = SitePrior(zero, zero, np.zeros((SITE_TYPES, SITE_TYPES), np.float32)).loss(va)  # uniform over site atoms
    grid = {}
    for l2 in (1e-6, 1e-5, 1e-4, 1e-3):
        grid[l2] = SitePrior.fit(tr, l2).loss(va)
        log(f"prior l2 {l2:g}  validation nll {grid[l2]:.4f}")
    best = min(grid, key=grid.get)
    model = SitePrior.fit(d, best)
    np.savez(OUT / "prior.npz", U=model.U, V=model.V, W=model.W)
    report = {"examples": d["ex"].n_unique(), "validation_nll": {str(k): v for k, v in grid.items()}, "l2": best,
              "uniform_atom_pair_nll": uniform}
    (OUT / "prior.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


# --- the two ceilings, combined per query ---------------------------------------------------------------------

def _rr_by_cut(joins: pl.DataFrame, sites: pl.DataFrame, model: SitePrior | None) -> pl.DataFrame:
    """Per cut (t, b1): distinct keys of the valid joins, whether the truth is among them, the uniform expected RR
    and the prior RR (both at 25; ties at the expected rank)."""
    j = joins.filter(pl.col("key").is_not_null())
    if model is not None:
        sa = sites.filter(pl.col("side") == 0).select("t", "b1", pl.col("r").alias("ra"), pl.col("h0").alias("a0"),
                                                      pl.col("h1").alias("a1"), pl.col("ty").alias("ta"))
        sb = sites.filter(pl.col("side") == 1).select("t", "b1", pl.col("r").alias("rb"), pl.col("h0").alias("b0"),
                                                      pl.col("h1").alias("b1h"), pl.col("ty").alias("tb"))
        j = j.join(sa, on=["t", "b1", "ra"]).join(sb, on=["t", "b1", "rb"])
        score = (model.U[j["a0"].to_numpy()] + model.V[j["a1"].to_numpy()] + model.U[j["b0"].to_numpy()]
                 + model.V[j["b1h"].to_numpy()] + model.W[j["ta"].to_numpy(), j["tb"].to_numpy()]
                 + np.log(j["na"].to_numpy() * j["nb"].to_numpy()))
        j = j.with_columns(score=pl.Series(score.astype(np.float64)))
    else:
        j = j.with_columns(score=pl.lit(0.0))
    # a key's weight: the sum over the class pairs that make it (log-sum-exp within the cut)
    k = (j.with_columns(mx=pl.col("score").max().over("t", "b1"))
         .group_by("t", "b1", "key").agg(w=((pl.col("score") - pl.col("mx")).exp()).sum(),
                                         truth=(pl.col("key") == pl.col("truth_key")).any()))
    per = k.group_by("t", "b1").agg(
        n_keys=pl.len(), has_truth=pl.col("truth").any(), w_true=pl.col("w").filter(pl.col("truth")).first(),
        above=(pl.col("w") > pl.col("w").filter(pl.col("truth")).first() * (1 + 1e-9)).sum(),
        tied=((pl.col("w") - pl.col("w").filter(pl.col("truth")).first()).abs()
              <= pl.col("w").filter(pl.col("truth")).first() * 1e-9).sum())
    # expected rank under a random order of ties (the truth is one of `tied`)
    rank = (1 + per["above"].to_numpy() + (per["tied"].to_numpy() - 1) / 2).astype(float)
    n = per["n_keys"].to_numpy()
    harm = np.concatenate([[0.0], np.cumsum(1 / np.arange(1, 26))])
    uniform = harm[np.minimum(n, 25)] / n
    has = per["has_truth"].to_numpy()
    rr = np.where(has & (rank <= 25), 1 / np.where(has, rank, 1.0), 0.0)
    return per.select("t", "b1", "n_keys", "has_truth").with_columns(
        rr_uniform=pl.Series(np.where(has, uniform, 0.0)), rr_prior=pl.Series(np.where(has, rr, 0.0)))


def combine() -> dict:
    """Per clean z query and cut policy: held (tau, depth) x RR (uniform, prior); the mean over writer A's misses
    at 25 and its hidden translation (`combined.parquet`, `combined.json`)."""
    cuts = pl.read_parquet(OUT / "cuts.parquet")
    joins = pl.read_parquet(OUT / "joins.parquet")
    sites = pl.read_parquet(OUT / "sites.parquet")
    z = np.load(OUT / "prior.npz")
    model = SitePrior(z["U"], z["V"], z["W"])
    rr = _rr_by_cut(joins, sites, None).drop("rr_prior").join(
        _rr_by_cut(joins, sites, model).select("t", "b1", "rr_prior"), on=["t", "b1"])
    t = pl.read_parquet(OUT / "truths.parquet").select("t", "mol_id")
    reads = population().join(t, on="mol_id", how="left")
    assert reads["t"].null_count() == 0
    c = cuts.join(rr, on=["t", "b1"], how="inner").filter(pl.col("t").is_in(reads["t"].implode()))
    out = {"queries": reads.height, "misses": int((~reads["reach_at25"]).sum()), "cuts_scored": c.height,
           "truth_among_joins": float(c["has_truth"].mean()), "keys": {
               "canonical_median": float(c.filter("canonical")["n_keys"].median()),
               "canonical_q": [float(c.filter("canonical")["n_keys"].quantile(q)) for q in (.1, .25, .75, .9)]}}
    rows = {}
    for depth in ("k1", "k2"):
        for tau in TAUS:
            h = f"{depth}_t{tau}"
            for policy, f in (("canonical", pl.col("canonical")), ("any", pl.lit(True)),
                              ("any3", pl.col("small") >= 3), ("any6", pl.col("small") >= 6)):
                sel = c.filter(f & pl.col(h))
                for prior_ in ("rr_uniform", "rr_prior"):
                    # an oracle over held cuts: the best one the truth offers (optimistic)
                    best = sel.group_by("t").agg(pl.col(prior_).max().alias("v"))
                    rows[(depth, tau, policy, prior_)] = best
    # coverage of every policy over the clean queries, from cuts (all cuts, not only those scored)
    cov = {}
    cc = cuts.filter(pl.col("t").is_in(reads["t"].implode()))
    for depth in ("k1", "k2"):
        for tau in TAUS:
            h = f"{depth}_t{tau}"
            for policy, f in (("canonical", pl.col("canonical")), ("any", pl.lit(True)),
                              ("any3", pl.col("small") >= 3), ("any6", pl.col("small") >= 6)):
                got = set(cc.filter(f & pl.col(h))["t"].to_list())
                cov[(depth, tau, policy)] = got
    table = []
    miss = ~reads["reach_at25"].to_numpy()
    tq = reads["t"].to_numpy()
    pool = reads["pool"].to_numpy()
    for (depth, tau, policy, prior_), best in rows.items():
        v = dict(zip(best["t"].to_list(), best["v"].to_list(), strict=True))
        val = np.array([v.get(int(x), 0.0) for x in tq])
        held = np.array([int(x) in cov[(depth, tau, policy)] for x in tq])
        rec = {"depth": depth, "tau": tau, "policy": policy, "rr": prior_, "held_all": held.mean(),
               "held_miss": held[miss].mean(), "c_miss": val[miss].mean(),
               **{f"c_miss_{g}": val[miss & (pool == g)].mean() for g in np.unique(pool)},
               **{f"held_{g}": held[pool == g].mean() for g in np.unique(pool)},
               "rr_given_held_miss": val[miss & held].mean() if (miss & held).any() else 0.0}
        rec["hidden_w32"], rec["hidden_w20"] = .32 * rec["c_miss"], .20 * rec["c_miss"]
        table.append(rec)
    tab = pl.DataFrame(table)
    tab.write_parquet(OUT / "combined.parquet")
    rr.write_parquet(OUT / "rr_by_cut.parquet")
    head = tab.filter((pl.col("depth") == "k2") & (pl.col("tau") == "0.6"))
    out["headline_tau06_k2"] = head.to_dicts()
    # sampling uncertainty of the headline (best held cut, prior RR): bootstrap over queries
    best = rows[("k2", "0.6", "any", "rr_prior")]
    v = dict(zip(best["t"].to_list(), best["v"].to_list(), strict=True))
    val = np.array([v.get(int(x), 0.0) for x in tq])[miss]
    rng = np.random.default_rng(0)
    boot = np.array([val[rng.integers(0, len(val), len(val))].mean() for _ in range(2000)])
    out["headline_any_prior_c_miss"] = {"mean": float(val.mean()), "ci90": [float(np.quantile(boot, .05)),
                                                                             float(np.quantile(boot, .95))]}
    (OUT / "combined.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["targets", "scan", "profile", "cover", "attach", "prior_data", "prior", "combine"])
    ap.add_argument("--part", choices=["db", "train", "world"], default="db")
    ap.add_argument("--panel", choices=["z", "m4", "m4db"], default="z")
    ap.add_argument("--rows", type=int, default=200_000)
    args = ap.parse_args()
    use_panel(args.panel)
    if args.stage == "targets":
        report = targets()
    elif args.stage == "scan":
        report = run_scan(args.part)
    elif args.stage == "profile":
        report = run_scan("db", sample=args.rows)
    else:
        report = {"cover": cover, "attach": attach, "prior_data": prior_data, "prior": prior, "combine": combine}[args.stage]()
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
