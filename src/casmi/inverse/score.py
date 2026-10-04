"""Score candidates with a trained inverse model: scale * cosine between query-spectrum and molecule
embeddings (`inv_*`) and, for a model with a cross head, its logit for each (spectrum, candidate) pair
(`xe_*`) and their sum (`joint_*`), each as the mean and max over the query's spectra.

    uv run python -m casmi.inverse.score --ckpt runs/inverse/base/best.pt --out data/eval/scores/inv_base.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from casmi.device import amp_dtype
from casmi.inverse.annotate import N_ANN, annotate_keys, formula_counts, ion_deltas
from casmi.inverse.data import (
    FingerprintStore,
    InverseShape,
    MolBatch,
    collate_spectra,
    cross_top,
    fp_cache,
    pack_first_fit,
    spectrum_peaks,
)
from casmi.inverse.fragments import N_FRAGMENT_STATS, match_fragments, molecule_fragments
from casmi.inverse.model import TOWER_TOKENS, InverseConfig, InverseModel, fragment_atoms
from casmi.molgraph import GraphStore, graph_cache
from casmi.queries import read_queries
from casmi.spectra import SpectrumStore

ROOT = Path(__file__).resolve().parents[3]


def load_inverse(ckpt: Path, device, unseen_lib: str = "unknown", own_library: bool = False) -> tuple[InverseModel, dict]:
    """The model in eval mode, conditioning every spectrum as a test spectrum, whose library is never a
    training library: as `unseen_lib` (SpectrumEncoder.condition_unseen_as). With `own_library`,
    spectra of training libraries keep their library's conditioning instead."""
    state = torch.load(ckpt, map_location=device, weights_only=False)
    model = InverseModel(InverseConfig(**state["config"]["model"])).to(device)
    model.load_state_dict(state["model"])
    model.spec.condition_unseen_as(unseen_lib)
    if not own_library:
        model.spec.condition_all_as_unseen()
    return model.eval(), state["config"]


# Molecules per encoder call: its first layer densifies the fingerprints, (chunk, FP_DIM) values.
MOL_CHUNK = 16384


@torch.no_grad()
def embed_rows(model, fps: FingerprintStore, rows: np.ndarray, device) -> torch.Tensor:
    """Float32 embeddings of these store rows (gathered in this order)."""
    out = []
    for a in range(0, len(rows), MOL_CHUNK):
        with torch.autocast("cuda", dtype=amp_dtype()):
            out.append(model.mol(**fps.gather(rows[a : a + MOL_CHUNK]).to(device)).float())
    return torch.cat(out)


@torch.no_grad()
def embed_spectra(model, spectra: SpectrumStore, ids: np.ndarray, max_peaks: int, device, chunk: int = 1024) -> torch.Tensor:
    """Float32 embeddings of these spectra, packed into token rows of one full spectrum (embeddings do
    not depend on the packing)."""
    row_len = -(-(1 + max_peaks) // 8) * 8
    out = []
    for a in range(0, len(ids), chunk):
        b = {k: v.to(device) for k, v in collate_spectra(spectra, ids[a : a + chunk].tolist(), max_peaks, row_len).items()}
        with torch.autocast("cuda", dtype=amp_dtype()):
            out.append(model.spec(b).float())
    return torch.cat(out)


def score_candidates(model, cfg: dict, cands: pl.DataFrame, queries: pl.DataFrame, spectra: SpectrumStore,
                     device, block: int = 262144, workers: int = 16) -> pl.DataFrame:
    """Per (qid, ik14): mean and max over the query's spectra of scale * cosine similarity (`inv_*`)
    and, with a cross head, of its logits (`xe_*`); `cands` has qid, ik14 and smiles (and formula, for
    the graph tower).

    Candidates (sorted by qid) are scored in blocks of whole queries; molecule embeddings are computed
    per block and never held for the whole table (tens of millions x d_embed would not fit).
    Fingerprints come from the cross-run cache (`fp_cache`).
    """
    assert cands["qid"].is_sorted(), "candidates must be sorted by qid"
    if model.cfg.mol_tower == "graph":
        return score_joint(model, cfg, cands, queries, spectra, device, workers)
    cache = fp_cache()
    cand_mol = cache.rows(cands["smiles"])
    fps = FingerprintStore.cached(cache)

    q = queries.select("qid", "spectra").explode("spectra")
    spec_emb = embed_spectra(model, spectra, q["spectra"].to_numpy(), cfg["max_peaks"], device)
    spec_rows = {qid: torch.tensor(r, device=device) for qid, r in q.with_row_index("row").group_by("qid").agg("row").iter_rows()}
    scale = model.scale().item()
    bounds = cands.with_row_index("i").group_by("qid", maintain_order=True).agg(
        pl.col("i").min().alias("lo"), (pl.col("i").max() + 1).alias("hi"))
    mean = torch.empty(len(cands), dtype=torch.float32, device=device)
    mx = torch.empty(len(cands), dtype=torch.float32, device=device)
    pending: list[tuple[int, int, int]] = []

    def flush() -> None:
        a, b = pending[0][1], pending[-1][2]
        # Each distinct molecule once, read in cache order: the cache is a multi-GB memory map, and
        # gathering it in candidate order is random access (page faults without readahead).
        uniq, inv = np.unique(cand_mol[a:b], return_inverse=True)
        emb = embed_rows(model, fps, uniq, device)[torch.from_numpy(inv).to(device)]
        for qid, lo, hi in pending:
            sc = scale * emb[lo - a : hi - a] @ spec_emb[spec_rows[qid]].T  # (n_cands, n_spectra)
            mean[lo:hi] = sc.mean(1)
            mx[lo:hi] = sc.amax(1)
        pending.clear()

    for qid, lo, hi in tqdm(bounds.iter_rows(), total=bounds.height, desc="inverse scores"):
        if pending and hi - pending[0][1] > block:
            flush()
        pending.append((qid, lo, hi))
    if pending:
        flush()
    return cands.select("qid", "ik14").with_columns(pl.Series("inv_mean", mean.cpu().numpy()),
                                                    pl.Series("inv_max", mx.cpu().numpy()))


# Graph-tower scoring: molecules per tower call and their token rows (static shapes, compiled once),
# (spectrum, candidate) pairs per cross-head call, and candidates per block (the tower states of its
# distinct molecules, (TOWER_TOKENS, graph_d) each, stay on the GPU while the block's pairs are scored).
MOL_CHUNK = 4096
GRAPH_ROWS = 1024
GRAPH_ROW_LEN = 136
MOL_ENTRIES = MOL_CHUNK * 320
PAIR_CHUNK = 4096
BLOCK_CANDS = 16384


class JointBlocks(Dataset):
    """Candidates in blocks of BLOCK_CANDS rows, taken in graph-cache order (`order`): the caches are
    tens of GB, and a block of whole queries would read its molecules from all over them (a page
    fault each), while a cache-ordered block reads a contiguous stretch and meets each structure
    shared by several queries once. An item holds a block's candidates (`cand`, rows of `cands`), its
    distinct molecules as collated tower batches and its (spectrum, candidate) pairs, candidate by
    candidate. Candidate i's spectra are rows spec_lo[i] .. spec_hi[i] - 1 of `spec_mz`, `spec_deltas`
    and `spec_prec` (their cross peaks' m/z, ion deltas and precursor m/z).

    With a cross head (`cross_peaks`), each pair has the annotation of its spectrum's cross peaks
    against the candidate's formula: one per distinct (spectrum, formula), all computed up front into
    `ann` (keys, 1 + cross_peaks, N_ANN), which pairs index (`pair_ann`). With `fragment_cuts`, each
    pair also has its fragment evidence (`casmi.inverse.fragments`, as `InverseShape.collate` gives it
    in training)."""

    def __init__(self, cands: pl.DataFrame, spec_lo: np.ndarray, spec_hi: np.ndarray, spec_mz: list[np.ndarray],
                 spec_deltas: np.ndarray, spec_prec: np.ndarray, cross_peaks: int, fragment_cuts: int = 0):
        fp_c, g_c = fp_cache(), graph_cache()
        self.fp_row = fp_c.rows(cands["smiles"])
        self.graph_row = g_c.rows(cands["smiles"])
        self.fps, self.graphs = FingerprintStore.cached(fp_c), GraphStore.cached(g_c)
        self.order = np.argsort(self.graph_row, kind="stable")
        self.spec_lo, self.spec_hi = spec_lo.astype(np.int64), spec_hi.astype(np.int64)
        self.spec_deltas = spec_deltas
        self.cross_peaks, self.fragment_cuts = cross_peaks, fragment_cuts
        # Each spectrum's query m/z: the precursor, then the cross peaks.
        self.query_mz = np.zeros((len(spec_mz), 1 + cross_peaks))
        self.query_n = np.array([1 + len(m) for m in spec_mz], np.int64)
        for k, m in enumerate(spec_mz):
            self.query_mz[k, 0], self.query_mz[k, 1 : 1 + len(m)] = spec_prec[k], m
        if cross_peaks:
            codes, formula_id = np.unique(cands["formula"].to_numpy(), return_inverse=True)
            self.formula_id, self.n_formulas = formula_id.astype(np.int64), len(codes)
            spans = (pl.DataFrame({"lo": self.spec_lo, "hi": self.spec_hi, "f": self.formula_id}).unique()
                     .select(pl.int_ranges("lo", "hi").alias("s"), "f").explode("s"))
            key_spec, key_formula = spans["s"].to_numpy().astype(np.int64), spans["f"].to_numpy()
            self.key_code = np.sort(key_spec * self.n_formulas + key_formula)
            key_spec, key_formula = self.key_code // self.n_formulas, self.key_code % self.n_formulas
            self.ann = np.zeros((len(self.key_code), 1 + cross_peaks, N_ANN), np.int16)
            annotate_keys(formula_counts(codes.tolist()), self.query_mz[:, 0].copy(), self.query_mz[:, 1:].copy(),
                          self.query_n - 1, spec_deltas, key_spec, key_formula, self.ann)
        self.shape = InverseShape(spectra=1, rows=1, row_len=8, peaks=1, mols=MOL_CHUNK + 1, entries=MOL_ENTRIES, ce_values=1,
                                  graph_rows=GRAPH_ROWS, graph_row_len=GRAPH_ROW_LEN)
        self.blocks = [(a, min(a + BLOCK_CANDS, cands.height)) for a in range(0, cands.height, BLOCK_CANDS)]

    def __len__(self) -> int:
        return len(self.blocks)

    def _chunks(self, fp_rows: np.ndarray, graph_rows: np.ndarray) -> list[tuple[torch.Tensor, int]]:
        """Collated tower batches of these molecules, in order: greedily as many as fit MOL_CHUNK slots,
        the fingerprint entries and (first-fit decreasing) the token rows."""
        tokens = self.graphs.atoms(graph_rows) + 1
        entries = self.fps.lengths(fp_rows)
        out, a = [], 0
        while a < len(fp_rows):
            b = min(a + MOL_CHUNK, len(fp_rows))
            b = a + max(1, min(np.searchsorted(np.cumsum(tokens[a:b]), GRAPH_ROWS * GRAPH_ROW_LEN, side="right"),
                               np.searchsorted(np.cumsum(entries[a:b]), MOL_ENTRIES, side="right")))
            while (pack_first_fit(tokens[a:b], GRAPH_ROW_LEN, GRAPH_ROWS)[0] < 0).any():
                b = a + max(1, (b - a) * 15 // 16)
            batch = MolBatch(self.fps.gather(fp_rows[a:b]), np.arange(b - a), None, self.graphs, graph_rows[a:b])
            buf, dropped = self.shape.collate(None, [], batch)
            assert dropped == 0
            out.append((buf, b - a))
            a = b
        return out

    def __getitem__(self, i: int) -> dict:
        lo, hi = self.blocks[i]
        cand = self.order[lo:hi]
        # Distinct molecules in cache order (sequential reads of the memory-mapped caches).
        uniq, first, cand_mol = np.unique(self.graph_row[cand], return_index=True, return_inverse=True)
        chunks = self._chunks(self.fp_row[cand][first], uniq)
        n_spec = self.spec_hi[cand] - self.spec_lo[cand]
        pair_cand = np.repeat(np.arange(len(cand)), n_spec)
        pair_spec = self.spec_lo[cand][pair_cand] + np.arange(len(pair_cand)) - np.repeat(np.cumsum(n_spec) - n_spec, n_spec)
        item = {"index": i, "cand": torch.from_numpy(cand), "chunks": chunks, "cand_mol": torch.from_numpy(cand_mol),
                "pair_cand": torch.from_numpy(pair_cand), "pair_spec": torch.from_numpy(pair_spec)}
        if self.cross_peaks:
            code = pair_spec * self.n_formulas + self.formula_id[cand][pair_cand]
            item["pair_ann"] = torch.from_numpy(np.searchsorted(self.key_code, code))
        if self.fragment_cuts:
            frags = molecule_fragments(*self.graphs.gather(uniq), self.fragment_cuts)
            code = np.zeros((len(pair_cand), 1 + self.cross_peaks), np.uint8)
            mask = np.zeros((len(pair_cand), 1 + self.cross_peaks, 2), np.uint64)
            stat = np.zeros((len(pair_cand), 1 + self.cross_peaks, N_FRAGMENT_STATS), np.float32)
            match_fragments(*frags, cand_mol[pair_cand], pair_spec, self.query_mz, self.query_n, self.spec_deltas, code,
                            mask, stat)
            item |= {"frag": torch.from_numpy(code), "fmask": torch.from_numpy(mask.view(np.int64)),
                     "fstat": torch.from_numpy(stat)}
        return item


@torch.no_grad()
def encode_query_spectra(model: InverseModel, spectra: SpectrumStore, ids: np.ndarray, max_peaks: int, device,
                         chunk: int = 1024) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[np.ndarray]]:
    """Per spectrum: float32 embedding, the encoder states of its cross queries (condition token, then
    `cross_top` peaks; padded with the condition token), their count and the queried peaks' m/z."""
    Q = model.cfg.cross_peaks if model.cross is not None else 0
    row_len = -(-(1 + max_peaks) // 8) * 8
    embs, states, lens, mzs = [], [], [], []
    for a in range(0, len(ids), chunk):
        part = ids[a : a + chunk].tolist()
        b = {k: v.to(device) for k, v in collate_spectra(spectra, part, max_peaks, row_len).items()}
        with torch.autocast("cuda", dtype=amp_dtype()):
            emb, tokens = model.spec.encode(b)
        embs.append(emb.float())
        if not Q:
            continue
        spec_tok = b["spec_tok"].cpu().numpy()
        x_tok = np.repeat(spec_tok[:, None], 1 + Q, 1)
        for k, s in enumerate(part):
            m, inten = spectrum_peaks(spectra, s, max_peaks)
            top = cross_top(inten, Q)
            x_tok[k, 1 : 1 + len(top)] += 1 + top
            lens.append(1 + len(top))
            mzs.append(m[top])
        states.append(tokens[torch.from_numpy(x_tok).to(device)])
    if not Q:
        return torch.cat(embs), None, None, []
    return torch.cat(embs), torch.cat(states), torch.tensor(lens, device=device, dtype=torch.int16), mzs


@torch.no_grad()
def score_joint(model: InverseModel, cfg: dict, cands: pl.DataFrame, queries: pl.DataFrame, spectra: SpectrumStore,
                device, workers: int) -> pl.DataFrame:
    """`score_candidates` for the graph tower: molecules embedded block by block (`JointBlocks`), every
    (spectrum, candidate) pair of a block scored by the retrieval score and the cross head."""
    cross = model.cross is not None
    q = queries.select("qid", "spectra").explode("spectra").with_row_index("row")
    spec_ids = q["spectra"].to_numpy()
    spec_emb, spec_q, spec_len, spec_mz = encode_query_spectra(model, spectra, spec_ids, cfg["max_peaks"], device)
    span = q.group_by("qid").agg(pl.col("row").min().alias("lo"), (pl.col("row").max() + 1).alias("hi"))
    per_cand = cands.select("qid").join(span, on="qid", how="left", maintain_order="left")
    assert per_cand["lo"].null_count() == 0, "candidates of queries without spectra"
    adducts = spectra.adducts
    assert (spectra.adduct_id[spec_ids] >= 0).all(), "spectra of unknown adducts cannot be annotated"
    deltas = np.stack([ion_deltas(int(adducts.charge[a]), float(adducts.carrier_mass[a])) for a in spectra.adduct_id[spec_ids]])
    blocks = JointBlocks(cands, per_cand["lo"].to_numpy(), per_cand["hi"].to_numpy(), spec_mz, deltas,
                         spectra.precursor_mz[spec_ids],
                         model.cfg.cross_peaks if cross else 0, model.cfg.fragment_cuts)

    dtype = amp_dtype()

    @torch.compile(dynamic=False)
    def molecules(batch):
        with torch.autocast("cuda", dtype=dtype):
            emb, states, valid = model.molecules(batch)
        return emb.float(), states, valid

    @torch.compile(dynamic=False)
    def pair_logits(qs, x_len, ann, kv, kv_valid, frag=None, fstat=None, fmask=None):
        atoms = None if fmask is None else fragment_atoms(fmask)
        with torch.autocast("cuda", dtype=dtype):
            x = model.cross.queries(qs, ann, frag, fstat)
            x_valid = torch.arange(qs.shape[1], device=qs.device) < x_len[:, None]
            return model.cross(x, x_valid, kv, kv_valid, atoms).float()

    scale = model.scale().item()
    n = cands.height
    kinds = ("inv", "xe", "joint") if cross else ("inv",)
    sums = {k: torch.zeros(n, device=device) for k in kinds}
    maxs = {k: torch.full((n,), -torch.inf, device=device) for k in kinds}
    count = torch.zeros(n, device=device)
    shape = blocks.shape
    graph_d = model.cfg.graph_d
    loader = DataLoader(blocks, batch_size=None, shuffle=False, num_workers=workers, pin_memory=True)
    ann = torch.from_numpy(blocks.ann).to(device) if cross else None
    for item in tqdm(loader, total=len(blocks), desc="joint scores"):
        n_mols = sum(c for _, c in item["chunks"])
        emb = torch.empty(n_mols, model.cfg.d_embed, device=device)
        states = torch.empty(n_mols, TOWER_TOKENS, graph_d, device=device) if cross else None
        valid = torch.empty(n_mols, TOWER_TOKENS, device=device, dtype=torch.bool) if cross else None
        a = 0
        for buf, c in item["chunks"]:
            e, st, va = molecules(shape.views(buf.to(device, non_blocking=True)))
            emb[a : a + c] = e[:c]
            if cross:
                states[a : a + c], valid[a : a + c] = st[:c], va[:c]
            a += c
        cand_mol = item["cand_mol"].to(device)
        pc, ps = item["pair_cand"].to(device), item["pair_spec"].to(device)
        mol = cand_mol[pc]
        scores = {"inv": scale * (emb[mol] * spec_emb[ps]).sum(-1)}
        if cross:
            pa = item["pair_ann"].to(device)
            frag = fstat = fmask = None
            if model.cfg.fragment_cuts:
                frag, fstat, fmask = item["frag"].to(device), item["fstat"].to(device), item["fmask"].to(device)
            xe = torch.empty(len(pc), device=device)
            for b in range(0, len(pc), PAIR_CHUNK):
                idx = torch.arange(b, b + PAIR_CHUNK, device=device).clamp(max=len(pc) - 1)  # padded with the last pair
                m, s = mol[idx], ps[idx]
                evidence = () if frag is None else (frag[idx], fstat[idx], fmask[idx])
                xe[b : b + PAIR_CHUNK] = pair_logits(spec_q[s], spec_len[s], ann[pa[idx]], states[m], valid[m],
                                                     *evidence)[: len(pc) - b]
            scores["xe"] = xe
            scores["joint"] = scores["inv"] + xe  # the sum the training validation selects by (val_sum_mrr)
        dest = item["cand"].to(device)[pc]
        count.index_add_(0, dest, torch.ones_like(scores["inv"]))
        for k, v in scores.items():
            sums[k].index_add_(0, dest, v)
            maxs[k].scatter_reduce_(0, dest, v, reduce="amax")
    out = {f"{k}_{agg}": v for k in kinds for agg, v in (("mean", sums[k] / count), ("max", maxs[k]))}
    return cands.select("qid", "ik14").with_columns(*(pl.Series(k, v.cpu().numpy()) for k, v in out.items()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--candidates", type=Path, default=ROOT / "data/eval/candidates.parquet")
    ap.add_argument("--queries", type=Path, default=ROOT / "data/splits/queries.parquet")
    ap.add_argument("--spectra", type=Path, default=ROOT / "data/corpus/spectra_store")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--unseen-lib", default="unknown", help="library to condition spectra as (test spectra have none)")
    ap.add_argument("--own-library", action="store_true",
                    help="condition spectra of training libraries as their library (eval queries only; the test cannot)")
    args = ap.parse_args()
    device = torch.device("cuda")
    model, cfg = load_inverse(args.ckpt, device, args.unseen_lib, args.own_library)
    columns = ["qid", "ik14", "smiles"] + (["formula"] if cfg["model"].get("mol_tower") == "graph" else [])
    cands = pl.read_parquet(args.candidates, columns=columns)
    queries = read_queries(args.queries)
    out = score_candidates(model, cfg, cands, queries, SpectrumStore(args.spectra), device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(args.out)


if __name__ == "__main__":
    main()
