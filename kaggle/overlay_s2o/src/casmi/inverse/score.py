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

from casmi.data.domains import DOMAIN_INDEX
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
from casmi.joint.model import is_joint, load_joint
from casmi.molgraph import GraphStore, graph_cache
from casmi.queries import read_queries
from casmi.spectra import LIB_INDEX, SpectrumStore

ROOT = Path(__file__).resolve().parents[3]


def load_inverse(ckpt: Path, device, unseen_lib: str = "unknown", own_library: bool = False) -> tuple[InverseModel, dict]:
    """The model in eval mode, conditioning every spectrum as a test spectrum, whose library is never a
    training library: as `unseen_lib` (SpectrumEncoder.condition_unseen_as). With `own_library`,
    spectra of training libraries keep their library's conditioning instead."""
    state = torch.load(ckpt, map_location=device, weights_only=False)
    if is_joint(state["config"]):  # a joint run (casmi.joint): its inverse model and inverse options
        model, config = load_joint(state, device).inv, state["config"]["inverse"]
    else:
        model, config = InverseModel(InverseConfig(**state["config"]["model"])).to(device), state["config"]
        model.load_state_dict(state["model"])
    model.spec.condition_unseen_as(unseen_lib)
    if not own_library:
        model.spec.condition_all_as_unseen()
    return model.eval(), config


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


def query_batch(model: InverseModel, spectra: SpectrumStore, ids: list[int], max_peaks: int,
                row_len: int) -> dict[str, torch.Tensor]:
    """`collate_spectra` with every index the spectrum encoder gathers with checked on the host against this model's
    tables, before the batch reaches a device (where one out of range is a device-side assert that poisons the
    context, and the stage is lost whole): an adduct the model has no row for is its "other" adduct (-1), a domain or
    library past its table the unknown one, each logged with its spectrum; a token-to-spectrum map out of range
    is a packing bug, raised."""
    b = collate_spectra(spectra, ids, max_peaks, row_len)
    enc = model.spec
    n = len(ids)
    tables = [("adduct_id", -1, enc.adduct.num_embeddings - 1, -1)]
    if getattr(enc, "domain", None) is not None:
        tables.append(("domain_id", 0, enc.domain.num_embeddings, DOMAIN_INDEX["unknown"]))
    if getattr(enc, "lib", None) is not None:
        tables.append(("lib_id", 0, min(enc.lib.num_embeddings, len(enc.lib_seen)), LIB_INDEX["unknown"]))
    for key, low, high, default in tables:
        v = b[key]
        bad = (v < low) | (v >= high)
        if bad.any():
            rows = bad.nonzero().flatten().tolist()
            print(f"inverse encoder: {len(rows)} spectra with {key} outside [{low}, {high}) take {default}: "
                  + ", ".join(f"{ids[r]}={int(v[r])}" for r in rows), flush=True)
            b[key] = torch.where(bad, default, v)
    tok, cond = b["tok_spec"], b["spec_tok"]
    if (tok < -1).any() or (tok >= n).any() or (cond < 0).any() or (cond >= tok.numel()).any() \
            or not torch.isfinite(b["precursor_mz"]).all():
        raise ValueError(f"inverse encoder: a packed batch of {n} spectra maps a token or a condition out of range, "
                         "or has a non-finite precursor")
    return b


@torch.no_grad()
def embed_spectra(model, spectra: SpectrumStore, ids: np.ndarray, max_peaks: int, device, chunk: int = 1024) -> torch.Tensor:
    """Float32 embeddings of these spectra, packed into token rows of one full spectrum (embeddings do
    not depend on the packing)."""
    row_len = -(-(1 + max_peaks) // 8) * 8
    out = []
    for a in range(0, len(ids), chunk):
        b = {k: v.to(device) for k, v in query_batch(model, spectra, ids[a : a + chunk].tolist(), max_peaks, row_len).items()}
        with torch.autocast("cuda", dtype=amp_dtype()):
            out.append(model.spec(b).float())
    return torch.cat(out)


def score_candidates(model, cfg: dict, cands: pl.DataFrame, queries: pl.DataFrame, spectra: SpectrumStore,
                     device, block: int = 262144, workers: int = 16, peaks: Path | None = None,
                     layout_peaks: int = 128, compiled: bool = True) -> pl.DataFrame:
    """Per (qid, ik14): mean and max over the query's spectra of scale * cosine similarity (`inv_*`)
    and, with a cross head, of its logits (`xe_*`); `cands` has qid, ik14 and smiles (and formula, for
    the graph tower).

    Candidates (sorted by qid) are scored in blocks of whole queries; molecule embeddings are computed
    per block and never held for the whole table (tens of millions x d_embed would not fit).
    Fingerprints come from the cross-run cache (`fp_cache`).

    `peaks` (cross head only; meant for a stage-2 shortlist, not a pool): a directory for the cross
    logits' attribution to each query peak (`CrossHead._attributed`), in the per-peak layout a forward
    model keeping `layout_peaks` peaks a spectrum dumps its densities in (`casmi.peaks.CrossPeaks`).
    """
    assert cands["qid"].is_sorted(), "candidates must be sorted by qid"
    assert peaks is None or model.cross is not None, "per-peak attributions are the cross head's"
    if model.cfg.mol_tower == "graph":
        return score_joint(model, cfg, cands, queries, spectra, device, workers, peaks, layout_peaks, compiled)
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
# (spectrum, candidate) pairs per cross-head call, and the GPU memory for a block's per-molecule cache
# (`mol_cache_bytes`), which stays on the GPU while the block's pairs are scored and sets the block's size.
# 2.5 GiB is about what the cache took before it held each cross layer's key projections, within a T4's
# 15 GiB at test time.
MOL_CHUNK = 4096
GRAPH_ROWS = 1024
GRAPH_ROW_LEN = 136
MOL_ENTRIES = MOL_CHUNK * 320
PAIR_CHUNK = 4096
MOL_CACHE_BYTES = 5 << 29


def mol_cache_bytes(cfg: InverseConfig, dtype: torch.dtype) -> int:
    """GPU bytes `score_joint` keeps per distinct molecule of a block: the embedding (float32) and, with a
    cross head, the token validity, each cross layer's key projections (TOWER_TOKENS, 2 graph_d) and, with
    fragment evidence, the tower states (TOWER_TOKENS, graph_d), in the autocast dtype."""
    size = 4 * cfg.d_embed
    if cfg.cross_layers:
        width = 2 * cfg.graph_d * cfg.cross_layers + (cfg.graph_d if cfg.fragment_cuts else 0)
        size += TOWER_TOKENS * (1 + width * dtype.itemsize)
    return size


def tower_shape() -> InverseShape:
    """The static shape of a molecules-only tower batch (`tower_batches`)."""
    return InverseShape(spectra=1, rows=1, row_len=8, peaks=1, mols=MOL_CHUNK + 1, entries=MOL_ENTRIES, ce_values=1,
                        graph_rows=GRAPH_ROWS, graph_row_len=GRAPH_ROW_LEN)


def tower_batches(fps: FingerprintStore, graphs: GraphStore, fp_rows: np.ndarray, graph_rows: np.ndarray,
                  shape: InverseShape) -> list[tuple[torch.Tensor, int]]:
    """Collated tower batches of these molecules, in order: greedily as many as fit MOL_CHUNK slots,
    the fingerprint entries and (first-fit decreasing) the token rows."""
    tokens = graphs.atoms(graph_rows) + 1
    entries = fps.lengths(fp_rows)
    out, a = [], 0
    while a < len(fp_rows):
        b = min(a + MOL_CHUNK, len(fp_rows))
        b = a + max(1, min(np.searchsorted(np.cumsum(tokens[a:b]), GRAPH_ROWS * GRAPH_ROW_LEN, side="right"),
                           np.searchsorted(np.cumsum(entries[a:b]), MOL_ENTRIES, side="right")))
        while (pack_first_fit(tokens[a:b], GRAPH_ROW_LEN, GRAPH_ROWS)[0] < 0).any():
            b = a + max(1, (b - a) * 15 // 16)
        batch = MolBatch(fps.gather(fp_rows[a:b]), np.arange(b - a), None, graphs, graph_rows[a:b])
        buf, dropped = shape.collate(None, [], batch)
        assert dropped == 0
        out.append((buf, b - a))
        a = b
    return out


class JointBlocks(Dataset):
    """Candidates in blocks of `block` rows, taken in graph-cache order (`order`): the caches are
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
                 spec_deltas: np.ndarray, spec_prec: np.ndarray, cross_peaks: int, fragment_cuts: int = 0,
                 block: int = 16384):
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
            # np.unique's sorted codes and inverse (a dense rank), from polars: minutes faster on 38M strings.
            codes = cands["formula"].unique().sort().to_numpy()
            self.formula_id, self.n_formulas = (cands["formula"].rank("dense") - 1).to_numpy().astype(np.int64), len(codes)
            spans = (pl.DataFrame({"lo": self.spec_lo, "hi": self.spec_hi, "f": self.formula_id}).unique()
                     .select(pl.int_ranges("lo", "hi").alias("s"), "f").explode("s"))
            key_spec, key_formula = spans["s"].to_numpy().astype(np.int64), spans["f"].to_numpy()
            self.key_code = np.sort(key_spec * self.n_formulas + key_formula)
            key_spec, key_formula = self.key_code // self.n_formulas, self.key_code % self.n_formulas
            self.ann = np.zeros((len(self.key_code), 1 + cross_peaks, N_ANN), np.int16)
            annotate_keys(formula_counts(codes.tolist()), self.query_mz[:, 0].copy(), self.query_mz[:, 1:].copy(),
                          self.query_n - 1, spec_deltas, key_spec, key_formula, self.ann)
        self.shape = tower_shape()
        self.blocks = [(a, min(a + block, cands.height)) for a in range(0, cands.height, block)]

    def __len__(self) -> int:
        return len(self.blocks)

    def _chunks(self, fp_rows: np.ndarray, graph_rows: np.ndarray) -> list[tuple[torch.Tensor, int]]:
        return tower_batches(self.fps, self.graphs, fp_rows, graph_rows, self.shape)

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
        b = {k: v.to(device) for k, v in query_batch(model, spectra, part, max_peaks, row_len).items()}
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
                device, workers: int, peaks: Path | None = None, layout_peaks: int = 128,
                compiled: bool = True) -> pl.DataFrame:
    """`score_candidates` for the graph tower: molecules embedded block by block (`JointBlocks`), every
    (spectrum, candidate) pair of a block scored by the retrieval score and the cross head."""
    cross = model.cross is not None
    fragments = cross and model.cfg.fragment_cuts > 0
    q = queries.select("qid", "spectra").explode("spectra").with_row_index("row")
    spec_ids = q["spectra"].to_numpy()
    spec_emb, spec_q, spec_len, spec_mz = encode_query_spectra(model, spectra, spec_ids, cfg["max_peaks"], device)
    span = q.group_by("qid").agg(pl.col("row").min().alias("lo"), (pl.col("row").max() + 1).alias("hi"))
    per_cand = cands.select("qid").join(span, on="qid", how="left", maintain_order="left")
    assert per_cand["lo"].null_count() == 0, "candidates of queries without spectra"
    adducts = spectra.adducts
    assert (spectra.adduct_id[spec_ids] >= 0).all(), "spectra of unknown adducts cannot be annotated"
    deltas = np.stack([ion_deltas(int(adducts.charge[a]), float(adducts.carrier_mass[a])) for a in spectra.adduct_id[spec_ids]])
    dtype = amp_dtype()
    block = max(1, MOL_CACHE_BYTES // mol_cache_bytes(model.cfg, dtype))  # a block's distinct molecules are at most its candidates
    blocks = JointBlocks(cands, per_cand["lo"].to_numpy(), per_cand["hi"].to_numpy(), spec_mz, deltas,
                         spectra.precursor_mz[spec_ids],
                         model.cfg.cross_peaks if cross else 0, model.cfg.fragment_cuts, block)
    sink = None
    if peaks is not None:
        from casmi.peaks import CrossPeaks, peak_layout

        layout = peak_layout(spectra, dict(queries.select("qid", "spectra").iter_rows()), layout_peaks)
        sink = CrossPeaks(layout, cands["qid"].to_numpy(), spectra, spec_ids, cfg["max_peaks"], model.cfg.cross_peaks, device)
    attributed = sink is not None

    def molecules(batch):
        with torch.autocast("cuda", dtype=dtype):
            m = model.molecules(batch)
        return m.emb.float(), m.states, m.valid, m.keys

    def pair_logits(qs, x_len, ann, keys, kv_valid, kv=None, frag=None, fstat=None, fmask=None):
        with torch.autocast("cuda", dtype=dtype):
            x = model.cross.queries(qs, ann, frag, fstat)
            x_valid = torch.arange(qs.shape[1], device=qs.device) < x_len[:, None]
            fragments = {} if fmask is None else {"kv": kv, "atoms": fragment_atoms(fmask)}
            if not attributed:
                return model.cross(x, x_valid, keys, kv_valid, **fragments).float()
            logit, attr = model.cross(x, x_valid, keys, kv_valid, **fragments, attribution=True)
            return logit.float(), attr.float()

    if compiled:  # not for a few thousand candidates scored inside a training run: each call would compile anew
        molecules, pair_logits = torch.compile(molecules, dynamic=False), torch.compile(pair_logits, dynamic=False)
    scale = model.scale().item()
    n = cands.height
    kinds = ("inv", "xe", "joint") if cross else ("inv",)
    sums = {k: torch.zeros(n, device=device) for k in kinds}
    maxs = {k: torch.full((n,), -torch.inf, device=device) for k in kinds}
    count = torch.zeros(n, device=device)
    shape = blocks.shape
    loader = DataLoader(blocks, batch_size=None, shuffle=False, num_workers=workers)
    ann = torch.from_numpy(blocks.ann).to(device) if cross else None
    for item in tqdm(loader, total=len(blocks), desc="joint scores"):
        # Per distinct molecule: embedding and (cross head) validity, each layer's key projections and
        # (fragment evidence) token states, so a molecule's pairs with several spectra share them.
        n_mols = sum(c for _, c in item["chunks"])
        per_mol, a = None, 0
        for buf, c in item["chunks"]:
            e, st, va, ks = molecules(shape.views(buf.to(device, non_blocking=True)))
            parts = [e, va, *(ks or ()), st if fragments else None] if cross else [e]
            if per_mol is None:
                per_mol = [None if t is None else t.new_empty(n_mols, *t.shape[1:]) for t in parts]
            for dst, t in zip(per_mol, parts, strict=True):
                if t is not None:
                    dst[a : a + c] = t[:c]
            a += c
        emb = per_mol[0]
        cand_mol = item["cand_mol"].to(device)
        pc, ps = item["pair_cand"].to(device), item["pair_spec"].to(device)
        mol = cand_mol[pc]
        scores = {"inv": scale * (emb[mol] * spec_emb[ps]).sum(-1)}
        dest = item["cand"].to(device)[pc]
        if cross:
            valid, keys, states = per_mol[1], per_mol[2:-1], per_mol[-1]
            pa = item["pair_ann"].to(device)
            if fragments:
                frag, fstat, fmask = item["frag"].to(device), item["fstat"].to(device), item["fmask"].to(device)
            xe = torch.empty(len(pc), device=device)
            for b in range(0, len(pc), PAIR_CHUNK):
                idx = torch.arange(b, b + PAIR_CHUNK, device=device).clamp(max=len(pc) - 1)  # padded with the last pair
                m, s = mol[idx], ps[idx]
                evidence = (states[m], frag[idx], fstat[idx], fmask[idx]) if fragments else ()
                logits = pair_logits(spec_q[s], spec_len[s], ann[pa[idx]], [k[m] for k in keys], valid[m], *evidence)
                if attributed:
                    logits, attr = logits
                    real = min(PAIR_CHUNK, len(pc) - b)
                    sink.place(dest[b : b + real], s[:real], attr[:real, 1:])  # token 0 is the condition token
                xe[b : b + PAIR_CHUNK] = logits[: len(pc) - b]
            scores["xe"] = xe
            scores["joint"] = scores["inv"] + xe  # the sum the training validation selects by (val_sum_mrr)
        count.index_add_(0, dest, torch.ones_like(scores["inv"]))
        for k, v in scores.items():
            sums[k].index_add_(0, dest, v)
            maxs[k].scatter_reduce_(0, dest, v, reduce="amax")
    if sink is not None:
        sink.write(peaks, cands.select("qid", "ik14"))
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
    ap.add_argument("--peaks", type=Path, default=None,
                    help="directory for the cross logits' per-peak attributions (score_candidates; for a stage-2 shortlist)")
    ap.add_argument("--layout-peaks", type=int, default=128, help="with --peaks: peaks a spectrum the forward model keeps")
    args = ap.parse_args()
    device = torch.device("cuda")
    model, cfg = load_inverse(args.ckpt, device, args.unseen_lib, args.own_library)
    columns = ["qid", "ik14", "smiles"] + (["formula"] if cfg["model"].get("mol_tower") == "graph" else [])
    cands = pl.read_parquet(args.candidates, columns=columns)
    queries = read_queries(args.queries)
    out = score_candidates(model, cfg, cands, queries, SpectrumStore(args.spectra), device, peaks=args.peaks,
                           layout_peaks=args.layout_peaks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(args.out)


if __name__ == "__main__":
    main()
