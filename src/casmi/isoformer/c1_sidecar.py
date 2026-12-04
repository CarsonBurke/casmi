"""V4-clean candidate-anchored C1NeuralMatcher feature sidecar and runtime lookup store."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.chem import parse_adduct
from casmi.isoformer.c1_matcher import (
    DEFAULT_M_MAX,
    C1MatcherConfig,
    C1NeuralMatcher,
    score_candidate_pairs_neural,
)
from casmi.isoformer.library import C1_FEATURES, LibraryEvidence
from casmi.isoformer.library_data import _lookup
from casmi.spectra import LIB_ALIASES, SpectrumStore


class C1CandidateStore:
    """Fast `(bag_id, row) -> (5,)` float32 lookup for detached V4-clean C1NeuralMatcher features.

    Feature layout (matches `casmi.isoformer.library.C1_FIELDS`):
      0: `c1_logit` (raw bag logit, clamped [-15, 15])
      1: `c1_prob` (calibrated posterior P(same_molecule | Q, R) in [0, 1])
      2: `c1_n_matched_log` (`log1p(c1_max_n_matched) / 3.0`)
      3: `c1_compat_pol_frac` (polarity-compatible scan match fraction in [0, 1])
      4: `c1_has_match` (`1.0` iff `c1_max_n_matched >= 1` and `c1_prob > 0`, else `0.0`)
    """

    def __init__(self, keys: np.ndarray, feats: np.ndarray) -> None:
        self.keys = np.ascontiguousarray(keys, dtype=np.int64)
        self.feats = np.ascontiguousarray(feats, dtype=np.float32)
        if self.keys.ndim != 2 or self.keys.shape[1] != 2:
            raise ValueError(f"keys must have shape (N, 2), got {self.keys.shape}")
        if self.feats.shape != (len(self.keys), C1_FEATURES):
            raise ValueError(f"feats must have shape ({len(self.keys)}, {C1_FEATURES}), got {self.feats.shape}")

    @classmethod
    def empty(cls) -> C1CandidateStore:
        return cls(np.zeros((0, 2), dtype=np.int64), np.zeros((0, C1_FEATURES), dtype=np.float32))

    @classmethod
    def from_dataframe(
        cls,
        df: pl.DataFrame,
        *,
        id_col: str = "bag_id",
        min_prob: float = 0.0,
        margin_gate: bool = False,
        margin_min_prob: float = 0.50,
        margin_min_gap: float = 0.15,
        margin_min_peaks: int = 3,
    ) -> C1CandidateStore:
        if df.is_empty():
            return cls.empty()
        pol_col = "c1_compat_pol_match_frac" if "c1_compat_pol_match_frac" in df.columns else "c1_match_frac"
        agg = (
            df.select(
                pl.col(id_col).cast(pl.Int64).alias("_id"),
                pl.col("row").cast(pl.Int64).alias("_row"),
                pl.when(pl.col("c1_logit").cast(pl.Float32).is_finite())
                .then(pl.col("c1_logit").cast(pl.Float32))
                .otherwise(None)
                .alias("_logit"),
                pl.when(pl.col("c1_prob").cast(pl.Float32).is_finite())
                .then(pl.col("c1_prob").cast(pl.Float32))
                .otherwise(None)
                .alias("_prob"),
                pl.col("c1_max_n_matched").cast(pl.Int32).alias("_nm"),
                pl.when(pl.col(pol_col).cast(pl.Float32).is_finite())
                .then(pl.col(pol_col).cast(pl.Float32))
                .otherwise(0.0)
                .alias("_pol"),
            )
            .sort(["_id", "_row", "_prob", "_logit"], descending=[False, False, True, True], nulls_last=True)
            .unique(subset=["_id", "_row"], keep="first", maintain_order=True)
            .sort(["_id", "_row"])
            .with_columns(
                pl.col("_logit").fill_null(-15.0),
                pl.col("_prob").fill_null(0.0),
            )
        )
        keys = np.column_stack((agg["_id"].to_numpy(), agg["_row"].to_numpy())).astype(np.int64)
        logit = np.clip(agg["_logit"].to_numpy().astype(np.float32), -15.0, 15.0)
        prob = np.clip(agg["_prob"].to_numpy().astype(np.float32), 0.0, 1.0)
        nm = np.maximum(agg["_nm"].to_numpy().astype(np.float32), 0.0)
        pol = np.clip(agg["_pol"].to_numpy().astype(np.float32), 0.0, 1.0)
        p_thr = float(min_prob)
        if margin_gate:
            # Compute per-bag leave-one-out maximum probability (handles ties & singleton bags cleanly)
            ids_arr = keys[:, 0]
            other_max = np.zeros(len(keys), dtype=np.float32)
            i = 0
            n_k = len(keys)
            while i < n_k:
                j = i + 1
                bi = ids_arr[i]
                while j < n_k and ids_arr[j] == bi:
                    j += 1
                if j - i >= 2:
                    seg = prob[i:j]
                    top_pos = int(np.argmax(seg))
                    top_val = float(seg[top_pos])
                    # Second highest across all other rows in this bag
                    second_val = float(np.max(np.delete(seg, top_pos)))
                    other_max[i:j] = top_val
                    other_max[i + top_pos] = second_val
                i = j
            uncond_thr = p_thr if p_thr > 0.0 else 0.80
            uncond_ok = (nm >= 1.0) & (prob >= uncond_thr)
            margin_ok = (
                (nm >= float(margin_min_peaks))
                & (prob >= float(margin_min_prob))
                & ((prob - other_max) >= float(margin_min_gap))
            )
            has_m = uncond_ok | margin_ok
        else:
            has_m = (nm >= 1.0) & (prob >= p_thr if p_thr > 0.0 else prob > 0.0)
        feats = np.zeros((len(keys), C1_FEATURES), dtype=np.float32)
        feats[has_m, 0] = logit[has_m]
        feats[has_m, 1] = prob[has_m]
        feats[has_m, 2] = np.log1p(nm[has_m]) / 3.0
        feats[has_m, 3] = pol[has_m]
        feats[has_m, 4] = 1.0
        return cls(keys, feats)

    @classmethod
    def load(
        cls,
        path: Path,
        *,
        id_col: str = "bag_id",
        min_prob: float = 0.0,
        margin_gate: bool = False,
        margin_min_prob: float = 0.50,
        margin_min_gap: float = 0.15,
        margin_min_peaks: int = 3,
    ) -> C1CandidateStore:
        return cls.from_dataframe(
            pl.read_parquet(path),
            id_col=id_col,
            min_prob=min_prob,
            margin_gate=margin_gate,
            margin_min_prob=margin_min_prob,
            margin_min_gap=margin_min_gap,
            margin_min_peaks=margin_min_peaks,
        )

    def assemble(self, bag_ids: np.ndarray, cand_rows: np.ndarray) -> torch.Tensor:
        """Assemble `(B, K, 5)` float32 C1 feature tensor for `(bag_ids[b], cand_rows[b, k])`."""
        bag_ids = np.asarray(bag_ids, dtype=np.int64)
        cand_rows = np.asarray(cand_rows, dtype=np.int64)
        B, K = cand_rows.shape
        out = np.zeros((B, K, C1_FEATURES), dtype=np.float32)
        if len(self.keys) == 0:
            return torch.from_numpy(out)
        cb, ck = np.nonzero((cand_rows >= 0) & (bag_ids[:, None] >= 0))
        if len(cb) > 0:
            req = np.column_stack((bag_ids[cb], cand_rows[cb, ck]))
            idx, hit = _lookup(self.keys, req)
            if hit.any():
                out[cb[hit], ck[hit]] = self.feats[idx[hit]]
        return torch.from_numpy(out)


def attach_c1_features(ev: LibraryEvidence, c1_feat: torch.Tensor | None) -> LibraryEvidence:
    """Attach a `(B, K, 5)` C1 feature tensor to an existing `LibraryEvidence`."""
    return ev._replace(c1_feat=c1_feat)


def load_c1_matcher(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    """Load a trained `C1NeuralMatcher` or `C1PeakFormer` checkpoint onto `device` in eval mode."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_d = ck["cfg"]
    if "p_max" in cfg_d:
        from casmi.isoformer.c1_peakformer import C1PeakFormer, C1PeakFormerConfig

        model: torch.nn.Module = C1PeakFormer(C1PeakFormerConfig(**cfg_d)).to(device)
    else:
        model = C1NeuralMatcher(C1MatcherConfig(**cfg_d)).to(device)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    return model


@dataclass(frozen=True)
class V4LibraryGuard:
    """Signed V4-clean public library store, metadata, copy components, and embargo key sets."""

    store: SpectrumStore
    meta: pl.DataFrame
    components: np.ndarray
    fit_scans: np.ndarray
    held_owners: np.ndarray
    fit_blocked: set[str]
    eval_blocked: set[str]


def load_v4_library_guard(data_root: Path) -> V4LibraryGuard:
    """Load the signed V4-clean public library store and embargo sets (ZERO NIST, ZERO H2)."""
    import sys

    repo_root = str(data_root.resolve().parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from scripts.iso_rag import c1_census as census
    from scripts.iso_rag.reference_guard import copy_components

    store = SpectrumStore(data_root / census.LIBRARY)
    meta = store.meta.with_row_index("spec_row")
    atlas = pl.read_parquet(data_root / census.ATLAS, columns=["mol_id", "metric_key"])
    meta = meta.join(atlas, on="mol_id", how="left").rename({"metric_key": "key"})

    guard_dir = data_root / census.GUARD
    fit_scans = np.load(guard_dir / "fit-scans.npy")
    sel_scans = np.load(guard_dir / "selection-scans.npy")
    held_owners = np.load(guard_dir / "held-owners.npy")

    outer_keys = pl.read_parquet(guard_dir / "outer-keys.parquet")["metric_key"]
    synth_keys = pl.read_parquet(guard_dir / "synthetic-excluded-keys.parquet")["metric_key"]
    omni_veto = pl.read_parquet(data_root / census.OMNI_FIT / "blocked-keys.parquet")["metric_key"]
    s2_owners = pl.read_parquet(data_root / "e2s/ksel/s2.parquet", columns=["mol_id"])["mol_id"].unique()
    s2_keys = atlas.filter(pl.col("mol_id").cast(pl.Int64).is_in(s2_owners.implode()))["metric_key"]
    sel_owners = meta["mol_id"].gather(sel_scans).unique()
    sel_keys = atlas.filter(pl.col("mol_id").is_in(sel_owners.implode()))["metric_key"]
    w1_keys = pl.read_parquet(data_root / census.W1, columns=["key"])["key"]
    h1_schema = pl.read_parquet_schema(data_root / census.H1)
    h1_keys = pl.read_parquet(data_root / census.H1, columns=["key"])["key"] if "key" in h1_schema else pl.Series([], dtype=pl.String)
    np5_keys = pl.read_parquet(
        data_root / "tmp/iso_unified_20261124/eval/np500-k128/bags.parquet", columns=["truth_key"]
    )["truth_key"]

    eval_blocked = set(pl.concat([outer_keys, synth_keys, w1_keys, h1_keys, np5_keys]).drop_nulls().unique().to_list())
    fit_blocked = eval_blocked | set(pl.concat([omni_veto, s2_keys, sel_keys]).drop_nulls().unique().to_list())

    analog = census.read(data_root / census.ANALOG)["guard"]
    exact, proc_w, _ = census.source_snapshots(data_root, meta, analog["mirrors"])
    cont_path = data_root / "tmp/iso_rag_20261124/c1-w1-cross-adduct/contained-copy-witnesses.parquet"
    if cont_path.exists():
        cw = pl.read_parquet(cont_path, columns=["query_row", "reference_row"]).to_numpy()
        if len(cw):
            proc_w = np.concatenate([proc_w, cw], axis=0)
    components = copy_components(exact, proc_w)
    return V4LibraryGuard(
        store=store,
        meta=meta,
        components=components,
        fit_scans=fit_scans,
        held_owners=held_owners,
        fit_blocked=fit_blocked,
        eval_blocked=eval_blocked,
    )


def _adduct_neutral_offsets(adducts: pl.Series) -> dict[str, float]:
    masses: dict[str, float] = {}
    for name in adducts.drop_nulls().unique().to_list():
        ion = parse_adduct(str(name))
        if ion is not None and ion.n_mol == 1 and abs(ion.charge) == 1:
            masses[str(name)] = float(ion.neutral_mass(0))
    return masses


def build_s3_fit_c1_pairs(
    guard: V4LibraryGuard,
    s3_dir: Path,
    blocked_fit_bags_path: Path | None = None,
    *,
    max_cands: int = 24,
    max_scans: int = 12,
    precursor_da: float = 0.02,
) -> pl.DataFrame:
    """Build strictly V4-clean candidate-anchored C1 pairs for `lists-s3-strict` fit bags.

    Enforces ALL V4 invariants:
      - Reference spectra strictly from `fit_scans`, `high_res=True`, `n_peaks >= 2`.
      - Reference keys strictly exclude `fit_blocked` (outer/synth/omni/s2/selection/W1/H1/NP500).
      - Reference owners strictly exclude `held_owners`.
      - Independent library: `ref_lib` excluded if it matches ANY scan's canonical library in the query bag.
      - Full-bag copy-component exclusion: `components[lib_row]` excluded if it matches ANY scan's
        copy component in the query bag (including `contained-copy-witnesses`).
    """
    b_df = pl.read_parquet(s3_dir / "bags.parquet").filter(pl.col("split") == "fit")
    if blocked_fit_bags_path is not None and blocked_fit_bags_path.is_file():
        blk = pl.read_parquet(blocked_fit_bags_path)["bag_id"].implode()
        b_df = b_df.filter(~pl.col("bag_id").is_in(blk))
    b_df = b_df.filter(pl.col("spectra").list.len() > 0)

    l_df = (
        pl.read_parquet(s3_dir / "lists_s3.parquet")
        .join(b_df.select("bag_id"), on="bag_id", how="inner")
        .sort(["bag_id", "is_true", "rank"], descending=[False, True, False])
        .with_columns(pl.cum_count("row").over("bag_id").alias("_pos"))
        .filter(pl.col("_pos") <= max_cands)
        .drop("_pos")
    )

    ref_df = guard.meta.filter(
        pl.col("spec_row").cast(pl.Int64).is_in(pl.Series(guard.fit_scans, dtype=pl.Int64).implode())
        & pl.col("high_res")
        & (pl.col("key").str.len_bytes() == 14)
        & ~pl.col("key").is_in(pl.Series(list(guard.fit_blocked), dtype=pl.String).implode())
        & ~pl.col("mol_id").is_in(pl.Series(guard.held_owners).implode())
        & (pl.col("n_peaks") >= 2)
    ).select(
        "key",
        "mode",
        "adduct",
        lib_row=pl.col("spec_row").cast(pl.Int64),
        ref_lib=pl.col("lib").replace(LIB_ALIASES),
        ref_precursor="precursor_mz",
    )

    queries = (
        b_df.select(pl.col("bag_id").cast(pl.Int64), pl.col("spectra").list.head(max_scans))
        .explode("spectra", empty_as_null=True)
        .drop_nulls("spectra")
        .rename({"spectra": "query_row"})
        .cast({"query_row": pl.Int64})
    )
    qmeta = guard.meta.filter(
        pl.col("spec_row").cast(pl.Int64).is_in(queries["query_row"].unique().implode())
    ).select(
        query_row=pl.col("spec_row").cast(pl.Int64),
        query_lib=pl.col("lib").replace(LIB_ALIASES),
        query_precursor="precursor_mz",
        mode="mode",
        adduct="adduct",
    )
    q = queries.join(qmeta, on="query_row", how="left")
    masses = _adduct_neutral_offsets(pl.concat([q["adduct"], ref_df["adduct"]]))
    q = q.with_columns(
        q_neu=pl.col("query_precursor") + pl.col("adduct").replace_strict(masses, default=None, return_dtype=pl.Float64)
    )
    ref_df = ref_df.with_columns(
        r_neu=pl.col("ref_precursor") + pl.col("adduct").replace_strict(masses, default=None, return_dtype=pl.Float64)
    )

    cands = l_df.select(pl.col("bag_id").cast(pl.Int64), "row", "key").filter(
        (pl.col("key").str.len_bytes() == 14) & pl.col("key").is_in(ref_df["key"].unique().implode())
    )
    pairs = (
        cands.join(q, on="bag_id")
        .join(ref_df, on=["key", "mode"])
        .filter(
            (pl.col("query_lib") != pl.col("ref_lib"))
            & pl.col("query_precursor").is_finite()
            & pl.col("ref_precursor").is_finite()
            & (
                ((pl.col("adduct") == pl.col("adduct_right")) & ((pl.col("query_precursor") - pl.col("ref_precursor")).abs() <= precursor_da))
                | ((pl.col("q_neu") - pl.col("r_neu")).abs() <= precursor_da)
            )
        )
        .select("bag_id", "row", "key", "query_row", "lib_row", "ref_lib")
    )
    # Full-bag library exclusion + full-bag copy-component exclusion
    q_libs = q.select("bag_id", "query_lib").unique()
    q_comps = (
        queries.with_columns(comp=pl.Series(guard.components[queries["query_row"].to_numpy()]))
        .select("bag_id", "comp")
        .unique()
    )
    pairs = pairs.join(q_libs, left_on=["bag_id", "ref_lib"], right_on=["bag_id", "query_lib"], how="anti")
    pairs = (
        pairs.with_columns(r_comp=pl.Series(guard.components[pairs["lib_row"].to_numpy()]))
        .join(q_comps, left_on=["bag_id", "r_comp"], right_on=["bag_id", "comp"], how="anti")
        .select("bag_id", "row", "key", "query_row", "lib_row")
        .unique()
        .sort(["bag_id", "row", "key", "query_row", "lib_row"])
    )
    return pairs


def build_external_panel_c1_pairs(
    guard: V4LibraryGuard,
    qstore: SpectrumStore,
    bags_df: pl.DataFrame,
    lists_df: pl.DataFrame,
    *,
    id_col: str = "bag_id",
    key_col: str = "key",
    max_scans: int = 12,
    precursor_da: float = 0.02,
) -> pl.DataFrame:
    """Build strictly V4-clean candidate-anchored C1 pairs for an external eval panel (NP500, H1, SwapGuard).

    Strictly excludes ALL `eval_blocked` keys from the public reference library so zero-exposure panels
    never see held-out molecules.
    """
    spec_col = "spectra" if "spectra" in bags_df.columns else "scans"
    qmeta = qstore.meta.with_row_index("spec_row").select(
        query_row=pl.col("spec_row").cast(pl.Int64),
        query_precursor="precursor_mz",
        mode="mode",
        adduct="adduct",
    )
    q = (
        bags_df.select(pl.col(id_col).cast(pl.Int64).alias("bag_id"), pl.col(spec_col).list.head(max_scans).alias("_sp"))
        .explode("_sp", empty_as_null=True)
        .drop_nulls("_sp")
        .rename({"_sp": "query_row"})
        .cast({"query_row": pl.Int64})
        .join(qmeta, on="query_row", how="left")
    )
    ref_df = guard.meta.filter(
        pl.col("high_res")
        & (pl.col("key").str.len_bytes() == 14)
        & ~pl.col("key").is_in(pl.Series(list(guard.eval_blocked), dtype=pl.String).implode())
        & (pl.col("n_peaks") >= 2)
    ).select(
        "key",
        "mode",
        "adduct",
        lib_row=pl.col("spec_row").cast(pl.Int64),
        ref_precursor="precursor_mz",
    )
    masses = _adduct_neutral_offsets(pl.concat([q["adduct"], ref_df["adduct"]]))
    q = q.with_columns(
        q_neu=pl.col("query_precursor") + pl.col("adduct").replace_strict(masses, default=None, return_dtype=pl.Float64)
    )
    ref_df = ref_df.with_columns(
        r_neu=pl.col("ref_precursor") + pl.col("adduct").replace_strict(masses, default=None, return_dtype=pl.Float64)
    )
    cands = lists_df.select(
        pl.col(id_col).cast(pl.Int64).alias("bag_id"),
        pl.col("row").cast(pl.Int64),
        pl.col(key_col).cast(pl.String).alias("key"),
    ).filter((pl.col("key").str.len_bytes() == 14) & pl.col("key").is_in(ref_df["key"].unique().implode()))
    return (
        cands.join(q, on="bag_id")
        .join(ref_df, on=["key", "mode"])
        .filter(
            pl.col("query_precursor").is_finite()
            & pl.col("ref_precursor").is_finite()
            & (
                ((pl.col("adduct") == pl.col("adduct_right")) & ((pl.col("query_precursor") - pl.col("ref_precursor")).abs() <= precursor_da))
                | ((pl.col("q_neu") - pl.col("r_neu")).abs() <= precursor_da)
            )
        )
        .select("bag_id", "row", "key", "query_row", "lib_row")
        .unique()
        .sort(["bag_id", "row", "key", "query_row", "lib_row"])
    )


def score_and_cache_c1_pairs(
    pairs: pl.DataFrame,
    qstore: SpectrumStore,
    rstore: SpectrumStore,
    matcher: torch.nn.Module,
    device: torch.device,
    out_path: Path | None = None,
    *,
    m_max: int = DEFAULT_M_MAX,
) -> pl.DataFrame:
    """Score V4-clean pairs with `C1NeuralMatcher` or `C1PeakFormer` and optionally write to parquet."""
    if isinstance(matcher, C1NeuralMatcher):
        df = score_candidate_pairs_neural(pairs, qstore, rstore, matcher, device, m_max=m_max)
    else:
        from casmi.isoformer.c1_peakformer import C1PeakFormer, score_candidate_pairs_peakformer

        if not isinstance(matcher, C1PeakFormer):
            raise TypeError(f"Unsupported C1 matcher type: {type(matcher)!r}")
        df = score_candidate_pairs_peakformer(pairs, qstore, rstore, matcher, device, m_max=m_max)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(out_path)
    return df
