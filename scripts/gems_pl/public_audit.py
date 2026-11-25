"""Find measured, mirror and writer-prior exposure in the public calibration roster."""

from pathlib import Path

import numpy as np
import polars as pl

from casmi import receipt
from casmi.aligned.holdout import Holdout
from casmi.aligned.pack import ROLE_TRAIN, key_ids
from casmi.data import mirrors
from casmi.data.held_panels import SERIES, exclusion
from casmi.forward.refit import require_reference_prefix


def eligible_public(data: Path, public: pl.DataFrame, corrected: Path) -> tuple[pl.DataFrame, dict]:
    corpus, library = data / "corpus", data / "library"
    meta_path = corpus / "spectra_store/meta.parquet"
    lib_path = library / "spectra_store/meta.parquet"
    meta = pl.read_parquet(meta_path, columns=["spec_id", "mol_id"])
    lib = pl.read_parquet(lib_path, columns=meta.columns)
    require_reference_prefix(meta, lib)
    mz = library / "spectra_store/mz.npy"
    stat = mz.stat()
    generation = (library / "mirrors" /
                  f"v{mirrors.VERSION}_build{mirrors.TOL_BUILD:g}_tol{mirrors.TOL:g}"
                  f"_icos{mirrors.ICOS:g}_n{mirrors.N_MIN}_prec{mirrors.PREC:g}" /
                  f"{mz.name}.{stat.st_size}.{stat.st_mtime_ns}")
    if Path((generation / "source.txt").read_text()) != mz.resolve():
        raise ValueError("the registered mirror graph addresses another acquisition store")
    mirror_paths = {k: generation / f"{k}.npy" for k in ("a", "b", "dmz", "icos", "n", "dprec", "same_mode")}
    pairs = {k: np.load(p, mmap_mode="r", allow_pickle=False) for k, p in mirror_paths.items()}
    valid = mirrors.is_copy(pairs, n_min=1)
    group = mirrors.groups(len(lib), pairs["a"][valid], pairs["b"][valid])
    selected = public.select("qid", scan="spectra").explode("scan", empty_as_null=False)
    components = selected.with_columns(pl.Series("group", group[selected["scan"].to_numpy()])).select("qid", "group").unique()
    touched = np.flatnonzero(np.isin(group[:len(meta)], components["group"].to_numpy()))
    guard = exclusion((SERIES,), corpus=corpus, bench=data / "bench")

    aliases = pl.read_parquet(corrected, columns=["mol_id", "key", "metric_key"]).join(
        public.select("qid", "metric_key"), on="metric_key", validate="m:1")
    owners = np.union1d(meta["mol_id"].to_numpy()[touched], aliases["mol_id"].to_numpy())
    s2_path = data / "e2s/ksel/s2.parquet"
    s2 = pl.read_parquet(s2_path, columns=["group"])["group"].unique()
    paths = {"corpus_meta": meta_path, "library_meta": lib_path, "s2": s2_path, **mirror_paths}
    blocked = {}

    for model, release in (("omni", "kgroups"), ("iso", "kmine2")):
        member_path = data / f"e2s/{release}/members.parquet"
        paths[model] = member_path
        active = (pl.scan_parquet(member_path).select("mol_id", "group", "spectra")
                  .filter(pl.col("mol_id").is_in(owners.tolist()) & ~pl.col("group").is_in(s2.implode())
                          & ~pl.col("mol_id").is_in(guard.mols.tolist())).collect()
                  .explode("spectra", empty_as_null=False))
        active = active.filter(~pl.Series(guard.spectra[active["spectra"].to_numpy()]))
        physical = active["spectra"].to_numpy()
        copied = components.filter(pl.col("group").is_in(np.unique(group[physical]).tolist()))["qid"]
        observed = aliases.filter(pl.col("mol_id").is_in(active["mol_id"].implode()))["qid"]
        blocked[model] = sorted(set(copied.to_list()) | set(observed.to_list()))

    lossless = data / "tmp/writer_lossless_20261123"
    pack = lossless / "wpack2_p128"
    hpath = lossless / "holdout_z_np500.parquet"
    hold = Holdout.read(hpath)
    molecules = pl.read_parquet(pack / "molecules.parquet", columns=["mol_id", "key", "train", "spellings"]).with_row_index("mol")
    active = molecules.filter(pl.col("train") & (pl.col("spellings") > 0) & ~pl.Series(np.isin(key_ids(molecules["key"]), hold.structures)))
    writer = (pl.scan_parquet(pack / "spectra.parquet").select("spec_id", "mol", "role")
              .filter(((pl.col("role") & ROLE_TRAIN) != 0) & pl.col("mol").is_in(active["mol"].implode())).collect())
    # the writer pack stores the physical corpus ordinal in spec_id
    physical = writer["spec_id"].to_numpy()
    if (physical < 0).any() or (physical >= len(meta)).any():
        raise ValueError("an active writer acquisition is outside the registered corpus")
    writer_copy = components.filter(pl.col("group").is_in(np.intersect1d(group[physical], components["group"].to_numpy()).tolist()))["qid"]
    writer_true = aliases.filter(pl.col("mol_id").is_in(active["mol_id"].implode()))["qid"]
    blocked["writer_measured"] = sorted(set(writer_copy.to_list()) | set(writer_true.to_list()))

    prior_path = pack / "prior_key.npy"
    prior = np.load(prior_path, mmap_mode="r")
    ids = np.c_[key_ids(aliases["key"]), key_ids(aliases["metric_key"])]
    relevant = np.unique(ids[~np.isin(ids, hold.prior)])
    seen = set()
    for start in range(0, len(prior), 131072):
        seen.update(np.intersect1d(relevant, prior[start:start + 131072]).tolist())
    blocked["writer_prior_or_synth"] = sorted(
        aliases.filter(pl.Series(np.isin(ids, np.fromiter(seen, np.uint64)).any(axis=1)))["qid"].unique().to_list())
    paths.update(writer_holdout=hpath, writer_mols=pack / "molecules.parquet",
                 writer_spectra=pack / "spectra.parquet", writer_prior=prior_path)
    base = data.parent / "runs"
    paths.update(omni_checkpoint=base / "omni/ladder/omni-kin2/ema_2822.pt",
                 omni_config=base / "omni/ladder/omni-kin2/config.json",
                 iso_checkpoint=base / "isoformer/stage1-1b/ema_best.pt",
                 iso_config=base / "isoformer/stage1-1b/config.json",
                 writer_checkpoint=lossless / "runs/lossless_s0/best.pt")
    veto = sorted({q for qids in blocked.values() for q in qids})
    return (public.filter(~pl.col("qid").is_in(veto)),
            {"blocked_qids": blocked, "sources": {k: receipt.file_digest(p) for k, p in paths.items()}})
