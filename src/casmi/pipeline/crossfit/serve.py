from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.core.cache import random_access
from casmi.core.chem import metric_key, parse_adduct
from casmi.core.metric import MAX_RANK
from casmi.core.runtime import deadline_exceeded, rss_stats_mb
from casmi.pipeline.crossfit import catalogue, lists, pack, scorer

FALLBACK_SMILES = (
    "O=C(O)c1ccccc1O",
    "O=C(O)c1cc(O)c(O)c(O)c1",
    "O=C(O)/C=C/c1ccc(O)c(O)c1",
    "COc1cc(/C=C/C(=O)O)ccc1O",
    "O=C(O)/C=C/c1ccc(O)cc1",
    "O=C(/C=C/c1ccc(O)c(O)c1)O[C@@H]1C[C@@](O)(C(=O)O)C[C@@H](O)[C@H]1O",
    "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
    "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",
    "O=c1cc(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
    "O=c1cc(-c2ccc(O)cc2)oc2cc(O)cc(O)c12",
    "O=C1CC(c2ccc(O)cc2)Oc2cc(O)cc(O)c21",
    "Oc1cc(O)c2c(c1)O[C@H](c1ccc(O)c(O)c1)[C@@H](O)C2",
    "Oc1cc(O)c2c(c1)O[C@H](c1cc(O)c(O)c(O)c1)[C@H](O)C2",
    "CC1OC(OCC2OC(Oc3c(-c4ccc(O)c(O)c4)oc4cc(O)cc(O)c4c3=O)C(O)C(O)C2O)C(O)C(O)C1O",
    "O=c1cc(-c2ccccc2)oc2cc(O)c(O)c(O)c12",
    "O=c1cc(-c2ccccc2)oc2cc(O)cc(O)c12",
    "O=c1c(-c2ccc(O)cc2)coc2cc(O)cc(O)c12",
    "O=c1c(-c2ccc(O)cc2)coc2cc(O)ccc12",
    "Oc1ccc(/C=C/c2cc(O)cc(O)c2)cc1",
    "COc1cc(/C=C/C(=O)CC(=O)/C=C/c2ccc(O)c(OC)c2)ccc1O",
    "COc1cc(C(=O)O)ccc1O",
    "COc1cc(C(=O)O)cc(OC)c1O",
    "O=C(O)c1ccc(O)c(O)c1",
    "COc1cc(/C=C/C(=O)O)cc(OC)c1O",
    "O=c1ccc2ccc(O)cc2o1",
    "COc1cc2ccc(=O)oc2cc1O",
    "COc1ccc2cc3[n+](cc2c1OC)CCc1cc2c(cc1-3)OCO2",
    "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    "C[n+]1cccc(C(=O)[O-])c1",
    "C[N+](C)(C)CC(=O)[O-]",
)
DOMAINS = {name: i for i, name in enumerate(lists.DOMAINS)}


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _domain_of(instrument: str | None) -> int:
    s = (instrument or "").lower()
    if "orbitrap" in s:
        return DOMAINS.get("orbitrap", 0)
    if "qtof" in s or "q-tof" in s:
        return DOMAINS.get("qtof", 0)
    if "itft" in s:
        return DOMAINS.get("itft", 0)
    return DOMAINS.get("timstof", 0)


def _parse_ce(val) -> tuple[float, float, float, bool]:
    if val is None:
        return 0.0, 0.0, 0.0, False
    if isinstance(val, (int, float)):
        if np.isfinite(val):
            v = float(val)
            return v, v, v, True
        return 0.0, 0.0, 0.0, False
    vals = [float(x) for x in val if x is not None and np.isfinite(float(x))]
    if not vals:
        return 0.0, 0.0, 0.0, False
    return min(vals), sum(vals) / len(vals), max(vals), True


def _pack_scans(frame: pl.DataFrame, adduct_vocab: dict[str, int]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    n = frame.height
    mz = np.zeros((n, pack.PEAKS), np.float32)
    inten = np.zeros((n, pack.PEAKS), np.float16)
    count = np.zeros(n, np.int16)
    precursor = np.zeros(n, np.float64)
    neutral = np.full(n, np.nan, np.float64)
    adduct = np.zeros(n, np.int16)
    ce = np.zeros((n, 3), np.float32)
    has_ce = np.zeros(n, np.bool_)

    mzs_col = frame["ms2_mzs"].to_list()
    its_col = frame["ms2_normalized_intensities"].to_list()
    pmz_col = frame["precursor_mz"].to_list()
    add_col = frame["adduct"].to_list()
    ce_col = frame["collision_energy_ev"].to_list() if "collision_energy_ev" in frame.columns else [None] * n

    for i in range(n):
        m_arr = np.asarray(mzs_col[i] or [], dtype=np.float32)
        it_arr = np.asarray(its_col[i] or [], dtype=np.float32)
        k = min(len(m_arr), len(it_arr))
        if k > 0:
            m_arr, it_arr = m_arr[:k], it_arr[:k]
            valid_p = np.isfinite(m_arr) & np.isfinite(it_arr) & (it_arr > 0)
            m_arr, it_arr = m_arr[valid_p], it_arr[valid_p]
            if len(m_arr) > 0:
                keep = np.sort(np.argsort(-it_arr)[: pack.PEAKS]) if len(m_arr) > pack.PEAKS else np.arange(len(m_arr))
                top = float(it_arr.max())
                mz[i, : len(keep)] = m_arr[keep]
                inten[i, : len(keep)] = np.clip(it_arr[keep] / top, 0.0, 1.0).astype(np.float16)
                count[i] = len(keep)
        pmz_raw = pmz_col[i]
        if pmz_raw is not None and np.isfinite(float(pmz_raw)):
            pmz = float(pmz_raw)
            precursor[i] = pmz
            add_name = str(add_col[i] or "[M+H]+")
            if add_name in adduct_vocab:
                adduct[i] = adduct_vocab[add_name]
            try:
                neutral[i] = parse_adduct(add_name).neutral_mass(pmz)
            except Exception:
                neutral[i] = pmz
        c0, c1, c2, ok = _parse_ce(ce_col[i])
        ce[i] = (c0, c1, c2)
        has_ce[i] = ok

    packed = {
        "mz": mz,
        "inten": inten,
        "count": count,
        "precursor": precursor,
        "adduct": adduct,
        "ce": ce,
        "has_ce": has_ce,
    }
    return packed, neutral


def _dedup_top_k(smiles_iter, k: int = MAX_RANK) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for smi in smiles_iter:
        if not smi:
            continue
        key = metric_key(smi) or smi
        if key not in seen:
            seen.add(key)
            out.append(smi)
            if len(out) >= k:
                return out
    for smi in FALLBACK_SMILES:
        key = metric_key(smi) or smi
        if key not in seen:
            seen.add(key)
            out.append(smi)
            if len(out) >= k:
                break
    return out


def _find_unique(roots: list[Path], predicate, label: str) -> Path:
    found: dict[Path, Path] = {}
    for root in roots:
        if not root.is_dir():
            continue
        seen_dirs: set[tuple[int, int]] = set()
        for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
            st = os.stat(dirpath)
            key = (st.st_dev, st.st_ino)
            if key in seen_dirs:
                dirnames.clear()
                continue
            seen_dirs.add(key)
            dirnames.sort()
            base = Path(dirpath)
            for name in sorted(filenames):
                p = base / name
                if predicate(p):
                    found.setdefault(p.resolve(), p)
    unique = list(found.values())
    if len(unique) != 1:
        raise FileNotFoundError(f"expected 1 {label} under {roots}, found {len(unique)}: {unique[:5]}")
    return unique[0]


def _resolve_catalogue(static_root: Path, bundle: Path) -> tuple[Path, Path, Path]:
    art_root = bundle / "artifacts"
    roots = [static_root, art_root]
    store_dir = _find_unique(
        roots,
        lambda p: p.is_file() and p.name == "group_mass.npy" and (p.parent / "meta.json").is_file(),
        "isomers store (group_mass.npy + meta.json)",
    ).parent

    def _cat_pred(p: Path) -> bool:
        return p.is_file() and p.name == "prior.npy" and (p.parent / "manifest.json").is_file()

    cat_dir: Path | None = None
    if art_root.is_dir():
        with contextlib.suppress(FileNotFoundError):
            cat_dir = _find_unique([art_root], _cat_pred, "catalogue dir (prior.npy + manifest.json)").parent
    if cat_dir is None:
        cat_dir = _find_unique(roots, _cat_pred, "catalogue dir (prior.npy + manifest.json)").parent
    fp_path = (
        store_dir / "fp.npy"
        if (store_dir / "fp.npy").is_file()
        else _find_unique(roots, lambda p: p.is_file() and p.name == "fp.npy", "fp.npy")
    )
    return store_dir, cat_dir, fp_path


def _resolve_ident_path(store_dir: Path, cat_dir: Path, roots: list[Path]) -> Path:
    if (store_dir / "ident.npy").is_file():
        return store_dir / "ident.npy"
    if (cat_dir / "ident.npy").is_file():
        return cat_dir / "ident.npy"
    for root in roots:
        if not root.is_dir():
            continue
        found: dict[Path, Path] = {}
        seen_dirs: set[tuple[int, int]] = set()
        for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
            st = os.stat(dirpath)
            key = (st.st_dev, st.st_ino)
            if key in seen_dirs:
                dirnames.clear()
                continue
            seen_dirs.add(key)
            dirnames.sort()
            if "ident.npy" in filenames:
                p = Path(dirpath) / "ident.npy"
                if p.is_file():
                    found.setdefault(p.resolve(), p)
        hits = list(found.values())
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise FileNotFoundError(f"expected 1 ident.npy under {root}, found {len(hits)}: {hits[:5]}")
    raise FileNotFoundError(f"expected 1 ident.npy under {roots}, found 0: []")


def _load_smiles_lookup(store_dir: Path, cat: catalogue.Catalogue):
    store_smi = None
    if cat.n > 0:
        heap_p, off_p = store_dir / "smiles_heap.npy", store_dir / "smiles_off.npy"
        if not (heap_p.is_file() and off_p.is_file()):
            raise FileNotFoundError(f"missing smiles_heap.npy / smiles_off.npy in {store_dir}")
        heap_mm = np.load(heap_p, mmap_mode="r")
        off_mm = np.load(off_p, mmap_mode="r")
        random_access(heap_mm)
        random_access(off_mm)
        store_smi = (heap_mm, off_mm)
    ext_smi = cat.ext["smiles"].to_list() if cat.x else []
    return store_smi, ext_smi


def _score_candidates(
    model: scorer.Scorer,
    prior_model: scorer.Prior | None,
    q: torch.Tensor,
    mass_t: torch.Tensor,
    cat: catalogue.Catalogue,
    store_rows: np.ndarray,
    ext_rows: np.ndarray,
    device: torch.device,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scale = model.scale.exp().float()
    q_f = q.float()
    all_scores: list[np.ndarray] = []
    all_is_ext: list[np.ndarray] = []
    all_ids: list[np.ndarray] = []

    for start in range(0, len(store_rows), chunk_size):
        rows = store_rows[start : start + chunk_size]
        g = np.searchsorted(cat.group_off, rows, side="right") - 1
        fp_t = torch.from_numpy(np.ascontiguousarray(cat.fp[rows]).view(np.int64)).to(device)
        form_t = torch.from_numpy(np.ascontiguousarray(cat.group_formula[g])).to(device)
        rm_t = torch.from_numpy(np.ascontiguousarray(cat.group_mass[g])).to(device)
        cand_emb = model.candidate(fp_t, form_t)
        ppm_err = ((rm_t - mass_t) / mass_t * 1e6).float()
        sc = scale * (q_f @ cand_emb.T).squeeze(0) + model.mass_term(ppm_err)
        if prior_model is not None:
            pr_t = torch.from_numpy(np.ascontiguousarray(cat.prior[rows], dtype=np.float32)).to(device)
            sc = sc + prior_model(pr_t)
        if not torch.isfinite(sc).all():
            raise ValueError("non-finite candidate scores")
        all_scores.append(sc.cpu().numpy())
        all_is_ext.append(np.zeros(len(rows), dtype=np.bool_))
        all_ids.append(rows)

    for start in range(0, len(ext_rows), chunk_size):
        rows = ext_rows[start : start + chunk_size]
        fp_t = torch.from_numpy(np.ascontiguousarray(cat.ext_fp[rows]).view(np.int64)).to(device)
        form_t = torch.from_numpy(np.ascontiguousarray(cat.ext_formula[rows])).to(device)
        rm_t = torch.from_numpy(np.ascontiguousarray(cat.ext_mass[rows])).to(device)
        cand_emb = model.candidate(fp_t, form_t)
        ppm_err = ((rm_t - mass_t) / mass_t * 1e6).float()
        sc = scale * (q_f @ cand_emb.T).squeeze(0) + model.mass_term(ppm_err)
        if prior_model is not None:
            pr_t = torch.from_numpy(np.ascontiguousarray(cat.prior[cat.n + rows], dtype=np.float32)).to(device)
            sc = sc + prior_model(pr_t)
        if not torch.isfinite(sc).all():
            raise ValueError("non-finite candidate scores")
        all_scores.append(sc.cpu().numpy())
        all_is_ext.append(np.ones(len(rows), dtype=np.bool_))
        all_ids.append(rows)

    return np.concatenate(all_scores), np.concatenate(all_is_ext), np.concatenate(all_ids)


def _decode_ranked(order: np.ndarray, is_ext: np.ndarray, ids: np.ndarray, store_smi, ext_smi):
    heap, off = store_smi if store_smi is not None else (None, None)
    for pos in order.tolist():
        rid = int(ids[pos])
        if is_ext[pos]:
            yield ext_smi[rid]
        else:
            yield bytes(heap[int(off[rid]) : int(off[rid + 1])]).decode("utf-8")


def serve(
    bundle: Path,
    static_root: Path,
    test_path: Path,
    out_csv: Path,
    report_path: Path,
    *,
    strict: bool = False,
    device_name: str = "auto",
    ppm: float = lists.WINDOW_PPM,
    chunk_size: int = 16384,
) -> dict:
    t0 = time.perf_counter()
    device = torch.device(
        "cuda" if (device_name == "auto" and torch.cuda.is_available()) else ("cpu" if device_name == "auto" else device_name)
    )
    ckpt_path = bundle / "artifacts/scorer.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_dict = ckpt.get("config") or {}
    cfg = scorer.Config(**{k: v for k, v in cfg_dict.items() if k in scorer.Config.__dataclass_fields__})
    adduct_vocab = ckpt.get("adduct_vocab")
    if not isinstance(adduct_vocab, dict) or not adduct_vocab:
        raise ValueError("checkpoint missing adduct_vocab")
    if any(not isinstance(v, int) or v < 0 or v >= cfg.adducts for v in adduct_vocab.values()):
        raise ValueError(f"checkpoint adduct_vocab index out of bounds for cfg.adducts={cfg.adducts}")

    model = scorer.Scorer(cfg).to(device).eval()
    model.load_state_dict(ckpt["ema"] if "ema" in ckpt else ckpt["model"])

    prior_model = None
    if "prior" in ckpt:
        w = ckpt["prior"]["weight"]
        prior_model = scorer.Prior(len(w)).to(device).eval()
        prior_model.load_state_dict(ckpt["prior"])

    store_dir, cat_dir, fp_path = _resolve_catalogue(static_root, bundle)
    ident_path = _resolve_ident_path(store_dir, cat_dir, [bundle / "artifacts", static_root])
    cat = catalogue.Catalogue(store=store_dir, directory=cat_dir, fp_path=fp_path, ident_path=ident_path)
    if prior_model is not None:
        if len(prior_model.weight) != cat.prior.shape[1]:
            raise ValueError(f"prior weight dim {len(prior_model.weight)} != catalogue prior dim {cat.prior.shape[1]}")
        ckpt_names = ckpt.get("prior_names")
        if ckpt_names is not None and list(ckpt_names) != list(cat.manifest["prior"]):
            raise ValueError(f"checkpoint prior_names {list(ckpt_names)} != catalogue prior {list(cat.manifest['prior'])}")
    store_smi, ext_smi = _load_smiles_lookup(store_dir, cat)

    df = pl.read_parquet(test_path)
    packed, neutral = _pack_scans(df, adduct_vocab)
    spectra = scorer.Spectra(packed, device)

    mids = df["molecule_id"].to_list()
    insts = df["instrument_type"].to_list() if "instrument_type" in df.columns else [None] * df.height
    by_mol: dict[str, list[int]] = {}
    for idx, mid in enumerate(mids):
        by_mol.setdefault(str(mid), []).append(idx)

    predictions: list[tuple[str, str]] = []
    n_fallbacks = 0
    deadline_degraded = 0
    errors: list[str] = []

    with torch.no_grad():
        for mid, scan_idxs in by_mol.items():
            if not strict and deadline_exceeded():
                deadline_degraded += 1
                predictions.append((mid, ";".join(_dedup_top_k(()))))
                continue
            try:
                use = scan_idxs[: lists.MAX_SCANS]
                padded = np.full(lists.MAX_SCANS, -1, dtype=np.int64)
                padded[: len(use)] = use
                masses_in = neutral[np.asarray(use, dtype=np.int64)]
                finite_masses = masses_in[np.isfinite(masses_in)]
                if len(finite_masses) == 0:
                    raise ValueError("no finite precursor mass")
                mass_val = float(np.median(finite_masses))
                dom_val = _domain_of(insts[use[0]])
                scans_t = torch.from_numpy(padded[None, :]).to(device)
                mass_t = torch.tensor([mass_val], dtype=torch.float64, device=device)
                dom_t = torch.tensor([dom_val], dtype=torch.int64, device=device)
                q, _, _ = model.query(spectra, scans_t, mass_t, dom_t)

                s_lo, s_hi, e_lo, e_hi = cat.window(np.array([mass_val]), ppm)
                a, b, ea, eb = int(s_lo[0]), int(s_hi[0]), int(e_lo[0]), int(e_hi[0])
                if b > a:
                    raw_rows = np.arange(a, b, dtype=np.int64)
                    store_rows = raw_rows[np.asarray(cat.ident[a:b]) == raw_rows]
                else:
                    store_rows = np.zeros(0, dtype=np.int64)
                if eb > ea:
                    ok = np.asarray(cat.ext_ok[ea:eb], dtype=bool)
                    ext_rows = np.arange(ea, eb, dtype=np.int64)[ok]
                else:
                    ext_rows = np.zeros(0, dtype=np.int64)

                if len(store_rows) == 0 and len(ext_rows) == 0:
                    n_fallbacks += 1
                    predictions.append((mid, ";".join(_dedup_top_k(()))))
                    continue

                scores, is_ext, ids = _score_candidates(
                    model, prior_model, q, mass_t, cat, store_rows, ext_rows, device, chunk_size
                )
                order = np.argsort(-scores, kind="stable")
                predictions.append((mid, ";".join(_dedup_top_k(_decode_ranked(order, is_ext, ids, store_smi, ext_smi)))))
            except Exception as exc:
                if strict:
                    raise
                n_fallbacks += 1
                errors.append(f"{mid}: {exc}")
                predictions.append((mid, ";".join(_dedup_top_k(()))))

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["molecule_id", "smiles"])
    writer.writerows(predictions)
    _atomic_write_text(out_csv, buf.getvalue())

    report = {
        "n_queries": len(by_mol),
        "n_fallbacks": n_fallbacks,
        "fallback_rate": n_fallbacks / max(len(by_mol), 1),
        "deadline_degraded_queries": deadline_degraded,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "rss_mb": rss_stats_mb(),
        "errors": errors[:20],
        "device": str(device),
    }
    _atomic_write_text(report_path, json.dumps(report, indent=2) + "\n")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--static-root", type=Path, required=True)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ppm", type=float, default=lists.WINDOW_PPM)
    ap.add_argument("--chunk-size", type=int, default=16384)
    a = ap.parse_args()
    serve(
        a.bundle,
        a.static_root,
        a.test,
        a.out,
        a.report,
        strict=a.strict,
        device_name=a.device,
        ppm=a.ppm,
        chunk_size=a.chunk_size,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
