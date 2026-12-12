from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
import torch

from casmi.core.chem import metric_key, parse_adduct
from casmi.core.metric import MAX_RANK
from casmi.pipeline.crossfit import catalogue, lists, pack, scorer

FALLBACK_SMILES = (
    "CCO", "CC(=O)O", "c1ccccc1", "CC(C)O", "CCCCO", "CC(=O)N", "O=C(O)c1ccccc1",
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CC(=O)Oc1ccccc1C(=O)O", "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
    "CCCCCC", "c1ccc(O)cc1", "CC(C)CC(=O)O", "O=C(O)CC(=O)O", "NCC(=O)O",
    "CC(N)C(=O)O", "c1ccc(N)cc1", "COc1ccccc1", "CC(=O)C", "CCCC(=O)O",
    "O=CO", "CC(O)C(=O)O", "c1ccncc1", "C1CCCCC1", "CC(C)(C)O",
)
DOMAINS = {name: i for i, name in enumerate(lists.DOMAINS)}


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.replace(tmp, path)
    except Exception:
        with open(os.devnull):
            pass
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
    neutral = np.zeros(n, np.float64)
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
            keep = np.sort(np.argsort(-it_arr)[: pack.PEAKS]) if k > pack.PEAKS else np.arange(k)
            top = float(it_arr.max()) if it_arr.max() > 0 else 1.0
            mz[i, : len(keep)] = m_arr[keep]
            inten[i, : len(keep)] = (it_arr[keep] / top).astype(np.float16)
            count[i] = len(keep)
        pmz = float(pmz_col[i])
        precursor[i] = pmz
        add_name = str(add_col[i] or "[M+H]+")
        adduct[i] = adduct_vocab.get(add_name, 0)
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


def _dedup_top_k(smiles_list: list[str], k: int = MAX_RANK) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for smi in smiles_list:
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


def _resolve_catalogue(static_root: Path) -> tuple[Path, Path]:
    store_candidates = [
        static_root / "isomers",
        static_root / "casmi-isomers-index",
        static_root / "e2s/isomers",
    ]
    cat_candidates = [
        static_root / "catalogue",
        static_root / "crossfit/catalogue",
    ]
    store = next((p for p in store_candidates if (p / "meta.json").is_file()), catalogue.STORE)
    cat = next((p for p in cat_candidates if (p / "manifest.json").is_file()), catalogue.DIR)
    return store, cat


def _load_smiles_lookup(store_dir: Path, cat: catalogue.Catalogue):
    heap_p, off_p = store_dir / "smiles_heap.npy", store_dir / "smiles_off.npy"
    store_smi = (np.load(heap_p, mmap_mode="r"), np.load(off_p, mmap_mode="r")) if heap_p.is_file() and off_p.is_file() else None
    ext_smi = cat.ext["smiles"].to_list() if cat.x else []
    return store_smi, ext_smi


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
    max_candidates: int = 16384,
) -> dict:
    device = torch.device(
        "cuda" if (device_name == "auto" and torch.cuda.is_available()) else ("cpu" if device_name == "auto" else device_name)
    )
    artifacts = bundle / "artifacts"
    ckpt_path = artifacts / "scorer.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_dict = ckpt.get("config") or {}
    cfg = scorer.Config(**{k: v for k, v in cfg_dict.items() if k in scorer.Config.__dataclass_fields__})
    model = scorer.Scorer(cfg).to(device).eval()
    model.load_state_dict(ckpt["ema"] if "ema" in ckpt else ckpt["model"])

    prior_model = None
    if "prior" in ckpt:
        w = ckpt["prior"]["weight"]
        prior_model = scorer.Prior(len(w)).to(device).eval()
        prior_model.load_state_dict(ckpt["prior"])

    adduct_vocab = ckpt.get("adduct_vocab") or {"[M+H]+": 0, "[M-H]-": 1}
    store_dir, cat_dir = _resolve_catalogue(static_root)
    cat = catalogue.Catalogue(store=store_dir, directory=cat_dir)
    store_smi, ext_smi = _load_smiles_lookup(store_dir, cat)
    group_of = np.repeat(np.arange(len(cat.group_mass), dtype=np.int32), np.diff(cat.group_off)) if cat.n else np.zeros(0, np.int32)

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
    errors: list[str] = []

    with torch.no_grad():
        for mid, scan_idxs in by_mol.items():
            try:
                idx_arr = np.asarray(scan_idxs[:8], dtype=np.int64)
                mass_val = float(np.median(neutral[idx_arr]))
                dom_val = _domain_of(insts[scan_idxs[0]])
                scans_t = torch.from_numpy(idx_arr[None, :]).to(device)
                mass_t = torch.tensor([mass_val], dtype=torch.float64, device=device)
                dom_t = torch.tensor([dom_val], dtype=torch.int64, device=device)
                q, _, _ = model.query(spectra, scans_t, mass_t, dom_t)

                s_lo, s_hi, e_lo, e_hi = cat.window(np.array([mass_val]), ppm)
                a, b, ea, eb = int(s_lo[0]), int(s_hi[0]), int(e_lo[0]), int(e_hi[0])
                n_store, n_ext = max(0, b - a), max(0, eb - ea)
                if n_store + n_ext == 0:
                    n_fallbacks += 1
                    predictions.append((mid, ";".join(_dedup_top_k([]))))
                    continue

                if n_store + n_ext > max_candidates:
                    n_store = min(n_store, max(0, max_candidates - n_ext))
                    b = a + n_store

                fps, forms, masses, priors, smis = [], [], [], [], []
                if n_store > 0:
                    g = group_of[a:b]
                    fps.append(np.asarray(cat.fp[a:b]).view(np.int64))
                    forms.append(cat.group_formula[g])
                    masses.append(cat.group_mass[g])
                    priors.append(np.asarray(cat.prior[a:b], dtype=np.float32))
                    if store_smi is not None:
                        heap, off = store_smi
                        smis.extend(bytes(heap[int(off[i]) : int(off[i + 1])]).decode("utf-8") for i in range(a, b))
                    else:
                        smis.extend("" for _ in range(n_store))
                if n_ext > 0:
                    ok = np.asarray(cat.ext_ok[ea:eb], dtype=bool)
                    if ok.any():
                        idx_e = np.arange(ea, eb)[ok]
                        fps.append(np.asarray(cat.ext_fp[idx_e]).view(np.int64))
                        forms.append(np.asarray(cat.ext_formula[idx_e]))
                        masses.append(np.asarray(cat.ext_mass[idx_e]))
                        priors.append(np.asarray(cat.prior[cat.n + idx_e], dtype=np.float32))
                        smis.extend(ext_smi[i] for i in idx_e.tolist())

                if not fps:
                    n_fallbacks += 1
                    predictions.append((mid, ";".join(_dedup_top_k([]))))
                    continue

                fp_t = torch.from_numpy(np.ascontiguousarray(np.concatenate(fps))).to(device)
                form_t = torch.from_numpy(np.ascontiguousarray(np.concatenate(forms))).to(device)
                rm_t = torch.from_numpy(np.ascontiguousarray(np.concatenate(masses))).to(device)
                cand_emb = model.candidate(fp_t, form_t)
                ppm_err = ((rm_t - mass_t) / mass_t * 1e6).float()
                scores = (model.scale.exp().float() * (q.float() @ cand_emb.T).squeeze(0) + model.mass_term(ppm_err))
                if prior_model is not None:
                    pr_t = torch.from_numpy(np.ascontiguousarray(np.concatenate(priors))).to(device)
                    scores = scores + prior_model(pr_t)
                order = torch.argsort(scores, descending=True).cpu().numpy().tolist()
                ranked_smis = [smis[i] for i in order if smis[i]]
                if not ranked_smis:
                    n_fallbacks += 1
                predictions.append((mid, ";".join(_dedup_top_k(ranked_smis))))
            except Exception as exc:
                if strict:
                    raise
                n_fallbacks += 1
                errors.append(f"{mid}: {exc}")
                predictions.append((mid, ";".join(_dedup_top_k([]))))

    lines = ["molecule_id,smiles\n"]
    for mid, smi in predictions:
        if "," in mid or '"' in mid:
            mid = '"' + mid.replace('"', '""') + '"'
        lines.append(f"{mid},{smi}\n")
    _atomic_write_text(out_csv, "".join(lines))

    report = {
        "n_queries": len(by_mol),
        "n_fallbacks": n_fallbacks,
        "fallback_rate": n_fallbacks / max(len(by_mol), 1),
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
    ap.add_argument("--max-candidates", type=int, default=16384)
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
        max_candidates=a.max_candidates,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
