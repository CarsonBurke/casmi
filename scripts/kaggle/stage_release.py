from __future__ import annotations

import argparse
import hashlib
import json
import keyword
import shutil
import subprocess
import sys
import tarfile
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WHEELS = ROOT / "data/kaggle/assets/wheels"
MANIFEST_NAME = "casmi-release.json"
SCHEMA = "casmi.release.v1"
PIPELINE_CONFIG_NAME = "pipeline_config.json"
UNIFIED_ENTRYPOINT = "casmi.pipeline.crossfit.serve_unified"
DEFAULT_SHARD_TIMEOUT_S = 28800.0
DEFAULT_SOFT_DEADLINE_S = 23400.0
DEFAULT_COMMIT_TIMEOUT_S = 900.0
_STRIP_CKPT_KEYS = ("ema", "ema_model", "opts", "recipe")
_C1_NEURAL_FEATURES = frozenset(("bitp_cos", "bitq_pearson", "bitp_cos_hinge85"))
_ISOPHYS_ANALOG_MMAP_FILES = (
    "schema.txt",
    "mol_id.npy",
    "pol.npy",
    "adduct_id.npy",
    "pmz.npy",
    "mass.npy",
    "ik14_hash.npy",
    "cluster.npy",
    "skel.npy",
    "fp_u64.npy",
    "fp_bits.npy",
    "ref_mz.npy",
    "ref_w.npy",
    "wl2_hashes.npy",
    "wl2_off.npy",
    "pos_indices.npy",
    "neg_indices.npy",
)


def _sha256(path: Path) -> tuple[int, str]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
            total += len(chunk)
    return total, h.hexdigest()


def _git_head(repo: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _check_clean_src(repo: Path) -> None:
    out = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain", "--", "src/casmi"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if out:
        sample = "; ".join(out.splitlines()[:5])
        raise RuntimeError(f"uncommitted changes under src/casmi ({sample}); commit them or pass --live-tree")


def _archive_src(repo: Path, dst_tar: Path, *, live_tree: bool = False) -> None:
    if not live_tree:
        _check_clean_src(repo)
        subprocess.run(
            ["git", "-C", str(repo), "archive", "--format=tar.gz", "-o", str(dst_tar), "HEAD", "src/casmi"],
            check=True,
        )
        return
    src_casmi = repo / "src/casmi"
    with tarfile.open(dst_tar, "w:gz") as tf:
        for path in sorted(src_casmi.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            tf.add(path, arcname=str(path.relative_to(repo)), recursive=False)


def _verify_archived_entrypoint(src_tar: Path, entrypoint: str) -> None:
    parts = entrypoint.split(".")
    if parts[0] != "casmi":
        return
    rel_py = Path("src", *parts).with_suffix(".py").as_posix()
    rel_pkg = (Path("src", *parts) / "__main__.py").as_posix()
    with tarfile.open(src_tar, "r:gz") as tf:
        names = set(tf.getnames())
    if rel_py not in names and rel_pkg not in names:
        raise FileNotFoundError(f"entrypoint {entrypoint!r} not found in {src_tar} (checked {rel_py}, {rel_pkg})")


def _validate_artifact_rel(rel: str) -> Path:
    p = Path(rel)
    if not rel or p.is_absolute() or not p.parts or ".." in p.parts:
        raise ValueError(f"invalid artifact relative path: {rel!r}")
    return p


def _ensure_src_on_path(repo: Path) -> None:
    repo_src = repo / "src"
    src_path = str(repo_src if (repo_src / "casmi/pipeline/crossfit/pipeline_cfg.py").is_file() else (ROOT / "src"))
    if src_path not in sys.path:
        sys.path.insert(0, src_path)


def _load_pipeline_config(path: Path, repo: Path = ROOT):
    _ensure_src_on_path(repo)
    from casmi.pipeline.crossfit.pipeline_cfg import PipelineConfig

    return PipelineConfig.load(path)


def _bag_ckpt_has_prior(path: Path) -> bool:
    import torch

    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return False
    return isinstance(ckpt, dict) and ckpt.get("prior") is not None


def _checkpoint_strip_kind(rel: str, cfg) -> str | None:
    p = Path(rel)
    if p.suffix != ".pt":
        return None
    if cfg is not None:
        if cfg.stage1_kind == "bag":
            bag_rels = tuple(getattr(cfg, "bag_ckpts", ()))
            if (bag_rels and rel in bag_rels) or (not bag_rels and rel == "bag_model.pt"):
                return "bag"
        if getattr(cfg, "use_isophys", False):
            iso_rels = tuple(getattr(cfg, "iso_ckpts", ()))
            if (iso_rels and rel in iso_rels) or (not iso_rels and rel == "isophys.pt"):
                return "iso"
        c3_mode = cfg.effective_c3_mode() if hasattr(cfg, "effective_c3_mode") else ("static" if cfg.use_c3 else "off")
        if c3_mode == "online":
            writer_rel = str(getattr(cfg, "c3_writer_ckpt", "") or "")
            if writer_rel not in ("", "auto") and rel == writer_rel:
                return "writer"
            if writer_rel == "auto" and rel == "c3_writer.pt":
                return "writer"
        s2_rels = (
            cfg.effective_s2v6_ckpts()
            if hasattr(cfg, "effective_s2v6_ckpts")
            else ((str(cfg.s2v6_ckpt),) if getattr(cfg, "s2v6_ckpt", "") else ())
        )
        if s2_rels and rel in s2_rels:
            return "s2v6"
        return None
    name = p.name
    if name.startswith("bag_"):
        return "bag"
    if name.startswith("iso_") or name == "isophys.pt":
        return "iso"
    if name == "c3_writer.pt":
        return "writer"
    if name.startswith("s2v6"):
        return "s2v6"
    return None


def _strip_checkpoint_file(src: Path, dst: Path, kind: str, repo: Path) -> None:
    import torch

    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict):
        shutil.copy2(src, dst)
        return
    out = dict(ckpt)
    if kind == "bag":
        ema = ckpt.get("ema")
        if isinstance(ema, dict) and "avg" in ema:
            _ensure_src_on_path(repo)
            from casmi.models.inverse.bag.model import BagConfig, BagModel

            m_rec = ckpt["config"]["model"]
            unknown_bag_keys = sorted(set(m_rec.keys()) - set(BagConfig.__dataclass_fields__.keys()))
            if unknown_bag_keys:
                raise ValueError(f"unsupported BagConfig fields in {src}: {unknown_bag_keys}")
            b_cfg = BagConfig(**m_rec)
            model = BagModel(b_cfg).eval()
            model.load_state_dict(ckpt["model"])
            params = [p for p in model.parameters() if p.requires_grad]
            with torch.no_grad():
                for p, a in zip(params, ema["avg"], strict=True):
                    p.copy_(a.to(torch.device("cpu")))
            out["model"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif isinstance(ema, dict):
            out["model"] = ema
    elif kind == "iso":
        if ckpt.get("ema") is not None:
            out["model"] = ckpt["ema"]
    elif kind == "writer":
        if ckpt.get("ema_model") is not None:
            out["model"] = ckpt["ema_model"]
    elif kind == "s2v6":
        if isinstance(ckpt.get("ema"), dict):
            out["model"] = ckpt["ema"]
    recipe = ckpt.get("recipe")
    preserved_recipe: dict[str, object] = {}
    if (kind == "writer" or str(ckpt.get("schema", "")).startswith("c3_writer")) and isinstance(recipe, dict):
        for rk in ("use_synth", "use_struct_nbrs"):
            if rk in recipe:
                preserved_recipe[rk] = bool(recipe[rk])
    for k in _STRIP_CKPT_KEYS:
        out.pop(k, None)
    if preserved_recipe:
        out["recipe"] = preserved_recipe
    torch.save(out, dst)


def _c1_gate_needs_neural(path: Path) -> bool:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(raw, dict):
        return False
    feats = raw.get("feature_names")
    if not isinstance(feats, list):
        return False
    return any(str(name) in _C1_NEURAL_FEATURES for name in feats)


def _validate_pipeline_artifacts(
    cfg,
    staged_artifacts: dict[str, Path],
    *,
    allow_missing_c3_vocab: bool = False,
) -> None:
    def _has_file(key: str) -> bool:
        p = staged_artifacts.get(key)
        return p is not None and p.is_file()

    def _has_any(keys: tuple[str, ...]) -> bool:
        return any(_has_file(k) for k in keys)

    missing: list[str] = []
    if cfg.stage1_kind == "bag":
        bag_rels = tuple(getattr(cfg, "bag_ckpts", ()))
        if bag_rels:
            for rel in bag_rels:
                if not _has_file(rel):
                    missing.append(rel)
        elif not _has_file("bag_model.pt"):
            missing.append("bag_model.pt")
        if float(getattr(cfg, "alpha_prior", 0.0)) != 0.0:
            bag_keys = bag_rels or ("bag_model.pt",)
            extra_priors = [
                k
                for k in staged_artifacts
                if Path(k).parent == Path(".")
                and Path(k).name.startswith("prior")
                and Path(k).suffix == ".json"
                and _has_file(k)
            ]
            has_prior_json = _has_any(("prior_f0.json", "prior.json")) or (len(extra_priors) == 1)
            has_prior = has_prior_json or any(
                _has_file(rel) and _bag_ckpt_has_prior(staged_artifacts[rel]) for rel in bag_keys
            )
            if not has_prior:
                missing.append("prior_f0.json|prior.json")
    elif cfg.stage1_kind == "crossfit" and not _has_file("scorer.pt"):
        missing.append("scorer.pt")
    if cfg.use_isophys:
        iso_rels = tuple(getattr(cfg, "iso_ckpts", ()))
        if iso_rels:
            for rel in iso_rels:
                if not _has_file(rel):
                    missing.append(rel)
        elif not _has_file("isophys.pt"):
            missing.append("isophys.pt")
    s2_rels = (
        cfg.effective_s2v6_ckpts()
        if hasattr(cfg, "effective_s2v6_ckpts")
        else ((str(cfg.s2v6_ckpt),) if getattr(cfg, "s2v6_ckpt", "") else ())
    )
    for s2_rel in s2_rels:
        if Path(s2_rel).is_absolute():
            raise ValueError(f"s2v6 checkpoint must be a relative artifact path for release staging, got {s2_rel!r}")
        if not _has_file(s2_rel):
            missing.append(s2_rel)
    if cfg.use_c1_gate:
        if not _has_file("c1_gate.json"):
            missing.append("c1_gate.json")
        elif cfg.stage1_kind != "bag" and _c1_gate_needs_neural(staged_artifacts["c1_gate.json"]):
            raise ValueError("c1_gate.json requires neural C1 features (stage1_kind='bag')")
    c3_mode = cfg.effective_c3_mode() if hasattr(cfg, "effective_c3_mode") else ("static" if cfg.use_c3 else "off")
    if c3_mode == "static" and not (_has_file("c3_candidates.parquet") or _has_file("c3_candidates.json")):
        missing.append("c3_candidates.parquet|c3_candidates.json")
    if c3_mode == "online":
        writer_rel = str(getattr(cfg, "c3_writer_ckpt", "") or "")
        if writer_rel and writer_rel != "auto":
            if Path(writer_rel).is_absolute():
                raise ValueError(
                    f"c3_writer_ckpt must be a relative artifact path for release staging, got {writer_rel!r}"
                )
            if not _has_file(writer_rel):
                missing.append(writer_rel)
        if float(getattr(cfg, "c3_gate_trigger_min", 0.0)) > 0.0:
            if not _has_file("c3_trigger_gate.json"):
                missing.append("c3_trigger_gate.json")
            else:
                tg_obj = json.loads(staged_artifacts["c3_trigger_gate.json"].read_text(encoding="utf-8"))
                feats_tg = tg_obj.get("features")
                weights_tg = tg_obj.get("weights")
                means_tg = tg_obj.get("means")
                stds_tg = tg_obj.get("stds")
                if (
                    not isinstance(feats_tg, list)
                    or not feats_tg
                    or not isinstance(weights_tg, list)
                    or not isinstance(means_tg, list)
                    or not isinstance(stds_tg, list)
                    or not (len(feats_tg) == len(weights_tg) == len(means_tg) == len(stds_tg))
                ):
                    raise ValueError("invalid c3_trigger_gate.json: mismatched or missing features/weights/means/stds")
        if not allow_missing_c3_vocab:
            if not _has_any(
                (
                    "c3_vocab/rgroup_vocab.parquet",
                    "rgroup_vocab.parquet",
                    "rgroup_vocab_f0clean_v2.parquet",
                )
            ):
                missing.append("c3_vocab/rgroup_vocab.parquet")
            if not _has_any(
                (
                    "c3_vocab/partner_bank.parquet",
                    "partner_bank.parquet",
                    "couple_partner_bank_f0clean_v2.parquet",
                )
            ):
                missing.append("c3_vocab/partner_bank.parquet")
    if missing:
        raise ValueError(f"missing required artifacts for pipeline_config: {', '.join(missing)}")


def _stage_optional_massbank2026(cfg, staged_artifacts: dict[str, Path], repo: Path) -> None:
    if not (
        getattr(cfg, "use_c1_gate", False)
        and getattr(cfg, "use_c1_extlib", False)
        and getattr(cfg, "use_c1_massbank2026", True)
    ):
        return
    target_name = "massbank_2026_11_netnew_ms2_hr.parquet"
    if any(Path(k).name == target_name for k in staged_artifacts):
        return
    for src in (
        Path(repo) / "data/raw/massbank_2026" / target_name,
        Path(repo) / "data/external/massbank_2026_11" / target_name,
    ):
        if src.is_file():
            staged_artifacts[target_name] = src
            return


def _stage_catalogue_dir(staged_artifacts: dict[str, Path], catalogue_dir: Path | None) -> None:
    if catalogue_dir is None:
        return
    cdir = Path(catalogue_dir)
    if not cdir.is_dir():
        raise FileNotFoundError(f"catalogue_dir not found: {cdir}")
    for req in ("prior.npy", "manifest.json"):
        if not (cdir / req).is_file():
            raise FileNotFoundError(f"catalogue_dir missing required file {req}: {cdir}")
    if "catalogue" in staged_artifacts or any(k.startswith("catalogue/") for k in staged_artifacts):
        raise ValueError("duplicate catalogue artifact: provided via both catalogue_dir and artifacts")
    staged_artifacts["catalogue"] = cdir


def _stage_optional_c3_vocab(cfg, staged_artifacts: dict[str, Path], c3_vocab_dir: Path | None) -> None:
    c3_mode = cfg.effective_c3_mode() if hasattr(cfg, "effective_c3_mode") else ("static" if cfg.use_c3 else "off")
    if c3_mode != "online":
        return
    src_dir = c3_vocab_dir
    if src_dir is None and getattr(cfg, "c3_vocab_dir", None):
        cand_dir = Path(cfg.c3_vocab_dir)
        if cand_dir.is_dir():
            src_dir = cand_dir
    if src_dir is None:
        return
    if not src_dir.is_dir():
        raise FileNotFoundError(f"c3_vocab_dir not found: {src_dir}")
    for dst_name, src_names in (
        ("c3_vocab/rgroup_vocab.parquet", ("rgroup_vocab.parquet", "rgroup_vocab_f0clean_v2.parquet")),
        ("c3_vocab/partner_bank.parquet", ("partner_bank.parquet", "couple_partner_bank_f0clean_v2.parquet")),
    ):
        if dst_name in staged_artifacts:
            continue
        for sname in src_names:
            sp = src_dir / sname
            if sp.is_file():
                staged_artifacts[dst_name] = sp
                break


def _apply_pipeline_ckpt_overrides(
    cfg,
    bag_rels: tuple[str, ...],
    iso_rels: tuple[str, ...],
    writer_rel: str,
    *,
    s2v6_rel: str = "",
    s2v6_rels: tuple[str, ...] = (),
    has_iso_analog: bool = False,
    pipeline_overrides: dict[str, object] | None = None,
) -> tuple[object, bool]:
    changed = False
    if pipeline_overrides:
        valid_fields = set(type(cfg).__dataclass_fields__.keys())
        unknown = sorted(set(pipeline_overrides.keys()) - valid_fields)
        if unknown:
            raise ValueError(f"unknown PipelineConfig override fields: {unknown}")
        ov_updates = {k: v for k, v in pipeline_overrides.items() if v is not None}
        if ov_updates:
            cfg = replace(cfg, **ov_updates)
            changed = True
    c3_mode = cfg.effective_c3_mode() if hasattr(cfg, "effective_c3_mode") else ("static" if cfg.use_c3 else "off")
    if bag_rels and cfg.stage1_kind != "bag":
        raise ValueError(f"bag_ckpts cannot be staged when stage1_kind={cfg.stage1_kind!r}")
    if iso_rels and not cfg.use_isophys:
        raise ValueError("iso_ckpts cannot be staged when use_isophys=False")
    if has_iso_analog and not cfg.use_isophys:
        raise ValueError("isophys_analog_idx cannot be staged when use_isophys=False")
    if writer_rel and c3_mode != "online":
        raise ValueError(f"c3_writer_ckpt cannot be staged when c3_mode={c3_mode!r}")
    ckpt_updates: dict[str, object] = {}
    if bag_rels:
        ckpt_updates["bag_ckpts"] = bag_rels
    if iso_rels:
        ckpt_updates["iso_ckpts"] = iso_rels
    if writer_rel:
        ckpt_updates["c3_writer_ckpt"] = writer_rel
    if s2v6_rels:
        ckpt_updates["s2v6_ckpts"] = s2v6_rels
        ckpt_updates["s2v6_ckpt"] = ""
    elif s2v6_rel:
        ckpt_updates["s2v6_ckpt"] = s2v6_rel
        ckpt_updates["s2v6_ckpts"] = ()
    if ckpt_updates:
        cfg = replace(cfg, **ckpt_updates)
        changed = True
    return cfg, changed


def stage_release(
    *,
    out_dir: Path,
    name: str,
    entrypoint: str | None = None,
    artifacts: dict[str, Path],
    pipeline_config: Path | None = None,
    bag_ckpts: Sequence[Path] | None = None,
    iso_ckpts: Sequence[Path] | None = None,
    isophys_analog_idx: Path | None = None,
    analog_neural_bank: Path | None = None,
    open_ext_ms2: Path | None = None,
    open_ext_wave2_ms2: Path | None = None,
    c3_writer_ckpt: Path | None = None,
    c3_gate: Path | None = None,
    c3_trigger_gate: Path | None = None,
    s2v6_ckpt: Path | None = None,
    s2v6_ckpts: Sequence[Path] | None = None,
    catalogue_dir: Path | None = None,
    c3_vocab_dir: Path | None = None,
    allow_missing_c3_vocab: bool = False,
    pipeline_overrides: dict[str, object] | None = None,
    wheels_dir: Path | None = None,
    serve_args: list[str] | None = None,
    max_fallback_rate: float = 0.05,
    commit_smoke_n: int = 5,
    shard_timeout_s: float = DEFAULT_SHARD_TIMEOUT_S,
    soft_deadline_s: float | None = DEFAULT_SOFT_DEADLINE_S,
    commit_timeout_s: float = DEFAULT_COMMIT_TIMEOUT_S,
    repo: Path = ROOT,
    live_tree: bool = False,
    strip_checkpoints: bool = False,
) -> dict:
    staged_artifacts: dict[str, Path] = {}
    norm_keys: set[str] = set()
    for rel, src in artifacts.items():
        norm_rel = _validate_artifact_rel(rel).as_posix()
        if norm_rel in norm_keys:
            raise ValueError(f"duplicate normalized artifact key: {norm_rel!r}")
        norm_keys.add(norm_rel)
        staged_artifacts[norm_rel] = Path(src)

    bag_rels: tuple[str, ...] = ()
    if bag_ckpts:
        bag_list = [Path(p) for p in bag_ckpts]
        bag_rels_l: list[str] = []
        for idx, p in enumerate(bag_list):
            rel = f"bag_f{idx}.pt"
            if rel in norm_keys:
                raise ValueError(f"duplicate artifact key {rel!r}: provided via both bag_ckpts and artifacts")
            norm_keys.add(rel)
            staged_artifacts[rel] = p
            bag_rels_l.append(rel)
        bag_rels = tuple(bag_rels_l)

    iso_rels: tuple[str, ...] = ()
    if iso_ckpts:
        iso_list = [Path(p) for p in iso_ckpts]
        iso_rels_l: list[str] = []
        for idx, p in enumerate(iso_list):
            rel = f"iso_f{idx}.pt"
            if rel in norm_keys:
                raise ValueError(f"duplicate artifact key {rel!r}: provided via both iso_ckpts and artifacts")
            norm_keys.add(rel)
            staged_artifacts[rel] = p
            iso_rels_l.append(rel)
        iso_rels = tuple(iso_rels_l)

    has_iso_analog = False
    if isophys_analog_idx is not None:
        iso_an_p = Path(isophys_analog_idx)
        if not iso_an_p.exists():
            raise FileNotFoundError(f"isophys_analog_idx not found: {iso_an_p}")
        if iso_an_p.is_dir():
            for req in _ISOPHYS_ANALOG_MMAP_FILES:
                if not (iso_an_p / req).is_file():
                    raise FileNotFoundError(
                        f"isophys_analog_idx mmap dir missing required file {req}: {iso_an_p}"
                    )
            rel = "isophys_analog_idx.mmap"
        else:
            rel = "isophys_analog_idx.npz"
        if (
            "isophys_analog_idx.npz" in norm_keys
            or "isophys_analog_idx.mmap" in norm_keys
            or any(k.startswith("isophys_analog_idx.mmap/") for k in norm_keys)
        ):
            raise ValueError(
                f"duplicate isophys_analog_idx artifact ({rel!r}): provided via both isophys_analog_idx and artifacts"
            )
        norm_keys.add(rel)
        staged_artifacts[rel] = iso_an_p
        has_iso_analog = True

    if analog_neural_bank is not None:
        bank_p = Path(analog_neural_bank)
        if not bank_p.is_dir():
            raise FileNotFoundError(f"analog_neural_bank dir not found: {bank_p}")
        for req_f in ("embeddings.npy", "proj_u.npy", "proj_b.npy", "meta.parquet", "manifest.json"):
            if not (bank_p / req_f).is_file():
                raise FileNotFoundError(f"analog_neural_bank missing {req_f}: {bank_p}")
        rel = "analog_neural_bank"
        if rel in norm_keys or any(k.startswith(f"{rel}/") for k in norm_keys):
            raise ValueError(f"duplicate artifact key {rel!r}: provided via both analog_neural_bank and artifacts")
        norm_keys.add(rel)
        staged_artifacts[rel] = bank_p

    if open_ext_ms2 is not None:
        oe_p = Path(open_ext_ms2)
        if not oe_p.is_file():
            raise FileNotFoundError(f"open_ext_ms2 parquet not found: {oe_p}")
        rel = "open_ext_v4_ms2_hr.parquet" if oe_p.name == "open_ext_v4_ms2_hr.parquet" else "open_ext_netnew_ms2_hr.parquet"
        if rel in norm_keys:
            raise ValueError(f"duplicate artifact key {rel!r}: provided via both open_ext_ms2 and artifacts")
        norm_keys.add(rel)
        staged_artifacts[rel] = oe_p

    if open_ext_wave2_ms2 is not None:
        ow_p = Path(open_ext_wave2_ms2)
        if not ow_p.is_file():
            raise FileNotFoundError(f"open_ext_wave2_ms2 parquet not found: {ow_p}")
        rel = "open_ext_wave2_ms2_hr.parquet"
        if rel in norm_keys:
            raise ValueError(f"duplicate artifact key {rel!r}: provided via both open_ext_wave2_ms2 and artifacts")
        norm_keys.add(rel)
        staged_artifacts[rel] = ow_p

    writer_rel = ""
    if c3_writer_ckpt is not None:
        rel = "c3_writer.pt"
        if rel in norm_keys:
            raise ValueError(f"duplicate artifact key {rel!r}: provided via both c3_writer_ckpt and artifacts")
        norm_keys.add(rel)
        staged_artifacts[rel] = Path(c3_writer_ckpt)
        writer_rel = rel

    if c3_gate is not None:
        cg_p = Path(c3_gate)
        if not cg_p.is_file():
            raise FileNotFoundError(f"c3_gate json not found: {cg_p}")
        cg_obj = json.loads(cg_p.read_text(encoding="utf-8"))
        if not isinstance(cg_obj, dict):
            raise ValueError(f"c3_gate must be a JSON object: {cg_p}")
        rel = "c3_gate.json"
        if rel in norm_keys:
            raise ValueError(f"duplicate artifact key {rel!r}: provided via both c3_gate and artifacts")
        norm_keys.add(rel)
        staged_artifacts[rel] = cg_p

    if c3_trigger_gate is not None:
        rel = "c3_trigger_gate.json"
        if rel in norm_keys:
            raise ValueError(f"duplicate artifact key {rel!r}: provided via both c3_trigger_gate and artifacts")
        norm_keys.add(rel)
        staged_artifacts[rel] = Path(c3_trigger_gate)

    if s2v6_ckpt is not None and s2v6_ckpts:
        raise ValueError("pass either s2v6_ckpt or s2v6_ckpts, not both")
    s2v6_rel = ""
    s2v6_rels: tuple[str, ...] = ()
    if s2v6_ckpts:
        s2_list = [Path(p) for p in s2v6_ckpts]
        s2_rels_l: list[str] = []
        for idx, p in enumerate(s2_list):
            rel = f"s2v6_f{idx}.pt"
            if rel in norm_keys:
                raise ValueError(f"duplicate artifact key {rel!r}: provided via both s2v6_ckpts and artifacts")
            norm_keys.add(rel)
            staged_artifacts[rel] = p
            s2_rels_l.append(rel)
        s2v6_rels = tuple(s2_rels_l)
    elif s2v6_ckpt is not None:
        rel = "s2v6_ranker.pt"
        if rel in norm_keys:
            raise ValueError(f"duplicate artifact key {rel!r}: provided via both s2v6_ckpt and artifacts")
        norm_keys.add(rel)
        staged_artifacts[rel] = Path(s2v6_ckpt)
        s2v6_rel = rel

    _stage_catalogue_dir(staged_artifacts, catalogue_dir)

    cfg_override = None
    effective_cfg = None
    if pipeline_config is not None:
        if PIPELINE_CONFIG_NAME in norm_keys:
            raise ValueError(f"duplicate {PIPELINE_CONFIG_NAME}: provided via both pipeline_config and artifacts")
        cfg = _load_pipeline_config(Path(pipeline_config), repo)
        cfg, changed = _apply_pipeline_ckpt_overrides(
            cfg,
            bag_rels,
            iso_rels,
            writer_rel,
            s2v6_rel=s2v6_rel,
            s2v6_rels=s2v6_rels,
            has_iso_analog=has_iso_analog,
            pipeline_overrides=pipeline_overrides,
        )
        effective_cfg = cfg
        if changed:
            cfg_override = cfg
        if entrypoint is None:
            entrypoint = UNIFIED_ENTRYPOINT
        elif entrypoint != UNIFIED_ENTRYPOINT:
            raise ValueError(f"pipeline_config requires entrypoint {UNIFIED_ENTRYPOINT!r}, got {entrypoint!r}")
        if cfg_override is None:
            staged_artifacts[PIPELINE_CONFIG_NAME] = Path(pipeline_config)
        _stage_optional_c3_vocab(cfg, staged_artifacts, c3_vocab_dir)
        _stage_optional_massbank2026(cfg, staged_artifacts, repo)
        _validate_pipeline_artifacts(cfg, staged_artifacts, allow_missing_c3_vocab=allow_missing_c3_vocab)
    elif entrypoint is None:
        raise ValueError("entrypoint is required when pipeline_config is not provided")
    elif entrypoint == UNIFIED_ENTRYPOINT:
        cfg_src = staged_artifacts.get(PIPELINE_CONFIG_NAME)
        if cfg_src is None or not cfg_src.is_file():
            raise ValueError(f"{UNIFIED_ENTRYPOINT} requires {PIPELINE_CONFIG_NAME} artifact")
        cfg = _load_pipeline_config(cfg_src, repo)
        cfg, changed = _apply_pipeline_ckpt_overrides(
            cfg,
            bag_rels,
            iso_rels,
            writer_rel,
            s2v6_rel=s2v6_rel,
            s2v6_rels=s2v6_rels,
            has_iso_analog=has_iso_analog,
            pipeline_overrides=pipeline_overrides,
        )
        effective_cfg = cfg
        if changed:
            cfg_override = cfg
            del staged_artifacts[PIPELINE_CONFIG_NAME]
        _stage_optional_c3_vocab(cfg, staged_artifacts, c3_vocab_dir)
        _stage_optional_massbank2026(cfg, staged_artifacts, repo)
        _validate_pipeline_artifacts(cfg, staged_artifacts, allow_missing_c3_vocab=allow_missing_c3_vocab)
    elif pipeline_overrides and any(v is not None for v in pipeline_overrides.values()):
        raise ValueError("pipeline_overrides require pipeline_config or unified entrypoint")

    parts = entrypoint.split(".")
    if not entrypoint or not all(part.isidentifier() and not keyword.iskeyword(part) for part in parts):
        raise ValueError(f"invalid dotted module entrypoint: {entrypoint!r}")
    norm_soft_deadline = None if (soft_deadline_s is None or soft_deadline_s <= 0.0) else float(soft_deadline_s)
    if shard_timeout_s > 0.0 and norm_soft_deadline is not None and norm_soft_deadline >= shard_timeout_s:
        raise ValueError(f"soft_deadline_s ({norm_soft_deadline}) must be smaller than shard_timeout_s ({shard_timeout_s})")

    out_resolved = out_dir.resolve()
    for src in staged_artifacts.values():
        if not src.exists():
            raise FileNotFoundError(f"artifact not found: {src}")
        if out_dir.exists() and src.resolve().is_relative_to(out_resolved):
            raise ValueError(f"artifact source {src} cannot reside inside out_dir {out_dir}")

    wheels: list[Path] = []
    if wheels_dir is not None:
        wdir = Path(wheels_dir)
        wheels = sorted(wdir.glob("*.whl"))
        if not wheels:
            raise FileNotFoundError(f"no .whl files in {wdir}")

    if not live_tree:
        _check_clean_src(repo)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    src_tar = out_dir / "src.tar.gz"
    _archive_src(repo, src_tar, live_tree=live_tree)
    _verify_archived_entrypoint(src_tar, entrypoint)

    art_dir = out_dir / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    for rel, src in sorted(staged_artifacts.items()):
        dst = art_dir / _validate_artifact_rel(rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            strip_kind = _checkpoint_strip_kind(rel, effective_cfg) if strip_checkpoints else None
            if strip_kind is not None:
                _strip_checkpoint_file(src, dst, strip_kind, repo)
            else:
                shutil.copy2(src, dst)
    if cfg_override is not None:
        cfg_override.save(art_dir / PIPELINE_CONFIG_NAME)

    if wheels:
        dst_wheels = out_dir / "wheels"
        dst_wheels.mkdir(parents=True, exist_ok=True)
        for whl in wheels:
            shutil.copy2(whl, dst_wheels / whl.name)

    files: dict[str, dict[str, int | str]] = {}
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file() or p.name == MANIFEST_NAME:
            continue
        size, digest = _sha256(p)
        files[p.relative_to(out_dir).as_posix()] = {"bytes": size, "sha256": digest}

    serve_cfg: dict[str, object] = {
        "entrypoint": entrypoint,
        "args": list(serve_args or ()),
        "max_fallback_rate": max_fallback_rate,
        "commit_smoke_n": commit_smoke_n,
        "shard_timeout_s": shard_timeout_s,
        "soft_deadline_s": norm_soft_deadline,
        "commit_timeout_s": commit_timeout_s,
    }

    manifest = {
        "schema": SCHEMA,
        "name": name,
        "git_head": _git_head(repo),
        "live_tree": bool(live_tree),
        "serve": serve_cfg,
        "files": files,
    }
    (out_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--entrypoint", default=None)
    ap.add_argument("--pipeline-config", type=Path, default=None)
    ap.add_argument("--bag-ckpts", action="extend", nargs="+", type=Path, default=[])
    ap.add_argument("--iso-ckpts", action="extend", nargs="+", type=Path, default=[])
    ap.add_argument("--isophys-analog-idx", type=Path, default=None)
    ap.add_argument("--analog-neural-bank", type=Path, default=None)
    ap.add_argument("--open-ext-ms2", type=Path, default=None)
    ap.add_argument("--open-ext-wave2-ms2", type=Path, default=None)
    ap.add_argument("--c3-writer-ckpt", type=Path, default=None)
    ap.add_argument("--c3-gate", type=Path, default=None)
    ap.add_argument("--c3-trigger-gate", type=Path, default=None)
    ap.add_argument("--s2v6-ckpt", type=Path, default=None)
    ap.add_argument("--s2v6-ckpts", action="extend", nargs="+", type=Path, default=[])
    ap.add_argument("--s2v6-alpha-bio", type=float, default=None)
    ap.add_argument("--c3-gate-s2-absent-min", type=float, default=None)
    ap.add_argument("--catalogue-dir", type=Path, default=None)
    ap.add_argument("--c3-vocab-dir", type=Path, default=None)
    ap.add_argument("--allow-missing-c3-vocab", action="store_true")
    ap.add_argument("--w-cross", type=float, default=None)
    ap.add_argument("--w-cross-post", type=float, default=None)
    ap.add_argument("--iso-max-scans", type=int, default=None)
    ap.add_argument("--iso-topk", type=int, default=None)
    ap.add_argument("--iso-pre-frac", type=float, default=None)
    ap.add_argument("--ppm", type=float, default=None)
    ap.add_argument("--mass-soft-ppm", type=float, default=None)
    ap.add_argument("--topk", type=int, default=None)
    ap.add_argument("--c1-absent-floor", type=float, default=None)
    ap.add_argument("--c1-neural-temp", type=float, default=None)
    ap.add_argument("--c1-neural-rerank-w", type=float, default=None)
    ap.add_argument("--w-bag", type=float, default=None)
    ap.add_argument("--w-iso", type=float, default=None)
    ap.add_argument("--w-iso-ll-gen", type=float, default=None)
    ap.add_argument("--w-iso-bilat", type=float, default=None)
    ap.add_argument("--w-iso-slate", type=float, default=None)
    ap.add_argument("--w-an", type=float, default=None)
    ap.add_argument("--alpha-prior", type=float, default=None)
    ap.add_argument("--prior-margin-scale", type=float, default=None)
    ap.add_argument("--artifact", action="append", default=[], help="relpath=srcpath")
    ap.add_argument("--wheels-dir", type=Path, default=None)
    ap.add_argument("--include-wheels", action="store_true")
    ap.add_argument("--serve-arg", action="append", default=[])
    ap.add_argument("--max-fallback-rate", type=float, default=0.05)
    ap.add_argument("--commit-smoke-n", type=int, default=5)
    ap.add_argument("--shard-timeout-s", type=float, default=DEFAULT_SHARD_TIMEOUT_S)
    ap.add_argument("--soft-deadline-s", type=float, default=DEFAULT_SOFT_DEADLINE_S)
    ap.add_argument("--commit-timeout-s", type=float, default=DEFAULT_COMMIT_TIMEOUT_S)
    ap.add_argument("--live-tree", action="store_true")
    ap.add_argument("--strip-checkpoints", action="store_true")
    a = ap.parse_args()

    wheels_dir = a.wheels_dir
    if wheels_dir is None and a.include_wheels:
        wheels_dir = DEFAULT_WHEELS

    artifacts: dict[str, Path] = {}
    for item in a.artifact:
        rel, sep, src = item.partition("=")
        if not sep:
            raise ValueError(f"expected rel=src for --artifact, got {item!r}")
        if rel in artifacts:
            raise ValueError(f"duplicate --artifact key: {rel!r}")
        artifacts[rel] = Path(src)

    pipeline_overrides: dict[str, object] = {}
    for field_name in (
        "w_cross",
        "w_cross_post",
        "iso_max_scans",
        "iso_topk",
        "iso_pre_frac",
        "ppm",
        "mass_soft_ppm",
        "topk",
        "c1_absent_floor",
        "c1_neural_temp",
        "c1_neural_rerank_w",
        "w_bag",
        "w_iso",
        "w_iso_ll_gen",
        "w_iso_bilat",
        "w_iso_slate",
        "w_an",
        "alpha_prior",
        "prior_margin_scale",
        "s2v6_alpha_bio",
        "c3_gate_s2_absent_min",
    ):
        val = getattr(a, field_name)
        if val is not None:
            pipeline_overrides[field_name] = val

    soft_deadline = None if a.soft_deadline_s <= 0.0 else a.soft_deadline_s
    manifest = stage_release(
        out_dir=a.out,
        name=a.name,
        entrypoint=a.entrypoint,
        artifacts=artifacts,
        pipeline_config=a.pipeline_config,
        bag_ckpts=a.bag_ckpts or None,
        iso_ckpts=a.iso_ckpts or None,
        isophys_analog_idx=a.isophys_analog_idx,
        analog_neural_bank=a.analog_neural_bank,
        open_ext_ms2=a.open_ext_ms2,
        open_ext_wave2_ms2=a.open_ext_wave2_ms2,
        c3_writer_ckpt=a.c3_writer_ckpt,
        c3_gate=a.c3_gate,
        c3_trigger_gate=a.c3_trigger_gate,
        s2v6_ckpt=a.s2v6_ckpt,
        s2v6_ckpts=a.s2v6_ckpts or None,
        catalogue_dir=a.catalogue_dir,
        c3_vocab_dir=a.c3_vocab_dir,
        allow_missing_c3_vocab=a.allow_missing_c3_vocab,
        pipeline_overrides=pipeline_overrides or None,
        wheels_dir=wheels_dir,
        serve_args=a.serve_arg,
        max_fallback_rate=a.max_fallback_rate,
        commit_smoke_n=a.commit_smoke_n,
        shard_timeout_s=a.shard_timeout_s,
        soft_deadline_s=soft_deadline,
        commit_timeout_s=a.commit_timeout_s,
        live_tree=a.live_tree,
        strip_checkpoints=a.strip_checkpoints,
    )
    print(
        json.dumps(
            {
                "staged": str(a.out),
                "entrypoint": manifest["serve"]["entrypoint"],
                "files": len(manifest["files"]),
                "git_head": manifest["git_head"],
                "live_tree": manifest["live_tree"],
                "shard_timeout_s": manifest["serve"]["shard_timeout_s"],
                "soft_deadline_s": manifest["serve"].get("soft_deadline_s"),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
