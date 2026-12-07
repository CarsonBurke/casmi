#!/usr/bin/env python3
"""Hardened Stage-A (`fsi-fix` `w1.py`) runner for `v15-clean-5eng` Kaggle reruns.

Adapts the proven `v14` Round-4 hardened Stage-A bootstrap:
  1. Verifies attachment confinement & manifests for `casmi-assets`, `casmi-overlay`, `casmi-writer`,
     and `casmi-torch-site`.
  2. Installs confined `assets/wheels/*.whl` + `casmi-torch-site` runtime (`casmi-runtime.pth`).
  3. Stages `overlay/src`, `writer/src`, and `assets`+`overlay` data symlinks into `TREE`.
  4. Hardens `test.parquet`, runs `casmi.data.test_set` -> `TREE/data/test/{queries.parquet,spectra_store}`,
     mounts inverse catalogue mirror, isomers (`casmi-isomers-morgan2`), and entropy reference.
  5. Runs `writer/w1.py` writing ONLY to `TREE/writer/stage_a_submission.csv` and `TREE/writer/work`
     (NEVER `WORK/submission.csv`).
  6. Fail-closed checks `TREE/ledger.jsonl` for zero `fell_back`/`raised` events and verifies
     `slot_fill.parquet` (or `part*/slot_fill.parquet`), `ranked.parquet`, `queries.parquet`,
     and `spectra_store` before emitting `stage_a_receipt.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import time
from pathlib import Path, PurePosixPath

FORBIDDEN_PATH_PARTS = frozenset({"nist", "h2_sealed", "sealed_h2", "pc_sids", "pcsid"})
ENTROPY_REFERENCE = Path("data/analog_reference")
SITE_PTH = "casmi-runtime.pth"
LEDGER_ENV = "CASMI_LEDGER"
START = time.monotonic()

SCHEMA = {
    "molecule_id": "str",
    "spectrum_id": "str",
    "ms2_mzs": "list",
    "ms2_normalized_intensities": "list",
    "base_peak_intensity": "float",
    "adduct": "str",
    "ionization_mode": "str",
    "instrument_type": "str",
    "precursor_mz": "float",
    "collision_energy_orig": "str",
    "collision_energy_ev": "list",
    "collision_energy_orig_units": "str",
}


def stamp(msg: str) -> None:
    print(f"[stage_a {time.monotonic() - START:7.1f}s] {msg}", flush=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _assert_confined(path: Path, allow_root: Path, *, context: str) -> Path:
    root_res = allow_root.resolve()
    for part in path.parts:
        if part.lower() in FORBIDDEN_PATH_PARTS:
            raise ValueError(f"[{context}] Forbidden path component {part!r} in {path}")
    resolved = path.resolve()
    for part in resolved.parts:
        if part.lower() in FORBIDDEN_PATH_PARTS:
            raise ValueError(f"[{context}] Forbidden resolved component {part!r} in {resolved}")
    try:
        resolved.relative_to(root_res)
    except ValueError as exc:
        raise ValueError(f"[{context}] Path escapes root {root_res}: {resolved}") from exc
    return resolved


def _verify_manifest(root: Path, what: str, *, streamed: frozenset[str] = frozenset()) -> None:
    man_p = root / "casmi-release.json"
    if not man_p.is_file():
        return
    _assert_confined(man_p, root, context=f"{what}:manifest")
    files = json.loads(man_p.read_text()).get("files", {})
    for rel, rec in files.items():
        if rel in streamed:
            continue
        parts = PurePosixPath(str(rel)).parts
        if any(p in ("..", "", ".") for p in parts):
            raise ValueError(f"[{what}] Unsafe manifest path: {rel!r}")
        p = root / rel
        _assert_confined(p, root, context=f"{what}:{rel}")
        if not p.is_file():
            raise FileNotFoundError(f"[{what}] Missing manifest file: {p}")
        if int(p.stat().st_size) != int(rec["bytes"]):
            raise ValueError(f"[{what}] Size mismatch for {rel}")


def _unpack_confined_tar(archive: Path, expected_sha256: str, out: Path, *, allow_root: Path) -> None:
    _assert_confined(archive, allow_root, context="unpack:archive")
    if _sha256_file(archive) != expected_sha256:
        raise ValueError(f"Archive SHA-256 mismatch: {archive}")
    out.mkdir(parents=True, exist_ok=True)
    out_res = out.resolve()
    with tarfile.open(archive, "r:*") as tf:
        for member in tf.getmembers():
            parts = PurePosixPath(member.name).parts
            if member.name.startswith("/") or any(p == ".." for p in parts):
                raise ValueError(f"Unsafe tar member: {member.name!r}")
            if member.issym() or member.islnk():
                raise ValueError(f"Refusing link tar member: {member.name!r}")
            dest = (out / member.name).resolve()
            dest.relative_to(out_res)
        tf.extractall(out, filter="data")


def _install_runtime(runtime_marker: Path | None, tree: Path) -> None:
    if runtime_marker is None or not runtime_marker.is_file():
        return
    rt_root = runtime_marker.parent
    _assert_confined(runtime_marker, rt_root, context="install_runtime:marker")
    runtime = json.loads(runtime_marker.read_text())
    site = runtime.get("site")
    if site is not None:
        _verify_manifest(rt_root, "torch runtime", streamed=frozenset({site}))
        site_p = rt_root / site
        _assert_confined(site_p, rt_root, context="install_runtime:site")
        rec = json.loads((rt_root / "casmi-release.json").read_text())["files"][site]
        _unpack_confined_tar(site_p, str(rec["sha256"]), tree / "site", allow_root=rt_root)
        pth = Path(sysconfig.get_paths()["purelib"]) / SITE_PTH
        pth.write_text(f"import sys; sys.path.insert(0, {str(tree / 'site')!r})\n")
        stamp(f"torch runtime unpacked: {site} -> {tree / 'site'}")
    else:
        _verify_manifest(rt_root, "torch runtime")
        wheels = [str(_assert_confined(rt_root / "wheels" / w, rt_root, context=f"rt_wheel:{w}")) for w in runtime.get("wheels", ())]
        if wheels:
            subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", *wheels], check=True)
            stamp(f"torch runtime installed: {len(wheels)} wheels")


def _collect_confined_wheels(assets: Path) -> list[str]:
    wheels_dir = assets / "wheels"
    if not wheels_dir.is_dir():
        return []
    _assert_confined(wheels_dir, assets, context="assets/wheels")
    out: list[str] = []
    for entry in sorted(wheels_dir.iterdir(), key=lambda p: p.name):
        if entry.suffix == ".whl" and entry.is_file():
            _assert_confined(entry, assets, context=f"wheel:{entry.name}")
            out.append(str(entry))
    return out


def _copy_tree_confined(src_dir: Path, dst_dir: Path, *, allow_root: Path) -> None:
    _assert_confined(src_dir, allow_root, context=f"copy_tree:{src_dir.name}")
    for root, dirs, files in os.walk(src_dir):
        dirs[:] = [d for d in sorted(dirs) if d != "__pycache__"]
        rel_root = Path(root).relative_to(src_dir)
        (dst_dir / rel_root).mkdir(parents=True, exist_ok=True)
        for fn in sorted(files):
            if fn.endswith((".pyc", ".pyo")):
                continue
            sp = Path(root) / fn
            _assert_confined(sp, allow_root, context=f"copy_file:{fn}")
            shutil.copy2(sp, dst_dir / rel_root / fn)


def _stage_rerun_payloads(assets: Path, overlay: Path, writer: Path, tree: Path) -> Path:
    _assert_confined(assets, assets, context="stage:assets")
    _assert_confined(overlay, overlay, context="stage:overlay")
    _assert_confined(writer, writer, context="stage:writer")
    _copy_tree_confined(overlay / "src", tree / "src", allow_root=overlay)
    source = tree / "src-writer"
    _copy_tree_confined(writer / "src", source, allow_root=writer)

    own_models = (overlay / "data/models").is_dir()
    for b_root in (assets, overlay):
        d_src = b_root / "data"
        if not d_src.is_dir():
            continue
        for root, dirs, files in os.walk(d_src):
            dirs[:] = sorted(dirs)
            rel_root = Path(root).relative_to(d_src)
            if b_root == assets and own_models and rel_root.parts and rel_root.parts[0] == "models":
                dirs[:] = []
                continue
            for fn in sorted(files):
                sp = _assert_confined(Path(root) / fn, b_root, context=f"data_link:{fn}")
                dp = tree / "data" / rel_root / fn
                dp.parent.mkdir(parents=True, exist_ok=True)
                dp.unlink(missing_ok=True)
                dp.symlink_to(sp)
    return source


def _mount_isomers(isomers_marker: Path | None, tree: Path) -> None:
    """Mount attached `casmi-isomers.json` (`data/e2s/isomers`) cleanly via confined symlinks."""
    if isomers_marker is None or not isomers_marker.is_file():
        return
    iso_root = isomers_marker.parent
    _assert_confined(isomers_marker, iso_root, context="isomers:marker")
    header = json.loads(isomers_marker.read_text())
    files = list(header.get("files", ()))
    if not files:
        return
    _verify_manifest(iso_root, "isomers catalogue")
    dst_dir = tree / "data/e2s/isomers"
    if dst_dir.is_symlink():
        dst_dir.unlink()
    elif dst_dir.is_dir():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fn in files:
        sp = _assert_confined(iso_root / fn, iso_root, context=f"isomers:{fn}")
        if not sp.is_file():
            raise FileNotFoundError(f"Missing isomers catalogue file: {sp}")
        (dst_dir / fn).symlink_to(sp)
    stamp(f"isomers catalogue mounted: {len(files)} files -> {dst_dir}")


def _harden_test_parquet(test: Path, out: Path, *, src_root: Path | None = None) -> Path:
    import polars as pl

    if src_root is not None and str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))
    from casmi.chem import parse_adduct

    df = pl.read_parquet(test)
    missing = [c for c in SCHEMA if c not in df.columns]
    if missing:
        raise ValueError(f"test.parquet missing required columns: {missing}")

    # Guard against null/unparseable adducts so `casmi.data.test_set` never crashes on a malformed hidden scan.
    raw_adds = df["adduct"].to_list()
    valid_mask = [bool(a is not None and str(a).strip() and parse_adduct(str(a).strip()) is not None) for a in raw_adds]
    n_dropped = len(valid_mask) - sum(valid_mask)
    if n_dropped > 0:
        stamp(f"hardened test.parquet: dropped {n_dropped}/{len(valid_mask)} scan rows with null/unparseable adduct")
        df = df.filter(pl.Series("_valid_adduct", valid_mask, dtype=pl.Boolean))
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out)
    return out


def _mount_entropy_reference(header: dict, overlay: Path, assets: Path, tree: Path) -> None:
    binding = header.get("entropy_reference")
    if binding is None:
        return
    ref = overlay / ENTROPY_REFERENCE
    _assert_confined(ref, overlay, context="entropy_ref")
    comp = ref / "complete.json"
    aman = assets / "casmi-release.json"
    if _sha256_file(comp) != binding["receipt_sha256"] or _sha256_file(aman) != binding["assets_sha256"]:
        raise ValueError("entropy reference does not match W1 overlay/assets pins")
    idx = tree / "data/test/work/analog_index"
    idx.parent.mkdir(parents=True, exist_ok=True)
    if idx.is_symlink():
        idx.unlink()
    idx.symlink_to(ref.resolve(), target_is_directory=True)


def _events(ledger: Path) -> list[dict]:
    if not ledger.is_file():
        return []
    return [json.loads(ln) for ln in ledger.read_text().splitlines() if ln.strip()]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test", type=Path, required=True, help="Competition test.parquet")
    ap.add_argument("--sample", type=Path, required=True, help="Competition sample_submission.csv")
    ap.add_argument("--assets", type=Path, required=True, help="casmi-assets root directory")
    ap.add_argument("--overlay", type=Path, required=True, help="casmi-overlay root directory")
    ap.add_argument("--writer", type=Path, required=True, help="casmi-writer root directory")
    ap.add_argument("--tree", type=Path, required=True, help="Scratch TREE root directory")
    ap.add_argument("--work-root", type=Path, required=True, help="Kaggle WORK root directory")
    ap.add_argument("--out-receipt", type=Path, required=True, help="Output stage_a_receipt.json path")
    ap.add_argument("--runtime-marker", type=Path, default=None, help="Optional casmi-torch.json marker")
    ap.add_argument("--isomers-marker", type=Path, default=None, help="Optional casmi-isomers.json marker")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rerun", action="store_true", help="True on competition scoring reruns")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.monotonic()

    _verify_manifest(args.writer, "writer release")
    wheels = _collect_confined_wheels(args.assets)
    if wheels:
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "-q", *wheels], check=True)
    _install_runtime(args.runtime_marker, args.tree)

    source = _stage_rerun_payloads(args.assets, args.overlay, args.writer, args.tree)
    w1_header = json.loads((args.overlay / "casmi-overlay.json").read_text())
    mode = str(w1_header["mode"])

    work = args.tree / "writer/work"
    keep = args.work_root / "writer"
    stage_a_out = args.tree / "writer/stage_a_submission.csv"
    stage_a_out.parent.mkdir(parents=True, exist_ok=True)
    ledger = args.tree / "ledger.jsonl"
    ledger.unlink(missing_ok=True)

    hardened = _harden_test_parquet(args.test, args.tree / "hardened/test.parquet", src_root=args.tree / "src")
    cache_root = args.tree / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    base_env = {
        **os.environ,
        LEDGER_ENV: str(ledger),
        "PYTHONPATH": str(args.tree / "src"),
        "CASMI_CACHE_ROOT": os.environ.get("CASMI_CACHE_ROOT") or str(cache_root),
    }

    subprocess.run(
        [sys.executable, "-m", "casmi.data.test_set", "--src", str(hardened)],
        check=True,
        cwd=args.tree,
        env=base_env,
    )
    stamp("test set converted")
    _mount_entropy_reference(w1_header, args.overlay, args.assets, args.tree)
    _mount_isomers(args.isomers_marker, args.tree)

    w1_cmd = [
        sys.executable,
        str(args.writer / "w1.py"),
        "--release", str(args.writer),
        "--source", str(source),
        "--test", str(args.tree / "data/test"),
        "--work", str(work),
        "--workers", str(int(args.workers)),
        *([] if args.rerun else ["--keep", str(keep)]),
        "--",
        "--mode", mode,
        "--sample", str(args.sample),
        "--workers", str(int(args.workers)),
        "--out", str(stage_a_out),
    ]
    stamp(f"Launching Stage-A w1.py (mode={mode}, workers={args.workers})...")
    subprocess.run(w1_cmd, check=True, cwd=args.tree, env=base_env)

    fallbacks = [e["stage"] for e in _events(ledger) if e.get("event") in ("fell_back", "raised")]
    if fallbacks:
        raise RuntimeError(f"FAIL-CLOSED Stage-A: w1.py recorded fallback/exception events: {fallbacks}")

    queries_p = args.tree / "data/test/queries.parquet"
    spectra_p = args.tree / "data/test/spectra_store"
    ranked_p = work / "ranked.parquet"
    has_slots = (work / "slot_fill.parquet").is_file() or bool(list(work.glob("part*/slot_fill.parquet")))
    if not (has_slots and queries_p.is_file() and spectra_p.is_dir()):
        raise RuntimeError(f"FAIL-CLOSED Stage-A: missing required outputs under {work} / {args.tree / 'data/test'}")

    rec = {
        "status": "ok",
        "wall_s": round(time.monotonic() - t0, 2),
        "mode": mode,
        "writer_work": str(work),
        "ranked": str(ranked_p) if ranked_p.is_file() else "",
        "queries": str(queries_p),
        "spectra_store": str(spectra_p),
        "db_structures": str(args.tree / "data/db/structures.parquet") if (args.tree / "data/db/structures.parquet").is_file() else "",
        "ledger": str(ledger),
        "stage_a_fallbacks": fallbacks,
    }
    args.out_receipt.parent.mkdir(parents=True, exist_ok=True)
    args.out_receipt.write_text(json.dumps(rec, indent=2) + "\n")
    stamp(f"Stage-A complete in {rec['wall_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
