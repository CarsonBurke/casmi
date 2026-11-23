"""A staged Kaggle dataset (an overlay, a writer release) derived from another by replacing named files, every other
byte kept: how a fix to the serving code reaches a release that was already staged, checked and scored, without
restaging it from a tree that has moved on since.

The copy is published as `kaggle/build_assets.py` publishes (`publish`: a fresh manifest, `casmi-release.json`, of
every file, the prior copy kept as a sibling backup). Its header (`casmi-overlay.json` or `casmi-writer.json`)
records where it came from: the source's manifest digest and each replaced file's digest (`derived`). An overlay's
`stage2_omni.patch` pins each patched file of the frozen tree by digest, so a replaced one is re-pinned there.

usage: derive_bundle.py SOURCE_DIR SLUG --replace REL=FILE [REL=FILE ...] [--data-root DATA]
  e.g. derive_bundle.py data/kaggle/casmi-overlay-s2o-nbl-mk-em1 casmi-overlay-s2o-nbl-mk-em1-safe \
         --replace src/casmi/submit.py=data/tmp/kaggle_stress/v7-submit-safe.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "kaggle"))
from build_assets import RELEASE, publish  # noqa: E402

HEADERS = ("casmi-overlay.json", "casmi-writer.json")
OWNER = "marvintmb"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def derive(source: Path, slug: str, replace: dict[str, Path], data_root: Path) -> Path:
    if not (source / RELEASE).is_file():
        raise SystemExit(f"{source} is not a staged release (no {RELEASE})")
    header_name = next((h for h in HEADERS if (source / h).is_file()), None)
    if header_name is None:
        raise SystemExit(f"{source} has no {' or '.join(HEADERS)}")
    files = json.loads((source / RELEASE).read_text())["files"]
    for rel, file in replace.items():
        if rel not in files:
            raise SystemExit(f"{rel} is not a file of {source}: a derived release replaces files, it adds none")
        if not file.is_file():
            raise SystemExit(f"{file} does not exist")
    out = data_root / "kaggle" / slug
    if out.resolve() == source.resolve():
        raise SystemExit("derive into another slug")

    def build(staging: Path) -> None:
        # Reflinked where the filesystem can (btrfs here), so a 3 GB overlay costs no copy; symlinks followed, as a
        # release holds regular files only.
        subprocess.run(["cp", "-rL", "--reflink=auto", f"{source}/.", str(staging)], check=True)
        # cp keeps modes, and a source mounted by a running local_e2e.sh is read-only for the run: the copy is ours.
        subprocess.run(["chmod", "-R", "u+w", str(staging)], check=True)
        (staging / RELEASE).unlink()
        for rel, file in replace.items():
            (staging / rel).unlink()
            shutil.copyfile(file, staging / rel)
        header = json.loads((staging / header_name).read_text())
        patch = header.get("stage2_omni", {}).get("patch", {})
        for rel in replace:
            name = rel.removeprefix("src/")
            if name in patch:
                patch[name] = digest(staging / rel)
        header["derived"] = {"from": str(source), "from_release_sha256": digest(source / RELEASE),
                             "replaced": {rel: digest(staging / rel) for rel in replace}}
        (staging / header_name).write_text(json.dumps(header, indent=1) + "\n")
        meta = staging / "dataset-metadata.json"
        body = json.loads(meta.read_text()) if meta.is_file() else {"licenses": [{"name": "other"}]}
        meta.write_text(json.dumps({**body, "title": slug, "id": f"{OWNER}/{slug}"}, indent=1) + "\n")

    publish(out, build)
    print(f"derived {out} from {source}: {', '.join(replace)} replaced", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("source", type=Path)
    ap.add_argument("slug")
    ap.add_argument("--replace", nargs="+", required=True, metavar="REL=FILE")
    ap.add_argument("--data-root", type=Path, default=Path("/home/marvin/Documents/repositories/casmi/data"))
    a = ap.parse_args()
    replace = {rel: Path(file).resolve() for rel, _, file in (r.partition("=") for r in a.replace)}
    derive(a.source.resolve(), a.slug, replace, a.data_root)


if __name__ == "__main__":
    main()
