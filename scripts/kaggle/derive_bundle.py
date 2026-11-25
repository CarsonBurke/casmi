"""A staged Kaggle dataset (an overlay, a writer release) derived from another by replacing named files, every other
byte kept: how a fix to the serving code reaches a release that was already staged, checked and scored, without
restaging it from a tree that has moved on since.

The copy is published as `kaggle/build_assets.py` publishes (`publish`: a fresh manifest, `casmi-release.json`, of
every file, the prior copy kept as a sibling backup). Its header (`casmi-overlay.json` or `casmi-writer.json`)
records where it came from: the source's manifest digest and each replaced file's digest (`derived`). An overlay's
`stage2_omni.patch` pins each patched file of the frozen tree by digest, so a replaced one is re-pinned there.

An overlay can also be pinned to an inverse catalogue dataset (`--inverse-catalogue DIR`): its header's
`inverse_catalogue_sha256` is set to the digest of the catalogue's manifest, which must name the database the overlay
reads (its own, else the assets'), as the kernel requires (`casmi_w1_writer.inverse_catalogue_env`).

A writer release can also be given a reduced commit run (`--commit-queries N`): the kernel's commit run answers only
the visible placeholder's first N molecules, and the scoring rerun answers the whole hidden set
(`casmi_w1_writer.commit_subset`). The commit run is what the weekly GPU quota pays for; the rerun is the score.

usage: derive_bundle.py SOURCE_DIR SLUG [--replace REL=FILE ...] [--inverse-catalogue DIR] [--commit-queries N]
                        [--data-root DATA]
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
from build_assets import ENTROPY_REFERENCE, RELEASE, publish, search_equivalent  # noqa: E402

HEADERS = ("casmi-overlay.json", "casmi-writer.json")
CATALOGUE_MANIFEST = "casmi-inverse-catalogue.json"  # `casmi_w1_writer.CATALOGUE_MANIFEST`
DB = "data/db/structures.parquet"
OWNER = "marvintmb"
ANALOG_SOURCE = "src/casmi/analogs.py"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def catalogue_pin(catalogue: Path, source: Path, data_root: Path) -> str:
    """The digest of `catalogue`'s manifest, refused unless it was built from the database `source` serves with."""
    raw = (catalogue / CATALOGUE_MANIFEST).read_bytes()
    bundle = source if (source / DB).is_file() else data_root / "kaggle/assets"
    served = json.loads((bundle / RELEASE).read_text())["files"][DB]["sha256"]
    if (built := json.loads(raw)["catalogue_sha256"]) != served:
        raise SystemExit(f"{catalogue} was built from database {built[:8]}; {bundle} serves {served[:8]}")
    return hashlib.sha256(raw).hexdigest()


def derive(source: Path, slug: str, replace: dict[str, Path], data_root: Path, catalogue: Path | None = None,
           commit_queries: int | None = None) -> Path:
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
    if not replace and catalogue is None and commit_queries is None:
        raise SystemExit("nothing to derive: no --replace, --inverse-catalogue or --commit-queries")
    if commit_queries is not None and (header_name != "casmi-writer.json" or commit_queries < 1):
        raise SystemExit("--commit-queries takes a positive count and applies to a writer release only")
    visible = None if commit_queries is None else digest(data_root / "raw/competition/test.parquet")
    pin = None if catalogue is None else catalogue_pin(catalogue, source, data_root)
    if pin is not None and header_name != "casmi-overlay.json":
        raise SystemExit("only an overlay is pinned to an inverse catalogue")
    out = data_root / "kaggle" / slug
    if out.resolve() == source.resolve():
        raise SystemExit("derive into another slug")

    def build(staging: Path) -> None:
        # The release's own files only, each checked against its receipt: whatever was written into the staged
        # directory since (bytecode from an import of its tree, 2026-11-24) is not carried into the derived one.
        # Reflinked where the filesystem can (btrfs here), so a 3 GB overlay costs no copy; symlinks followed, as a
        # release holds regular files only.
        subprocess.run(["cp", "-rL", "--reflink=auto", f"{source}/.", str(staging)], check=True)
        # cp keeps modes, and a source mounted by a running local_e2e.sh is read-only for the run: the copy is ours.
        subprocess.run(["chmod", "-R", "u+w", str(staging)], check=True)
        keep = {*files, header_name, "dataset-metadata.json"}
        for path in sorted(staging.rglob("*"), key=lambda p: len(p.parts), reverse=True):
            rel = path.relative_to(staging).as_posix()
            if path.is_dir():
                if not any(path.iterdir()):
                    path.rmdir()
            elif rel not in keep:
                path.unlink()
        for rel, receipt in files.items():
            if not (staging / rel).is_file() or digest(staging / rel) != receipt["sha256"]:
                raise SystemExit(f"{source / rel} is not the file its release lists")
        for rel, file in replace.items():
            (staging / rel).unlink()
            shutil.copyfile(file, staging / rel)
        header = json.loads((staging / header_name).read_text())
        if binding := header.get("entropy_reference"):
            protected = {"src/casmi/spectra.py", "data/corpus/structures.parquet"}
            if protected.intersection(replace) or any(
                rel.startswith(("data/corpus/spectra_store/", f"{ENTROPY_REFERENCE}/")) for rel in replace
            ):
                raise ValueError("an entropy-bound overlay cannot replace its spectrum reader, corpus or reference")
            if ANALOG_SOURCE in replace:
                before, after = source / ANALOG_SOURCE, staging / ANALOG_SOURCE
                equivalent = binding.setdefault("search_equivalent", {})
                old_digest = files[ANALOG_SOURCE]["sha256"]
                key = ANALOG_SOURCE.removeprefix("src/")
                record = equivalent.setdefault(key, {"native_sha256": old_digest, "served_sha256": old_digest,
                                                       "differs_in": []})
                if digest(before) != old_digest or record["served_sha256"] != old_digest:
                    raise ValueError("the source overlay's entropy reader does not match its receipt")
                changed = search_equivalent(before.read_text(), after.read_text())
                record.update(served_sha256=digest(after), differs_in=sorted(set(record["differs_in"]) | set(changed)))
        patch = header.get("stage2_omni", {}).get("patch", {})
        for rel in replace:
            name = rel.removeprefix("src/")
            if name in patch:
                patch[name] = digest(staging / rel)
        header["derived"] = {"from": str(source), "from_release_sha256": digest(source / RELEASE),
                             "replaced": {rel: digest(staging / rel) for rel in replace}}
        if commit_queries is not None:  # read by the kernel only (`casmi_w1_writer.commit_subset`)
            header["commit_queries"] = header["derived"]["commit_queries"] = {
                "molecules": commit_queries, "test_sha256": visible}
        if pin is not None:
            header["inverse_catalogue_sha256"] = header["derived"]["inverse_catalogue_sha256"] = pin
        (staging / header_name).write_text(json.dumps(header, indent=1) + "\n")
        meta = staging / "dataset-metadata.json"
        body = json.loads(meta.read_text()) if meta.is_file() else {"licenses": [{"name": "other"}]}
        meta.write_text(json.dumps({**body, "title": slug, "id": f"{OWNER}/{slug}"}, indent=1) + "\n")

    publish(out, build)
    print(f"derived {out} from {source}: {', '.join(replace) or 'no files'} replaced"
          + ("" if commit_queries is None else f"; commit run answers {commit_queries} visible molecules"), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("source", type=Path)
    ap.add_argument("slug")
    ap.add_argument("--replace", nargs="+", action="extend", default=[], metavar="REL=FILE")  # repeatable
    ap.add_argument("--inverse-catalogue", type=Path, help="pin the overlay to this inverse catalogue dataset")
    ap.add_argument("--commit-queries", type=int, metavar="N",
                    help="a writer release whose commit run answers only N visible molecules; the scoring rerun answers all")
    ap.add_argument("--data-root", type=Path, default=Path("/home/marvin/Documents/repositories/casmi/data"))
    a = ap.parse_args()
    replace = {rel: Path(file).resolve() for rel, _, file in (r.partition("=") for r in a.replace)}
    derive(a.source.resolve(), a.slug, replace, a.data_root, a.inverse_catalogue and a.inverse_catalogue.resolve(),
           a.commit_queries)


if __name__ == "__main__":
    main()
