"""Seal the prepared Omni NP rows and write a fixed, shared recipe."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from casmi import receipt, usage
from casmi.e2s.kpack import rows_id
from casmi.forward.refit import signed
from casmi.omni.startup import file_identity
from casmi.omni.train import LADDER, OConfig

STORE = "e2s/kmine2"
SEL = "e2s/ksel"
FORMAT = "omni-kinetic-fit-v1"


def assemble(data: Path, fitrows: Path, rivals: Path, destination: Path, *, v4: bool = False) -> None:
    positive, negative = fitrows / "manifest.json", rivals / "manifest.json"
    fit, lists = (json.loads(p.read_text()) for p in (positive, negative))
    positive_digest = receipt.file_digest(positive)
    dependencies = {Path(name).resolve(): digest for name, digest in lists["inputs"].items()}
    fit_overlap = fit["report"]["overlap"]
    list_overlap = lists["overlap"]
    if lists["fitrows"] != positive_digest or dependencies.get(positive.resolve()) != positive_digest:
        raise ValueError("the rival roster addresses different positive fit rows")
    if not fit_overlap or not list_overlap or any(fit_overlap.values()) or any(list_overlap.values()):
        raise ValueError("the physical fit and rival audit must close all exposure roles")
    if not v4 and fit["report"]["e180_scan_share"] > .25:
        raise ValueError("the fit exceeds the Enveda-180 acquisition cap")
    store = data / STORE
    sel = data / SEL
    packed_id = rows_id(store / "packed")
    if packed_id != lists["packed_rows"]:
        raise ValueError("the fit and the rival lists refer to different packed rows")
    members = "donor-members.parquet" if v4 else "members.parquet"
    pos = signed(fitrows / members, fit["outputs"][members])
    extra = {}
    if v4:
        if (fit.get("scope") != "omni-np-v4-corpus" or lists.get("scope") != "omni-np-v4-rivals"
                or lists.get("donor_members") != fit["outputs"][members]
                or dependencies.get(pos.resolve()) != fit["outputs"][members]):
            raise ValueError("V4 requires the independently audited source-pure donor roster")
        extra = {
            "unit_epochs": 2., "warm_lr_mult": 4., "blocker_readout_weight": .5,
            "edges_base": str(store / "edges_m2.npz"),
        }
    cands = signed(rivals / "cands.parquet", lists["outputs"]["cands.parquet"])
    mined = signed(rivals / "lists.parquet", lists["outputs"]["lists.parquet"])
    s2 = sel / "s2.parquet"
    s2_digest = receipt.file_digest(s2)
    if s2_digest != dependencies.get(s2.resolve()) or s2_digest != fit["inputs"][str(Path(SEL) / "s2.parquet")]:
        raise ValueError("the fit and rivals were audited under a different S2 guard")
    group_path = destination / "groups"
    edge_path = destination / "edges.npz"
    cfg = OConfig(**(LADDER["omni"] | {
        "ladder": "omni", "groups": str(group_path), "sel": str(sel),
        "sealed_fit": str(destination / "manifest.json"), "mined": str(mined), "exclude": "",
        "edges": str(edge_path), "edges_base": str(data / "tmp/gemini_20261124/stage2/edges_s2.npz"),
        "count_scope": "plan", "cands": min(64, int(lists["limit"]) + 6), "unit_epochs": 6., "read_epochs": 0., "cull_epochs": 0.,
        "init": "", "cull": False, "warm_lr_mult": 0., "warm_lr_warmup": 100,
        "prior": "none", "alphas": (1.,), "fast_reads": 0.,
        "spectra_per_mol": 2, "unit_spectra": 2, "unit_spectra_counts": (4., 1.),
        "cond_dropout": 0., "drop_domain": 0., "neutral_domain": True,
        "acquire": str(data / "e2s/acq/kgroups"), "acquire_broad": .35,
        "schedule": "wsd", "log_every": 10, "workers": 4, **extra,
    }))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".fit-inputs-") as temp:
        stage = Path(temp) / destination.name
        groups = stage / "groups"
        groups.mkdir(parents=True)
        for name, path in (("members.parquet", pos), ("cands.parquet", cands), ("packed", store / "packed"),
                           ("spectra", store / "spectra")):
            (groups / name).symlink_to(path.resolve(strict=True))
        manifest = {
            "format": FORMAT, "zero_exposure": True, "packed_rows": packed_id,
            "inputs": {"positive": positive_digest, "rivals": receipt.file_digest(negative)},
            "spectra": {p.name: {"identity": file_identity(p), "digest": receipt.file_digest(p)}
                        for p in (groups / "spectra").iterdir() if p.is_file()},
            "packed_files": {p.name: file_identity(p) for p in (groups / "packed").iterdir() if p.is_file()},
            "training": {"members": receipt.file_digest(pos), "cands": receipt.file_digest(cands),
                         "mined": receipt.file_digest(mined), "s2": s2_digest,
                         "spectra_offsets": receipt.file_digest(groups / "spectra/off.npy")},
        }
        if v4:
            blocked, components = ("blocked-copy-scans.npy", "copy-components.npz")
            for name in (blocked, components):
                source = signed(fitrows / name, fit["outputs"][name])
                (stage / name).symlink_to(source.resolve(strict=True))
            guard = data / "tmp/simdata_20261124/guard-v2/manifest.json"
            signed(guard, fit["inputs"]["guard"])
            closure = stage / "copy-closure.json"
            receipt.write(closure, {"blocked": fit["outputs"][blocked], "components": fit["outputs"][components],
                                    "inputs": {str(guard): fit["inputs"]["guard"],
                                               str(positive): positive_digest}})
            manifest.update(new_acquisition_components=receipt.file_digest(closure), synth_draw_ceiling=.67,
                            likelihood_parent={"corpus": positive_digest, "copy_closure": fit["outputs"][blocked]})
        receipt.write(stage / "manifest.json", manifest)
        receipt.write(stage / "recipe.json", asdict(cfg))
        if destination.exists():
            raise FileExistsError(destination)
        stage.rename(destination)


def recipe(path: Path, **overrides) -> OConfig:
    specs = json.loads(path.read_text())
    return OConfig(**({key: tuple(v) if isinstance(v, list) else v for key, v in specs.items()} | overrides))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--fitrows", type=Path, required=True)
    ap.add_argument("--rivals", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--v4", action="store_true", help="seal the source-pure view of an expanded V4 positive corpus")
    args = ap.parse_args()
    with usage.Scope() as scope:
        assemble(args.data, args.fitrows, args.rivals, args.out, v4=args.v4)
    print(json.dumps(scope.report()), flush=True)


if __name__ == "__main__":
    main()
