"""Issue a production-only public measured package, independent of development cohorts."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from scripts.discovery import reference_portable_local as mounted
from scripts.discovery import reference_production as public
from scripts.discovery import reference_scalar as merge
from scripts.discovery.refit_model_data import digest, require

ROOT = public.ROOT
STAGE = ROOT / "portable"
MEASUREMENTS = "7435294e00ded73b424928d01574b987806dc7e65e1966274b38da3c43208780"
CANONICAL = "1f07fd41ba81d9fd2e99400bd738664f45db745129776ca4e10b143663428f05"


def release(folder):
    scans, keys, report = public.roster()
    require(report["measurements"] == MEASUREMENTS and report["canonical"] == CANONICAL, "different roster")
    rows = public.stage.metadata(scans, keys, False)
    report["catalogued"] = int(np.count_nonzero(np.diff(rows["slot_off"])))
    index = folder / "index"
    index.mkdir()
    np.savez(index / "records.npz", **rows)
    public.stage.write_peaks(index, rows)
    info = {p.name: dict(size=p.stat().st_size, sha256=digest(p)) for p in index.iterdir()}
    payload = dict(
        schema=public.stage.FORMAT,
        files=info,
        measurements={k: report[k] for k in ("scans", "keys", "sources", "n_peaks")},
    )
    (index / "manifest.json").write_text(json.dumps(payload, indent=2, sort_keys=True))
    old = mounted.ROOT / "portable"
    require(digest(old / "reference.json") == mounted.PIN, "unknown source package")
    doc = json.loads((old / "reference.json").read_bytes())
    (folder / "measured").mkdir()
    for name, pin in [("law.npz", doc["law"]), *((f"measured/{k}", v) for k, v in doc["module"].items())]:
        (folder / name).write_bytes((old / name).read_bytes())
        require(digest(folder / name) == pin, "changed law or code")
    plugin = folder / "measured" / "merge.py"
    plugin.write_bytes(Path(merge.__file__).read_bytes())
    doc["module"]["merge.py"] = digest(plugin)
    doc["index"] = digest(index / "manifest.json")
    (folder / "reference.json").write_text(json.dumps(doc, sort_keys=True, indent=2))
    return dict(
        inputs={str(p): pin for p, pin in public.PINS.items()},
        observations=public.TRAIN,
        physical=public.stage.mask.source.PHYSICAL,
        standard=mounted.PIN,
        modules={m.__name__: digest(m.__file__) for m in (public, public.stage, public.stage.issued, merge)},
        stage=digest(__file__),
        report=report,
        index=doc["index"],
        pin=digest(folder / "reference.json"),
        bytes=sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()),
        allow_evaluation=False,
    )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    require(not STAGE.exists(), "already staged")
    with usage.Scope() as scope, TemporaryDirectory(dir=ROOT) as tmp:
        work = Path(tmp)
        result = release(work)
        work.rename(STAGE)
    result.update(scope=scope.report(), process=usage.process())
    with (ROOT / "receipt.json").open("x") as out:
        json.dump(result, out, indent=2)
    print(digest(ROOT / "receipt.json"), result["pin"], result["bytes"], result["process"], result["scope"])
