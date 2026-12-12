"""Issue the additional fitting alternatives once in physical row order."""

import hashlib
import mmap
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from casmi import usage
from scripts.discovery import isomer_support as fixed
from scripts.discovery import isomer_support_issue as old
from scripts.discovery import refit_catalogue_build as catalogue
from scripts.discovery import rotation_plan as plan
from scripts.discovery.rotation_plan import require


def signed_sources():
    hashes = {Path(m.__file__).name: catalogue.sha(Path(m.__file__)) for m in (fixed, old, plan, catalogue)}
    require(
        hashes["isomer_support_issue.py"]
        == "2e6f22333f55e43ff396388f09896e501c50c92c5b15c18a87f14486311e3fe6"
        and hashes["isomer_support.py"] == "11d9e5054c5e2f41164ad501dde86977f9e3d942895ec384d7f5927749ebd2d4"
        and hashes["refit_catalogue_build.py"] == old.SOURCES["refit_catalogue_build.py"],
        "changed source contract",
    )
    return {**hashes, "rotation_build.py": catalogue.sha(Path(__file__))}


def exclusions(bank):
    inputs, rows, labels, binding = old._inputs()
    require(
        binding == old.BINDING == bank.binding
        and all(np.array_equal(v, getattr(bank, k)) for k, v in inputs.items()),
        "training projection changed",
    )
    layout = dict(group=bank.group, rep_start=bank.rep_start, off=np.r_[0, bank.native.cumsum()])
    forbidden, stat = old._exclude(layout, rows, labels)
    require(
        stat["excluded_sha256"] == old.EXCLUDED_SHA
        and stat["hits"] == 69112
        and not stat["unknown"]
        and not stat["unresolved_owners"],
        "changed training witnesses",
    )
    return forbidden


def _write(path, rows):
    projector = catalogue.Projection()
    sources = (projector.fp, projector.db, projector.ids, projector.inverse)
    digest = hashlib.sha256()
    step = 65536
    with path.open("xb", buffering=0) as stream:
        for lo in range(0, len(rows), step):
            block = projector.project(rows[lo : lo + step], verify=lo == 0)
            digest.update(block)
            require(stream.write(block) == block.nbytes, "short bit write")
            if lo % (32 * step) == 0:
                print("Additional rows", lo + len(block), "of", len(rows), flush=True)
            for source in sources:
                source._mmap.madvise(mmap.MADV_DONTNEED)
            del block
        os.fsync(stream.fileno())
    path.chmod(0o400)
    size = len(rows) * fixed.WIDTH
    require(path.stat().st_size == size and catalogue.sha(path) == digest.hexdigest(), "changed output")
    stat = path.stat()
    return dict(
        bytes=size,
        sha256=digest.hexdigest(),
        dev=stat.st_dev,
        ino=stat.st_ino,
        mtime=stat.st_mtime_ns,
        ctime=stat.st_ctime_ns,
        source_bytes=sum(projector.manifest["files"][k]["bytes"] for k in projector.checked),
    )


def publish():
    started = perf_counter()
    sources = signed_sources()
    require(not plan.ROOT.exists() and not plan.ROOT.is_symlink(), "existing output")
    bank = fixed.load()
    bank.bits._mmap.madvise(mmap.MADV_DONTNEED)
    forbidden = exclusions(bank)
    print("Verified witnesses", len(forbidden), perf_counter() - started, usage.process(), flush=True)
    order, rows = plan.sample(bank, forbidden)
    offsets, _, _ = plan.check_order(bank, order)
    count = int(np.diff(offsets)[bank.group].sum())
    require(len(order) == plan.ROWS and len(rows) == plan.EXTRA and count == 48196757, "unexpected coverage")
    print(
        "Coverage",
        count,
        "selector",
        old._sha(order),
        "extra addresses",
        old._sha(rows),
        perf_counter() - started,
        usage.process(),
        flush=True,
    )
    with TemporaryDirectory(dir=plan.ROOT.parent, prefix=".rotation-") as tmp:
        root = Path(tmp)
        selection = root / "order.u16"
        order.tofile(selection)
        selection.chmod(0o400)
        require(catalogue.sha(selection) == old._sha(order), "changed selector")
        proof = _write(root / "extra.u8", rows)
        require(signed_sources() == sources, "changed build code")
        doc = dict(
            schema="casmi.train.rotated-support.v1",
            teacher=[0],
            epochs=plan.EPOCHS,
            code=sources,
            allow_promotion=False,
            allow_evaluation=False,
            support=bank.sha256,
            excluded=old.EXCLUDED_SHA,
            order=old._sha(order),
            rows=old._sha(rows),
            pool=plan.ROWS,
            added=len(rows),
            interactions=count,
            bits=proof,
        )
        pin = catalogue._record(root / "receipt.json", doc)
        root.rename(plan.ROOT)
        print("Published", pin, proof, "elapsed", perf_counter() - started)


if __name__ == "__main__":
    with usage.Scope() as scope:
        publish()
    print(usage.process(), scope.report())
