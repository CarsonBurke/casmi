"""Remap corrected, distinct graph-scan scores to the 9,212 legacy signed comparison votes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from casmi.eval.replay import require
from casmi.usage import Scope, process
from scripts.v33 import response_energies_domain_votes as axes
from scripts.v33 import response_energies_domains as domains
from scripts.v33.response_inputs import publish
from scripts.v34 import slate_physics as grid
from scripts.v34 import slate_physics_domains as corrected

ROOT = Path("data/tmp/v34_physics_domains_20261211")
SCHEMA = "casmi.v34.physics-transfer-domains.v1"


def remap(d, old, slots, source):
    """Restore candidate order and local observed-ion positions, including repeated votes."""
    ids = old["scan_ids"]
    length = np.diff(old["off"])
    require(
        slots.shape == (len(ids), 2)
        and (slots >= 0).all()
        and (slots < len(d["rows"])).all()
        and np.array_equal(d["rows"][slots], old["rows"])
        and (d["scan_ids"][slots] == ids[:, None]).all()
        and (np.diff(d["off"])[slots] == length[:, None]).all(),
        "wrong graph, scan or peak axis",
    )
    owner = np.repeat(np.arange(len(ids)), length)
    local = np.arange(len(owner)) - old["off"][owner]
    ions = d["off"][slots[owner]] + local[:, None]
    obs, g = source["obs"][ions], source["global"][slots]
    require(
        np.isfinite(obs).all()
        and np.isfinite(g).all()
        and np.array_equal(obs[:, :, -2:], g[owner, :, 1::-1]),
        "nonfinite or mismatched global broadcasts",
    )
    return {"obs": obs, "global": g}


def compare(old, out, affected):
    for name, changed in (("global", affected), ("obs", np.repeat(affected, np.diff(old["off"])))):
        left, right = old[name], out[name]
        require(
            left.shape == right.shape
            and left.dtype == right.dtype == np.float32
            and np.array_equal(left[~changed].view(np.uint32), right[~changed].view(np.uint32)),
            f"unexpected {name} change",
        )

    def margin(a):
        return a["global"][:, 0, 0].astype(float) - a["global"][:, 1, 0]

    before, after = margin(old), margin(out)
    return dict(
        changed_likelihoods=int((old["global"][:, :, 0] != out["global"][:, :, 0]).sum()),
        changed_margins=int((before != after).sum()),
        changed_signs=int((np.sign(before) != np.sign(after)).sum()),
        reversed=int(((before * after) < 0).sum()),
        support_changes=int((old["obs"][:, :, 0] != out["obs"][:, :, 0]).sum()),
        max_abs_margin=float(np.max(np.abs(before - after))),
    )


def run(sha):
    require(not ROOT.exists(), "corrected vote export already present")
    with Scope() as scope:
        d, sp, changed, old, slots = axes.inputs()
        report = axes.incidence(d, sp, changed, old, slots)
        require(report["changed_votes"] == 1857 and report["changed_ions"] == 31736, "changed coverage")
        # Exact reconstruction of both original columns catches arbitrary axis conventions.
        original = remap(d, old, slots, grid.load(axes.LEGACY, axes.PROJECTION))
        compare(old, original, np.zeros(len(slots), bool))
        del original
        meta = grid.receipt(corrected.ROOT, sha)
        require(
            meta["mapper"] == axes.MAPPING
            and meta["raw"] == domains.RAW_SHA
            and np.array_equal(meta["domain_id"], sp.domain_id),
            "wrong mapping",
        )
        out = remap(d, old, slots, corrected.load(sha, axes.PROJECTION))
        proof = compare(old, out, changed[old["scan_ids"]])
    record = dict(
        schema=SCHEMA,
        training=grid.TRAINING,
        response=grid.TRANSFER,
        transfer=grid.TRANSFER,
        legacy=grid.ARCHIVE,
        projection=axes.PROJECTION,
        corrected_grid=sha,
        mapping=axes.MAPPING,
        raw=domains.RAW_SHA,
        adapter=grid.digest(Path(__file__)),
        axes=grid.digest(Path(axes.__file__)),
        obs_channels=grid.OBS,
        global_channels=grid.GLOBAL,
        candidate_order="Ordered candidate columns of transfer rows.npy",
        scans=len(out["global"]),
        observed=len(out["obs"]),
        n_forward_instances=0,
        distinct=int(np.unique(slots).size),
        allow_promotion=False,
        proof=proof,
        geometry=report,
        usage=process(),
        scope=scope.report(),
    )
    receipt = publish(ROOT, out, record)
    print(json.dumps(dict(receipt=receipt, proof=proof, usage=record["usage"], scope=record["scope"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("corrected_grid", help="authenticated complete source-corrected grid receipt")
    run(parser.parse_args().corrected_grid)
