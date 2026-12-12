"""Bind the historical peak encoder to the already authorized raw acquisitions."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from casmi.eval.transfer import checked
from casmi.retrieval import spec2fp_window as window
from casmi.v32 import input as raw
from scripts.discovery import (
    challenge_live,
    choice_observations,
    common_e,
    inverse_live_exposure,
    inverse_live_issue,
)
from scripts.discovery import (
    inverse_live_inputs as source,
)
from scripts.discovery.refit_model_data import require

ROOT = challenge_live.ROOT / "perturb"
PACK = ROOT / "pack"
RAW_READER = "9508e7f7a9c37d0e54b78f6448523f6f7b62b7799cfca9d4e554e513ab7801b0"
SCORER = "a3595fc8bcf687610fa7837c17346248fb7b1b5b3aea403753b5afd60a7c0a4a"


def binding():
    require(
        common_e.sha(window.__file__) == SCORER and common_e.sha(raw.__file__) == RAW_READER,
        "changed raw measurement code",
    )
    return dict(
        issuer=common_e.sha(__file__),
        reader=RAW_READER,
        scorer=SCORER,
        raw=source.RAW_SHA,
        encoder=choice_observations.ENC,
        fit=inverse_live_exposure.SERVE_SCORER,
        slots=common_e.SLOTS,
        features=inverse_live_issue.FEATURES,
        allow_promotion=False,
    )


def archive():
    return np.load(
        checked(
            source.base.DATA / "tmp/v32_full_slates_20261211/spec2fp_query_cache_1012q.npz",
            choice_observations.ENC,
        ),
        allow_pickle=False,
    )


def project():
    ids, owner, _ = source.offers()
    require(np.array_equal(inverse_live_issue.load()["pooled"].owner, owner), "different retained order")
    with archive() as enc:
        index = {int(mid): j for j, mid in enumerate(enc["mol_ids"])}
        key = np.array([index[int(uid.split(":")[1])] for uid in ids])
    physical = source.raw_inputs().drop("collision_energy_orig")
    lookup = {bag.molecule_id: bag for bag in raw.group_rows_to_bags(physical.to_dicts(), max_peaks=512)}
    approved = [lookup[source.base.opaque(uid)] for uid in ids]
    packed = window.pack_clean_bags_for_spec2fp_v4(approved, p_max=128, s_max=8)
    count = packed["peak_valid"].sum(1)
    require(
        len(np.unique(key)) == len(lookup) == 845
        and np.all(count > 0)
        and all(np.isfinite(v).all() for v in packed.values()),
        "wrong query support",
    )
    return dict(mapped=key, **packed), dict(
        scans=sum(len(b.scans) for b in approved),
        peaks=int(count.sum()),
        saturation=int((count == 128).sum()),
        multi=int((packed["scan_idx"].max(1) > 0).sum()),
    )


def load(pin):
    doc = json.loads(checked(PACK / "receipt.json", pin).read_bytes())
    require(doc["binding"] == binding(), "input or scorer drift")
    with np.load(checked(PACK / "batch.npz", doc["sha256"]), allow_pickle=False) as z:
        inputs = dict(z)
    idx = inputs.pop("mapped")
    with archive() as enc:
        target = enc["z_rank"][idx], enc["z_spec"][idx]
    return inputs, target


def main():
    require(not PACK.exists(), "already packed")
    with usage.Scope() as scope:
        proof = binding()
        inputs, doc = project()
    ROOT.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=ROOT, prefix=".pack-") as tmp:
        stage = Path(tmp)
        path = stage / "batch.npz"
        np.savez(path, **inputs)
        doc.update(binding=proof, sha256=common_e.sha(path), usage=usage.process(), scope=scope.report())
        (stage / "receipt.json").write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
        stage.rename(PACK)
    print(common_e.sha(PACK / "receipt.json"), doc)


if __name__ == "__main__":
    main()
