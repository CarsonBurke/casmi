"""Bind public release manifests to an aggregate acquisition-contact bound.

This module never reads an ownership map, a score vector, a raw scan, a
molecular label, a data split, or a model checkpoint. A possible contact
does not tell whether a given record was retrieved or sampled by the model.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from casmi import usage
from scripts.discovery import panel_allowlist

BASE = Path("data/kaggle")
PARENT = Path("kaggle/v13_v8contract")
TMP = Path("data/tmp")
ROOT = TMP / "discovery_enveda_anchor_20261212"
FRAME = TMP / "discovery_prospective_raw_20261212"
W1 = "casmi-overlay-s2o-nbl-mk-em1-fast-safe-fix"
WRITER = "casmi-writer-c2-slotfill-safe-nr"
LAST = "casmi-v13-v8contract"
PINS = {
    "assets": "185c70f5a69bc9b3ccf0f582c4afba4b6aa03a764fe666f2b98e8c57cdfc86bd",
    W1: "1dcf5959a59102f6b514540a23ebe8d8a376ca3894e312fd1d5a45145b67a11c",
    WRITER: "b4803a4eda181a83097728e717e4674332028ed177872f9a5a0457744562e7c3",
    LAST: "5879d49b978371fa8c07d4ca7fd5084b4ee40d6e56371bed8e15a901bb82cd7f",
}
SOURCES = {
    PARENT / "kernel-metadata.json": "1ea88e7addaa1ffcd757c92b50ab19def463f662cab554a84298e9f9328dc83c",
    PARENT
    / "casmi_arm_v13_v8contract.py": "af5a0c74773828415666f8e3783644f756a18c6d2a521dc63e419f906ac107de",
    ROOT / "receipt.json": "e05e2c9ccbd04a8d6c582f113218f46156e2dbbd1f4003142580f46f5812d030",
    FRAME / "audit.json": "0b7e12e5b36d558a63663fbd50b9a87af4f95de302174c5d330bf9c2ff973152",
    FRAME / "panel/receipt.json": "8e63cdd28de8edad1666bf800fb717a62c3a34cceef095080dbf177b5e6176c2",
    TMP / "discovery_observed_search_20261212/prospective/receipt.json": (
        "3e51283e8f606f6dc8baf60985143c05769a801b1e8ae73aeee6fdc580efa708"
    ),
    TMP / "discovery_raw_references_grade_20261212.json": (
        "f98a54a25d6b6709d4a0c3073e1c71a70dd641602dbbae01d9eec1aa1ea87c16"
    ),
    Path(
        "scripts/discovery/prospective/prospective_custody.py"
    ): "13079f1125a3ca373eeec31880eb08cc0ad6dbae8ac82b37b47648125f6cc510",
    Path(
        "scripts/discovery/panel/panel_allowlist.py"
    ): "1cdc9338ba92d543c932e36dd1c4681a7a293d37a9331a04f9b11f26c4c9b57c",
}


def read(path, pin):
    if path.absolute() != path.resolve() or path.stat().st_size > 2**21:
        raise ValueError("unexpected source")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("unverified input")
    return json.loads(raw) if path.suffix == ".json" else None


def margins(n, a, b):
    """Exact best- and worst-case intersection given only population margins."""
    if not (n > 0 and 0 <= a <= n and 0 <= b <= n):
        raise ValueError("invalid count")
    return [max(a + b - n, 0), min(a, b)]


def census():
    docs = {k: read(k, pin) for k, pin in SOURCES.items()}
    files = {k: read(BASE / k / "casmi-release.json", pin)["files"] for k, pin in PINS.items()}
    kernel = docs[PARENT / "kernel-metadata.json"]
    if not {"marvintmb/" + k for k in (W1, WRITER, LAST, "casmi-assets")} <= set(kernel["dataset_sources"]):
        raise ValueError("different launcher inputs")
    code = {}
    for mount, selected in (
        (WRITER, ("w1.py", "casmi-writer.json")),
        (LAST, ("casmi-v8-release.json", "model_bundle.json", "slot_fill.json")),
        (
            W1,
            (
                "src/casmi/pipeline/submit.py",
                "src/casmi/pipeline/analogs.py",
                "src/casmi/core/eval/library.py",
                "src/casmi/models/inverse/train.py",
                "src/casmi/nn/training.py",
                "casmi-overlay.json",
                "data/analog_reference/complete.json",
            ),
        ),
    ):
        for name in selected:
            pin = files[mount][name]["sha256"]
            docs[BASE / mount / name] = read(BASE / mount / name, pin)
            code[mount + "/" + name] = pin
    overlay = docs[BASE / W1 / "casmi-overlay.json"]
    ref = overlay["entropy_reference"]
    if not (
        ref["assets_sha256"] == PINS["assets"]
        and ref["receipt_sha256"] == code[W1 + "/data/analog_reference/complete.json"]
        and files["assets"]["data/corpus/spectra_store/meta.parquet"]["sha256"]
        == panel_allowlist.METADATA_SHA
        and files["assets"]["data/corpus/structures.parquet"]["sha256"]
        == "487733202f37cf89ad7abd87a7c412099667f231774ea04e5d59abd653775aab"
        and overlay["mode"] == "ranker"
    ):
        raise ValueError("different corpus or serving policy")
    audit = docs[FRAME / "audit.json"]
    read(Path("scripts/discovery/prospective/prospective_audit.py"), audit["producer"])
    raw = FRAME / "panel/receipt.json"
    observed = docs[TMP / "discovery_observed_search_20261212/prospective/receipt.json"]
    result = docs[ROOT / "receipt.json"]
    if not (
        audit["receipt"] == SOURCES[raw]
        and observed["binding"]["raw"] == docs[raw]["sha256"]
        and observed["binding"]["role"] == result["source"] == "prospective"
        and observed["owners"] == result["identity"]
        and result["allow_promotion"] is False
        and audit["allow_promotion"] is False
    ):
        raise ValueError("different outcome or contact axis")
    e = audit["summary"]["enveda-180"]
    owner = e["owners"]
    n, found = owner["total"], owner["in_corpus"]
    joint = result["results"]
    old_clear = joint["no_recorded_contact"]["n"]
    external = docs[TMP / "discovery_raw_references_grade_20261212.json"]["roles"]["alternate"]["enveda-180"][
        "open"
    ]
    if not (
        n == joint["all"]["n"] == external["n"]
        and found == owner["old_usable"]
        and e["scans"]["in_corpus"] == e["scans"]["old_usable"]
        and old_clear == n - owner["v13_any_in_family"]
    ):
        raise ValueError("incompatible population margins")
    return dict(
        schema="casmi.enveda.public.contact.v1",
        allow_training=False,
        allow_promotion=False,
        allow_v13_comparison=False,
        signed_sources={str(k): v for k, v in SOURCES.items()},
        release=PINS,
        code=code,
        encoder=files[W1]["data/models/inverse.pt"]["sha256"],
        issuer=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        owners=n,
        scans=e["scans"]["total"],
        own_scans_in_corpus=e["scans"]["in_corpus"],
        owners_with_own_scans=found,
        remaining_max=n - found,
        historical_v13_identity=owner["v13_with_alias"],
        historical_v13_family=owner["v13_any_in_family"],
        exact_available_in_source_excluded_alternate=external["any_exact"],
        own_and_no_recorded_contact=margins(n, found, old_clear),
        own_and_offered_by_both_readers=margins(n, found, joint["all"]["retained"]),
        own_and_outside_legacy_molecular_exclusion=margins(n, found, n - owner["historical_exclusion"]),
    )


if __name__ == "__main__":
    outcome = census()
    outcome["usage"] = usage.process()
    data = (json.dumps(outcome, indent=2, allow_nan=False) + "\n").encode()
    with (ROOT / "exposure.json").open("xb") as f:
        f.write(data)
    print(len(data), hashlib.sha256(data).hexdigest(), outcome["usage"])
