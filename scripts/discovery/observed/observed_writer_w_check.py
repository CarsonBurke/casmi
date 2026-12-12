"""Reconcile the bounded certification path with the complete signed 40777 control."""

import json

from casmi import usage
from scripts.discovery import analog_parent_audit as audit
from scripts.discovery import analog_parent_parity as parity
from scripts.discovery.observed_bundle import require
from scripts.discovery.observed_writer_w_issue import ROOT

if __name__ == "__main__":
    with usage.Scope() as scope:
        path = audit.ROOT / "sample.json"
        old = json.loads(path.read_bytes())
        doc = parity.run(True)
        for key in ("nomination", "support", "inventory", "n", "roles", "reported", "check"):
            require(old[key] == doc[key], "changed public projection " + key)
        doc.update(original=audit.sha(path), same_bits=old["bits"] == doc["bits"])
    doc.update(scope=scope.report(), process=usage.process(), code=audit.sha(__file__))
    print(doc, flush=True)
    audit.stamp(ROOT / "control.json", doc)
