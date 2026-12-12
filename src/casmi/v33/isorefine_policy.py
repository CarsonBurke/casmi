"""Signed opt-in IsoRefine intervention for masked paired development only."""

from __future__ import annotations

import hashlib
import json
import re

POLICIES = ("batch-v1", "acquisition-v1")


class IsoRefineReplay:
    """Trace ordered decoder inputs before it can mutate the offered candidates.

    The raw acquisitions are pinned by the outer catalogue and test receipts.
    Batch boundaries matter for the historical RNG. Only hashes leave the runner.
    """

    def __init__(self, policy: str):
        if policy not in POLICIES:
            raise ValueError("Unknown IsoRefine sampling policy")
        self.policy = policy
        self.inputs = hashlib.sha256()
        self.outputs = hashlib.sha256()
        self.n = 0

    @staticmethod
    def _update(digest, value):
        digest.update(json.dumps(value, separators=(",", ":"), allow_nan=False).encode() + b"\n")

    def before(self, bags, assembled, additions):
        self._update(self.inputs, [b.molecule_id for b in bags])
        for i, asm in enumerate(assembled):
            if asm is None:
                self._update(self.inputs, None)
                continue
            for rows in (asm["cands"], additions.get(i, ())):
                self._update(self.inputs, [(c["metric_key"], c["smiles"], c.get("route")) for c in rows])

    def decode(self, runner, bags, formulas, seeds, limit: int):
        self._update(
            self.inputs, [(b.molecule_id, f, s) for b, f, s in zip(bags, formulas, seeds, strict=True)]
        )
        kwargs = {} if self.policy == "batch-v1" else {"sampling_policy": self.policy}
        proposals = runner.decode_bags(bags, formulas, seeds, max_proposals=limit, **kwargs)
        for bag, rows in zip(bags, proposals, strict=True):
            self._update(self.outputs, (bag.molecule_id, [(r.metric_key, r.smiles) for r in rows]))
        self.n += len(bags)
        return proposals

    def receipt(self) -> dict:
        if not self.n:
            raise ValueError("No IsoRefine queries in registered replay")
        return dict(
            policy=self.policy,
            queries=self.n,
            inputs_sha256=self.inputs.hexdigest(),
            offers_sha256=self.outputs.hexdigest(),
        )


def check_sampling(requested: str | None, policy: dict, report: dict, n: int) -> None:
    """All three assertions (issue receipt, actual CLI, observed run) must agree."""
    if requested is None:
        if "isorefine_sampling" in policy or "isorefine_sampling" in report:
            raise ValueError("Unexpected IsoRefine sampling evidence")
        return
    audit = report.get("isorefine_sampling")
    if not (
        requested in POLICIES
        and policy.get("isorefine_sampling") == requested
        and isinstance(audit, dict)
        and audit.get("policy") == requested
        and type(audit.get("queries")) is int
        and 0 < audit["queries"] <= n
        and all(
            isinstance(audit.get(k), str) and re.fullmatch("[0-9a-f]{64}", audit[k])
            for k in ("inputs_sha256", "offers_sha256")
        )
    ):
        raise ValueError("Invalid IsoRefine sampling evidence")
