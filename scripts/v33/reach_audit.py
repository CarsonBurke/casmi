"""Authenticate supervision for nonempty, fully scored training slates.

A missing numeric target alone is ambiguous. It can also represent an
unlabelled serving example. Verify it against the independently judged keys.
Only the training audit handles this metadata.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from casmi.eval.replay import require


class ReachAudit:
    def __init__(
        self,
        manifest: Path,
        shards: list[Path],
        k_total: int,
        *,
        mol_store=None,
        spectra_root: Path | None = None,
        forward_ckpt: Path | None = None,
        max_scans: int = 4,
        fresh_observations: bool = False,
    ):
        raw = manifest.read_bytes()
        table = json.loads(raw)
        self.digest = hashlib.sha256(raw).hexdigest()
        self.shards = table["shards"]
        self.truths = table["truth_keys"]
        self.k_total = k_total
        self.pending = {p.name for p in shards}
        self.seen: set[str] = set()
        self.misses = 0
        self.max_scans = max_scans
        self.mol_store = mol_store
        self.binding = table.get("training_cache")
        self.a1_context = table.get("a1_context")
        self.precursor_physics = table.get("precursor_physics")
        if "precursor_physics" in table:
            from casmi.v33.precursor_policy import check_physics

            require(self.binding and self.precursor_physics, "precursor physics requires the guarded training cache")
            check_physics(self.precursor_physics, disabled=table.get("disable_alt_hyps", False))
        if self.a1_context is not None:
            from casmi.retrieval.a1_context import A1_CONTEXT

            require(self.binding and self.a1_context == A1_CONTEXT, "unsupported training A1 context")
        self.observations = table.get("observations") if fresh_observations else None
        if fresh_observations:
            from casmi.v33 import observations

            require(
                self.binding and table.get("guard_sha256") == observations.GUARD,
                "missing guarded acquisition fit",
            )
            observations.verify_fit(self.observations, selection=table.get("scan_selection"))
            require(
                table.get("disable_alt_hyps", False) is self.observations["disable_alt_hyps"]
                and self.precursor_physics == self.observations.get("precursor_physics"),
                "fresh observation precursor recipe differs from manifest",
            )
            self.producer = observations.digest(self.observations)
            self.support = None
        if "scan_selection" in table or "ordinals_sha256" in table:
            require(self.binding is not None, "selected scans require the guarded training cache")
        if "disable_alt_hyps" in table:
            require(self.binding is not None, "selected precursors require the guarded training cache")
        self._manifest = manifest
        self._table = table
        self.fit = None
        if self.binding is not None:
            from scripts.v33.blind_split import _sha

            self._check_store()
            require(
                spectra_root is not None
                and forward_ckpt is not None
                and _sha(forward_ckpt) == table["forward_sha256"],
                "different training Forward checkpoint",
            )
            spectra = {p.name: _sha(p) for p in spectra_root.glob("*.npy")}
            require(spectra and spectra == table["spectra_sha256"], "different training spectra")
        require(
            table["version"] == 1
            and self.pending == self.shards.keys()
            and len(self.pending) == len(shards)
            and self.pending,
            "incomplete reach manifest",
        )
        require(
            self.truths and all(re.fullmatch("[A-Z]{14}", v) for v in self.truths.values()),
            "invalid canonical training identity",
        )
        self.files = {p: p.stat() for p in shards}
        for p in shards:
            with p.open("rb") as f:
                require(
                    hashlib.file_digest(f, "sha256").hexdigest() == self.shards[p.name],
                    "changed training shard",
                )

    def verify_training_fit(self, init_digest: str | None = None, *, warm_start: bool = False):
        """Apply the experiment-specific quarantine only to shared training exports."""
        if self.binding is not None:
            from scripts.v33.augment_acquisitions import verify_fit

            self.fit = verify_fit(self._manifest, self._table)
            require(not warm_start or init_digest == self.digest, "unverified training initializer lineage")

    def _check_store(self):
        if self.binding is not None:
            from casmi.v33.serve_pipeline import training_cache_binding

            require(
                self.mol_store is not None and training_cache_binding(self.mol_store) == self.binding,
                "different training cache generation or feature recipe",
            )

    def check_file(self, p: Path):
        self._check_store()
        now, then = p.stat(), self.files[p]
        require(
            (now.st_dev, now.st_ino, now.st_size, now.st_mtime_ns)
            == (then.st_dev, then.st_ino, then.st_size, then.st_mtime_ns),
            "training shard changed during fit",
        )

    def observe(self, path: Path, bags: list, metadata: list | None) -> None:
        self.check_file(path)
        require(
            path.name in self.pending and bags and metadata and len(bags) == len(metadata),
            "incomplete reach audit",
        )
        self.pending.remove(path.name)
        for bag, meta in zip(bags, metadata, strict=True):
            require(meta.get("precursor_physics") == self.precursor_physics, "training precursor physics mismatch")
            require(meta.get("a1_context") == self.a1_context, "training A1 context does not match manifest")
            if self.observations is not None:
                from casmi.v33.observations import support

                require(self.fit is not None, "unverified fit eligibility")
                counts = support(bag, self.producer)
                self.support = counts if self.support is None else self.support + counts
            uid = bag.owner_id
            require(uid and uid in self.truths and uid not in self.seen, "unknown or repeated training owner")
            self.seen.add(uid)
            keys = meta["issued_keys"]
            require(
                0 < len(keys) == len(bag.cand_mc_rows) <= self.k_total
                and 0 < len(bag.scan_ids) <= self.max_scans,
                "outside training requires nonempty full slates",
            )
            if self.binding is not None:
                require(
                    bag.cand_mc_rows.min() >= 0 and bag.cand_mc_rows.max() < len(self.mol_store.status),
                    "training molecule rows no longer available",
                )
            if self.fit is not None:
                row = self.fit[uid]
                require(
                    bag.fold_id == 1
                    and bag.scan_ids.tolist() == row["scan_ids"]
                    and len(keys) == row["n_candidates"]
                    and len(meta.get("scan_libraries", ())) == len(bag.scan_ids),
                    "training bag disagrees with the acquisition ledger",
                )
                if "source_ordinals" in row:
                    require(
                        row["scan_libraries"] == meta["scan_libraries"], "changed selected source libraries"
                    )
            require(
                meta["query_id"] == uid and list(meta["cand_ik14"]) == list(bag.cand_ik14),
                "mismatched training identities",
            )
            require(all(re.fullmatch("[A-Z]{14}", k) for k in keys), "unresolved proposal key")
            matches = [i for i, key in enumerate(keys) if key == self.truths[uid]]
            if matches:
                require(bag.target in matches, "candidate truth was marked missing or misaligned")
            else:
                require(bag.target == -1, "unreached truth has a positive target")
                self.misses += 1

    def finish(self) -> dict:
        require(not self.pending and self.seen == self.truths.keys(), "incomplete training roster")
        require(0 < self.misses < len(self.seen), "both reached and missed training examples required")
        result = {"sha256": self.digest, "n_questions": len(self.seen), "n_misses": self.misses}
        if self.observations is not None:
            from casmi.v33.observations import verify_support

            counts = self.support.tolist()
            verify_support(counts, self.observations["disable_alt_hyps"])
            result["observations"] = dict(
                binding=self.observations,
                guard=self._table["guard_sha256"],
                reach_manifest=self.digest,
                nonzero=counts,
            )
        return result
