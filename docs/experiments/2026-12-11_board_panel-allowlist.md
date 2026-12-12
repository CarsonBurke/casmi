---
date: 2026-12-11
line: board
arm: panel-allowlist
status: completed
result: "Exact 37422 primary lock reproduced. Published 530,024 TRAIN scans for 88,940 owners in 4,241,007 bytes with receipt. All pairs checked after writing, 36 synthetic tests passed."
topics: eval-protocol, dev-panels, shortcut-leakage
code: scripts/discovery/panel_allowlist_export.py
scratch: data/tmp/panel_allowlist_20261211/
---

## 2026-12-11: panel-allowlist (board)

### 2026-12-11 · Before projection

Records search for panel-feasibility, prospective-refit and training allowlists found [37415 and 37422](2026-12-11_board_panel-feasibility.md) and the [refit design](../reports/prospective-refit-2026-12-11.md). The all-acquisition role assignment depends on the signed [training projection](2026-12-11_board_panel-capacity.md), natural membership and family closure. Predict exact reproduction of the primary roles, including every scan, using only these inputs. Check the SHA-256 of the registered 37422 aggregate and derive its role, stratum, roster, protocol and lineage commitments. Rebuild those projections with the existing operators. Historical support and alternative plans do not enter the primary draw. Preserve the complete plan lock. Never export held identities, strata, chemistry, exposure metadata or assignments.

Expect 88,940 allowed owners and 530,024 scans. Export a fixed-width little-endian unsigned pair of scan and physical owner in ascending scan order, 4,240,192 bytes plus a bounded JSON receipt. Pin exact bytes independently of the adjacent receipt, check stage and final files after publication and test substitutions, out-of-projection recordings, aliases, relatives, duplicate scans and wrong roles. A trusted consumer must present each actual scan and owner in this same namespace. All other observations remain excluded. No retrieval, training, labels from outside the registered eligible TRAIN projection, protected inputs, scores, grades, model execution or selection.

Minimum one verification of the signed aggregate and small receipt metadata ~.03 CPU-s / .025 GiB. Forecast .05–1 CPU-s, .12 GiB, cpujob 1 CPU 1G 14s. Minimum one pass through signed TRAIN inputs plus projection of 620,832 scans and disjoint closure, ~.9 CPU-s / .4 GiB. Forecast per candidate digest and confirmed export 1.5–5 CPU-s (.0014 CPU-h), .55–1.25 GiB RSS incl. mappings. cpujob 2 CPUs 3G 28s. Verification requires one load of 4.04 MiB plus imports, ~.08 CPU-s and .04 GiB minimum, forecast .1–1 CPU-s / .12 GiB, cpujob 1 CPU 1G 14s. Synthetic fixtures minimum imports .5 CPU-s/.2 GiB, forecast 1–5 CPU-s / .8 GiB, cpujob 1 CPU 2G 24s. Zero GPU. The experiment's receipt and training allowlist are the only retained scratch.

### 2026-12-11 · Frozen projection and approved train bytes

37600 and 37602 read only the registered aggregate via `mlq logs 37422`, plus the pinned 36878 census metadata in 37602. .043/.044 CPU-s and .019 GiB RSS. Before extraction, require `panel_feasibility.signature(manifest)` equal to the registered lock `c4e4461e2967f5fac5afda3fe67c7ca5ccffc7c67949d226a3b807f51c4c433b`. The canonical signature of its complete lineage is `80a99b078c893c001b5621973eda9b7c8f395c67e718ed463c9efad001466482`. Keep `schema, protocol, lineage, roster` and add `primary` equal to the `members, absent, held, fit, quarantine, stratum_sha256` fields of `refit_only[protocol["primary"]]`. That object's signature is `446681bd37053bbfec5222cd57537e03a953e613b8706a189e1c26e7db99afa9`. It binds all scans in all four roles and the full source and code fingerprints, including ancestry inputs whose historical evidence does not enter this draw.

37607 rebuilt that projection with the [private exporter](../../scripts/discovery/panel_allowlist_export.py) in 1.877 CPU-s, .657 GiB RSS and .485 GiB anonymous. In-memory training byte digest `2f308faabe0d2b7953f7b30b4463f1a4023274d76c2e3963006e40c16f2681c5` at 4,240,192 bytes is the only authorized physical pairing. Pin it before publishing. The [consumer](../../scripts/discovery/panel_allowlist.py) reads only the two training package files and requires independently observed source digests to verify batches.

### 2026-12-11 · Positive training release

[Fixtures](../../tests/test_discovery_panel_allowlist.py) 37609 correctly rejected a shared secondary scan. One test expected the earlier representative-level error. 37610 passed all 36 after correcting the expected all-acquisition error, .96 CPU-s and .289 GiB RSS. 37611 reconstructed, staged, verified and published the package in 1.834 CPU-s, .686 GiB RSS, .503 GiB anonymous. Private rebuild checks the projection before serializing and refuses conflicts on replay. Fresh process 37612 verified and submitted all 530,024 allowed pairs to the batch validator in .086 CPU-s, .045 GiB RSS. This last check tested package consistency only. Zero GPU.

| File in `data/tmp/panel_allowlist_20261211/` | Bytes | SHA-256 |
| --- | ---: | --- |
| `scan_owner.u32le` | 4,240,192 | `2f308faabe0d2b7953f7b30b4463f1a4023274d76c2e3963006e40c16f2681c5` |
| `receipt.json` | 815 | `58a7613f5fc26f10207495b3f37bbbb2581ec6c922a19b199a4ed9e7204552a7` |

```sh
scripts/host/cpujob --mem 3G --threads 2 --time-limit 28s --name board-allow-export -- env CUDA_VISIBLE_DEVICES= .venv/bin/python -m scripts.discovery.panel_allowlist_export
scripts/host/cpujob --mem 1G --threads 1 --time-limit 14s --name board-allow-read -- env CUDA_VISIBLE_DEVICES= .venv/bin/python -m scripts.discovery.panel_allowlist
```

### Consumer contract

Use the public reader only. Obtain independently verified SHA-256 fingerprints of the consuming physical source snapshots for `data/corpus/spectra_store/meta.parquet` and `data/library_open_v2/structures.parquet`. Reuse the producer's authenticated snapshot digests. Copying expected values from the package cannot establish the identity of the source a producer actually opened.

```python
from scripts.discovery.panel_allowlist import Allowlist

train = Allowlist()
# train.pairs is the complete immutable [scan, mol_id] projection.
train.require_pairs(
    physical_scans,
    physical_owner_ids,
    metadata_sha256=observed_metadata_sha256,
    structures_sha256=observed_structures_sha256,
)
```

Use zero-based physical scan indices and their observed physical mol_id values as parallel one-dimensional NumPy integer arrays. Validate at each input boundary before renumbering or transformations. Start joins from the positive pairs and check the resulting physical pairs. A partial batch and repeated sampling of valid pairs are allowed. An absent scan, reassigned owner, unregistered namespace, malformed vector or altered package rejects the entire operation. No owner-only expansion. Training and reference ancestors including data preparation, selection, teachers, synthetic donors, calibration and priors must independently establish lineage to allowed pairs. The role lock incorporates registered family and acquisition-copy closure. It cannot prove downstream identity transformations, unobserved aliases, peak contents, parser behavior, family-disjoint inner folds or learned ancestry. The package confers no evaluation or promotion permission.
