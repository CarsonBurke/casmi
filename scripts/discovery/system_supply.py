"""Compare signed deployment and menu aggregates. No masks, owner rows or grades."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path("data/tmp/discovery_system_supply_20261211")
PINS = {
    "parent": ("parent_rank", "issued/issue.json", "5c5fb4324aab4100d36f495f120f22de1a37e2a39a0736c095482163421fe8df"),
    "site": ("attachment_apply", "issued/issue.json", "e500d0bdce24f26b3590cf572976a2a6431a74d69d85efb63484b8e7fee2c677"),
    "mixed": ("cross_source", "mixed/issued/issue.json", "434528a90c19988514d5cd74ffbd823b43f5af309b5ffbd9109be225d47b41c6"),
    "fit": ("assembly_rank", "fit.json", "d20e61f86c286187054d47ad1a2717da4a5c50c7f4180c5db0f8b1ff55ce901e"),
    "issue": ("assembly_rank", "issued/issue.json", "69120dfccadd10a285e09c08fb37ae03c535bbb547afdf23f5df05e3ffd8153d"),
    "system_donors": ("system_donors", "release.json", "63d2ead3ec12c34a8ccab1a0f992de1dfd257d17b689feb4d0439a460d1ffe77"),
    "system_measured": ("system_measured", "release.json", "cf60fa59c2ca578ddce4bcf4f31038a4d436fc0991d2c0b029f9160f1e46f5bd"),
    "system_pure": ("system_pure", "release.json", "9d1230ee529c6b486378c8125619207e3f4869829004b9ea19fe9e7a7fd73856"),
    "system_mixed": ("system_mixed", "release.json", "55b869fe421ab55d8a84b9e5960945a224fc4bc12ab32ff51ec48916cec77703"),
    "system_fit": ("system_assembly", "fit.json", "97abafa2c4f6d92555ffa37b9c3b5a9f33afe86d6178e7a1eebf2d08fdc51c6c"),
    "system_issue": ("system_assembly", "scores.json", "75028e07719613e1c9baeea9443eb10b45df7ddd32978143662b89960d8554a5"),
    "system_top": ("system_assembly", "release.json", "68b5762e02c85503edff835e8d1e3839ea097fdc81300be49907f4ea7c65b5d9"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def published():
    result = {}
    for name, (experiment, filename, sha) in PINS.items():
        path = ROOT.parent / f"discovery_{experiment}_20261211" / filename
        require(path.suffix == ".json", "aggregate metadata only")
        data = path.read_bytes()
        require(hashlib.sha256(data).hexdigest() == sha, f"changed {name} summary")
        result[name] = json.loads(data)
    return result
