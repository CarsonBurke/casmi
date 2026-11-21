"""Check that packed inverse parts are complete before a GPU read: every block bench's reader will load exists with
the size and mtime its manifest records, and the identity files match their digests (the 11-21 failure was a pack
whose blocks had been retired). usage: check_packs.py PACK [PACK ...]"""

import json
import sys
from pathlib import Path

from casmi import receipt

for pack in map(Path, sys.argv[1:]):
    saved = json.loads((pack / "manifest.json").read_text())
    for name in ("candidates.parquet", "ann.npy", "spec-ids.npy"):
        assert receipt.file_digest(pack / name) == saved["outputs"][name], (pack, name)
    for i, meta in enumerate(saved["blocks"]):
        stat = (pack / "blocks" / f"{i:06d}.pt").stat()
        assert (stat.st_size, stat.st_mtime_ns) == (meta["bytes"], meta["mtime_ns"]), (pack, i)
    print(pack.name, "blocks", len(saved["blocks"]), "pairs", saved["part"]["pairs"], "ok", flush=True)
