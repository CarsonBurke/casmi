"""Print dc2 report cells compactly: per roster and order, each arm's RR and paired deltas by stratum."""
import json
import sys
from pathlib import Path

r = json.loads(Path(sys.argv[1]).read_text())
for roster, cells in r["rosters"].items():
    for first, rows in cells.items():
        if first.split(":")[0] != sys.argv[2]:
            continue
        print(f"== {roster} {first}")
        for c in rows:
            comps = "  ".join(f"vs {x['incumbent']}: {x['delta']:+.4f} [{x['ci95'][0]:+.4f},{x['ci95'][1]:+.4f}]" for x in c["comparisons"])
            print(f"  {str(c['stratum']):10s} n={c['queries']:5d} rr={c['rr']:.4f}  {comps}")
