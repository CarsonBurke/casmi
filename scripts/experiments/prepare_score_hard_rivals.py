"""Prepare a CPU-only source-bound training rival view; no inference or fitting."""
import argparse
import json
from pathlib import Path

from casmi.action_evidence.rival_selection import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('packet', 'baseline', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--rivals', type=int, default=8)
    parser.add_argument('--policy', choices=('score-hard', 'original'), default='score-hard')
    parser.add_argument('--existing-budget', action='store_true',
                        help='retain original up-to-cap shortages; only valid at the original rival cap')
    args = parser.parse_args()
    result = prepare(args.packet, args.baseline, args.out, args.rivals, args.policy, not args.existing_budget)
    print(json.dumps(result['stats'], indent=2))


if __name__ == '__main__':
    main()
