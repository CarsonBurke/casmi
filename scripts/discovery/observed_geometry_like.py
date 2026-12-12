"""Qualify the same-role propensity reader selected after the initial cooperative replay."""

from casmi import usage
from scripts.discovery import observed_geometry_combined as combined
from scripts.discovery import observed_geometry_replay as replay

CHOICE = {"combined": ("cooperative_cleavage", "like", combined.FIT, combined.LOCK)}


if __name__ == "__main__":
    with usage.Scope() as scope:
        replay.run(scope, plan=CHOICE, out="like.json")
