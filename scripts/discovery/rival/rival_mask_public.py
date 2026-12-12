"""Issue and cache exact DB keys for every possible generated overlap."""

import json

from casmi import chem, usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from scripts.discovery import rival_mask_collision as collision
from scripts.discovery.refit_model_data import digest, require

ROOT = collision.ROOT
blind = collision.blind
PIN = "35b29547ead986c8a93ced921b6d56fcf92e47ee416700bb6ac12941eca21c24"


def load():
    doc = json.loads(checked(ROOT / "collision.json", PIN).read_bytes())
    require(
        doc["program"] == digest(collision.__file__)
        and doc["draw"] == collision.render.PIN
        and not doc["promotion"],
        "foreign ambiguity",
    )
    return blind.io.load(ROOT / "collision.npz", doc["payload"])


def issue(scope):
    x = load()
    needed = x.known == b""
    table = collision.tables
    names = collision.observed_bundle.read_smiles(
        table.ASSETS / "identity", x.db[needed], table.PINS["identity"]
    )
    counts = {}
    x.known[needed] = chem.MetricKeys().keys(names.tolist(), workers=grant(), chunk=16, counts=counts)
    require((x.known != b"").all(), "missing DB key")
    print(counts, flush=True)
    payload = blind.io.save(ROOT / "public.npz", db=x.db, keys=x.known)
    blind.io.publish(
        ROOT / "public.json", scope, collision=PIN, program=digest(__file__), payload=payload, counts=counts
    )


if __name__ == "__main__":
    with usage.Scope() as scope:
        issue(scope)
