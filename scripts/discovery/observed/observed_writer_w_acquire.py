"""Convert signed W reconstructions into compact owner-local acquisition menus."""

from __future__ import annotations

import argparse
from time import perf_counter

import numpy as np
import torch

from casmi import usage
from scripts.discovery import analog_parent as writer
from scripts.discovery import analog_parent_audit as audit
from scripts.discovery import observed_writer_query as queries
from scripts.discovery import observed_writer_release, observed_writer_w
from scripts.discovery import observed_writer_w_issue as issue
from scripts.discovery.observed_bundle import require


def project(data, values, counts):
    """Each role receives only its own selected certificates and scores."""
    start = 0
    for count in counts:
        end = start + count
        ptr = data["ptr"][start : end + 1]
        sl = slice(ptr[0], ptr[-1])
        selected = {k: data[k][sl] for k in ("slots", "precursor", "log_mass", "gain")}
        common = {k: data[k] for k in ("raw", "off", "digest", "formula")}
        result = writer.acquire(dict(ptr=ptr-ptr[0], **common, **selected), values[sl])
        x = observed_writer_w.menu(result)
        require(np.array_equal(writer.graphs.formulas(x.raw, x.off), result["formula"]), "changed selected formula")
        yield x
        start = end
    require(start + 1 == len(data["ptr"]), "unused W rows")


def acquire(root, roles, pin):
    source = issue.prior(root / "geometry.json", pin)
    require(tuple(source["roles"]) == roles, "different acquisition authority")
    data = issue.load(root / "data.npz", source["data"])
    path = root / "bits.u8"
    require(audit.sha(path) == source["bits"], "changed W bits")
    bits = np.memmap(path, dtype=np.uint8, mode="r").reshape(-1, 1152)
    require(len(bits) == len(data["digest"]), "different W feature axis")
    owner = np.repeat(np.arange(sum(source["counts"]), dtype=np.int32), np.diff(data["ptr"]))
    with queries.reader(roles) as reader:
        require(source["owners"] == [reader.proof["reports"][r]["owners"] for r in roles], "different query order")
        start = perf_counter()
        values = reader(bits, owner, data["slots"])
        elapsed = perf_counter()-start
    reports = {}
    for role, x in zip(roles, project(data, values, source["counts"]), strict=True):
        fields = vars(x).copy()
        fields.pop("receipt")
        digest = issue.save(root / (role + ".npz"), **fields)
        reports[role] = dict(
            physical=len(x.digest), active=int((x.index > 0).sum()), supported=int((x.gain > 0).sum()),
            queries=len(x.index), sha256=digest,
        )
    return dict(
        owners=source["owners"], reports=reports, price_s=elapsed,
        reserved=torch.cuda.max_memory_reserved() / 2**30, wrapper=audit.sha(observed_writer_w.__file__),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("authority", choices=issue.ROLES)
    parser.add_argument("--pin", required=True)
    args = parser.parse_args()
    roles = issue.ROLES[args.authority]
    root = issue.ROOT / args.authority
    with usage.Scope() as scope:
        doc = acquire(root, roles, args.pin)
    doc.update(
        binding=observed_writer_release.PINS[roles], roles=roles, upstream=args.pin, code=audit.sha(__file__),
        usage=usage.process(), scope=scope.report(),
    )
    print(doc, flush=True)
    audit.stamp(root / "acquire.json", doc)


if __name__ == "__main__":
    main()
