"""Isolated released runtime vs direct prior projection and canonical production search."""

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from casmi import usage
from casmi.compile_cache import grant
from casmi.eval.transfer import checked
from casmi.structure.graph import graph_cache
from scripts.discovery import series_mobile_pack as pack
from scripts.discovery import series_mobile_provider as provider
from scripts.discovery import series_site as site

io, ROOT = site.io, site.ROOT
SEALED = "32b93a63a51de02dafed3be4747e2627166bade7db91ca64747a1a36593e19b2"
FULL = "6fadb08a7f529025ca5204ee04e705a4e9f9a7a1486791b0e8c2463ce714b1b9"


def check(scope):
    rendered = provider.render()
    doc = json.loads(checked(ROOT / "mobile.json", FULL).read_bytes())
    io.require(
        doc["manifest"] == provider.PIN and doc["runtime"] == io.digest(pack.mobile.__file__), "foreign pack"
    )
    with TemporaryDirectory(dir=ROOT) as tmp:
        script = Path(tmp) / "portable_series.py"
        script.write_text(rendered)
        spec = importlib.util.spec_from_file_location("portable_series", script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        folder = mod.find_index(ROOT / "mobile")
        index = mod.restore(folder, provider.PIN, "search")
        # Synthetic neutral mass probes from the index itself. No production score on held queries.
        probes = 0
        for i in (1000000, 6000000, 11000000):
            m = index["mass"][i] + index["side_mass"][1]
            actual = mod.propose(index, [m, m])
            ref = pack.mobile.propose(index, [m])
            io.require(
                len(actual) == len(ref)
                and len(ref) > 0
                and all(
                    np.array_equal(a[0], b[0]) and a[1:] == b[1:] for a, b in zip(actual, ref, strict=True)
                ),
                "foreign lookup",
            )
            probes += len(actual)
        print("direct parity", probes, flush=True)
        del index
        # Exercise the release's prior decoder with the historical donor universe.
        columns = dict(zip(("core", "parent", "identity", "common"), site.read(), strict=True))
        path = Path(tmp) / "prior"
        pin = pack.write(path, (("prior", columns),))
        del columns
        historical = mod.restore(path, pin, "prior")
        receipt = json.loads(checked(ROOT / "site_scores.json", SEALED).read_bytes())
        io.require(
            receipt["index"] == site.PIN and receipt["program"] == io.digest(site.__file__), "foreign prior"
        )
        x = io.load(ROOT / "site_scores.npz", receipt["payload"])
        _, table, _, _, _ = site.archive.menu.literal(("smiles",))
        names = table["smiles"]
        io.require(io.sha(names.to_numpy().astype("S")) == receipt["stats"]["w1"]["names"], "wrong order")
        take = np.linspace(0, len(names) - 1, 2048, dtype=int)
        names = names.gather(take)
        live = names.is_in(graph_cache().found(names)["smiles"].implode()).to_numpy()
        names = names.gather(np.flatnonzero(live))
        prices = mod.features(historical, names, grant())
        expected = x.w1[take[live]]
        print("prior", len(prices), int((prices != expected).sum()), flush=True)
        io.require(len(prices) >= 128 and np.array_equal(prices, expected), "different prior")
        target = ROOT / "mobile" / "series.py"
        with target.open("x") as f:
            f.write(rendered)
        io.publish(
            ROOT / "module.json",
            scope,
            program=io.digest(__file__),
            renderer=io.digest(provider.__file__),
            script=io.digest(target),
            production=FULL,
            development=SEALED,
            source_index=pack.links.PIN,
            probes=probes,
            drawings=len(prices),
            active=int((prices[:, 0] > 0).sum()),
        )


if __name__ == "__main__":
    with usage.Scope() as scope:
        check(scope)
