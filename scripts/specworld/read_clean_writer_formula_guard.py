"""Read a formula-centered W1 predictor on the signed historical NP500 SwapGuard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from casmi import receipt, usage
from casmi.specworld.data import check_unsealed
from scripts.compset_align.read import _rhos
from scripts.editsearch.c3_evolve import _sealed_directory
from scripts.frag_physics.roster import Inputs
from scripts.specworld.fit_clean_writer_formula import load_predictor
from scripts.specworld.read_union_incumbent import REPORT, _read


def run(data: Path, root: Path, predictor: Path, out: Path) -> dict:
    from scripts.specworld import clean_writer_guard_preflight as preflight
    from scripts.specworld import clean_writer_guard_replay as guard
    from scripts.specworld import clean_writer_guard_right as right

    data, root, predictor, out = map(check_unsealed, (data, root, predictor, out))
    inputs = Inputs()
    for module in (guard, preflight, right):
        inputs.bind(Path(module.__file__))
    with usage.Scope() as scope, _sealed_directory(out) as stage:
        archive = _read(inputs, data / REPORT, preflight.ARCHIVE_SHA)
        ranker = load_predictor(predictor, inputs)
        routes, spectra = guard._inputs(data, root, inputs)
        scores, lanes = {}, {}
        views = preflight._fixed_views(data, inputs, archive["provenance"])
        for arm, (rows, queries) in zip(guard.ARMS, views, strict=True):
            offers = guard._offers(data, root, arm, routes, spectra, queries, inputs)
            scores[arm], lanes[arm] = guard._score_views(ranker, rows, queries, offers)
            scores[arm].write_parquet(stage / f"{arm}-scores.parquet")
        rho = _rhos(scores["right"], scores["perm"], ("score",), queries)[0]["score"]
        perm, med = lanes["perm"]["mrr25"], rho["median_rho"]
        gates = {str(name): {"perm_max": p, "rho_max": r, "passed": med is not None and perm <= p and med <= r}
                 for name, p, r in (("union", .090, .12), ("release", .100, .25))}
        report = {
            "format": "casmi-clean-writer-formula-centered-swapguard-v1",
            "scope": "Historical NP500 fixed K64 parent; independent blind K16 Writer for each acquisition assignment",
            "lanes": lanes, "rho": rho, "gates": gates, "inputs": inputs.digests,
            "source": receipt.file_digest(Path(__file__)), "usage": scope.report(),
            "outputs": {p.name: receipt.file_digest(p) for p in sorted(stage.iterdir())},
        }
        receipt.write(stage / "swapguard.json", report)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    for name in ("root", "predictor", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    result = run(**vars(cli.parse_args()))
    print(json.dumps({name: result[name] for name in ("lanes", "rho", "gates")}), flush=True)
