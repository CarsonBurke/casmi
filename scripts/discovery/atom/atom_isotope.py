"""FIT detector with directed exchange of H across a severed bond."""

from casmi.inverse import poly_hydrogen, poly_transfer
from scripts.discovery import atom_poly as poly
from scripts.discovery.refit_model_data import digest, require

base, emitter, poly_tree, poly_cuda = poly.base, poly.emitter, poly.poly_tree, poly.poly_cuda
NAME = "isotope"
MODULES = (poly, poly_hydrogen, poly_transfer, *poly.MODULES)
EPOCHS, CHECKS = poly.EPOCHS, poly.CHECKS


def model():
    return poly_hydrogen.Emitter(poly.chemistry.carriers())


class Fit(poly.Fit):
    network = staticmethod(model)

    def load(self):
        super().load()
        self.axis["transfer"] = digest(poly_transfer.SOURCE)


def make(pin):
    require(pin is None, "fresh")
    return Fit()


if __name__ == "__main__":
    import json
    from time import perf_counter

    import torch

    from casmi import usage

    base.refit_model.configure()
    torch.manual_seed(37883)
    with usage.Scope() as scope:
        start = perf_counter()
        fit = make(None)
        r = fit.epoch(32)
        r["val"] = fit.validate(96)
    print(
        json.dumps(
            dict(
                result=r,
                axis=fit.axis,
                elapsed=perf_counter() - start,
                scope=scope.report(),
                process=usage.process(),
                reserved=torch.cuda.max_memory_reserved() / 2**30,
            )
        )
    )
