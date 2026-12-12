"""Check the reviewed empty-bucket edge on a frozen reader, without a CUDA launch."""

import runpy
from pathlib import Path

import numpy as np

profile = runpy.run_path(str(Path(__file__).with_name("v13_portable_ion_profile.py")))
verify = profile["verify"]


def check(weights):
    import torch
    from ion import geometry, runtime

    raw, query, live, *_ = verify["inputs"]()
    head = runtime.prefix(live, live["score"].to_numpy())
    keep, m = runtime.measurements(raw, query, head.qids[:1])
    np.testing.assert_array_equal(keep, [0])
    net = runtime.restore(weights, "cpu")
    names = ["CC.CC"] + head.smiles[:14]
    for n in (1, 15):
        positions = (np.arange(15) % n).reshape(1, 15)
        table = geometry.build(names, positions, device="cpu")
        lengths = table.lengths(torch.as_tensor(positions.ravel()))
        assert lengths.count_nonzero() == n - 1
        result = runtime.predict(net, table, m, positions, head.anchor[:1], dtype=torch.bfloat16)
        np.testing.assert_array_equal(result, np.zeros((2, 1, 15)))


if __name__ == "__main__":
    usage = verify["initialize"]()
    with usage.Scope() as scope:
        weights = profile["install"]("candidate", profile["PIN"])
        check(weights)
    print(scope.report(), usage.process())
