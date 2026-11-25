"""Checkpoint identities withdrawn after the Stage 2 formula-padding audit."""

from pathlib import Path

from casmi import receipt

# Every distinct weight file from runs/isoformer/stage2-full. Checking the
# bytes also catches renamed copies and weights staged in serving bundles.
RETRACTED_STAGE2 = frozenset({
    "36ce108fb9a32924543163682c7a593eb512014ac9be71bcfb70f9fa4f7418b1",
    "5cec0e14f8b8ad4db8347b86ec2b26309ba0484cfd8d12e2b9eeb39d52178d47",
    "6577df599b6559745c4133cad978aac7f2c629c6bf84850444c6930e9da3668b",
    "965cef7644af1933e4c2c440a30519579231968b73c2ec6cfa26228f1547364a",
    "f83d6675232d8f4b70e2c7445cf0ef7a333d33f255ca6402c5070e94a58daea0",
})


def checkpoint_digest(path: Path) -> dict:
    """Return the file witness after excluding the withdrawn Stage 2 release."""
    for location in (path, path.resolve()):
        if any(parent.parts[-2:] == ("isoformer", "stage2-full") for parent in location.parents):
            raise ValueError(f"{path}: retracted IsoFormer Stage 2 checkpoint (formula-padding leak)")
    identity = receipt.file_digest(path)
    if identity["sha256"] in RETRACTED_STAGE2:
        raise ValueError(f"{path}: retracted IsoFormer Stage 2 checkpoint (formula-padding leak)")
    return identity
