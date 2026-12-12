"""Reviewed source revisions for the 2026-12-11 instrument correction.

Only validation of source files from the original transfer receipts uses this
table. Input arrays, result receipts and external dependencies retain their own
exact SHA checks. A subsequent edit requires a new explicit compatibility review.
"""

from pathlib import Path

from casmi.eval.transfer import checked

ROOT = Path(__file__).resolve().parent.parent
REVISIONS = {
    # Physical now takes a measured domain by default, plus legacy_zero_domain.
    (
        ROOT / "ion_transfer_ancestry.py",
        "54187659223247d60493e7ca8bc9c1aa316b492bf1d082f4f50dedde73159d8d",
    ): "1f437265392af57223cfeda582093fc6781b724a618e2c409602b53e5b7ab2fc",
    # The signed local-query scorer changed only its check of the ancestry source.
    (
        ROOT / "ion_transfer_score.py",
        "17dd921cf60bfcfd68c3990efc427f8d45df7a865da9de2b9d338b40c69982c6",
    ): "6266a6d97cb7ce9e24303700f71c05cfe9074bc3c023c321713e596d86d75980",
}


def checked_source(path: Path, receipt_sha: str) -> Path:
    """Check the exact current revision associated with this specific historical source."""
    return checked(path, REVISIONS.get((path.resolve(), receipt_sha), receipt_sha))
