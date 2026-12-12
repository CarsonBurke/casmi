"""Issue and verify the opaque prospective development projection, without custody data."""

from casmi import usage
from scripts.discovery import observed_search as search
from scripts.discovery import prospective

PANEL = "8e63cdd28de8edad1666bf800fb717a62c3a34cceef095080dbf177b5e6176c2"
RAW = "62429b192a344e4af566445c87e953dbcdc84b0430ee507580f87c599d6f5a7a"


def main():
    with usage.Scope() as scope:
        query = prospective.load(PANEL)
        search.publish("prospective", query, RAW, scope)
        pin = search.data.digest(search.ROOT / "prospective" / "receipt.json")
        panel = search.load("prospective", pin)
        print(
            dict(
                pin=pin,
                total=len(panel),
                no_supported_scan=int((panel.observed == 0).sum()),
                some_unsupported_scan=int((panel.unsupported > 0).sum()),
                no_visible_formula=int(panel.routes.unknown.sum()),
                usage=usage.process(),
                scope=scope.report(),
            )
        )


if __name__ == "__main__":
    main()
