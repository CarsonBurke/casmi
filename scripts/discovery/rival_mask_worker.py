"""Load only the calling process's task. Keep chemistry workers free of model imports."""

if __name__ == "__main__":
    import argparse

    from casmi import usage
    from scripts.discovery import rival_mask_render

    parser = argparse.ArgumentParser()
    parser.add_argument("profile")
    with usage.Scope() as scope:
        rival_mask_render.run(scope, parser.parse_args().profile)
