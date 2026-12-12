"""Spawn chemistry workers with lightweight imports only."""

if __name__ == "__main__":
    from casmi import usage
    from scripts.discovery import rival_mask_public

    with usage.Scope() as scope:
        rival_mask_public.issue(scope)
