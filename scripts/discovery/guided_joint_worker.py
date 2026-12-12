"""Launch key workers with no model imports."""

if __name__ == "__main__":
    import sys

    from casmi import usage
    from scripts.discovery import guided_joint_keys

    with usage.Scope() as scope:
        guided_joint_keys.run(scope, *sys.argv[1:])
