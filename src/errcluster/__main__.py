"""Allow running via `python -m errcluster`."""

from errcluster.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
