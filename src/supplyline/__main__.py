"""Allow ``python -m supplyline``."""

from supplyline.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
