"""Allow `python -m meta_harness` to invoke the operator CLI."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
