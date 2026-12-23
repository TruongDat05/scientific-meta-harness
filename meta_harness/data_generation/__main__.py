"""Run the SySClaim data-generation pipeline as a module."""

from .sysclaim_pipeline import main


if __name__ == "__main__":
    raise SystemExit(main())
