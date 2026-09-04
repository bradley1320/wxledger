"""Command line entry point."""

from __future__ import annotations

import argparse

PROG = "wxledger"


def build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(prog=PROG, description=__doc__)


def main(argv: list[str] | None = None) -> int:
    build_parser().parse_args(argv)
    print(f"{PROG}: nothing to do yet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
