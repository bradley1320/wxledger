"""The import contract.

Runs in a SUBPROCESS deliberately. sys.modules is process-global and pytest
collects everything into one process, so an in-process "X was never imported"
check only holds until some other test touches X -- it would pass today and rot
silently later. A fresh interpreter makes this identical to the CI gate.
"""

import subprocess
import sys

# The package name is bound here, on its own short line, rather than
# interpolated into each test's source string. Otherwise line length -- and
# therefore whether ruff wraps, and whether E501 fires -- depends on how long
# the generated name happens to be, so no static template could satisfy both
# `ruff check` and `ruff format --check` for every project name.
PKG = "wxledger"


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)


def _assert_ok(code: str):
    r = _run(code)
    assert r.returncode == 0, f"stdout={r.stdout!r} stderr={r.stderr[-2000:]!r}"


def test_package_imports():
    _assert_ok(f"import {PKG}")


def test_cli_parser_builds():
    _assert_ok(f"from {PKG}.cli import build_parser; build_parser().parse_args([])")


def test_core_import_pulls_no_optional_deps():
    """Add heavy names here as extras are added. xclim drags in xarray and
    pandas; stumpy drags in numba. This is what keeps the extras split honest
    rather than aspirational, and it is also what keeps pandas out: polars is
    the frame library here."""
    _assert_ok(
        f"import sys, {PKG}; "
        "heavy={'pandas','xarray','xclim','stumpy','numba','dask'}; "
        "bad=[m for m in sys.modules if m.split('.')[0] in heavy]; "
        "assert not bad, bad"
    )
