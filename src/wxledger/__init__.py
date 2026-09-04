"""Nationwide weather event log and anomaly scanner.

Ingests NOAA station history and storm reports, finds what's unusual.

Import contract, enforced by tests/test_import_surface.py: importing this
package must not pull any optional dependency. Heavy deps are declared in
[project.optional-dependencies] and imported inside the function that uses them.
"""

__all__ = []
