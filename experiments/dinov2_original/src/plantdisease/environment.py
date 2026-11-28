"""Versions of the modules actually imported, independent of stale dist-info."""

from importlib import import_module


def active_versions(
    names: tuple[str, ...] = ("torch", "timm", "numpy"),
) -> dict[str, str]:
    return {name: str(import_module(name).__version__) for name in names}
