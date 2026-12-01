"""Actionable errors at command boundaries."""


class DataError(Exception):
    """Invalid input or unsafe preparation request requiring user action."""
