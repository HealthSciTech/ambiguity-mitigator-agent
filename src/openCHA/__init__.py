"""Public package exports with optional components loaded on demand."""

from importlib import import_module

from openCHA.CustomDebugFormatter import CustomDebugFormatter
from openCHA.utils import get_from_dict_or_env, get_from_env, parse_addresses


__all__ = [
    "openCHA",
    "CustomDebugFormatter",
    "get_from_dict_or_env",
    "get_from_env",
    "parse_addresses",
]


def __getattr__(name):
    if name == "openCHA":
        return import_module("openCHA.openCHA").openCHA
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
