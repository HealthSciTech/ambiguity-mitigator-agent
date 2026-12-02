"""Task exports.

Only the dependency-light base types are imported eagerly. Optional tasks are
loaded when requested so ambiguity experiments do not require browser,
translation, search, or UI packages.
"""

from importlib import import_module

from openCHA.tasks.task import BaseTask
from openCHA.tasks.task_types import TaskType


__all__ = [
    "BaseTask",
    "AskUser",
    "ExtractText",
    "GoogleSearch",
    "GoogleTranslate",
    "initialize_task",
    "RunPythonCode",
    "SerpAPI",
    "TaskType",
    "TestFile",
    "TASK_TO_CLASS",
]

_LAZY_EXPORTS = {
    "AskUser": ("openCHA.tasks.ask_user", "AskUser"),
    "ExtractText": ("openCHA.tasks.extract_text", "ExtractText"),
    "GoogleSearch": ("openCHA.tasks.google_search", "GoogleSearch"),
    "GoogleTranslate": (
        "openCHA.tasks.google_translator",
        "GoogleTranslate",
    ),
    "initialize_task": (
        "openCHA.tasks.initialize_task",
        "initialize_task",
    ),
    "RunPythonCode": ("openCHA.tasks.run_python_code", "RunPythonCode"),
    "SerpAPI": ("openCHA.tasks.serpapi", "SerpAPI"),
    "TestFile": ("openCHA.tasks.test_file", "TestFile"),
    "TASK_TO_CLASS": ("openCHA.tasks.types", "TASK_TO_CLASS"),
}


def __getattr__(name):
    try:
        module_name, attribute = _LAZY_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from exc
    return getattr(import_module(module_name), attribute)
