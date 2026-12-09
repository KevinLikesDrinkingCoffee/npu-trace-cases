"""Reference-only example of the backend API. Replace run() with your NPU call.

This adapter exercises dispatch and comparisons; it does not execute an NPU.
"""
import importlib.util
from pathlib import Path

_modules = {}


def execute(op_name, **inputs):
    if op_name not in _modules:
        path = Path(__file__).resolve().parent / "ops" / op_name / "ref.py"
        spec = importlib.util.spec_from_file_location("backend_" + op_name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _modules[op_name] = module
    return _modules[op_name].run(**inputs)
