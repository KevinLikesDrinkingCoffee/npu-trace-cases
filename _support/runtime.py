"""Batch adapter: execute each case's own standalone ref.py implementation."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import types
from .standalone_runtime import (fingerprint, estimated_bytes, save_bundle,
                                 compare_outputs, compare_bundle)

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 2


def discover():
    cases = []
    for path in sorted(ROOT.glob("*/ref.py")):
        tree = ast.parse(path.read_text())
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CASE" for t in node.targets):
                case = ast.literal_eval(node.value)
                if case.get("schema_version") == SCHEMA:
                    cases.append(case)
                break
    return cases



def load_case_module(case):
    path = ROOT / case["name"] / "ref.py"
    name = "_npu_ref_" + hashlib.sha256(str(path).encode()).hexdigest()[:16]
    module = types.ModuleType(name)
    module.__file__ = str(path)
    # Dataclass annotations resolve through sys.modules while the file is loaded.
    sys.modules[name] = module
    try:
        exec(compile(path.read_text(), str(path), "exec"), module.__dict__)
    finally:
        sys.modules.pop(name, None)
    if module.CASE != case:
        raise ValueError(f"case metadata differs from {path}")
    return module


def implementation_fingerprint(case=None):
    if case is not None:
        return hashlib.sha256((ROOT / case["name"] / "ref.py").read_bytes()).hexdigest()
    sha = hashlib.sha256()
    for path in sorted(ROOT.glob("*/ref.py")):
        sha.update(path.parent.name.encode())
        sha.update(path.read_bytes())
    return sha.hexdigest()


def run_case(case, profile="small", seed=None, max_memory_gib=2.0, device="cpu"):
    return load_case_module(case).run_case(case, profile, seed, max_memory_gib, device)
