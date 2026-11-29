#!/usr/bin/env python3
"""Build readable, self-contained ref.py files from the reviewed source templates.

Each file contains its operator and the transitive closure of required helpers.
There is no repository import, encoded source, or runtime source generation.
Rebuilding replaces local edits: use --check to inspect without overwriting.
"""
import argparse
import ast
import json
from pathlib import Path
import pprint
import re

ROOT = Path(__file__).resolve().parents[1]
HEADER = '''#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0 (vLLM excerpts identified below)
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project (upstream excerpts)
"""Standalone {name}.

Run: python ref.py --small [--device cuda] [--save golden.pt]
The operator body is below; its required math/quantization helpers and CLI follow.
Copy this file anywhere: only PyTorch/NumPy and the Python standard library are needed.
Upstream source URLs accompany the retained reference function bodies.
Local edits take effect in both this CLI and verify_all.py; rebuilding with
tools/inline_refs.py or tools/build_catalog.py replaces those edits.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace
import torch
import torch.nn.functional as F

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
SCHEMA = 2

'''


def registry():
    records = {}
    for filename in ('vendor.py', 'lowp.py', 'operators.py'):
        source = (ROOT / '_support' / filename).read_text()
        lines = source.splitlines()
        for node in ast.parse(source).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                name = node.name
            elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name == 'OPERATORS':
                    continue
            else:
                continue
            first = min([node.lineno] + [d.lineno for d in getattr(node, 'decorator_list', [])])
            code = '\n'.join(lines[first - 1:node.end_lineno]) + '\n'
            # Namespace removal only: helper implementations remain literal source.
            code = re.sub(r'\bV\.([A-Za-z_]\w*)', r'\1', code)
            records[name] = (filename, code)
    return records


def render(case):
    records = registry()
    needed = set()

    def include(name):
        if name in needed:
            return
        needed.add(name)
        node = ast.parse(records[name][1])
        for ref in ast.walk(node):
            if isinstance(ref, ast.Name) and isinstance(ref.ctx, ast.Load) and ref.id in records:
                include(ref.id)

    include(case['operator'])
    sources = json.loads((ROOT / 'upstream/SOURCES.json').read_text())['functions']
    out = [HEADER.format(name=case['name']), '# ---- Case metadata ----\n',
           'CASE = ' + pprint.pformat(case, width=110, sort_dicts=False) + '\n\n',
           '# ---- Operator body: edit this implementation for this case ----\n',
           records[case['operator']][1],
           '\n\ndef execute(case, shape):\n',
           f'    return {case["operator"]}(case, shape)\n\n',
           '# ---- Required math and quantization helpers ----\n']
    # Constants/classes must be defined before runtime; functions resolve later.
    for name, (filename, code) in records.items():
        if name not in needed or name == case['operator']:
            continue
        if filename == 'vendor.py' and name in sources:
            out += ['\n# Upstream: ' + sources[name]['url'] + '\n']
        else:
            out += [f'\n# Local source template: _support/{filename}:{name}\n']
        out.append(code)
    runtime = (ROOT / '_support/standalone_runtime.py').read_text()
    out += ['\n# ---- Standalone execution / golden comparison ----\n',
            runtime[runtime.index('def fingerprint('):],
            "\n\nif __name__ == '__main__':\n    main(CASE)\n"]
    result = '\n'.join(out)
    compile(result, case['name'] + '/ref.py', 'exec')
    return result


def materialize(cases=None, check=False):
    cases = cases if cases is not None else json.loads((ROOT / 'manifest.json').read_text())
    changed = []
    for case in cases:
        path = ROOT / case['name'] / 'ref.py'
        code = render(case)
        if not path.exists() or path.read_text() != code:
            changed.append(case['name'])
            if not check:
                path.parent.mkdir(exist_ok=True)
                path.write_text(code)
    if check and changed:
        raise SystemExit('Files differ from templates (local edits preserved): ' + ', '.join(changed))
    print(f'{len(cases)} standalone references; {len(changed)} updated' if not check else f'{len(cases)} references match templates')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    materialize(check=parser.parse_args().check)
