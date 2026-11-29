"""Executable contract: files are independent, editable, and source-attributed."""
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from _support import runtime


class StandaloneContracts(unittest.TestCase):
    def test_every_file_runs_in_isolation(self):
        """No shared directory, PYTHONPATH, or package installation from this repo."""
        cases = runtime.discover()
        with tempfile.TemporaryDirectory() as tmp:
            def run(case):
                directory = Path(tmp) / case['name']
                directory.mkdir()
                script = directory / 'ref.py'
                script.write_bytes((ROOT / case['name'] / 'ref.py').read_bytes())
                env = os.environ.copy()
                env['PYTHONDONTWRITEBYTECODE'] = '1'
                result = subprocess.run([sys.executable, '-I', str(script), '--small'],
                    cwd=directory, env=env, capture_output=True, text=True, timeout=120)
                return case['name'], result
            with ThreadPoolExecutor(max_workers=4) as executor:
                for name, result in executor.map(run, cases):
                    with self.subTest(case=name):
                        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                        self.assertTrue(result.stdout.rstrip().endswith('OK'))

    def test_local_edit_changes_batch_execution_and_fingerprint(self):
        case = next(c for c in runtime.discover() if c['name'] == 'quant-nvfp4-roundtrip-boundaries')
        source = (ROOT / case['name'] / 'ref.py').read_text()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / case['name'] / 'ref.py'
            path.parent.mkdir()
            path.write_text(source)
            with patch.object(runtime, 'ROOT', Path(tmp)):
                before = runtime.run_case(case)
                # Real local operator edit, with the metadata and imports unchanged.
                path.write_text(source.replace('deq = qt.dequantize()', 'deq = qt.dequantize() + 1'))
                after = runtime.run_case(case)
            self.assertNotEqual(before['implementation_fingerprint'], after['implementation_fingerprint'])
            torch.testing.assert_close(after['outputs']['dequantized'], before['outputs']['dequantized'] + 1, atol=0, rtol=0)

    def test_local_bodies_have_no_repository_imports_and_preserve_upstream(self):
        sources = json.loads((ROOT / 'upstream/SOURCES.json').read_text())['functions']
        for case in runtime.discover():
            path = ROOT / case['name'] / 'ref.py'
            source = path.read_text()
            tree = ast.parse(source)
            functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
            self.assertIn(case['operator'], functions)
            self.assertIn('run_case', functions)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    self.assertEqual(node.level, 0)
                    self.assertFalse((node.module or '').startswith(('_support', 'tools')))
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    self.assertNotIn(node.func.id, ('exec', 'eval', '__import__'))
            for name, node in functions.items():
                if name in sources:
                    excerpt = '\n'.join(source.splitlines()[node.lineno - 1:node.end_lineno]) + '\n'
                    self.assertEqual(hashlib.sha256(excerpt.encode()).hexdigest(),
                                     sources[name]['executable_excerpt_sha256'], (case['name'], name))


if __name__ == '__main__':
    unittest.main(verbosity=2)
