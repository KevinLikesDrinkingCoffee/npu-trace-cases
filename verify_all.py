#!/usr/bin/env python3
"""Run selected v2 cases; missing goldens and numerical mismatches are failures."""
import argparse
import gc
import json
from pathlib import Path
import sys
from _support.runtime import discover, run_case, compare_bundle, save_bundle


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--filter', default='')
    ap.add_argument('--device', default='cpu', help='cpu (default) or cuda[:index]')
    ap.add_argument('--full', action='store_true')
    ap.add_argument('--export-manifest', type=Path, help='metadata only; does not execute cases')
    ap.add_argument('--save-dir', type=Path)
    ap.add_argument('--compare-dir', type=Path)
    ap.add_argument('--report', type=Path)
    ap.add_argument('--max-memory-gib', type=float, default=2.)
    args = ap.parse_args()
    cases = [c for c in discover() if args.filter in c['name']]
    if not cases:
        ap.error('no cases matched')
    if args.export_manifest:
        args.export_manifest.write_text(json.dumps(cases, indent=2, ensure_ascii=False) + '\n')
        print(f'exported {len(cases)} cases -> {args.export_manifest}')
        return 0
    results = []
    for case in cases:
        row = {'name': case['name']}
        try:
            path = args.compare_dir.resolve() / (case['name'] + '.pt') if args.compare_dir else None
            if path is not None and not path.is_file():
                raise FileNotFoundError(f'required golden missing: {path}')
            bundle = run_case(case, 'default' if args.full else 'small', max_memory_gib=args.max_memory_gib, device=args.device)
            if path:
                row['max_abs_diff'] = compare_bundle(bundle, path, case)
            if args.save_dir:
                save_bundle(bundle, args.save_dir / (case['name'] + '.pt'))
            row.update(status='PASS', device=bundle['device'], seconds=bundle['seconds'], metrics=bundle['metrics'])
            del bundle
        except Exception as exc:
            row.update(status='FAIL', error=f'{type(exc).__name__}: {exc}')
        results.append(row)
        print(f"{row['status']}  {case['name']}" + (f"  {row['error']}" if 'error' in row else ''), flush=True)
        gc.collect()
    passed = sum(r['status'] == 'PASS' for r in results)
    print(f"\n{passed}/{len(results)} passed ({'default' if args.full else 'small'} shapes)")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({'passed': passed, 'total': len(results), 'results': results}, indent=2) + '\n')
    return 0 if passed == len(results) else 1


if __name__ == '__main__':
    sys.exit(main())
