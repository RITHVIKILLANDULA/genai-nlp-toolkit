"""Tiny stdlib test runner. Discovers test_*.py, runs check_* functions.

No pytest, no dependencies. Each test module exposes functions named check_*
that raise AssertionError on failure. Exit code is non-zero if anything fails.
"""
from __future__ import annotations

import importlib
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)


def main() -> int:
    modules = sorted(f[:-3] for f in os.listdir(HERE)
                     if f.startswith("test_") and f.endswith(".py"))
    passed = 0
    failed = 0
    for modname in modules:
        mod = importlib.import_module(modname)
        checks = sorted(n for n in dir(mod) if n.startswith("check_"))
        for name in checks:
            fn = getattr(mod, name)
            try:
                fn()
                passed += 1
                print(f"  pass  {modname}.{name}")
            except Exception:
                failed += 1
                print(f"  FAIL  {modname}.{name}")
                traceback.print_exc()
    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
