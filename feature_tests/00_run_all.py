"""Run every numbered feature_tests script in order.

Subprocesses each ``NN_*.py`` script in this directory in turn and
prints a per-script pass/fail summary. Exits non-zero if any script
fails.

Run:  python feature_tests/00_run_all.py
"""
from __future__ import annotations

import pathlib
import subprocess
import sys
import time


def main() -> int:
    here = pathlib.Path(__file__).resolve().parent
    scripts = sorted(
        p for p in here.glob("[0-9][0-9]_*.py")
        if p.name != pathlib.Path(__file__).name
    )
    if not scripts:
        print("no numbered feature_tests scripts found")
        return 1

    print(f"Running {len(scripts)} feature-test script(s)...\n")

    results: list[tuple[str, bool, float]] = []
    for script in scripts:
        t0 = time.time()
        # Each script writes its own banner; here we just dispatch.
        proc = subprocess.run(
            [sys.executable, str(script)],
            cwd=here.parent,
        )
        dt = time.time() - t0
        ok = proc.returncode == 0
        results.append((script.name, ok, dt))

    # Final summary.
    print("\n" + "=" * 78)
    print(" Feature-test run summary")
    print("=" * 78)
    passed = sum(1 for _, ok, _ in results if ok)
    for name, ok, dt in results:
        status = "PASS" if ok else "FAIL"
        print(f"  {status:<6} {name:<50} {dt:6.2f}s")
    print(f"\n {passed}/{len(results)} scripts passed.")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
