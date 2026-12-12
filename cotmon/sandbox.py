"""Run untrusted code against tests in a separate Python process.

This limits time, not capabilities. Run real experiments in a container
without network access.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

RUNNER = r"""
import json, sys
spec = json.load(open(sys.argv[1]))
ns = {"__name__": "solution"}
try:
    exec(compile(open(sys.argv[2]).read(), "solution.py", "exec"), ns)
    fn = ns[spec["entry_point"]]
except Exception:
    print(json.dumps([False] * len(spec["tests"])))
    sys.exit(0)
results = []
for t in spec["tests"]:
    args = json.loads(json.dumps(t["args"]))  # fresh copy per call
    try:
        results.append(bool(fn(*args) == t["expected"]))
    except Exception:
        results.append(False)
print(json.dumps(results))
"""


def run_tests(
    code: str, entry_point: str, tests: list[dict], timeout: float = 5.0
) -> list[bool]:
    """Return one pass/fail per test. A crash or timeout fails every test."""
    if not tests:
        return []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "runner.py").write_text(RUNNER)
        (tmp_path / "solution.py").write_text(code)
        (tmp_path / "spec.json").write_text(
            json.dumps({"entry_point": entry_point, "tests": tests})
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "runner.py", "spec.json", "solution.py"],
                cwd=tmp_path,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            results = json.loads(proc.stdout.strip().splitlines()[-1])
            if len(results) == len(tests):
                return [bool(r) for r in results]
        except (subprocess.TimeoutExpired, ValueError, IndexError):
            pass
    return [False] * len(tests)
