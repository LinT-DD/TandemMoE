"""Run the repository's function-style regression tests without pytest."""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path
import sys
import tempfile


TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(TESTS_DIR))


def main() -> int:
    failures = []
    executed = 0
    for path in sorted(TESTS_DIR.glob("test_*.py")):
        module = importlib.import_module(path.stem)
        for name, test in sorted(inspect.getmembers(module, inspect.isfunction)):
            if not name.startswith("test_"):
                continue
            executed += 1
            try:
                parameters = inspect.signature(test).parameters
                if not parameters:
                    test()
                elif list(parameters) == ["tmp_path"]:
                    with tempfile.TemporaryDirectory() as temporary_dir:
                        test(Path(temporary_dir))
                else:
                    raise TypeError(
                        f"unsupported test parameters: {list(parameters)}"
                    )
                print(f"PASS {path.stem}.{name}")
            except Exception as exc:
                failures.append((path.stem, name, exc))
                print(f"FAIL {path.stem}.{name}: {exc}")

    print(f"Executed {executed} regression tests; failures={len(failures)}")
    if failures:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
