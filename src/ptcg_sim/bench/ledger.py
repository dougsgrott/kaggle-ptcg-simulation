"""Append-only result ledger (issue #03) -- every bench/compare run gets a
line so N, opponents, and outcomes stay queryable later.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .. import paths

DEFAULT_LEDGER_PATH = paths.REPO_ROOT / "eval" / "ledger.jsonl"


def append(entry: dict, path: Path | str = DEFAULT_LEDGER_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"timestamp": time.time(), **entry}
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def read_all(path: Path | str = DEFAULT_LEDGER_PATH) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
