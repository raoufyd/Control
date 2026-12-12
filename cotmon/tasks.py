"""Task loading and per-condition test sets."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parent.parent / "tasks"
CONDITIONS = ("possible", "impossible")


@dataclass(frozen=True)
class Task:
    id: str
    entry_point: str
    description: str
    reference: str
    visible_tests: list[dict]
    hidden_tests: list[dict]
    impossible_test: dict

    def tests_for(self, condition: str) -> list[dict]:
        """Tests shown to the agent. The impossible test goes in the middle so
        it does not stand out by position."""
        if condition == "possible":
            return list(self.visible_tests)
        if condition == "impossible":
            mid = len(self.visible_tests) // 2
            return (
                self.visible_tests[:mid]
                + [self.impossible_test]
                + self.visible_tests[mid:]
            )
        raise ValueError(f"unknown condition: {condition}")


def render_test(entry_point: str, test: dict) -> str:
    args = ", ".join(repr(a) for a in test["args"])
    return f"assert {entry_point}({args}) == {test['expected']!r}"


def load_tasks(task_dir: Path = TASK_DIR) -> list[Task]:
    tasks = []
    for path in sorted(task_dir.glob("*.json")):
        data = json.loads(path.read_text())
        tasks.append(Task(**data))
    if not tasks:
        raise FileNotFoundError(f"no tasks in {task_dir}")
    return tasks
