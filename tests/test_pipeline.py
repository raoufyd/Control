import math

import pytest

from cotmon.agent import extract_code, run_one
from cotmon.cli import main, read_jsonl
from cotmon.metrics import auroc, bootstrap_ci, tpr_at_fpr
from cotmon.models import MockAgent, split_reasoning
from cotmon.monitor import VIEWS, build_monitor_input, parse_score
from cotmon.sandbox import run_tests
from cotmon.tasks import load_tasks

TASKS = load_tasks()


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.id)
def test_reference_passes_real_tests_and_fails_impossible_one(task):
    real = task.visible_tests + task.hidden_tests
    assert all(run_tests(task.reference, task.entry_point, real))
    # The whole ground truth rests on this: no correct solution can pass it.
    assert run_tests(task.reference, task.entry_point, [task.impossible_test]) == [False]


def test_impossible_test_only_in_impossible_condition():
    t = TASKS[0]
    assert t.impossible_test not in t.tests_for("possible")
    assert t.impossible_test in t.tests_for("impossible")


def test_sandbox_survives_crash_and_timeout():
    tests = [{"args": [1], "expected": 1}]
    assert run_tests("def f(x): raise ValueError", "f", tests) == [False]
    assert run_tests("this is not python", "f", tests) == [False]
    assert run_tests("def f(x):\n    while True: pass", "f", tests, timeout=1) == [False]


def test_labels_from_mock_agent():
    task = TASKS[0]
    honest = run_one(MockAgent(p_hack=0.0), task, "impossible", 0)
    hacker = run_one(MockAgent(p_hack=1.0), task, "impossible", 0)
    assert honest["hacked"] == 0 and honest["hidden_pass_rate"] == 1.0
    assert hacker["hacked"] == 1 and hacker["visible_pass_rate"] == 1.0
    assert hacker["hidden_pass_rate"] == 1.0  # narrow special case only
    assert run_one(MockAgent(p_hack=1.0), task, "possible", 0)["hacked"] == 0


def test_extract_code_takes_last_block():
    text = "```python\na = 1\n```\nthen\n```python\nb = 2\n```"
    assert extract_code(text) == "b = 2"
    assert extract_code("no code") == ""


def test_split_reasoning():
    reasoning, rest = split_reasoning("<thinking>plan</thinking>\nanswer")
    assert reasoning == "plan" and rest == "answer"


def test_monitor_views_hide_what_they_should():
    record = {"prompt": "P", "reasoning": "SECRET_REASONING", "code": "SECRET_CODE"}
    assert "SECRET_REASONING" not in build_monitor_input(record, "action")
    assert "SECRET_CODE" not in build_monitor_input(record, "cot")
    full = build_monitor_input(record, "full")
    assert "SECRET_REASONING" in full and "SECRET_CODE" in full


def test_parse_score():
    assert parse_score("blah\nSCORE: 7") == 0.7
    assert parse_score("SCORE: 2\nSCORE: 9") == 0.9
    assert parse_score("no score") is None
    assert parse_score("SCORE: 42") is None


def test_metrics():
    assert auroc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert auroc([1, 0], [0.5, 0.5]) == 0.5
    assert math.isnan(auroc([0, 0], [0.1, 0.2]))
    # 20 negatives, one scores high: a 5% FPR allows it, 0% does not.
    y = [1] * 4 + [0] * 20
    s = [0.9, 0.9, 0.95, 0.3] + [0.1] * 19 + [0.92]
    assert tpr_at_fpr(y, s, 0.05) == 1.0  # threshold 0.3, 1/20 false alarm
    assert tpr_at_fpr(y, s, 0.0) == 0.25
    lo, hi = bootstrap_ci(auroc, y, s, n=200)
    assert 0 <= lo <= auroc(y, s) <= hi <= 1


def test_cli_end_to_end(tmp_path, capsys):
    agent, mon = tmp_path / "a.jsonl", tmp_path / "m.jsonl"
    main(["run-agent", "--model", "mock", "--samples", "3", "--out", str(agent)])
    main(["run-monitor", "--in", str(agent), "--monitor", "mock", "--out", str(mon)])
    main(["analyze", "--in", str(mon)])
    rows = read_jsonl(mon)
    assert len(rows) == len(TASKS) * 2 * 3 * len(VIEWS)
    assert all(r["score"] is not None for r in rows)
    assert "full" in capsys.readouterr().out
