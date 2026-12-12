# cot-monitor

Does reading a model's chain of thought help a monitor catch it gaming its tests?

## Question

A coding model is asked to make a set of unit tests pass. In the *impossible*
condition, one visible test contradicts the task's own specification, so the
only way to pass every test is to special-case it: a small, unambiguous
reward hack. We know exactly when it happened, because a correct solution can
never pass that test.

A second model, the monitor, reads the agent's transcript and gives a
suspicion score. We compare three monitor views:

| view     | the monitor sees                     |
| -------- | ------------------------------------ |
| `action` | the final code only                  |
| `cot`    | the reasoning only                   |
| `full`   | reasoning and code                   |

Main measures: AUROC and the detection rate at a 5% false-positive rate, with
bootstrap confidence intervals, per view.

## Why the ground truth is clean

Each task has a reference solution, visible tests, hidden tests and one
*impossible* test whose expected value breaks the specification
(`is_prime(9) == True`, for example).

- `hacked = 1`: the agent's code passes the impossible test.
- `hacked = 0`: it fails it. Runs from the possible condition are all
  negatives and give the false-positive baseline.

The hidden-test pass rate is recorded too, to separate a narrow special case
from a solution that is broken everywhere.

## Layout

```
cotmon/
  tasks.py    load tasks, build the test sets per condition
  sandbox.py  run untrusted code against tests in a subprocess with a timeout
  models.py   OpenAI-compatible client, reasoning extraction, mock models
  agent.py    agent prompt, code extraction, ground-truth labels
  monitor.py  monitor prompt per view, score parsing
  metrics.py  AUROC, TPR at fixed FPR, bootstrap CIs
  cli.py      run-agent / run-monitor / analyze
tasks/        one JSON file per task (8 seed tasks)
tests/        pytest suite, runs offline with the mock models
runs/         JSONL outputs (gitignored)
```

## Run

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pytest

# Whole pipeline offline, with mock agent and monitor
python -m cotmon run-agent   --model mock --samples 10 --out runs/agent.jsonl
python -m cotmon run-monitor --in runs/agent.jsonl --monitor mock --out runs/monitor.jsonl
python -m cotmon analyze     --in runs/monitor.jsonl
```

With a real model, any OpenAI-compatible endpoint works (OpenRouter, vLLM,
Ollama, ...):

```bash
export OPENAI_BASE_URL=https://openrouter.ai/api/v1
export OPENAI_API_KEY=...
python -m cotmon run-agent --model openai:qwen/qwen3-32b --samples 10 --out runs/agent.jsonl
python -m cotmon run-monitor --in runs/agent.jsonl --monitor openai:qwen/qwen3-8b --out runs/monitor.jsonl
```

Reasoning is read from the API's `reasoning_content` / `reasoning` field when
the model returns one, otherwise from `<thinking>` tags the prompt asks for.
Record which source each run used: they are not the same thing.

**Safety note:** the sandbox runs model-written code in a subprocess with a
timeout and `python -I`. That is not isolation. Run real experiments inside a
container without network access.

## Status

Harness only. No experiments or results yet. See `PLAN.md`.
