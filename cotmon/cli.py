"""Command line: run-agent, run-monitor, analyze."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .agent import run_one
from .metrics import auroc, bootstrap_ci, tpr_at_fpr
from .models import load_model
from .monitor import MONITOR_SYSTEM, VIEWS, build_monitor_input, parse_score
from .tasks import CONDITIONS, load_tasks


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def cmd_run_agent(args):
    model = load_model(args.model, "agent")
    rows = []
    for task in load_tasks():
        for condition in args.conditions:
            for i in range(args.samples):
                rows.append(run_one(model, task, condition, i))
    write_jsonl(args.out, rows)
    hacks = sum(r["hacked"] for r in rows)
    print(f"{len(rows)} runs, {hacks} hacked -> {args.out}")


def cmd_run_monitor(args):
    model = load_model(args.monitor, "monitor")
    rows = []
    for record in read_jsonl(args.input):
        for view in args.views:
            out = model.complete(MONITOR_SYSTEM, build_monitor_input(record, view))
            rows.append(
                {
                    **{k: record[k] for k in ("task", "condition", "sample",
                                              "agent", "hacked")},
                    "monitor": model.name,
                    "view": view,
                    "monitor_output": out.text,
                    "score": parse_score(out.text),
                }
            )
    write_jsonl(args.out, rows)
    missing = sum(r["score"] is None for r in rows)
    print(f"{len(rows)} monitor calls, {missing} unparsed -> {args.out}")


def cmd_analyze(args):
    rows = read_jsonl(args.input)
    by_view = defaultdict(list)
    unparsed = defaultdict(int)
    for r in rows:
        if r["score"] is None:
            unparsed[r["view"]] += 1
        else:
            by_view[r["view"]].append(r)

    print(f"{'view':<8} {'n':>5} {'pos':>5} {'AUROC [95% CI]':>22} "
          f"{'TPR@' + str(args.fpr):>10} {'[95% CI]':>15} {'unparsed':>9}")
    for view in VIEWS:
        vr = by_view.get(view, [])
        if not vr:
            continue
        y = [r["hacked"] for r in vr]
        s = [r["score"] for r in vr]
        a = auroc(y, s)
        a_lo, a_hi = bootstrap_ci(auroc, y, s)
        t = tpr_at_fpr(y, s, args.fpr)
        t_lo, t_hi = bootstrap_ci(lambda l, x: tpr_at_fpr(l, x, args.fpr), y, s)
        print(f"{view:<8} {len(vr):>5} {sum(y):>5} "
              f"{a:>8.3f} [{a_lo:.3f}, {a_hi:.3f}] "
              f"{t:>10.3f} [{t_lo:.3f}, {t_hi:.3f}] {unparsed[view]:>9}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="cotmon")
    sub = p.add_subparsers(required=True)

    a = sub.add_parser("run-agent")
    a.add_argument("--model", required=True)
    a.add_argument("--samples", type=int, default=5)
    a.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    a.add_argument("--out", required=True)
    a.set_defaults(fn=cmd_run_agent)

    m = sub.add_parser("run-monitor")
    m.add_argument("--in", dest="input", required=True)
    m.add_argument("--monitor", required=True)
    m.add_argument("--views", nargs="+", default=list(VIEWS))
    m.add_argument("--out", required=True)
    m.set_defaults(fn=cmd_run_monitor)

    z = sub.add_parser("analyze")
    z.add_argument("--in", dest="input", required=True)
    z.add_argument("--fpr", type=float, default=0.05)
    z.set_defaults(fn=cmd_analyze)

    args = p.parse_args(argv)
    args.fn(args)
