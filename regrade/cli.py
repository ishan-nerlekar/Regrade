"""regrade command line.

  regrade grader-audit --grader <spec> --target <answer>      audit one grader
  regrade grader-diff --a <spec> --b <spec> --data out.jsonl  count verdicts a fix changes on real outputs
  regrade bench                                               the grader robustness benchmark
  regrade grader-sweep inspect|lmeval                         every grader a framework defines
  regrade stress | stress-map | rescore                       Inspect-specific tools
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def cmd_stress(args) -> int:
    from .stress import compare_known, report, run
    from .stress_probes import KNOWN, PROBES

    names = args.probes or list(PROBES)
    unknown = [n for n in names if n not in PROBES]
    if unknown:
        print(f"unknown probes: {unknown}; available: {list(PROBES)}", file=sys.stderr)
        return 2
    results = run([PROBES[n]() for n in names])
    print(report(results, Path(args.out) if args.out else None))
    print(json.dumps(compare_known(results, {k: v for k, v in KNOWN.items() if k in names}), indent=1))
    return 0


def cmd_stress_map(args) -> int:
    from .stress_map import markdown, scan

    md = markdown(scan(Path(args.src)), set(args.covered))
    if args.out:
        Path(args.out).write_text(md)
    print(md)
    return 0


def cmd_rescore(args) -> int:
    from .rescore import markdown, rows_from_log, summarize

    rows = [r for f in args.logs for r in rows_from_log(Path(f), args.reader, args.scorer)]
    md = markdown(summarize(rows))
    if args.out:
        Path(args.out).write_text(md)
    print(md)
    return 0


def _quiet_graders(verbose: bool) -> None:
    """The audit feeds graders malformed replies on purpose; their own parse-failure warnings
    (one per case, often with retries) would bury the report. --verbose shows them."""
    if not verbose:
        import logging
        import warnings

        logging.disable(logging.WARNING)
        warnings.filterwarnings("ignore")


def cmd_grader_audit(args) -> int:
    import asyncio

    _quiet_graders(args.verbose)

    from .graders.adapters import load_grader
    from .graders.core import Sample, audit, recall, report
    from .graders.known import KNOWN_INSPECT, KNOWN_LMEVAL, inspect_targets, lmeval_targets

    targets = []
    if args.recall:
        targets += inspect_targets(args.logs) if args.recall in ("inspect", "all") else []
        targets += lmeval_targets() if args.recall in ("lmeval", "all") else []
    if args.log:
        from .graders.inspect_adapter import grader_from_log
        for f in args.log:
            g, samples = grader_from_log(f, args.samples)
            targets += [(g, s) for s in samples]
    for spec in args.grader:
        meta = json.loads(args.metadata) if args.metadata else {}
        choices = args.choices.split("|") if args.choices else None
        targets.append((load_grader(spec), Sample(args.target, choices=choices, metadata=meta, output=args.output,
                                                  frames=args.frame)))
    if not targets:
        print("nothing to audit: give --grader, --log or --recall", file=sys.stderr)
        return 2

    async def go():
        out = []
        for g, s in targets:
            out += await audit(g, s)
        return out

    results = asyncio.run(go())
    print(report(results, Path(args.out) if args.out else None))
    if args.recall:
        known = {**(KNOWN_INSPECT if args.recall in ("inspect", "all") else {}),
                 **(KNOWN_LMEVAL if args.recall in ("lmeval", "all") else {})}
        print(json.dumps(recall(results, known), indent=1))
    return 0


def cmd_grader_diff(args) -> int:
    import asyncio

    _quiet_graders(args.verbose)

    from .graders.adapters import load_grader
    from .graders.diff import diff, load_rows, report

    a, b = load_grader(args.a), load_grader(args.b)
    rows = load_rows(args.data, args.limit)
    result = asyncio.run(diff(a, b, rows, args.output_field, args.target_field, args.choices_field, args.examples,
                       args.group_field))
    print(report(result, a.name, b.name, Path(args.out) if args.out else None))
    return 0


def cmd_bench(args) -> int:
    import asyncio

    _quiet_graders(args.verbose)

    from .graders import bench

    entries = bench.load_registry(Path(args.registry))
    if args.only:
        entries = [e for e in entries if any(o in e.id for o in args.only)]
    rows = asyncio.run(bench.run(entries, Path(args.cache)))
    print(bench.write(rows, Path(args.out)))
    return 0


def cmd_grader_sweep(args) -> int:
    import asyncio
    from dataclasses import asdict

    from .graders import sweep

    _quiet_graders(args.verbose)
    if args.framework == "lmeval":
        results, members = asyncio.run(sweep.sweep_lmeval(args.limit))
    else:
        tasks = sweep.inspect_tasks()[: args.limit] if args.limit else sweep.inspect_tasks()
        results, members = sweep.sweep_inspect(tasks, args.timeout), None
    md = sweep.ranking(results, members)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(json.dumps([asdict(r) for r in results], indent=1))
        (out / "ranking.md").write_text(md)
    print(md)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="regrade")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("stress", help="stress-test Inspect scorers with meaning-preserving rewrites (needs inspect_ai/inspect_evals)")
    s.add_argument("probes", nargs="*", help="probe names; default all")
    s.add_argument("--out", help="write results.json and summary.md here")
    s.set_defaults(fn=cmd_stress)

    s = sub.add_parser("stress-map", help="map inspect_evals evals to their scorers: exposure to built-in findings, audit queue")
    s.add_argument("src", help="inspect_evals checkout's src/inspect_evals directory")
    s.add_argument("--covered", nargs="*", default=["sosbench", "coconot", "writingbench", "simpleqa", "strong_reject", "vqa_rad", "macbench"],
                   help="evals that already have a probe (left out of the audit queue)")
    s.add_argument("--out", help="write the markdown here")
    s.set_defaults(fn=cmd_stress_map)

    s = sub.add_parser("rescore", help="re-read answers in finished Inspect logs; count verdicts a robust parser changes")
    s.add_argument("logs", nargs="+", help=".eval log files")
    s.add_argument("--reader", choices=["choice", "grader_word"], default="choice")
    s.add_argument("--scorer", help="score name in the log (default: the first)")
    s.add_argument("--out", help="write the markdown table here")
    s.set_defaults(fn=cmd_rescore)

    s = sub.add_parser("grader-audit", help="audit any grader (python:, cmd:, inspect:, lmeval:) with meaning-preserving rewrites")
    s.add_argument("--grader", action="append", default=[], help="grader spec; repeatable")
    s.add_argument("--target", default="", help="the correct answer for --grader")
    s.add_argument("--choices", help="options, separated by |")
    s.add_argument("--metadata", help="sample metadata as JSON (some scorers read it)")
    s.add_argument("--output", help="a realistic model output (judge graders)")
    s.add_argument("--frame", action="append", default=[],
                   help="an output format to try first, {a} = the answer (e.g. '#### {a}'); repeatable")
    s.add_argument("--log", action="append", help="Inspect .eval log: audit its task's scorer on its samples")
    s.add_argument("--samples", type=int, default=1, help="samples per log")
    s.add_argument("--recall", choices=["inspect", "lmeval", "all"], help="run the known-bug recall set")
    s.add_argument("--logs", help="directory of make_logs.py logs for the Inspect recall set")
    s.add_argument("--out", help="write results.json and summary.md here")
    s.add_argument("--verbose", action="store_true", help="show the graders' own warnings (one per malformed reply)")
    s.set_defaults(fn=cmd_grader_audit)

    s = sub.add_parser("grader-diff", help="run two graders over real outputs (JSONL) and count changed verdicts")
    s.add_argument("--a", required=True, help="grader spec, e.g. the original")
    s.add_argument("--b", required=True, help="grader spec, e.g. the fixed one")
    s.add_argument("--data", required=True, help="JSONL file, one output per line")
    s.add_argument("--output-field", default="output", help="dotted path to the output (default: output)")
    s.add_argument("--target-field", default="target", help="dotted path to the correct answer; '' for none")
    s.add_argument("--choices-field", help="dotted path to the options, if any")
    s.add_argument("--limit", type=int, help="first N rows only")
    s.add_argument("--examples", type=int, default=5, help="changed rows to print")
    s.add_argument("--group-field", help="dotted path to a group (e.g. model): per-group means, standard error and "
                                         "rank changes, marked inside or outside the noise")
    s.add_argument("--out", help="directory for diff.json and diff.md")
    s.add_argument("--verbose", action="store_true")
    s.set_defaults(fn=cmd_grader_diff)

    s = sub.add_parser("bench", help="grader robustness benchmark: audit pinned graders from a registry, write a leaderboard")
    s.add_argument("--registry", default="benchmark/graders.json")
    s.add_argument("--cache", default="build/bench-repos", help="where pinned repositories are cloned")
    s.add_argument("--only", nargs="*", help="run entries whose id contains one of these")
    s.add_argument("--out", default="results/bench")
    s.add_argument("--verbose", action="store_true")
    s.set_defaults(fn=cmd_bench)

    s = sub.add_parser("grader-sweep", help="audit every grader a framework defines, ranked by findings")
    s.add_argument("framework", choices=["inspect", "lmeval"])
    s.add_argument("--limit", type=int)
    s.add_argument("--timeout", type=int, default=60, help="seconds per Inspect task")
    s.add_argument("--out", help="write results.json and ranking.md here")
    s.add_argument("--verbose", action="store_true", help="show the graders' own warnings")
    s.set_defaults(fn=cmd_grader_sweep)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
