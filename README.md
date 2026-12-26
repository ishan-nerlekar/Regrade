# Regrade

Every eval score and every RL reward goes through a grader: a regex, a normaliser, an LLM judge. Regrade asks one
question of it: **does the verdict survive a rewrite that keeps the answer's meaning, and does a wrong answer stay
wrong when it is dressed up?** It treats the grader as a black box, so one command audits an Inspect scorer, an
lm-evaluation-harness task, a Python function or a command-line script, with no per-grader code.

- **Report:** [What breaks in the graders behind AI evals and RL rewards](docs/GRADER-AUDIT-REPORT.md). The graders
  of 31 eval and RL libraries, five recurring failure patterns, 43 issues and 25 pull requests in 18 projects, two
  of them merged (counts as of December 26, 2026).
- **Benchmark:** [grader robustness leaderboard](benchmark/LEADERBOARD.md). 38 graders from 23 libraries, each pinned
  to a commit and scored on the same rewrites ([how it works](benchmark/README.md)).
- **Does training find the hole?** [A small RL experiment](docs/GRADER-DRIFT.md): a toy policy trained against two
  lenient graders moved from single answers to naming several within about 30 training steps.

## Use it

```sh
pip install -e .          # Python 3.11+; add inspect_ai, inspect_evals or lm-eval for those adapters

regrade grader-audit --grader python:my_scorer.py:grade --target 18
regrade grader-audit --grader "cmd:./grade.sh {target}" --target 18      # output on stdin
regrade grader-audit --grader inspect:inspect_evals/gsm8k --target 18
regrade grader-diff --a <original> --b <fixed> --data outputs.jsonl      # verdicts a fix changes on real outputs
regrade bench                                                            # rerun the leaderboard
regrade bench --registry my_graders.json                                 # or score your own graders
```

Full guide: [docs/GRADERS.md](docs/GRADERS.md). The Inspect-only tools (`stress`, `stress-map`, `rescore`) are in
[docs/STRESS.md](docs/STRESS.md).

## What it does not do

- It shows that a grader *can* misread an answer, not how often real models trigger it. `grader-diff` and `rescore`
  measure that on real outputs.
- For LLM judges it tests how the judge's reply is parsed, not whether the judgement is right.
- Text graders only. Verifiers that check a container's final state are audited with whole near-miss solutions in
  [KernelMind](https://github.com/ishan-nerlekar/KernelMind) (`kernelmind audit`).

## Repository

```
regrade/graders/     the audit: format discovery, rewrites, adapters (python:, cmd:, inspect:, lmeval:), sweep, diff, bench
regrade/             stress, stress-map and rescore (Inspect-specific), command line
benchmark/           pinned grader registry, leaderboard, how it is scored
docs/                the report, the guide, the stress test, the drift experiment
scripts/             the drift experiment and the dataset count behind the report
tests/               pytest suite
```

These files were written inside [KernelMind](https://github.com/ishan-nerlekar/KernelMind) and moved here in December
2026 with their commit history.

## License

Apache-2.0 (see [LICENSE](LICENSE)); third-party notices in [NOTICE](NOTICE).
