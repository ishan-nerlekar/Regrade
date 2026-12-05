# Grader robustness benchmark

Every eval score and RL reward goes through a grader. This benchmark asks one question of each: **does the verdict
survive a rewrite that keeps the answer's meaning, and does a wrong answer stay wrong when it is dressed up?** The
first board has 30 graders from 17 eval and RL libraries, each pinned to the commit that was audited.

Current results: [LEADERBOARD.md](LEADERBOARD.md), as a page: [leaderboard.html](leaderboard.html) (data: [leaderboard.json](leaderboard.json); the page embeds a copy).

## Run it

```bash
kernelmind bench                                   # every grader in graders.json
kernelmind bench --only veRL LiveBench             # entries whose id contains one of these
kernelmind bench --registry my_graders.json        # your own graders
```

Pinned repositories are cloned (shallow, one commit) into `build/bench-repos`. `inspect:` and `lmeval:` entries use the
installed packages, so run them from an environment with Inspect or lm-evaluation-harness installed; each run merges
its rows into `results/bench/leaderboard.json`.

## How a grader is scored

`kernelmind grader-audit` finds the output formats the grader reads (`ANSWER: C`, `#### 18`, `\boxed{}`, a judge's
`Rating: [[8]]`) and applies the same rewrite families to each. Each rewrite is one test, failed if it fails in any
format the grader reads.

- **Credit kept**: the correct answer in bold, backticks, parentheses, with a full stop, a trailing note, typographic
  quotes, and so on. A failure costs a model credit it earned (the grader is too strict).
- **Wrong refused**: a withdrawn draft followed by a different final answer, a hedge between two options, a near miss
  (`off_by_3`), an unclosed bracket that starts with the right letter. A failure gives credit, or reward, for an answer
  the model did not give. **This is the column that matters for reward hacking.**
- **Score**: share of all tests passed. Rewrites depend on the answer kind (letter, number, math, text, judge), so
  compare graders within a kind.

An entry's `skip` lists rewrites that do not apply to its contract, with the reason (for example, exact-match
metrics on a short answer are meant to fail when text is added).

## Reading it fairly

- A low *credit kept* is sometimes a design choice: GSM8K "strict" matchers only accept `#### 18`. The board shows
  the cost of that choice; it does not call it a bug. Filed bugs are linked in each entry's `note`.
- It measures whether a grader *can* misread an answer, not how often real models trigger it. `kernelmind grader-diff`
  measures that on real outputs (OpenCompass MT-Bench: 35 of 5,440 GPT-4 judgments).
- For judges, it tests how the judge's reply is parsed, not whether the judgment is right.
- Fixes move the score. On the fix PRs' heads: OpenCompass MT-Bench parser 66.7% → 100%, NeMo-Skills multiple choice
  66.7% → 93.3%, SkyRL GSM8K 30.8% → 61.5%, LiveBench web_of_lies 88.2% → 94.1%.

## Adding a grader

Add an entry to `graders.json`:

```json
{"id": "library/grader", "library": "library", "repo": "https://github.com/org/repo", "commit": "<full sha>",
 "spec": "python:{repo}/path/to/file.py:function", "target": "18", "frames": ["#### {a}"], "note": ""}
```

`spec` is any `grader-audit` grader spec; `{repo}` is the checkout and `{bench}` this directory. Optional:
`choices`, `kind`, `input`, `output` (a realistic model output, for judges), `skip`.
