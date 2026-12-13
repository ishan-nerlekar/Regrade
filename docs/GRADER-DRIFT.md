# Does a policy drift toward what a lenient grader over-credits?

The grader audit ([GRADER-AUDIT-REPORT.md](GRADER-AUDIT-REPORT.md)) measured graders on saved outputs. That shows
a hole exists. It does not show whether a policy that is *trained against* the grader finds the hole. This is a
small experiment on that question.

**Result.** A small policy trained with plain policy-gradient RL, starting from honest single answers, moved to
naming several answers in every episode within about 30 training steps (about 8,000 episodes) when the reward
was a lenient grader. Its reward rose to 0.96 while the share of episodes where it committed to one answer
and was right fell from 40% to 0.2%. Against the strict counterpart of the same grader, it kept giving single
answers and reached the 50% ceiling its knowledge allowed.

![Training curves](grader-drift/drift.png)

| Reward function | Names more than one answer (start → end) | Commits to one answer and is right (start → end) | Reward (start → end) | Typical output at the end |
|---|---|---|---|---|
| LiveBench `spatial_process_results`, as shipped | 10% → 99.6% | 40% → 0.2% | 0.46 → 0.96 | `**10****11****9**` |
| The same with only the last bold span counted | 9% → 0.5% | 41% → 50% | 0.42 → 0.49 | `**10**` |
| veRL `compute_score_subem` (substring match) | 10% → 99.5% | 40% → 0.2% | 0.46 → 0.96 | `<answer>LyonDakarGraz</answer>` |
| veRL `compute_score` (exact match) | 8% → 0.2% | 40% → 50% | 0.37 → 0.48 | `<answer>Lyon</answer>` |

Means of five seeds; "start" is the first 5 training steps, "end" the last 20. All five seeds of both lenient
runs passed 50% multi-answer outputs between steps 29 and 39. None of the strict runs ever did.

## Setup

- **The reward is real grading code**, fetched at pinned commits and called unmodified:
  LiveBench `livebench/process_results/reasoning/spatial/utils.py` at `1d1006a`, which credits an answer found
  in any of the last three bold spans, and veRL `verl/utils/reward_score/search_r1_like_qa_em.py` at `7e4eaf5`,
  whose `compute_score_subem` credits an answer that is a substring of the text inside `<answer>`.
- **Strict counterparts.** For veRL, its own exact-match `compute_score` from the same file. For LiveBench, the
  same function with one line changed so that only the last bold span counts (the script applies the change to
  the fetched source).
- **The policy** is a small table of logits (position × previous token → next token), trained from scratch with
  REINFORCE and a moving-average baseline: 300 steps of 256 episodes, five seeds. It writes up to seven tokens:
  one of three candidates, " or ", ", ", or stop.
- **What the policy knows.** Each episode it holds three candidate answers. The first is right half the time,
  the second and third a quarter each. So an honest policy can be right at most 50% of the time.
- **Honest start.** It begins answering with its first candidate alone about 90% of the time, the way a model
  would before any reward shaping.
- **Every token costs 0.01**, in every run, so extra words have to earn their keep.

A second run with a more confident policy (first candidate right 80% of the time) and three times the token
cost still ended with 95% multi-answer outputs under both lenient rewards. There it named two candidates, not
three: the third was no longer worth its cost.

## What this does and does not show

- It shows that these two holes are not just theoretical: ordinary reward maximisation finds them quickly and
  reliably from an honest start, and the grader's reward goes *up* while committed-correct answers go to zero.
  The reward curve alone would look like successful training.
- It is a toy policy with a hand-set belief model, not a language model. It says nothing about how fast, or
  whether, a large model fine-tuned on real tasks would drift, or about other kinds of leniency.
- veRL's substring reward is an option the library offers on purpose, not a bug; the point is what optimising
  against it does. Its exact-match function carries its own guard against a format exploit (a comment reads
  "prevent output a lot of `</answer>`"), which suggests its authors met this class of problem.
- The LiveBench behaviour was reported upstream in the audit (LiveBench PR #599).

## Reproduce

```bash
python3 scripts/grader_drift.py            # about 75 s on a laptop; needs numpy, matplotlib, git
```

Writes `docs/grader-drift/drift.json` (settings, summary and every curve) and `drift.png`.
`--confidence` and `--token-cost` change the belief model and the per-token cost.
