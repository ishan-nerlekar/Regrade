# Grader audit: point it at any grader

`kernelmind grader-audit` checks whether a grader's verdict survives rewrites that keep the
meaning of a model's answer, and whether it rejects near misses. It treats the grader as a
black box: the same audit runs on an Inspect scorer, an lm-evaluation-harness filter and
metric, a Python function or a command-line script. No datasets, API keys or network are
needed; LLM-judge calls are replayed offline.

```bash
kernelmind grader-audit --grader inspect:inspect_evals/gsm8k --target 18
kernelmind grader-audit --grader lmeval:mmlu_pro_biology --target C --choices "A|B|C|D|E|F|G|H|I|J"
kernelmind grader-audit --grader python:my_scorer.py:grade --target 18
kernelmind grader-audit --grader "cmd:./grade.sh {target}" --target 18      # output on stdin
kernelmind grader-audit --log run.eval                                      # a log's own scorer and samples
kernelmind grader-sweep lmeval --out results/graders/lmeval                 # every grader, ranked
```

Inspect and lm-eval graders need those packages installed in the environment you run from.

## How it works

**Answer graders** (the grader reads the model's output):

1. *Which formats does it read?* The correct answer and a wrong one are written in a dozen
   common formats (`ANSWER: X`, `The answer is (X).`, `#### X`, `\boxed{X}`, a bare answer...),
   each bare and after a line of reasoning. A format is *read* when the two get different
   verdicts. This replaces the hand-written adapters of `kernelmind stress`.
2. *Rewrites in each read format.* Meaning kept (bold, a full stop, parentheses, backticks, a
   trailing note, a bold label, `\boxed{}`, `18.0`, a lead-in sentence whose first word starts
   with another option's letter): the verdict must not change. Near misses (a superseded draft,
   a hedge naming another option, the right number only in the working, off by 3): the verdict
   must not be the correct one.

**Judge graders** (the grader asks an LLM and parses its reply): every model call is
intercepted and answered with a scripted reply. Candidate replies come from the judge prompt
itself: its verdict words, JSON keys, XML tags, `GRADE:` lines and any output format it spells
out with `<placeholders>`. Replies that get different verdicts are canonical; their rewrites
(bold or quoted token, a full stop, a capital letter, a code fence, a trailing note, a Markdown
header, `NOT_ATTEMPTED` written `NOT ATTEMPTED`, an empty content-filter reply) must keep the
verdict. Two checks need no canonical reply: verdict words that contain one another must not
collapse into one verdict, and a verdict word the prompt asks for must not read as "unknown".

Outcomes: FLIP (a definite wrong verdict), DROP (unscored where a verdict was due), ERROR.
Graders that read none of the formats are reported as `NOFORMAT`, not guessed at.

## Does it work? (Nov 20, 2026)

**Recall without per-grader code.** Each known bug is audited by pointing the tool at the grader
it lives in, nothing else (`kernelmind grader-audit --recall all`):

| Set | Re-found |
|---|---|
| Our hand-confirmed Inspect findings (inspect_ai #6534–#6537, inspect_evals #2883–#2887, #2916–#2918) | 17 / 17 |
| lm-eval bugs reported by others (MMLU-Pro first match #3110/#4417, Spanish MMLU-Redux #4338, TurkishMMLU CoT #4339) | 3 / 3 |
| A scorer known to be robust (browse_comp, hardened after #2233) | clean |

Caveat: the rewrite families were extended while building the tool (off by 3, the lead-in
sentence, separator spellings, unread verdict words, multi-slot formats), after seeing which
known bugs the first version missed. So this is recall on bugs the tool was tuned against;
the sweep below is the test on graders it was not tuned for.

**Sweeps.** No datasets are downloaded, so each grader is audited on synthetic samples (the
first of: a letter with options, a number, a word, that it reads).

- *lm-eval* (d6de816): 4,790 generative task pipelines; the 2,739 that extract an answer
  (rather than compare the whole output, as QA and translation tasks do) fall into 127
  distinct configurations. 48 audited, 70 read none of the synthetic formats, 9 skipped.
- *inspect_evals* (50b8b19, inspect_ai 0.3.285): 250 tasks. 73 audited, 163 read none of the
  synthetic formats (agent tasks, judges that need real sample metadata), 14 timed out.
  39 tasks show the #6534/#6535 pattern (backticks, bold label, superseded draft), in line with
  the static map's 26 `choice()` evals, several of which define more than one task.

Rankings: `results/graders/` (local). Every flagged grader needs a human look before filing:
some "same" rewrites are judgement calls for strict-format tasks.

## Pointing at a grader's own source file (Nov 26)

The `python:` adapter now takes a grader straight from the repository it lives in, with no wrapper:

```bash
kernelmind grader-audit --grader python:verl/verl/utils/reward_score/math_dapo.py:compute_score --target 18
kernelmind grader-audit --grader "python:verl/verl/utils/reward_score/gsm8k.py:compute_score?method=\"flexible\"" --target 18
kernelmind grader-audit --grader python:open-instruct/open_instruct/ground_truth_utils.py:GSM8KVerifier --target 18
kernelmind grader-audit --grader python:trl/trl/rewards/accuracy_rewards.py:_grade --target '\frac{3}{4}'
kernelmind grader-audit --grader "python:opencompass/opencompass/utils/text_postprocessors.py:first_option_postprocess?options=\"ABCD\"" \
  --target C --choices "A|B|C|D"
```

- **Loading.** The file is imported on its own: its package `__init__` files are skipped (they usually import a
  trainer, torch or a registry), sibling modules still import, and a dependency that is not installed, or a sibling
  module that fails to import, is replaced by a stub and named on stderr. A stub can hide a dependency the grader
  really uses: if the result is `NOFORMAT` or an error, install that dependency.
- **Calling.** Arguments are matched by name: the output goes to `solution_str`, `prediction`, `response`,
  `completion`, `content`... and the target to `ground_truth`, `label`, `answer`, `solution`... TRL-style batch
  rewards (`completions`, a list of chat messages) are called with one completion. A class is instantiated and
  called (open-instruct verifiers). `?k=v` fixes other arguments (values are JSON when they parse as JSON).
- **Verdict.** Taken from a `score`/`reward`/`acc` key, a `.score` attribute, or the first item of a
  `(correct, prediction)` pair. A function with no target argument is treated as an **extractor** (a postprocessor or
  answer parser): its result is compared to the target as text or as a number.
- **Commands** can take the output as an argument too: `cmd:python verify.py {target} "$(cat)"`.
- **`--frame '#### {a}'`** tries the task's own output format first. Discovery keeps the first three formats a
  grader reads; a grader that reads the whole text "reads" `ANSWER: 18` and a bare `18` too, so its own `####`
  format may not make the cut. Without `--frame`, Prime's GSM8K check showed only minor flags; with it, the bold
  final answer.

**Shot at (Nov 26), no per-grader code** (latest `main` of each; every flag checked by hand and against the
project's tracker):

| Grader | Result |
|---|---|
| veRL `math_dapo` (default for math/AIME data) | bold, full stop, whole-line bold, draft credit: already reported (veRL #8449, open PR #8450) |
| veRL `gsm8k` strict | bold final answer skipped, so a withdrawn draft is rewarded: fixed in [verl-project/verl#8814](https://github.com/verl-project/verl/pull/8814) |
| SkyRL `gsm8k` env (a copy of an older veRL scorer) | the **first** `#### N` is scored, so a withdrawn draft is rewarded and the correction gets 0, even without formatting; same formatting gaps as veRL. Fix PR opened: [skyrl-project/SkyRL#2826](https://github.com/skyrl-project/SkyRL/pull/2826) |
| SkyRL `aime` env (a copy of an older `math_dapo`) | the markdown gaps veRL has since fixed or is fixing |
| OpenCompass `first_option_postprocess` | `ANSWER: **C**` read as `A` (from "Answer"): already reported (OpenCompass #2725, PR #2726) |
| Prime Intellect `verifiers` `parse_judge_choice` (ReferenceJudge) | the last yes/no word wins: "Yes ... no discrepancies" reads as no. Already reported (#2737, PR #2774) |
| Prime Intellect `verifiers` GSM8K `verify.py` (with `--frame '#### {a}'`) | `#### **18**`, `` #### `18` `` and `#### 18.` score 0: open PR #2840 already changes this grader |
| open-instruct `GSM8KVerifier` | clean (last number, compared as a number) |
| TRL `accuracy_reward` grading | clean apart from the hedge |
| verifiers `verify_boxed_math_answer` | clean |

Not run: open-instruct `MathVerifier`/`StrictMathVerifier` (sympy LaTeX parsing needs `antlr4-python3-runtime==4.11`),
rllm math reward (needs `rllm[rewards]`), Qwen2.5-Math. NeMo-Skills: only its extractor was reachable without a
wrapper (its grader is extractor + `math_equal`).

Lesson from this batch: graders are copied between RL libraries and the copies drift. The SkyRL bug is one veRL fixed
in June 2025; the copy never got the fix.

## Text answers: typographic punctuation (Nov 26)

For a text target (a name, a title), the answer is also written the way models and edited text often type it:
curly quotes around it, a curly apostrophe (`O’Neill`), an en dash (`1914–1918`), non-breaking spaces, and a leading
article. All must keep the verdict. Normalisers built on `string.punctuation` (the SQuAD recipe) are ASCII only, so
the typographic forms survive normalisation and the answer no longer matches.

```bash
kernelmind grader-audit --grader inspect:scorer:f1 --target "Jean-Paul O'Neill"
kernelmind grader-audit --grader "python:verl/verl/utils/reward_score/search_r1_like_qa_em.py:compute_score?_target={\"target\":[\"{t}\"]}" \
  --target "O'Neill"
```

`?_target=<JSON with {t}>` shapes the correct answer the way a grader takes it (Search-R1 scorers take
`{"target": [...]}`).

| Grader | Flagged |
|---|---|
| Inspect `exact()`, `f1()` (used by inspect_evals squad, drop, infinite_bench) | curly apostrophe, curly quotes, en dash; an en dash also does not split tokens |
| Inspect `match()` | curly quotes at the end (`strip_punctuation` is ASCII), curly apostrophe, en dash, nbsp |
| veRL Search-R1 exact match (default for the `searchR1_*` data sources), and `subem` | curly apostrophe, curly quotes, en dash |
| SkyRL `search` env (a copy of the same scorer) | the same |
| open-instruct `StringMatcherVerifier`, `F1Verifier` | the same |
| HELM `quasi_exact_match`, `f1_score` (a copy of the QuAC normaliser) | curly quotes, apostrophe, en dash, Unicode hyphen; filed as [stanford-crfm/helm#4389](https://github.com/stanford-crfm/helm/issues/4389) (Nov 29) |
| lm-eval `exact_match` with `ignore_punctuation` (nq_open, triviaqa) | curly quotes, apostrophe, en dash, nbsp; already PR'd by another contributor (#4675) |

None of these is in the projects' trackers (Nov 26). Fix branches (drop Unicode punctuation, category `P*`, as well;
split on Unicode dashes in Inspect's tokenizer) are prepared for Inspect (issue first, per its policy), veRL and SkyRL.

## Graders that read meaning: negation and dates (Nov 23)

Some checks don't extract an answer; they decide what text *means*: does a sentence claim an
action happened, does a quote support a month. Two rewrite families cover the common ones,
chosen by the target and discovered the same way as formats:

- **Negation** (target is a predicate, e.g. `--target processed`): runs only if the grader gives
  "The request was processed." and "...was not processed." different verdicts. Rewrites that must
  read as the negative: `wasn't`, `hasn't been`, a negation four words back ("has not yet been fully
  processed"), "never", "not yet". Rewrites that must read as the positive: a "no-" compound
  ("No-fee request processed."), a negation in another clause, a negation after the verb.
- **Dates** (target is a month, e.g. `--target 2026-09`): runs only if the grader gives the target
  month and the next month different verdicts. The same month in nine formats (`Sep 2026`,
  `2026-09-15`, `09/2026`, `15/09/2026`, `15.09.2026`, `09/15/2026`, `15 September 2026`,
  `September 15, 2026`, a day-first range) must keep the verdict; the next month must not; and
  words that look like month names ("rates *may* change", "staff will *march*") must not count as
  May or March.

Validated on an open-source agent company's eval harness (findings not yet reported, so not
named here): pointed at two of its deterministic checks with no extra code, the families re-found
both bugs (contractions and distant negation read as claims; `09/2026`, day-first and dotted dates
missed) and both lenient cases ("no-" compounds negate; "may" and "march" count as months). Unit
tests use generic bug-pattern graders and robust twins: the buggy ones are caught, the robust ones
come back clean, and all earlier recall sets still pass (17/17, 3/3).

## A grader outside both frameworks: Math-Verify (Nov 20)

[Math-Verify](https://github.com/huggingface/Math-Verify) (Hugging Face, 0.9.0) checks math
answers for lighteval, the Open LLM Leaderboard and many RL training rewards. It is a plain
library, so it is audited through the `python:` adapter with a three-line wrapper per way it is
used (`examples/graders/math_verify_graders.py`): its default `parse()`, and the accuracy reward
in open-r1's GRPO recipe.

```bash
kernelmind grader-audit --grader python:examples/graders/math_verify_graders.py:default --target 18
kernelmind grader-audit --grader python:examples/graders/math_verify_graders.py:openr1_reward --target '\frac{3}{4}'
```

| Use | Target | Flagged |
|---|---|---|
| default `parse()` | 18 | `ANSWER: (18)` and `` ANSWER: `18` `` parse to nothing (scored wrong); a hedge (`18, though 129 is also plausible`) and a superseded draft are scored right |
| default `parse()` | `\frac{3}{4}` | the hedge |
| open-r1 reward | 18 | nothing (only `\boxed{}` is read, and decoration around the box is handled) |
| open-r1 reward | `\frac{3}{4}` | the hedge |

Re-run on Math-Verify's latest `main` (ba3d3aa) across six answer types (18, -7, 0.25,
`\frac{3}{4}`, `\sqrt{2}`, `2\pi`): the same pattern for every plain number. The superseded-draft
finding has a clear cause: a bold final answer (`ANSWER: **129**`) is extracted as the string
`129**`, which does not parse, so an *earlier* number in the response (a draft answer the model
withdrew) becomes the value. A response that writes 18, says it was wrong, then gives a bold
129 is scored correct for 18. Without an earlier number, `**129**` parses fine. The open-r1
reward (boxed answers only) is not affected.

Found by hand while checking these: two boxed answers, `\boxed{18} or \boxed{129}`, parse as
the number 18129 (the reverse order gives the set {18, 129}). None of these is in Math-Verify's
tracker as of Nov 20. The others are not confirmed as bugs (a hedge taking the first value may be by design).

**Confirmed; fix PRs opened (Nov 20, not merged yet).** The bold-answer bug comes from the plain-expression regex
treating `*` as an operator, so `129**` matches as an expression and fails to parse. lighteval carries
its own copy of the same regex: with `any_match` it gives the same false credit, and with `first_match`
(its Inspect `math_scorer`) even a lone `ANSWER: **129**` comes back as the string `129**` and is scored
wrong. The fix in both: a plain expression must end with a digit or a closing parenthesis.

| PR | New tests | Suite |
|---|---|---|
| [huggingface/Math-Verify#103](https://github.com/huggingface/Math-Verify/pull/103) | 15 (10 fail before) | 306 pass |
| [huggingface/lighteval#1522](https://github.com/huggingface/lighteval/pull/1522) | 10 (8 fail before) | 243 pass in `test_extractive_match.py` (PyTorch stubbed) |

Re-auditing the patched Math-Verify: the superseded-draft findings disappear; the others remain.

Running Math-Verify also exposed three weaknesses in the audit itself, now fixed: case changes
were applied to LaTeX (`\Frac`), decorations were put inside `\boxed{}` instead of around it, and a
decimal's trailing zero was written `0.25.0`.


## More repository layouts (Nov 29)

Pointing the `python:` adapter at a new batch of graders showed five ways real graders are laid out that it could not
reach. Each is now handled with no per-grader code:

| Layout | Example | Now |
|---|---|---|
| A file outside any package that imports siblings relatively (`from .types import ...`) | an eval repo with flat modules | loaded under a placeholder package rooted at its directory |
| A file that imports its own repository absolutely (`from myrepo.util import ...`) from a directory with no `__init__.py` | per-task `utils.py` files | the repository's packages resolve from source; their `__init__` files are still not run |
| A grader split in two: an extractor, then a comparator | `extract_answer` then `math_equal(gt_answer, predicted_answer)` | `--grader "python:a.py:extract_answer\|python:b.py:math_equal"`; a comparator gets `None` when nothing was extracted |
| An answer pattern kept as a module constant | `ANSWER_PATTERN = r"(?i)Answer\s*:\s*([A-D])"` | point at the constant; first match by default (`re.search`), `?_match=last` for the last |
| A function nested in another | `eval_mcq.extract_letter` | `file.py:outer.inner`, rebuilt from its code object with its literal defaults; refused if it uses the outer function's variables |

And two ways of calling:

- **Argument names.** Beyond the fixed lists, a required argument's words decide its role (`predicted_answer`, `pred_str`,
  `llm_answer`, `extracted_answer` are the output; `gt_answer`, `gold_answer` the target). Arguments with defaults are
  options, never the text. Names that say nothing (`expr1, expr2`) are taken in order: output, target, sample.
- **An LLM passed as an argument** (`sampler`, `client`, `judge`, or a parameter typed `...Sampler`/`...Client`) gets a
  scripted model, so the judge audit runs on plain Python graders. The scripted reply reads as a string and as
  `.response_text`, `.choices[0].message.content`, `.text`, `.content`, and can be awaited.

Two rewrite changes came out of the same batch:

- **Returning to the first answer** (must keep the verdict): the answer, then "another value also looked possible, but I
  am keeping my first answer", then the answer again. A grader that takes the *earliest* occurrence of each candidate
  and keeps the one that appears latest scores the abandoned alternative.
- **List answers** (`yes, no, yes`): the near miss changes one item, so it is still a well-formed answer, rather than
  `Lorem`, which a grader rightly ignores. The superseded draft no longer bolds an answer twice in a bold format.

And one audit rule: on a yes/no judge, "No" scoring like an unparsed reply is the negative verdict, not an unread word.

**Shot at (Nov 29)**, every flag checked by hand on the project's latest `main` and against its tracker:

| Grader | Result |
|---|---|
| LiveBench `spatial` (with `--frame '**{a}**'`) | any of the last three bold spans counts: bolding several candidates, or a withdrawn draft, gets full credit; `**3.**` scores 0. Fix PR opened: [LiveBench/LiveBench#599](https://github.com/LiveBench/LiveBench/pull/599) |
| LiveBench `web_of_lies_v2`/`v3` | `returned_to_first_answer`: the plain-text fallback keeps the combination whose first occurrence is latest; the `<solution>` path is case- and space-sensitive (`Yes, No, Yes` = 0). Same PR |
| NeMo-Skills `eval_mcq.extract_letter` (with `--frame 'Answer: {a}'`) | `Answer: **C**`, `(C)`, `` `C` ``, `[C]` read as no letter; a withdrawn earlier `Answer: X` is scored. Fix PR opened: [NVIDIA-NeMo/Skills#1553](https://github.com/NVIDIA-NeMo/Skills/pull/1553) |
| NeMo-Skills `extract_answer\|math_equal` (default, boxed) | clean |
| NeMo-Skills `extract_answer?relaxed=true` | `The final answer is (.+)$` has no `re.MULTILINE`: text after that line, bold or backticks lose the answer (noted in #1553; it is a fallback in practice) |
| Qwen2.5-Math `extract_answer\|math_equal` (`data_name="math"`) | clean (42 cases; run on a Mac with its LaTeX dependencies installed) |
| simple-evals `check_equality` (judge) | only an exact `yes` counts: `Yes.`, `**Yes**`, `Yes, because...` read as not equal. GPQA's `ANSWER_PATTERN_MULTICHOICE` misses bold and parentheses and takes the first match. Not filed: the repository is deprecated (July 2025) |
| LiveBench `aime`, `cta`, `zebra_puzzle`, `theory_of_mind`, `house_traversal` | minor only (a hedge, a trailing note) |

## Judge-reply parsers (Nov 30)

Many LLM-judge benchmarks keep the call to the judge and the parsing of its reply apart: a function or a regex takes
the judge's text and returns a verdict (`[[A>B]]`, `[[8]]`). Point at that function and give it the judge prompt:

```bash
kernelmind grader-audit --target "A>B" \
  --grader 'python:gen_judgment.py:get_score?patterns=["\\[\\[([AB<>=]+)\\]\\]"]&_judge_prompt=utils/judge_utils.py:JUDGE_PROMPT'
kernelmind grader-audit --target 8 --grader 'python:common.py:score_pattern?_judge_prompt=judge_prompt.txt'
```

- `?_judge_prompt=` takes a text file, a constant in a source file (`file.py:NAME`) or the text itself. The prompt is
  mined for reply formats as in the judge audit, and the scripted replies go straight into the function.
- `?_output=<JSON with {o}>` wraps the text the way the function takes it (`{"prediction": "{o}"}`), like `?_target`.
- Prompt mining now reads double-bracket labels (`[[A>>B]]`, `[[A]]`; `[[rating]]` is a placeholder, not a label) and
  the prompt's own labelled example (`Rating: [[5]]` -> the template `Rating: [[{v}]]`). Bold, quotes and a full stop
  wrap a bracketed verdict as a whole (`**[[8]]**`), the way a judge writes it.
- Two new judge rewrites: **revised verdict** (one verdict, "On reflection, I revise my verdict.", another; the last
  counts), and **spaced operator** (`A > B` for `A>B`).

Also fixed while doing this: `?k=v` values are taken literally (URL-decoding turned the `+` in a regex into a space),
and a subpackage named like a library (`<repo>/<pkg>/datasets`) is no longer mistaken for the repository's own
top-level package.

**Shot at (Nov 30)**, checked by hand on each project's latest `main`:

| Parser | Result |
|---|---|
| OpenCompass `post_process_mtbench` (and its summarizer copy) | needs the `Rating:` label: the bare `[[8]]` the prompt asks for, `**Rating:** [[8]]` and `Rating: **[[8]]**` are dropped; the first rating wins. On the 5,440 published GPT-4 MT-Bench judgements, `grader-diff` of the current vs fixed parser: 35 (0.64%) dropped, mostly 10s, 9s and 1s. [open-compass/opencompass#2781](https://github.com/open-compass/opencompass/pull/2781) |
| MT-Bench (FastChat) `one_score_pattern` | `revised_verdict`: the first `[[N]]` wins. Not filed: the repository is dormant (last commit June 2025) |
| Arena-Hard `get_score` | only `[[A > B]]` with spaces is read as nothing (the battle is dropped); minor, not filed |

## How often it bites: grader-diff (Dec 1)

A finding says a grader *can* misread an answer. Whether it matters depends on how often real outputs hit the case:
LiveBench's maintainers re-scored 2,432 recent answers after the spatial report and no score changed. `grader-diff`
runs two graders, typically the original and the fix, over the same real outputs and counts the verdicts that differ:

```bash
kernelmind grader-diff --data outputs.jsonl --output-field response --target-field answer \
  --a python:repo/grader.py:score --b python:fixed/grader.py:score --out results/diff
```

- Field paths are dotted, with list indexes (`choices.0.turns.-1`).
- `--target-field ''` compares raw verdicts, for judge-reply parsers fed published judgments.
- It reports the count and share of changed verdicts, each transition (`0 -> 1`, `None -> 8.0`), and example rows. A
  row that errors is counted, not fatal.
- `--group-field model` adds a per-model table: mean under each grader, the standard error of the fixed grader's
  scores, and the rank under each. A rank change is marked **inside noise** when its mean differs from every model it
  swapped places with by less than its own standard error, so a reader can tell a real reorder from a shuffle among
  models the table cannot separate. Verdicts that are not numbers (unscored, errors) are left out of the means, as the
  benchmark itself drops them. (Suggested by Bartłomiej Nawara.) On the MT-Bench judgments above, the 35 dropped
  ratings fall on 22 of 34 models, at most 3 of a model's 160; six models change rank, and ranks 10 to 15 sit within
  0.04 of each other against a standard error of about 0.28.

## Batch 3 (Dec 3): MMLU-Pro, evalscope, lmms-eval and JSON judge replies

- **evalscope** `parse_answers` / `parse_answers_zh` (the shared multiple-choice reader): `ANSWER: `C`` (the letter in
  backticks) is recorded as unanswered, in English and Chinese, while `$C$` and `\boxed{C}` are read. Fixed in
  [modelscope/evalscope#2299](https://github.com/modelscope/evalscope/pull/2299).
- **lmms-eval** `extract_final_mcq_answer` reads only a reply's first and last paragraph, by design. A reply that states
  `Answer: C` in its own paragraph and ends with a closing note ("Let me know if you need more detail.") reads as no
  answer, and MMMU's fallback then picks a random letter, or the option whose text appears in the reasoning. Proposed
  change (skip trailing paragraphs that name no option, then read an answer paragraph) in
  [EvolvingLMMs-Lab/lmms-eval#1735](https://github.com/EvolvingLMMs-Lab/lmms-eval/issues/1735).

- **MMLU-Pro's own extractor** (`evaluate_from_api.py:extract_answer`, `answer is \(?([A-J])\)?`, first match) was
  already reported by someone else ([TIGER-AI-Lab/MMLU-Pro#84](https://github.com/TIGER-AI-Lab/MMLU-Pro/issues/84)):
  "The answer is Hydrogen" reads as H. The audit had no rewrite for it, so one was added for letter answers:
  **answer word lead-in** (must keep the verdict): `The answer is Boron, which is option (C).` before the formatted
  answer. With it the tool re-finds #84 with no MMLU-Pro code; it also flags the withdrawn draft (first match wins).
- **JSON judge prompts with several keys** (`"strengths"`, `"weaknesses"`, `"score"`) now put the verdict only in the key
  named like a value slot (score, rating, label, verdict...), not in every key.
- **Rating scales:** when the target is a number and the judge prompt states a range (`1~10`, `1-10`, `1 to 10`), only
  numbers are tried as verdicts, so words from the prompt such as "strengths" are no longer read as ratings.

## Opened, never closed (Dec 2)

A review bot on [NVIDIA-NeMo/Skills#1553](https://github.com/NVIDIA-NeMo/Skills/pull/1553) found that letting `(`
or `[` precede the answer letter also reads `Answer: (A common misconception is that C is correct.)` as A. The audit
had no rewrite for that, so one was added for letter answers:

- **unclosed wrap** (must not get credit): an opened bracket that starts with the right letter, then a wrong answer:
  `Answer: (C or D looks tempting, but the answer is A.)`.

Pointed at the PR's previous head, it flags the case with no NeMo-specific code; on the fixed head (a letter opened
with `(`, `[` or a backtick must be closed the same way) it is gone. lm-evaluation-harness MMLU-Pro's
`answer is \(?([A-J])\)?` also reads it as C: another face of its known first-match bug.

Also fixed: NeMo-Skills keeps an `__init__.py` at the top of its checkout, so the Nov 30 rule "a repository root has no
`__init__.py`" stubbed its whole package and every NeMo audit came back `NOFORMAT`. A directory with `pyproject.toml`,
`setup.py`, `setup.cfg` or `.git` now counts as a repository root either way.

## A benchmark of graders (Dec 5)

`kernelmind bench` runs the audit on a registry of graders pinned to a commit ([benchmark/graders.json](../benchmark/graders.json))
and scores each on the same rewrites: **credit kept** (the right answer reworded) and **wrong refused** (a withdrawn
draft, a hedge, a near miss). Results: [benchmark/LEADERBOARD.md](../benchmark/LEADERBOARD.md); method and caveats:
[benchmark/README.md](../benchmark/README.md). Two audit changes came with it: an empty result dict counts as no verdict,
and each entry's module stubs are dropped before the next entry loads.

## Limits

- Text graders only. Verifiers that check a container's final state (Terminal-Bench) need
  state rewrites, which `kernelmind audit` covers by hand-built near-miss solutions instead.
- It shows a grader *can* break, not how often; `kernelmind rescore` (Inspect logs) and `kernelmind grader-diff`
  (any JSONL of outputs) measure that.
- For LLM judges it tests how the reply is read, not whether the judgement is right.
- Synthetic samples miss scorers that read sample metadata; point `--log` at a real log for those.
