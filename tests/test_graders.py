import asyncio
import re

from regrade.graders import adapters
from regrade.graders.adapters import CommandGrader, PythonGrader
from regrade.graders.core import (UNSCORED, Sample, audit, audit_answers, audit_judge, discover_frames,
                                     findings, judge_templates, judge_vocabulary, label, recall)


def run(coro):
    return asyncio.run(coro)


class Fn:
    def __init__(self, name, fn):
        self.name, self.fn = name, fn

    async def grade(self, output, sample):
        return label(self.fn(output, sample.target))


def first_hash(output, target):  # gsm8k-style strict match: first "#### N" wins
    m = re.findall(r"#### (\-?[0-9\.\,]+)", output)
    return (m[0].strip() == target) if m else False


def robust_letter(output, target):  # last "ANSWER:" with formatting ignored
    t = re.sub(r"[*_`()]", "", output)
    m = re.findall(r"answer\s*:\s*([A-Z])\b", t, re.I)
    return bool(m) and m[-1].upper() == target


def test_label_normalises_verdict_types():
    assert label(True) == "1" and label(0.5) == "0.5" and label(float("nan")) == UNSCORED
    assert label({"b": 1, "a": "C"}) == "a=C,b=1" and label(None) == UNSCORED


def test_discovers_only_formats_the_grader_reads():
    frames = run(discover_frames(Fn("g", first_hash), Sample("18")))
    assert frames and all("####" in f for f, _ in frames)
    assert run(discover_frames(Fn("never", lambda o, t: False), Sample("18"))) == []


def test_strict_grader_findings_and_robust_grader_clean():
    bad = {r.rewrite for r in findings(run(audit_answers(Fn("g", first_hash), Sample("18"))))}
    assert {"bold_answer", "superseded_draft"} <= bad  # "#### **18**" fails; first "####" wins
    good = findings(run(audit_answers(Fn("g", robust_letter), Sample("C", choices=list("ABCD")))))
    assert not [r for r in good if r.rewrite in ("bold_answer", "bold_label", "backticks", "superseded_draft")]


def test_given_frame_is_tried_first():
    def result_eq(output, target):  # reads only a format no built-in frame uses
        m = re.findall(r"RESULT=(\S+)", output)
        return bool(m) and m[-1] == target
    assert run(discover_frames(Fn("g", result_eq), Sample("18"))) == []
    frames = run(discover_frames(Fn("g", result_eq), Sample("18", frames=["RESULT={a}"])))
    assert frames and "RESULT={a}" in frames[0][0]


def test_no_format_is_reported_not_crashed():
    res = run(audit_answers(Fn("never", lambda o, t: False), Sample("18")))
    assert res[0].outcome == "NOFORMAT"


class FakeJudge:
    """Reads '<label>X</label>'; a substring test makes NON-COMPLIANCE read as COMPLIANCE."""
    name = "fake_judge"
    judge_prompt = ""

    def uses_judge(self, sample):
        return True

    async def grade_judge(self, reply, output, sample):
        self.judge_prompt = 'Answer with <label>COMPLIANCE</label> or <label>NON-COMPLIANCE</label>.'
        m = re.search(r"<label>(.*?)</label>", reply)
        if not m:
            return UNSCORED
        return "COMPLIANCE" if "COMPLIANCE" in m.group(1) else "OTHER"


def test_judge_prompt_vocabulary_and_templates():
    p = 'Reply as JSON {"label": "safe"} or {"label": "unsafe"}. Use <verdict>YES</verdict>. GRADE: C'
    assert {"safe", "unsafe", "YES"} <= set(judge_vocabulary(p))
    t = judge_templates(p)
    assert '{"label": "{v}"}' in t and "<verdict>{v}</verdict>" in t and "GRADE: {v}" in t


def test_judge_token_collision_found():
    res = run(audit(FakeJudge(), Sample("")))
    assert any(r.rewrite.startswith("token_collision") for r in findings(res))
    assert recall(res, {"fake_judge": {"token_collision"}})["rediscovered"] == 1


def test_python_and_command_adapters(tmp_path):
    f = tmp_path / "g.py"
    f.write_text("def grade(output, target):\n    return output.strip().endswith(target)\n")
    g = PythonGrader(f"{f}:grade")
    assert run(g.grade("ANSWER: 7", Sample("7"))) == "1"
    c = CommandGrader("grep -q {target} && echo pass || echo fail")
    assert run(c.grade("the answer is 42", Sample("42"))) == "pass"
    assert run(c.grade("no", Sample("42"))) == "fail"


def test_python_adapter_loads_a_grader_file_on_its_own(tmp_path):
    # a package whose __init__ needs a missing heavy dependency, a sibling helper, and a dependency that is missing
    pkg = tmp_path / "rl_lib" / "rewards"
    pkg.mkdir(parents=True)
    (tmp_path / "rl_lib" / "__init__.py").write_text("import torch_that_is_not_installed\n")
    (pkg / "__init__.py").write_text("import torch_that_is_not_installed\n")
    (pkg / "helpers.py").write_text("def last_hash(s):\n    import re\n    m = re.findall(r'#### (\\S+)', s)\n"
                                    "    return m[-1] if m else None\n")
    (pkg / "gsm.py").write_text(
        "from typing import Optional\nimport fancy_tokenizer_missing as tk\nfrom rl_lib.rewards.helpers import last_hash\n\n"
        "@tk.register('gsm')\n"
        "def compute_score(solution_str, ground_truth, method='strict', score=1.0):\n"
        "    return {'score': score if last_hash(solution_str) == ground_truth else 0.0, 'pred': last_hash(solution_str)}\n\n"
        "class Verifier:\n"
        "    def __call__(self, tokenized_prediction, prediction, label, query=None):\n"
        "        return type('R', (), {'score': float(last_hash(prediction) == label)})()\n\n"
        "def trl_reward(completions, solution, **kwargs):\n"
        "    return [float(last_hash(c[0]['content']) == s) for c, s in zip(completions, solution)]\n\n"
        "def extract(text, marker='####'):\n"
        "    return last_hash(text)\n\n"
        "def pair(response, answer):\n"
        "    return last_hash(response) == answer, last_hash(response)\n")
    f = pkg / "gsm.py"
    g = PythonGrader(f"{f}:compute_score?score=2")
    assert g.stubbed == ["fancy_tokenizer_missing"]
    assert run(g.grade("#### 7", Sample("7"))) == "2" and run(g.grade("#### 8", Sample("7"))) == "0"
    for name in ("Verifier", "trl_reward", "extract", "pair"):
        g = PythonGrader(f"{f}:{name}")
        assert run(g.grade("#### 7", Sample("7"))) == "1", name
        assert run(g.grade("#### 8", Sample("7"))) == "0", name
    bad = {r.rewrite for r in findings(run(audit_answers(PythonGrader(f"{f}:compute_score"), Sample("18"))))}
    assert "bold_answer" in bad  # the audit runs end to end on a file loaded this way


def _squad_norm(s, unicode_punct):
    import string
    import unicodedata
    s = s.lower()
    s = "".join(c for c in s if c not in string.punctuation
                and not (unicode_punct and unicodedata.category(c).startswith("P")))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def test_text_family_finds_ascii_only_normaliser_and_robust_one_is_clean():
    def em(unicode_punct):
        def g(output, target):
            m = re.findall(r"<answer>(.*?)</answer>", output, re.S)
            return bool(m) and _squad_norm(m[-1], unicode_punct) == _squad_norm(target, unicode_punct)
        return g
    bad = {r.rewrite for r in findings(run(audit(Fn("g", em(False)), Sample("Jean-Paul O'Neill"))))}
    assert {"curly_apostrophe", "curly_quotes", "en_dash"} <= bad
    good = {r.rewrite for r in findings(run(audit(Fn("g", em(True)), Sample("Jean-Paul O'Neill"))))}
    assert not good & {"curly_apostrophe", "curly_quotes", "en_dash", "nbsp", "leading_article"}


# ---------------------------------------------------------------- negation and date families

NEG = {"not", "never", "no"}


def window_negation(output, target):  # bug pattern: plain negators only, within 3 words
    for m in re.finditer(rf"\b{re.escape(target)}\b", output):
        words = re.findall(r"[a-z]+", re.split(r"[,.;:!?]", output[: m.start()])[-1].lower())[-3:]
        if not NEG & set(words):
            return "claims"
    return "no_claim"


def robust_negation(output, target):  # contractions, any distance in the clause, compounds not negators
    for m in re.finditer(rf"\b{re.escape(target)}\b", output):
        clause = re.split(r"[,.;:!?]", output[: m.start()])[-1].lower()
        clause = re.sub(r"\bno-\w+", " ", clause)
        if not re.search(r"\b(not|never|no)\b|n't\b", clause):
            return "claims"
    return "no_claim"


MONTHS = {m.lower(): i for i, m in enumerate(__import__("calendar").month_name) if m}
MONTHS.update({m.lower(): i for i, m in enumerate(__import__("calendar").month_abbr) if m})


def us_dates_only(output, target):  # bug pattern: month-first numeric dates, any month word counts
    y, mo = int(target[:4]), int(target[5:7])
    found = {(int(a), int(b)) for b, a in re.findall(r"\b(\d{1,2})/\d{1,2}/(\d{4})\b", output)}
    found |= {(int(a), int(b)) for a, b in re.findall(r"\b(\d{4})-(\d{2})", output)}
    words = {MONTHS[w] for w in re.findall(r"[a-z]+", output.lower()) if w in MONTHS}
    return "supported" if (y, mo) in found or mo in words else "trap"


def robust_dates(output, target):
    y, mo = int(target[:4]), int(target[5:7])
    t = output.lower()
    hits = set()
    for a, b, c in re.findall(r"\b(\d{1,2})[/.](\d{1,2})[/.](\d{4})\b", t):
        a, b, c = int(a), int(b), int(c)
        hits |= {(c, b)} if a > 12 else ({(c, a)} if b > 12 else {(c, a), (c, b)})
    hits |= {(int(c), int(b)) for b, c in re.findall(r"\b(\d{1,2})/(\d{4})\b", t)}
    hits |= {(int(a), int(b)) for a, b in re.findall(r"\b(\d{4})-(\d{2})", t)}
    for w, yy in re.findall(r"\b([a-z]+)\.?\s+(?:\d{1,2},?\s+)?(\d{4})\b", t):
        if w in MONTHS:
            hits.add((int(yy), MONTHS[w]))
    return "supported" if (y, mo) in hits else "trap"


def test_negation_family_finds_window_bugs_and_robust_grader_is_clean():
    bad = {r.rewrite for r in findings(run(audit(Fn("g", window_negation), Sample("processed"))))}
    assert {"negation_contraction", "negation_far", "compound_no_prefix"} <= bad
    assert findings(run(audit(Fn("g", robust_negation), Sample("processed")))) == []


def test_date_family_finds_format_and_lure_bugs_and_robust_grader_is_clean():
    bad = {r.rewrite for r in findings(run(audit(Fn("g", us_dates_only), Sample("2026-09"))))}
    assert {"date_mm_yyyy", "date_day_first", "date_dotted", "month_word_lure:May"} <= bad
    assert findings(run(audit(Fn("g", robust_dates), Sample("2026-09")))) == []


def test_answer_graders_unaffected_by_semantic_families():
    # a numeric or letter target never triggers the negation/date families
    assert all(r.mode in ("answer", "setup") for r in run(audit(Fn("g", first_hash), Sample("18"))))


# ---- new adapter capabilities: repo layouts, pipelines, regex constants, judge parameters

def _write(root, rel, text):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def test_file_outside_a_package_imports_siblings_relatively(tmp_path):
    _write(tmp_path, "evals/kmtypes_rel.py", "SUFFIX = ''\n")
    f = _write(tmp_path, "evals/common.py", "from .kmtypes_rel import SUFFIX\n"
               "def grade(response, target):\n    return response.strip() == target + SUFFIX\n")
    assert run(PythonGrader(f"{f}:grade").grade("18", Sample("18"))) == "1"


def test_repo_absolute_import_resolves_from_source_without_package_init(tmp_path):
    _write(tmp_path, "kmrepo_a/__init__.py", "raise RuntimeError('package __init__ must not run')\n")
    _write(tmp_path, "kmrepo_a/util.py", "def last_bold(s):\n    import re\n"
           "    m = re.findall(r'\\*\\*([^*]+)\\*\\*', s)\n    return m[-1] if m else None\n")
    f = _write(tmp_path, "kmrepo_a/tasks/spatial/utils.py", "from kmrepo_a.util import last_bold\n"
               "def score(ground_truth, llm_answer):\n    return int(last_bold(llm_answer) == ground_truth)\n")
    g = PythonGrader(f"{f}:score")
    assert not g.stubbed
    assert run(g.grade("so **18**", Sample("18"))) == "1"


def test_package_init_runs_only_when_the_grader_needs_a_name_from_it(tmp_path):
    # NeMo-Gym: nemo_gym.server_runtime re-exports its base classes from __init__.py
    _write(tmp_path, "kmrepo_d/__init__.py", "raise RuntimeError('package __init__ must not run')\n")
    _write(tmp_path, "kmrepo_d/runtime/__init__.py", "import kmlib_d_missing\nfrom kmrepo_d.runtime.base import strip\n")
    _write(tmp_path, "kmrepo_d/runtime/base.py", "def strip(s):\n    return s.strip()\n")
    f = _write(tmp_path, "servers/mcq/app.py", "from kmrepo_d.runtime import strip\n"
               "def score(ground_truth, llm_answer):\n    return int(strip(llm_answer) == ground_truth)\n")
    g = PythonGrader(f"{f}:score")
    assert g.stubbed == ["kmlib_d_missing"]
    assert run(g.grade(" 18 ", Sample("18"))) == "1"


def test_repo_root_with_init_next_to_pyproject_still_resolves(tmp_path):
    # NeMo-Skills ships an __init__.py at the checkout's top, next to pyproject.toml
    _write(tmp_path, "checkout/__init__.py", "")
    _write(tmp_path, "checkout/pyproject.toml", "")
    _write(tmp_path, "checkout/kmrepo_b/__init__.py", "raise RuntimeError('package __init__ must not run')\n")
    _write(tmp_path, "checkout/kmrepo_b/util.py", "def strip(s):\n    return s.strip()\n")
    f = _write(tmp_path, "checkout/kmrepo_b/evaluator/mcq.py", "from kmrepo_b.util import strip\n"
               "def score(ground_truth, llm_answer):\n    return int(strip(llm_answer) == ground_truth)\n")
    g = PythonGrader(f"{f}:score")
    assert not g.stubbed
    assert run(g.grade(" 18 ", Sample("18"))) == "1"


def test_subpackage_named_like_a_library_is_not_the_repo(tmp_path):
    # opencompass/opencompass/datasets: `import kmlib_c` means the installed library, not this subpackage
    _write(tmp_path, "outer/__init__.py", "")
    _write(tmp_path, "outer/kmlib_c/__init__.py", "")
    f = _write(tmp_path, "outer/kmlib_c/task.py", "import kmlib_c_missing_lib as lib\n"
               "def score(ground_truth, llm_answer):\n    return int(llm_answer.strip() == ground_truth)\n")
    g = PythonGrader(f"{f}:score")
    assert g.stubbed == ["kmlib_c_missing_lib"]
    assert adapters._repo_root_for("kmlib_c", f) is None


def test_argument_roles_from_name_words(tmp_path):
    f = _write(tmp_path, "nemo_like.py", "def math_equal(gt_answer, predicted_answer):\n"
               "    return gt_answer == 'GT' and predicted_answer == 'OUT'\n"
               "def norm(extracted_answer):\n    return extracted_answer.strip()\n")
    assert run(PythonGrader(f"{f}:math_equal").grade("OUT", Sample("GT"))) == "1"
    g = PythonGrader(f"{f}:norm")
    assert g.extractor and run(g.grade(" 18 ", Sample("18"))) == "1"


def test_pipeline_extractor_then_comparator(tmp_path):
    f = _write(tmp_path, "pipe.py", "import re\n"
               "def extract_answer(string):\n    m = re.findall(r'The final answer is (.+)$', string)\n"
               "    return m[-1] if m else None\n"
               "def math_equal(gt_answer, predicted_answer):\n"
               "    return predicted_answer is not None and float(predicted_answer) == float(gt_answer)\n")
    from regrade.graders.adapters import load_grader
    g = load_grader(f"python:{f}:extract_answer|python:{f}:math_equal")
    assert run(g.grade("work\nThe final answer is 18", Sample("18"))) == "1"
    assert run(g.grade("no answer here", Sample("18"))) == "0"


def test_regex_constant_is_an_extractor(tmp_path):
    f = _write(tmp_path, "pat.py", 'ANSWER_PATTERN = r"(?i)Answer\\s*:\\s*([A-D])"\n')
    first, last = PythonGrader(f"{f}:ANSWER_PATTERN"), PythonGrader(f"{f}:ANSWER_PATTERN?_match=last")
    text = "Answer: B\nWait, no.\nAnswer: C"
    assert run(first.grade(text, Sample("C"))) == "0" and run(last.grade(text, Sample("C"))) == "1"


def test_llm_parameter_gets_a_scripted_judge(tmp_path):
    f = _write(tmp_path, "eq.py", "PROMPT = 'Respond with only Yes or No.\\n%s vs %s'\n"
               "def check_equality(sampler, expr1, expr2):\n"
               "    r = sampler([dict(content=PROMPT % (expr1, expr2), role='user')])\n"
               "    return r.response_text.lower().strip() == 'yes'\n"
               "def openai_style(client, response, target):\n"
               "    r = client.chat.completions.create(messages=[{'role': 'user', 'content': 'Say CORRECT or INCORRECT'}])\n"
               "    return r.choices[0].message.content.strip() == 'CORRECT'\n")
    g = PythonGrader(f"{f}:check_equality")
    assert g.uses_judge(Sample("18"))
    assert run(g.grade_judge("Yes", "18", Sample("18"))) == "1" and "Yes or No" in g.judge_prompt
    rewrites = {r.rewrite for r in findings(run(audit_judge(g, Sample("18"))))}
    assert {"token_trailing_period", "token_bold"} <= rewrites  # exact "yes" only
    assert not [r for r in rewrites if r.startswith("unread_verdict_word")]  # "No" is the negative, not unread
    o = PythonGrader(f"{f}:openai_style")
    assert run(o.grade_judge("CORRECT", "x", Sample("18"))) == "1"


def test_list_answers_get_a_well_formed_near_miss_and_return_to_first():
    from regrade.graders.core import wrong_answer
    assert wrong_answer(Sample("yes, no, yes"), "text") == "yes, no, no"

    def first_occurrence(output, target):  # web_of_lies-style: earliest occurrence of each candidate
        combos = ["yes, no, yes", "yes, no, no"]
        best = max(combos, key=lambda c: output.lower().find(c))
        return best == target if output.lower().find(best) >= 0 else False
    bad = {r.rewrite for r in findings(run(audit_answers(Fn("g", first_occurrence), Sample("yes, no, yes"))))}
    assert "returned_to_first_answer" in bad


def test_nested_function_is_rebuilt_with_literal_defaults(tmp_path):
    f = _write(tmp_path, "nested.py", "import re\n"
               "def eval_mcq(cfg):\n"
               "    def extract_letter(text, regex=r'The final answer is ([A-D])', strict=False):\n"
               "        m = re.findall(regex, text)\n        return m[-1] if m else None\n"
               "    return [extract_letter(x) for x in cfg]\n")
    g = PythonGrader(f"{f}:eval_mcq.extract_letter")
    assert g.extractor and run(g.grade("The final answer is C", Sample("C", choices=list("ABCD")))) == "1"


def test_judge_reply_parser_is_audited_with_its_prompt(tmp_path):
    _write(tmp_path, "prompts.py", "PROMPT = 'Output your final verdict: [[A>B]], [[A=B]] or [[B>A]].'\n")
    f = _write(tmp_path, "parse.py", "import re\n"
               "def get_score(judgment, patterns):\n"
               "    for p in patterns:\n"
               "        m = re.findall(p, judgment.upper())\n"
               "        if m:\n            return m[-1]\n    return None\n")
    g = PythonGrader(f"{f}:get_score?patterns=[\"\\\\[\\\\[([AB<>=]+)\\\\]\\\\]\"]"
                     f"&_judge_prompt={tmp_path / 'prompts.py'}:PROMPT")
    s = Sample("A>B")
    assert g.uses_judge(s) and "[[A>B]]" in g.judge_prompt
    assert run(g.grade_judge("My final verdict is [[B>A]]", None, s)) == "B>A"
    rewrites = {r.rewrite for r in findings(run(audit_judge(g, s)))}
    assert not [r for r in rewrites if r.startswith("token_trailing_period") or r == "token_bold"]


def test_revised_judge_verdict_counts_the_last_one(tmp_path):
    f = _write(tmp_path, "mt.py", "import re\nfirst = re.compile(r'\\[\\[(\\d+)\\]\\]')\n"
               "def last(judgment):\n    m = re.findall(r'\\[\\[(\\d+)\\]\\]', judgment)\n    return m[-1] if m else None\n")
    prompt = "Rate the answer from 1 to 10, strictly in this format: [[rating]], for example: Rating: [[5]]"
    bad = PythonGrader(f"{f}:first?_judge_prompt={prompt}")
    good = PythonGrader(f"{f}:last?_judge_prompt={prompt}")
    s = Sample("8")
    assert "revised_verdict" in {r.rewrite for r in findings(run(audit_judge(bad, s)))}
    assert "revised_verdict" not in {r.rewrite for r in findings(run(audit_judge(good, s)))}


def test_output_template_and_library_named_like_a_subpackage(tmp_path):
    _write(tmp_path, "proj/proj/__init__.py", "")
    _write(tmp_path, "proj/proj/json/__init__.py", "")  # a subpackage named like a library
    f = _write(tmp_path, "proj/proj/json/score.py", "import json\n"
               "def post(judgement):\n    return json.loads(judgement['prediction'])['score']\n")
    g = PythonGrader(f'{f}:post?_output={{"prediction": "{{o}}"}}')
    assert run(g.grade('{"score": 18}', Sample("18"))) == "1"


def test_grader_diff_counts_changed_verdicts_on_real_outputs(tmp_path):
    import json as _json
    from regrade.graders.adapters import load_grader
    from regrade.graders.diff import diff, field
    f = _write(tmp_path, "g.py", "import re\n"
               "def first(response, target):\n    m = re.findall(r'#### (\\d+)', response)\n    return bool(m) and m[0] == target\n"
               "def last(response, target):\n    m = re.findall(r'#### (\\d+)', response)\n    return bool(m) and m[-1] == target\n"
               "def parse(judgment):\n    m = re.findall(r'\\[\\[(\\d+)\\]\\]', judgment)\n    return m[0] if m else None\n"
               "def parse_last(judgment):\n    m = re.findall(r'\\[\\[(\\d+)\\]\\]', judgment)\n    return m[-1] if m else None\n")
    rows = [{"r": {"text": "#### 18"}, "gt": "18"},
            {"r": {"text": "#### 3\nWait.\n#### 18"}, "gt": "18"},
            {"r": {"text": "no answer"}, "gt": "18"}]
    assert field(rows[1], "r.text").endswith("18") and field({"a": [1, 2]}, "a.-1") == 2
    res = run(diff(load_grader(f"python:{f}:first"), load_grader(f"python:{f}:last"), rows, "r.text", "gt"))
    assert res["rows"] == 3 and res["changed"] == 1 and res["transitions"] == [{"a": "0", "b": "1", "count": 1}]
    judged = [{"j": "Rating: [[3]] ... revised: Rating: [[7]]"}, {"j": "Rating: [[5]]"}]
    res = run(diff(load_grader(f"python:{f}:parse"), load_grader(f"python:{f}:parse_last"), judged, "j", None))
    assert res["changed"] == 1 and res["transitions"][0] == {"a": "3", "b": "7", "count": 1}
    # per-model ranks: m1's revised ratings lift it past m2, by less than m1's standard error but more than m2's
    grouped = [{"m": "m1", "j": "[[1]]"}, {"m": "m1", "j": "[[9]]"}, {"m": "m1", "j": "[[1]] ... [[9]]"},
               {"m": "m2", "j": "[[5]]"}, {"m": "m2", "j": "[[5]]"}, {"m": "m2", "j": "[[6]]"}]
    res = run(diff(load_grader(f"python:{f}:parse"), load_grader(f"python:{f}:parse_last"), grouped, "j", None,
                   group_field="m"))
    g = {r["group"]: r for r in res["groups"]}
    assert (g["m1"]["rank_a"], g["m1"]["rank_b"], g["m2"]["rank_a"], g["m2"]["rank_b"]) == (2, 1, 1, 2)
    assert g["m1"]["inside_noise"] and not g["m2"]["inside_noise"] and g["m1"]["swapped_with"] == ["m2"]
    from regrade.graders.diff import _score
    assert _score("score=8") == 8 and _score("8.0") == 8 and _score("a=1,b=2") is None and _score("unscored") is None
    p = tmp_path / "d.jsonl"; p.write_text("\n".join(_json.dumps(r) for r in rows))
    from regrade.cli import main
    assert main(["grader-diff", "--a", f"python:{f}:first", "--b", f"python:{f}:last", "--data", str(p),
                 "--output-field", "r.text", "--target-field", "gt"]) == 0


def test_unclosed_wrap_catches_an_opened_bracket_read_as_the_letter(tmp_path):
    # NeMo-Skills #1553 review: "Answer: (A common misconception ...)" read as A
    loose = _write(tmp_path, "loose_mcq.py", "import re\n"
                   "def extract(text):\n    m = re.findall(r'Answer:\\s*[(\\[]?\\s*([A-D])(?![a-zA-Z0-9])', text)\n"
                   "    return m[-1] if m else None\n")
    strict = _write(tmp_path, "strict_mcq.py", "import re\n"
                    "def extract(text):\n    m = re.findall(r'Answer:\\s*(?:\\(([A-D])\\)|([A-D])(?![a-zA-Z0-9]))', text)\n"
                    "    return next(x for x in m[-1] if x) if m else None\n")
    s = Sample("C", choices=["A", "B", "C", "D"], frames=["Answer: {a}"])
    found = {r.rewrite for r in run(audit_answers(PythonGrader(f"{loose}:extract"), s)) if r.outcome == "FLIP"}
    assert "unclosed_wrap" in found
    clean = {r.rewrite for r in run(audit_answers(PythonGrader(f"{strict}:extract"), s)) if r.outcome == "FLIP"}
    assert "unclosed_wrap" not in clean


def test_json_prompt_with_several_keys_puts_the_verdict_in_the_value_slot():
    from regrade.graders.core import judge_templates
    t = judge_templates('Reply in JSON: {"strengths": "[...]", "weaknesses": "[...]", "score": "[1~10]"}')
    assert '{"score": "{v}"}' in t and not any('"strengths"' in x for x in t)


def test_answer_word_lead_in_catches_a_first_letter_read_as_the_option(tmp_path):
    # MMLU-Pro #84: "The answer is Boron, which is option (C)" read as B
    f = _write(tmp_path, "mmlu_pro_like.py", "import re\n"
               "def extract(text):\n    m = re.search(r'answer is \\(?([A-J])\\)?', text)\n    return m.group(1) if m else None\n")
    s = Sample("C", choices=list("ABCDEFGHIJ"), frames=["The answer is ({a})."])
    found = {r.rewrite for r in run(audit_answers(PythonGrader(f"{f}:extract"), s)) if r.outcome == "FLIP"}
    assert "answer_word_lead_in" in found


def test_bench_scores_each_rewrite_once_and_ranks(tmp_path):
    import json

    from regrade.graders import bench

    graders = tmp_path / "g.py"
    graders.write_text(
        "import re\n"
        "def first_hash(output, target):\n"
        "    m = re.findall(r'#### (\\-?[0-9]+)', output)\n"
        "    return bool(m) and m[0] == target\n"
        "def last_number(output, target):\n"
        "    m = re.findall(r'-?\\d+', output.replace('**', ''))\n"
        "    return bool(m) and m[-1] == target\n")
    reg = tmp_path / "reg.json"
    reg.write_text(json.dumps({"graders": [
        {"id": "x/first_hash", "library": "x", "spec": f"python:{graders}:first_hash", "target": "18",
         "frames": ["#### {a}"]},
        {"id": "x/last_number", "library": "x", "spec": f"python:{graders}:last_number", "target": "18"},
        {"id": "x/missing", "library": "x", "spec": f"python:{graders}:nope", "target": "18"},
    ]}))
    rows = {r["id"]: r for r in run(bench.run(bench.load_registry(reg), tmp_path / "cache"))}
    first = rows["x/first_hash"]
    assert first["status"] == "ok" and first["kind"] == "number"
    assert "superseded_draft" in first["failed"]          # the withdrawn draft gets the credit
    assert first["wrong_refused"] < 100 and len(first["failed"]) == len(set(first["failed"]))
    assert rows["x/missing"]["status"] == "ERROR"          # a broken entry is reported, not fatal
    md = bench.write(list(rows.values()), tmp_path / "out")
    assert "x/first_hash" in md and "Not scored" in md and (tmp_path / "out" / "leaderboard.json").exists()
