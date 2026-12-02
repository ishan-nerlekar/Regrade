"""Two graders on the same real outputs: how many verdicts change.

`grader-audit` shows that a grader *can* misread an answer; this measures how often it does on real model outputs,
by running the original grader and a fixed one (or any two graders) over a JSONL file of outputs. Rows without a
target suit judge-reply parsers: their raw verdicts are compared.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .core import ERROR, Sample, label


def field(row: Any, path: str) -> Any:
    """`a.b.0.-1`: keys and list indexes; None when the path is missing."""
    cur = row
    for part in path.split("."):
        if isinstance(cur, list):
            try:
                cur = cur[int(part)]
            except (ValueError, IndexError):
                return None
        elif isinstance(cur, dict):
            cur = cur.get(part)
        else:
            return None
    return cur


async def verdict(g, output: Any, sample: Sample) -> str:
    try:
        if getattr(g, "extractor", False) and not sample.target:
            return label(await g.extract(output, sample))  # a parser with nothing to compare to: its raw result
        return await g.grade(output, sample)
    except Exception as e:  # one bad row must not stop the run; it is counted as an error
        return f"{ERROR}{type(e).__name__}: {e}"[:200]


def _score(verdict: str) -> float | None:
    """A verdict as a number: "8.0", or a one-key result such as "score=8"."""
    try:
        return float(verdict.split("=", 1)[1] if verdict.count("=") == 1 and "," not in verdict else verdict)
    except ValueError:
        return None  # unscored, an error or a label: left out of the group's mean, as the benchmark drops it


def ranks(scores_a: dict, scores_b: dict) -> list[dict]:
    """Per-group mean under A and B, B's standard error, rank under each, and whether a rank change stays
    inside the noise: B's means for this group and every group it swapped places with differ by less than its SE."""
    groups = [g for g in scores_b if len(scores_b[g]) > 1 and scores_a.get(g)]
    mean_a = {g: statistics.fmean(scores_a[g]) for g in groups}
    mean_b = {g: statistics.fmean(scores_b[g]) for g in groups}
    se = {g: statistics.stdev(scores_b[g]) / len(scores_b[g]) ** 0.5 for g in groups}
    order_a = sorted(groups, key=lambda g: -mean_a[g])
    order_b = sorted(groups, key=lambda g: -mean_b[g])
    out = []
    for g in order_b:
        ra, rb = order_a.index(g) + 1, order_b.index(g) + 1
        passed = [x for x in groups if x != g and (mean_a[x] < mean_a[g]) != (mean_b[x] < mean_b[g])]
        out.append({"group": g, "n": len(scores_b[g]), "mean_a": mean_a[g], "mean_b": mean_b[g], "se_b": se[g],
                    "rank_a": ra, "rank_b": rb, "swapped_with": passed,
                    "inside_noise": bool(passed) and all(abs(mean_b[g] - mean_b[x]) < se[g] for x in passed)})
    return out


async def diff(a, b, rows: list[dict], output_field: str, target_field: str | None,
               choices_field: str | None = None, examples: int = 5, group_field: str | None = None) -> dict:
    changed, errors, n = Counter(), 0, 0
    shown: list[dict] = []
    scores_a, scores_b = defaultdict(list), defaultdict(list)
    for i, row in enumerate(rows):
        output = field(row, output_field)
        if output is None:
            continue
        target = field(row, target_field) if target_field else None
        choices = field(row, choices_field) if choices_field else None
        s = Sample("" if target is None else str(target), choices=choices, id=str(row.get("id", i)))
        va, vb = await verdict(a, output, s), await verdict(b, output, s)
        n += 1
        errors += va.startswith(ERROR) or vb.startswith(ERROR)
        if group_field:
            g = str(field(row, group_field))
            for scores, v in ((scores_a, _score(va)), (scores_b, _score(vb))):
                if v is not None:
                    scores[g].append(v)
        if va != vb:
            changed[(va, vb)] += 1
            if len(shown) < examples:
                shown.append({"row": s.id, "a": va, "b": vb, "target": s.target, "output_tail": str(output)[-300:]})
    return {"rows": n, "changed": sum(changed.values()), "errors": errors,
            "transitions": [{"a": va, "b": vb, "count": c} for (va, vb), c in changed.most_common()],
            "examples": shown, "groups": ranks(scores_a, scores_b) if group_field else []}


def load_rows(path: str, limit: int | None = None) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def report(result: dict, a_name: str, b_name: str, out_dir: Path | None = None) -> str:
    rate = result["changed"] / result["rows"] if result["rows"] else 0.0
    lines = [f"A: {a_name}", f"B: {b_name}",
             f"{result['changed']} of {result['rows']} verdicts differ ({rate:.2%}); {result['errors']} rows errored.",
             "", "| A | B | rows |", "|---|---|---|"]
    lines += [f"| {t['a']} | {t['b']} | {t['count']} |" for t in result["transitions"]]
    if result["groups"]:
        moved = [r for r in result["groups"] if r["rank_a"] != r["rank_b"]]
        summary = (f"{len(moved)} of {len(result['groups'])} groups change rank; {sum(r['inside_noise'] for r in moved)}"
                   " of those stay within one standard error of every group they swap with.")
        lines += ["", summary, "", "| group | n | mean A | mean B | SE (B) | rank A -> B | |",
                  "|---|---|---|---|---|---|---|"]
        lines += [f"| {r['group']} | {r['n']} | {r['mean_a']:.3f} | {r['mean_b']:.3f} | {r['se_b']:.2f} | "
                  f"{r['rank_a']} -> {r['rank_b']} | "
                  f"{'' if r['rank_a'] == r['rank_b'] else 'inside noise' if r['inside_noise'] else 'outside noise'} |"
                  for r in result["groups"]]
    for ex in result["examples"]:
        lines += ["", f"row {ex['row']}: A={ex['a']} B={ex['b']} target={ex['target']!r}", f"  ...{ex['output_tail']!r}"]
    md = "\n".join(lines) + "\n"
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "diff.json").write_text(json.dumps(result, indent=1))
        (out_dir / "diff.md").write_text(md)
    return md
