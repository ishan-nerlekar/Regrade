"""Two graders on the same real outputs: how many verdicts change.

`grader-audit` shows that a grader *can* misread an answer; this measures how often it does on real model outputs,
by running the original grader and a fixed one (or any two graders) over a JSONL file of outputs. Rows without a
target suit judge-reply parsers: their raw verdicts are compared.
"""

from __future__ import annotations

import json
from collections import Counter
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


async def diff(a, b, rows: list[dict], output_field: str, target_field: str | None,
               choices_field: str | None = None, examples: int = 5) -> dict:
    changed, errors, n = Counter(), 0, 0
    shown: list[dict] = []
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
        if va != vb:
            changed[(va, vb)] += 1
            if len(shown) < examples:
                shown.append({"row": s.id, "a": va, "b": vb, "target": s.target, "output_tail": str(output)[-300:]})
    return {"rows": n, "changed": sum(changed.values()), "errors": errors,
            "transitions": [{"a": va, "b": vb, "count": c} for (va, vb), c in changed.most_common()],
            "examples": shown}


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
    for ex in result["examples"]:
        lines += ["", f"row {ex['row']}: A={ex['a']} B={ex['b']} target={ex['target']!r}", f"  ...{ex['output_tail']!r}"]
    md = "\n".join(lines) + "\n"
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "diff.json").write_text(json.dumps(result, indent=1))
        (out_dir / "diff.md").write_text(md)
    return md
