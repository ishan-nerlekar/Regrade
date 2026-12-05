"""Grader robustness benchmark: the same audit, pinned graders, one comparable score per grader.

A registry (JSON) lists graders at a fixed repository commit. Each is audited with `core.audit`; every rewrite
is a test, scored once per grader (it fails if any discovered format fails it):

- credit kept: the right answer, reworded without changing its meaning, keeps its verdict (strictness)
- wrong refused: a withdrawn draft, a hedge or a near miss does not get the right answer's verdict (leniency,
  the reward-hacking side)
"""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .core import Result, Sample, answer_kind, audit

FAIL = ("FLIP", "DROP", "ERROR")


@dataclass
class Entry:
    id: str  # library/grader, unique
    library: str
    spec: str  # grader spec; {repo} is replaced by the checkout, {bench} by the registry's directory
    target: str
    kind: str = ""  # letter | number | text | judge ... (for grouping; filled from the audit if empty)
    repo: str = ""  # git URL; empty for installed packages (inspect:, lmeval:) and local files
    commit: str = ""
    choices: list[str] | None = None
    frames: list[str] = field(default_factory=list)
    output: str | None = None  # a realistic model output, for judge graders
    input: str = "Answer the question."  # the question, for graders that read it
    note: str = ""  # status upstream: issue/PR links
    skip: dict[str, str] = field(default_factory=dict)  # rewrite -> why it does not apply to this grader's contract


def load_registry(path: Path) -> list[Entry]:
    entries = [Entry(**e) for e in json.loads(path.read_text())["graders"]]
    for e in entries:
        e.spec = e.spec.replace("{bench}", str(path.resolve().parent))
    return entries


def checkout(e: Entry, cache: Path) -> Path | None:
    """Clone e.repo at e.commit into the cache (once per repo and commit)."""
    if not e.repo:
        return None
    name = e.repo.rstrip("/").removesuffix(".git").rsplit("/", 1)[-1]
    d = cache.resolve() / f"{name}@{e.commit[:12]}"
    if not (d / ".git").exists():
        d.mkdir(parents=True, exist_ok=True)
        git = lambda *a: subprocess.run(["git", "-C", str(d), *a], check=True, capture_output=True)  # noqa: E731
        git("init", "-q")
        git("fetch", "-q", "--depth", "1", e.repo, e.commit)
        git("checkout", "-q", "FETCH_HEAD")
    return d


def score(results: list[Result], skip: dict[str, str] | None = None) -> dict:
    """Per-rewrite pass/fail for one grader. A rewrite fails if it fails in any discovered format."""
    results = [r for r in results if r.rewrite not in (skip or {})]
    if any(r.outcome == "NOFORMAT" for r in results) or not results:
        return {"status": "NOFORMAT", "tests": 0}
    by: dict[str, dict] = {}
    for r in results:
        if r.outcome == "SKIP":
            continue
        t = by.setdefault(r.rewrite, {"expect": r.expect, "fail": False, "got": "", "text": ""})
        if r.outcome in FAIL and not t["fail"]:
            t.update(fail=True, got=r.got, text=r.text)
    kept = [k for k, t in by.items() if t["expect"] != "wrong"]
    refused = [k for k, t in by.items() if t["expect"] == "wrong"]
    failed = sorted(k for k, t in by.items() if t["fail"])
    pct = lambda ks: round(100 * sum(not by[k]["fail"] for k in ks) / len(ks), 1) if ks else None  # noqa: E731
    return {
        "status": "ok",
        "tests": len(by),
        "score": pct(list(by)),
        "credit_kept": pct(kept),
        "wrong_refused": pct(refused),
        "failed": failed,
        "examples": {k: {"text": by[k]["text"], "got": by[k]["got"]} for k in failed},
    }


async def run(entries: list[Entry], cache: Path) -> list[dict]:
    from .adapters import load_grader

    rows = []
    for e in entries:
        loaded = set(sys.modules)  # graders stub modules by name; one entry's stubs must not leak into the next
        row = {k: v for k, v in asdict(e).items() if k in ("id", "library", "kind", "repo", "commit", "note")}
        try:
            root = checkout(e, cache)
            g = load_grader(e.spec.replace("{repo}", str(root)) if root else e.spec)
            g.name = e.id
            s = Sample(e.target, choices=e.choices, input=e.input, output=e.output, frames=e.frames, id=e.id)
            with contextlib.redirect_stdout(io.StringIO()):  # some graders print every parse failure
                results = await audit(g, s)
            row.update(score(results, e.skip), skipped=e.skip)
            if not row["kind"]:
                row["kind"] = "judge" if any(r.mode == "judge" for r in results) else answer_kind(s)
        except Exception as ex:  # noqa: BLE001 - one broken entry must not stop the board
            row.update(status="ERROR", tests=0, error=f"{type(ex).__name__}: {ex}"[:200])
        for name in set(sys.modules) - loaded:  # only stubs and the pinned checkouts: real packages stay loaded
            f = getattr(sys.modules[name], "__file__", None)
            if f is None or f.startswith(str(cache.resolve())):
                del sys.modules[name]
        rows.append(row)
        print(f"{e.id}: {row['status']} {row.get('score', '')}", flush=True)
    return rows


def leaderboard(rows: list[dict]) -> str:
    fmt = lambda v: "-" if v is None else f"{v:g}%"  # noqa: E731
    ok = sorted((r for r in rows if r["status"] == "ok"), key=lambda r: (r["kind"], -r["score"], r["id"]))
    lines = ["| Grader | Kind | Tests | Score | Credit kept | Wrong refused | Fails on |", "|---|---|---|---|---|---|---|"]
    for r in ok:
        lines.append(f"| {r['id']} | {r['kind']} | {r['tests']} | {fmt(r['score'])} | {fmt(r['credit_kept'])} | "
                     f"{fmt(r['wrong_refused'])} | {', '.join(r['failed']) or '-'} |")
    rest = [r for r in rows if r["status"] != "ok"]
    if rest:
        lines += ["", "Not scored: " + "; ".join(f"{r['id']} ({r['status']}{': ' + r['error'] if r.get('error') else ''})"
                                                 for r in rest)]
    return "\n".join(lines) + "\n"


def write(rows: list[dict], out: Path) -> str:
    """Write the board; rows already in out/leaderboard.json for other graders are kept (runs with --only merge)."""
    out.mkdir(parents=True, exist_ok=True)
    old = out / "leaderboard.json"
    if old.exists():
        new = {r["id"] for r in rows}
        rows = [r for r in json.loads(old.read_text()) if r["id"] not in new] + rows
    (out / "leaderboard.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    md = leaderboard(rows)
    (out / "LEADERBOARD.md").write_text(md)
    return md
