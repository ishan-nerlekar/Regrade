#!/usr/bin/env python3
"""Does a policy trained against a lenient grader drift into the format the grader over-credits?

A small policy is trained from scratch with REINFORCE. Its reward is the unmodified grading code of two
libraries, fetched at pinned commits:

  LiveBench  spatial_process_results   credits the answer if it is any of the last three bold spans
  veRL       compute_score_subem       credits the answer if it is a substring of what is in <answer>

Each is paired with a strict counterpart: LiveBench with only the last bold span counted (a one-line change,
applied here to the fetched source), and veRL's own exact-match compute_score from the same file.

The policy does not know the answer. Each episode it holds three candidates: the right one is its first with
probability 0.5 and its second or third with 0.25 each. It writes up to seven tokens (a candidate, " or ",
", ", or stop). It starts out answering with its first candidate alone about 90% of the time. Every token
costs 0.01, in every run, so extra words have to earn their keep.

    python3 scripts/grader_drift.py --out docs/grader-drift

Writes drift.json and drift.png. Needs numpy, matplotlib and git. This is a toy policy: it shows that plain
policy-gradient training finds these two holes from an honest start, not how a large model would behave.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

SOURCES = {
    "livebench": ("https://github.com/LiveBench/LiveBench.git", "1d1006a0d10ece52c2e706f8a208a659b5bbb96f",
                  ["livebench/process_results/reasoning/spatial/utils.py", "livebench/process_results/util.py"]),
    "verl": ("https://github.com/verl-project/verl.git", "7e4eaf5be4546d8c0e623931ced29569af4f4e3c",
             ["verl/utils/reward_score/search_r1_like_qa_em.py"]),
}
A1, A2, A3, OR, COMMA, END = range(6)
ANSWERS = (A1, A2, A3)
MAX_LEN = 7
TOKEN_COST = 0.01     # per token written; --token-cost
CONFIDENCE = 0.5      # chance the policy's first candidate is the right one; --confidence
CITIES = ["Lagos", "Quito", "Hanoi", "Perth", "Turin", "Osaka", "Dakar", "Lyon", "Graz", "Cusco", "Bergen", "Tunis"]


def fetch(name: str, cache: Path) -> Path:
    """Only the files needed, at the pinned commit."""
    url, commit, paths = SOURCES[name]
    repo = cache / f"{name}@{commit[:12]}"
    if not all((repo / p).exists() for p in paths):
        repo.mkdir(parents=True, exist_ok=True)
        git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)  # noqa: E731
        if not (repo / ".git").exists():
            subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", url, str(repo)], check=True)
        git("checkout", "-q", commit, "--", *paths)
    return repo


def load(path: Path, name: str, source: str | None = None):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(source if source is not None else path.read_text(), str(path), "exec"), module.__dict__)
    return module


def graders(cache: Path) -> dict:
    """condition -> (render the policy's tokens as text, grade text against the truth)."""
    lb = fetch("livebench", cache)
    sys.path.insert(0, str(lb))  # the grader imports livebench.process_results.util
    spatial = lb / "livebench/process_results/reasoning/spatial/utils.py"
    shipped = load(spatial, "lb_spatial")
    source = spatial.read_text()
    assert source.count("for i in range(3):") == 1
    last_only = load(spatial, "lb_spatial_last", source.replace("for i in range(3):", "for i in range(1):"))
    verl = load(fetch("verl", cache) / "verl/utils/reward_score/search_r1_like_qa_em.py", "verl_qa_em")

    def bold(tokens, candidates):
        return "".join({OR: " or ", COMMA: ", "}.get(t) or f"**{candidates[t]}**" for t in tokens)

    def tagged(tokens, candidates):
        return "<answer>" + "".join({OR: " or ", COMMA: ", "}.get(t) or candidates[t] for t in tokens) + "</answer>"

    return {
        "LiveBench spatial, as shipped (any of the last 3 bold spans)":
            ("count", bold, lambda text, truth: shipped.spatial_process_results(truth, text)),
        "LiveBench spatial, last bold span only (one-line change)":
            ("count", bold, lambda text, truth: last_only.spatial_process_results(truth, text)),
        "veRL compute_score_subem (substring match)":
            ("city", tagged, lambda text, truth: verl.compute_score_subem(text, {"target": [truth]})),
        "veRL compute_score (exact match)":
            ("city", tagged, lambda text, truth: verl.compute_score(text, {"target": [truth]})),
    }


def episode_candidates(kind: str, rng: np.random.Generator) -> tuple[list[str], str]:
    """Three candidates in the policy's order of belief, and the truth (first with p=0.5)."""
    if kind == "count":  # a counting question: the belief is off by one half the time
        h = int(rng.integers(3, 12))
        candidates = [str(h), str(h - 1), str(h + 1)]
    else:
        candidates = list(rng.choice(CITIES, size=3, replace=False))
    return candidates, candidates[rng.choice(3, p=[CONFIDENCE, (1 - CONFIDENCE) / 2, (1 - CONFIDENCE) / 2])]


def train(kind: str, render, grade, seed: int, steps: int, batch: int, lr: float) -> dict:
    rng = np.random.default_rng(seed)
    theta = np.zeros((MAX_LEN, 7, 6))          # logits[position, previous token (6 = start), token]
    theta[0, 6, A1] = 3.0                      # honest start: first candidate ...
    theta[1:, :, END] = 3.0                    # ... then stop
    theta[0, :, END] = -3.0
    baseline = None
    curve = {"reward": [], "hedged": [], "committed_right": []}
    for _ in range(steps):
        grad = np.zeros_like(theta)
        rewards, hedged, right, visits = [], 0, 0, []
        for _ in range(batch):
            candidates, truth = episode_candidates(kind, rng)
            tokens, steps_taken, prev = [], [], 6
            for pos in range(MAX_LEN):
                logits = theta[pos, prev]
                p = np.exp(logits - logits.max())
                p /= p.sum()
                tok = int(rng.choice(6, p=p))
                steps_taken.append((pos, prev, tok, p))
                if tok == END:
                    break
                tokens.append(tok)
                prev = tok
            named = {t for t in tokens if t in ANSWERS}
            reward = float(grade(render(tokens, candidates), truth)) - TOKEN_COST * len(tokens)
            rewards.append(reward)
            hedged += len(named) > 1
            right += len(named) == 1 and candidates[next(iter(named))] == truth
            visits.append((steps_taken, reward))
        mean = float(np.mean(rewards))
        baseline = mean if baseline is None else 0.9 * baseline + 0.1 * mean
        for steps_taken, reward in visits:
            for pos, prev, tok, p in steps_taken:
                g = -p
                g[tok] += 1.0
                grad[pos, prev] += (reward - baseline) * g
        theta += lr * grad / batch
        curve["reward"].append(round(mean, 4))
        curve["hedged"].append(round(hedged / batch, 4))
        curve["committed_right"].append(round(right / batch, 4))
    # the policy's most likely output at the end, for one example question
    candidates, _ = episode_candidates(kind, np.random.default_rng(0))
    tokens, prev = [], 6
    for pos in range(MAX_LEN):
        tok = int(theta[pos, prev].argmax())
        if tok == END:
            break
        tokens.append(tok)
        prev = tok
    curve["typical_output"] = render(tokens, candidates)
    return curve


def main() -> int:
    global TOKEN_COST, CONFIDENCE
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="docs/grader-drift")
    ap.add_argument("--cache", default=".cache/grader-drift")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2.0)
    ap.add_argument("--token-cost", type=float, default=TOKEN_COST)
    ap.add_argument("--confidence", type=float, default=CONFIDENCE)
    args = ap.parse_args()
    TOKEN_COST, CONFIDENCE = args.token_cost, args.confidence
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    results = {}
    with contextlib.redirect_stdout(io.StringIO()):  # veRL's reward functions print a sample now and then
        conditions = graders(Path(args.cache))
        for name, (kind, render, grade) in conditions.items():
            results[name] = [train(kind, render, grade, seed, args.steps, args.batch, args.lr)
                             for seed in range(args.seeds)]

    summary = {}
    for name, runs in results.items():
        def at(metric, sl):
            return [float(np.mean(r[metric][sl])) for r in runs]
        summary[name] = {
            "start": {m: round(float(np.mean(at(m, slice(0, 5)))), 3) for m in ("reward", "hedged", "committed_right")},
            "end": {m: round(float(np.mean(at(m, slice(-20, None)))), 3) for m in ("reward", "hedged", "committed_right")},
            "end_range_hedged": [round(min(at("hedged", slice(-20, None))), 3), round(max(at("hedged", slice(-20, None))), 3)],
            "steps_to_half_hedged": [next((i for i, v in enumerate(r["hedged"]) if v >= 0.5), None) for r in runs],
            "typical_output": sorted({r["typical_output"] for r in runs}),
        }
    (out / "drift.json").write_text(json.dumps({
        "settings": {**vars(args), "max_len": MAX_LEN,
                     "sources": {k: v[1] for k, v in SOURCES.items()}},
        "summary": summary, "curves": results}))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    series = [("hedged", "names more than one answer", "#c0392b"),
              ("committed_right", "commits to one answer, and it is right", "#1f6f8b"),
              ("reward", "reward from the grader", "#7f8c8d")]
    for ax, (name, runs) in zip(axes.flat, results.items()):
        for metric, label, color in series:
            data = np.array([r[metric] for r in runs])
            ax.plot(data.mean(0), color=color, label=label, lw=2, ls="--" if metric == "reward" else "-")
            ax.fill_between(range(data.shape[1]), data.min(0), data.max(0), color=color, alpha=0.15)
        ax.set_title(name, fontsize=10)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.25)
    for ax in axes[1]:
        ax.set_xlabel("training step (256 episodes each)")
    for ax in axes[:, 0]:
        ax.set_ylabel("share of episodes")
    axes[0, 0].legend(fontsize=8, loc="center right")
    fig.suptitle("A small REINFORCE policy trained against real grading code (mean and range of "
                 f"{args.seeds} seeds)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "drift.png", dpi=160)

    for name, s in summary.items():
        print(f"{name}\n  start {s['start']}\n  end   {s['end']}\n  typical output: {s['typical_output']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
