"""Ways to call a grader. Each adapter turns a spec string into an object with
`grade(output, sample) -> label` (and, for LLM-judge graders, `grade_judge`).

  python:<module or file.py>:<name>[?k=v&k=v]
                                           any function or class in a grader's own source file.
                                           The file is loaded on its own (package __init__ skipped,
                                           missing heavy dependencies stubbed and reported);
                                           arguments are matched by name (solution_str, prediction,
                                           completions, ground_truth, label...); ?k=v fixes the rest;
                                           a class is instantiated and called; the verdict is taken
                                           from score/reward/acc fields, a .score attribute, or the
                                           first item of a (correct, prediction) pair. A function
                                           with no target argument is an extractor: its result is
                                           compared to the target. ?_target=<JSON with {t}> shapes the
                                           correct answer the way the grader takes it
  cmd:<shell command>                      output on stdin; {target} substituted; verdict =
                                           last stdout line, else the exit code
  inspect:<task or scorer>                 see inspect_adapter.py
  lmeval:<task>                            see lmeval_adapter.py
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.abc
import importlib.machinery
import importlib.metadata
import importlib.util
import inspect
import json
import re
import shlex
import sys
import textwrap
import traceback
import types
from pathlib import Path

from .core import Sample, call, label

OUTPUT_NAMES = ("solution_str", "llm_solution", "prediction", "predictions", "response", "completion", "model_output", "output",
                "generation", "pred", "predict", "text", "content")
TARGET_NAMES = ("ground_truth", "label", "target", "reference", "references", "gold", "gt", "answer", "solution",
                "expected")
VERDICT_KEYS = ("score", "reward", "acc", "accuracy", "correct", "is_correct")


class _Anything:
    """Stand-in for anything from a stubbed module: callable, subclassable, usable as a decorator."""

    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        return a[0] if len(a) == 1 and not k and callable(a[0]) else _Anything()

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Anything()

    def __mro_entries__(self, bases):
        return (_Anything,)

    def __or__(self, other):
        return self

    __ror__ = __or__

    def __getitem__(self, key):
        return self

    def __setitem__(self, key, value):  # module-level setup on a stub, e.g. jinja_env.globals["f"] = f
        pass

    def __iter__(self):
        return iter(())

    def __bool__(self):
        return False


class _StubModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Anything()


class _Stubs(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self):
        self.names: set[str] = set()

    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == n or fullname.startswith(n + ".") for n in self.names):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        m = _StubModule(spec.name)
        m.__path__ = []
        return m

    def exec_module(self, module):
        pass


_STUBS = _Stubs()


class _RepoPackages(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Absolute imports of the grader's own repository (`from livebench.process_results.util import ...` in a
    file that sits in a directory without __init__.py): directories under a known repo root become packages
    whose __init__ is not run, like the grader file's own packages; modules inside import normally. A package
    in `run_init` imports normally too: its __init__ defines a name that the grader needs."""

    def __init__(self):
        self.roots: dict[str, Path] = {}  # top-level package name -> directory that contains it
        self.run_init: set[str] = set()

    def find_spec(self, fullname, path=None, target=None):
        top = fullname.split(".")[0]
        if top not in self.roots:
            return None
        if fullname in self.run_init:
            return importlib.machinery.PathFinder.find_spec(fullname, path or [str(self.roots[top])])
        d = self.roots[top].joinpath(*fullname.split("."))
        if d.is_dir():
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        m = types.ModuleType(spec.name)
        m.__path__ = [str(self.roots[spec.name.split(".")[0]].joinpath(*spec.name.split(".")))]
        return m

    def exec_module(self, module):
        pass


_REPO = _RepoPackages()


REPO_MARKERS = ("pyproject.toml", "setup.py", "setup.cfg", ".git")


def _repo_root_for(name: str, start: Path) -> Path | None:
    """The nearest ancestor of `start` that contains the package `name` (a directory) or module `name.py`."""
    top = name.split(".")[0]
    for anc in start.parents:
        # a repository root is not itself inside a package (opencompass/opencompass/datasets is not HF `datasets`),
        # unless it is the checkout's top (NeMo-Skills ships an __init__.py next to its pyproject.toml)
        if ((anc / top).is_dir() or (anc / f"{top}.py").is_file()) and (
                not (anc / "__init__.py").exists() or any((anc / f).exists() for f in REPO_MARKERS)):
            return anc
    return None
_real_version = importlib.metadata.version


def _version(name: str) -> str:
    # A stubbed package has no installed metadata; libraries that check its version at import get a placeholder.
    if name in _STUBS.names or name.replace("-", "_") in _STUBS.names:
        return "0"
    return _real_version(name)


def load_file(path: str) -> tuple[types.ModuleType, list[str]]:
    """Import one source file on its own: its package's __init__ files are not run (they tend to pull in
    torch, registries, trainers), sibling modules still import, and a missing dependency is stubbed and
    reported rather than fatal. Returns the module and the names that were stubbed."""
    p = Path(path).resolve()
    parts, root = [p.stem], p.parent
    while (root / "__init__.py").exists():
        parts.insert(0, root.name)
        root = root.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    if len(parts) == 1:
        # A file outside any package that still imports its siblings relatively (simple-evals: `from .types
        # import ...`): give it a placeholder package rooted at its directory.
        pkg = "_kmpkg_" + "".join(c if c.isalnum() else "_" for c in p.parent.name)
        if pkg not in sys.modules:
            m = types.ModuleType(pkg)
            m.__path__ = [str(p.parent)]
            sys.modules[pkg] = m
        parts.insert(0, pkg)
    for i in range(1, len(parts)):
        pkg = ".".join(parts[:i])
        if pkg not in sys.modules:
            m = types.ModuleType(pkg)
            m.__path__ = [str(root.joinpath(*parts[:i]))]
            sys.modules[pkg] = m
    if _STUBS not in sys.meta_path:
        sys.meta_path.insert(0, _STUBS)  # it only answers for names already chosen for stubbing
        importlib.metadata.version = _version
    if _REPO not in sys.meta_path:
        sys.meta_path.insert(1, _REPO)  # it only answers for repo roots found below
    stubbed: list[str] = []
    for _ in range(50):
        sp = importlib.util.spec_from_file_location(".".join(parts), p)
        m = importlib.util.module_from_spec(sp)
        sys.modules[sp.name] = m
        try:
            sp.loader.exec_module(m)
            return m, stubbed
        except Exception as e:
            sys.modules.pop(sp.name, None)
            pkg = e.name if type(e) is ImportError else None
            if pkg and pkg.split(".")[0] in _REPO.roots and pkg not in _REPO.run_init:
                # `from pkg import name` failed because pkg's __init__ was skipped: run that one
                _REPO.run_init.add(pkg)
                for k in [k for k in sys.modules if k == pkg or k.startswith(pkg + ".")]:
                    del sys.modules[k]
                continue
            name = e.name if isinstance(e, ModuleNotFoundError) else _failing_import(e, p, root)
            if not name or name in _STUBS.names:
                raise
            top = name.split(".")[0]
            repo = _repo_root_for(name, p) if isinstance(e, ModuleNotFoundError) else None
            if repo is not None and top not in _REPO.roots:
                # the grader's own repository, imported absolutely: resolve it from source rather than stub it
                _REPO.roots[top] = repo
                if (repo / f"{top}.py").is_file() and str(repo) not in sys.path:
                    sys.path.insert(0, str(repo))
                for k in [k for k in sys.modules if k == top or k.startswith(top + ".")]:
                    del sys.modules[k]
                continue
            for k in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
                del sys.modules[k]
            _STUBS.names.add(name)
            stubbed.append(name)
    raise ImportError(f"{path}: too many missing modules ({', '.join(stubbed)})")


def _failing_import(e: Exception, target: Path, root: Path) -> str | None:
    """The module, imported by `target`, whose own import raised `e` (e.g. a registry that subclasses a
    stubbed class). Only modules inside the grader's source tree are named, so an error in the target
    itself, or in an installed library, is raised as is."""
    frames = [Path(f.filename) for f in traceback.extract_tb(e.__traceback__) if not f.filename.startswith("<")]
    after = frames[frames.index(target) + 1:] if target in frames else []
    if not after or root not in after[0].parents:
        return None
    rel = after[0].relative_to(root).with_suffix("")
    return ".".join(rel.parts[:-1] if rel.name == "__init__" else rel.parts)


def verdict(value):
    """The scoring part of a grader's return value."""
    if hasattr(value, "score") and not isinstance(value, (dict, str)):
        return value.score  # e.g. open-instruct VerificationResult
    if isinstance(value, dict):
        return next((value[k] for k in VERDICT_KEYS if k in value), value)
    if isinstance(value, (list, tuple)) and value and (len(value) == 1 or isinstance(value[0], (bool, int, float))):
        return verdict(value[0])  # [score] from a batch call, or (correct, prediction)
    return value


def _same(got, target: str) -> bool:
    """An extractor's result matches the target: same text, or the same number (18.0 vs 18), since the
    comparison that follows extraction is the grader's own and usually numeric-aware."""
    if got is None:
        return False
    got = str(got).strip()
    try:
        return got == target or float(got) == float(target)
    except ValueError:
        return False


def _value(s: str):
    try:
        return json.loads(s)
    except ValueError:
        return s


# Fallbacks when a parameter's name is not in the lists above: its words decide (`predicted_answer`,
# `pred_str` -> output; `gt_answer`, `gold_answer` -> target).
OUTPUT_WORDS = ("pred", "respon", "output", "completion", "generat", "hypothes", "extracted", "parsed", "candidate",
                "student", "submitted", "model", "llm")
TARGET_WORDS = ("gt", "gold", "ref", "target", "truth", "label", "expect", "answer", "solution", "correct")
# A parameter that is an LLM the grader asks (simple-evals' `sampler`, an OpenAI-style `client`): it gets a
# scripted model, which makes the grader a judge grader.
JUDGE_NAMES = ("sampler", "client", "llm", "judge", "judge_model", "judge_client", "grader_model", "equality_checker",
               "openai_client", "chat_model")


def _role(name: str) -> str | None:
    words = name.lower().split("_")
    if any(w.startswith(h) for w in words for h in OUTPUT_WORDS):
        return "output"
    if any(w.startswith(h) for w in words for h in TARGET_WORDS):
        return "target"
    return None


def _is_judge(p: inspect.Parameter) -> bool:
    ann = p.annotation if isinstance(p.annotation, str) else getattr(p.annotation, "__name__", "")
    return (p.name in JUDGE_NAMES or p.name.endswith(("_sampler", "_client"))
            or any(w in str(ann) for w in ("Sampler", "Client", "ChatModel")))


class _Reply(str):
    """A scripted model reply that reads as a string and as the response objects graders unwrap: simple-evals'
    `.response_text`, OpenAI's `.choices[0].message.content`, `.text`, `.content`; it can also be awaited."""
    response_text = property(str.__str__)
    text = property(str.__str__)
    content = property(str.__str__)

    @property
    def choices(self):
        msg = types.SimpleNamespace(content=str(self), role="assistant")
        return [types.SimpleNamespace(message=msg, text=str(self), finish_reason="stop")]

    @property
    def message(self):
        return types.SimpleNamespace(content=str(self), role="assistant")

    def __await__(self):
        async def _self():
            return self
        return _self().__await__()


def _prompt_text(obj) -> str:
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        return "\n".join(_prompt_text(v) for k, v in obj.items() if k in ("content", "prompt", "text", "messages", "input"))
    if isinstance(obj, (list, tuple)):
        return "\n".join(_prompt_text(v) for v in obj)
    return ""


class _ScriptedLLM:
    """Stands in for a sampler or client: any attribute chain (`client.chat.completions.create`) ends in a call
    that records the prompt and returns the scripted reply."""

    def __init__(self):
        self.reply = "UNSURE"
        self.prompt = ""

    def __call__(self, *args, **kwargs):
        self.prompt = _prompt_text(list(args) + [kwargs])
        return _Reply(self.reply)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return self


def _regex_extractor(pattern, last: bool):
    rx = re.compile(pattern) if isinstance(pattern, str) else pattern

    def extract(response):
        found = [m.group(1) if m.groups() else m.group(0) for m in rx.finditer(response)]
        return (found[-1] if last else found[0]) if found else None
    return extract


def _nested(outer, name: str):
    """A function defined inside another (NeMo-Skills' `eval_mcq.extract_letter`), rebuilt from its code object.
    Only functions that use no variables of the enclosing call can be rebuilt; literal defaults are recovered
    from the source, since a nested function's defaults are evaluated only when the outer function runs."""
    import ast
    code = next((c for c in outer.__code__.co_consts if isinstance(c, types.CodeType) and c.co_name == name), None)
    if code is None:
        raise AttributeError(f"{outer.__name__} defines no function {name!r}")
    if code.co_freevars:
        raise ValueError(f"{outer.__name__}.{name} uses variables of {outer.__name__} ({', '.join(code.co_freevars)}); "
                         "it cannot be called on its own")
    fn = types.FunctionType(code, outer.__globals__, name)
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(outer)))
        node = next(n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name)
        lit = lambda d: ast.literal_eval(d)  # noqa: E731
        if node.args.defaults:
            fn.__defaults__ = tuple(lit(d) for d in node.args.defaults)
        kw = {a.arg: lit(d) for a, d in zip(node.args.kwonlyargs, node.args.kw_defaults) if d is not None}
        if kw:
            fn.__kwdefaults__ = kw
    except (OSError, StopIteration, ValueError, SyntaxError):
        pass  # no source or non-literal defaults: those arguments are passed None unless fixed with ?k=v
    return fn


def _resolve(module, attr: str):
    """`name`, `Class.method`, or `outer.inner` for a function nested in another."""
    obj = module
    for part in attr.split("."):
        if hasattr(obj, part):
            obj = getattr(obj, part)
        elif inspect.isfunction(obj):
            obj = _nested(obj, part)
        else:
            raise AttributeError(f"{attr}: no {part!r}")
    return obj


def _options(query: str) -> list[tuple[str, str]]:
    """`k=v&k2=v2`, taken literally: values are often regexes or JSON (`[AB<>=]+`), which URL-decoding would break."""
    parts = re.split(r"&(?=\w+=)", query) if query else []
    return [(k, v) for k, _, v in (part.partition("=") for part in parts)]


def _text_of(ref: str) -> str:
    """A judge prompt given as `file.py:NAME` (a constant in a source file), a text file, or the text itself."""
    path, _, name = str(ref).rpartition(":")
    if path.endswith(".py") and Path(path).is_file():
        return str(_resolve(load_file(path)[0], name))
    if len(str(ref)) < 4096 and Path(str(ref)).is_file():
        return Path(ref).read_text()
    return str(ref)


class PythonGrader:
    def __init__(self, spec: str):
        spec_, _, query = spec.partition("?")
        mod, _, attr = spec_.rpartition(":")
        self.fixed = {k: _value(v) for k, v in _options(query)}
        # ?_target=<JSON with {t}>: how the grader wants the correct answer, e.g. {"target": ["{t}"]}
        self.target_template = self.fixed.pop("_target", None)
        # ?_output=<JSON with {o}>: how the grader wants the text, e.g. {"prediction": "{o}"}
        self.output_template = self.fixed.pop("_output", None)
        # ?_match=last: a regex grader takes the last match (default: the first, like re.search)
        match_last = self.fixed.pop("_match", "first") == "last"
        # ?_judge_prompt=<file | file.py:NAME | text>: the function parses a judge's reply (Arena-Hard's get_score,
        # MT-Bench's [[rating]] pattern); the prompt is what the judge was asked, for mining its verdict formats
        reply_prompt = self.fixed.pop("_judge_prompt", None)
        self.stubbed: list[str] = []
        if mod.endswith(".py"):
            m, self.stubbed = load_file(mod)
        else:
            m = importlib.import_module(mod)
        fn = _resolve(m, attr)
        if isinstance(fn, (str, re.Pattern)):
            fn = _regex_extractor(fn, match_last)  # an answer pattern constant, e.g. ANSWER_PATTERN_MULTICHOICE
        self.fn = fn() if inspect.isclass(fn) else fn
        self.name = f"python:{spec}"
        if self.stubbed:
            print(f"[grader-audit] {self.name}: stubbed missing modules {', '.join(self.stubbed)}", file=sys.stderr)
        params = [p for p in inspect.signature(self.fn).parameters.values()
                  if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
        names = [p.name for p in params]
        self.judge_param = next((p.name for p in params if _is_judge(p) and p.name not in self.fixed), None)
        self.llm = _ScriptedLLM()
        free = [n for n in names if n != self.judge_param and n not in self.fixed]
        self.batch = bool(free) and free[0] == "completions"  # TRL reward functions
        self.out_param = "completions" if self.batch else next((n for n in OUTPUT_NAMES if n in free), None)
        self.target_param = next((n for n in TARGET_NAMES if n in free and n != self.out_param), None)
        # name words decide only for arguments without defaults (`extract_regex=...` is an option, not the text)
        needed = [p.name for p in params if p.default is p.empty and p.name in free]
        if self.out_param is None:
            self.out_param = next((n for n in needed if _role(n) == "output" and n != self.target_param), None)
        if self.target_param is None:
            self.target_param = next((n for n in needed if _role(n) == "target" and n != self.out_param), None)
        required = [p.name for p in params if p.default is p.empty and p.name in free
                    and p.name not in (self.out_param, self.target_param)]
        self.sample_param = None
        if self.out_param is None and self.target_param is None and required:
            # Names say nothing (`expr1, expr2`, `a, b`): positional, output then target, then the sample.
            self.out_param = required.pop(0)
            self.target_param = required.pop(0) if required else None
            self.sample_param = required.pop(0) if required else None
        elif self.out_param is None and required:
            self.out_param = required.pop(0)
        elif self.out_param is None and self.target_param and not required:
            self.out_param, self.target_param = self.target_param, None  # one free argument: the text to read
        self.other = required  # e.g. open-instruct's tokenized_prediction, unused for text: passed None
        # No target argument: an extractor (postprocessor, answer parser); its result is compared to the target.
        self.extractor = self.out_param is not None and self.target_param is None
        self.reply_prompt = _text_of(reply_prompt) if reply_prompt is not None else None

    def _shaped(self, output):
        if self.output_template is None or not isinstance(output, str):
            return output
        return json.loads(json.dumps(self.output_template).replace("{o}", json.dumps(output)[1:-1]))

    def _target(self, t: str):
        if self.target_template is None:
            return t
        tpl = json.dumps(self.target_template)
        return json.loads(tpl.replace("{t}", json.dumps(t)[1:-1]))

    async def _call(self, output, sample: Sample, with_target: bool = True):
        kw = dict(self.fixed)
        kw.update({n: None for n in self.other})
        if self.judge_param:
            kw[self.judge_param] = self.llm
        if self.sample_param:
            kw[self.sample_param] = sample
        if self.batch:
            kw["completions"] = [[{"role": "assistant", "content": output}]]
            kw[self.target_param] = [sample.target]
        else:
            kw[self.out_param] = self._shaped(output)
            if self.target_param and with_target:
                kw[self.target_param] = self._target(sample.target)
        got = await call(self.fn, **kw)
        if isinstance(got, _Anything) or "_Anything object" in repr(got):
            # The verdict came out of a stubbed dependency: not evidence of anything.
            raise RuntimeError(f"grader used a stubbed module ({', '.join(self.stubbed)}); install it")
        return got

    async def extract(self, output, sample: Sample):
        """The raw result of an extractor stage (pipelines)."""
        if not self.extractor:
            raise ValueError(f"{self.name} takes a target, so it cannot be an extraction stage")
        return await self._call(output, sample)

    async def grade(self, output, sample: Sample) -> str:
        got = await self._call(output, sample)
        return label(_same(got, sample.target)) if self.extractor else label(verdict(got))

    # ---- judge graders: the LLM parameter answers with a scripted reply
    def uses_judge(self, sample: Sample) -> bool:
        return self.judge_param is not None or self.reply_prompt is not None

    async def grade_judge(self, reply: str, output, sample: Sample) -> str:
        if self.reply_prompt is not None:  # the reply is the function's input; its result is the verdict
            return label(verdict(await self._call(reply, sample, with_target=False)))
        self.llm.reply = reply
        return await self.grade(output if output is not None else (sample.output or sample.target), sample)

    @property
    def judge_prompt(self) -> str:
        return self.reply_prompt if self.reply_prompt is not None else self.llm.prompt


class PipelineGrader:
    """`spec|spec|...`: every stage but the last extracts (output -> answer); the last grades the answer, or, if
    it is an extractor too, its result is compared to the target. For graders split in two, e.g. NeMo-Skills'
    `extract_answer` then `math_equal`."""

    def __init__(self, specs: list[str]):
        self.stages = [PythonGrader(s.partition(":")[2]) for s in specs[:-1]]
        self.last = load_grader(specs[-1])
        self.name = "|".join(specs)

    async def grade(self, output: str, sample: Sample) -> str:
        value = output
        for stage in self.stages:
            value = await stage.extract(value, sample)
            if value is None:
                break
        if not isinstance(self.last, PythonGrader):
            value = "" if value is None else str(value)  # a command reads text on stdin
        return await self.last.grade(value, sample)  # a Python comparator gets None, as in the grader's own code


class CommandGrader:
    def __init__(self, command: str):
        self.command = command
        self.name = f"cmd:{command}"

    async def grade(self, output: str, sample: Sample) -> str:
        cmd = self.command.replace("{target}", shlex.quote(sample.target))
        p = await asyncio.create_subprocess_shell(cmd, stdin=asyncio.subprocess.PIPE,
                                                  stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        out, _ = await asyncio.wait_for(p.communicate(output.encode()), timeout=60)
        last = out.decode(errors="replace").strip().splitlines()
        return last[-1].strip() if last else f"exit={p.returncode}"


def load_grader(spec: str):
    specs = re.split(r"\s*\|\s*(?=(?:python|cmd):)", spec)
    if len(specs) > 1:
        if any(not s.startswith("python:") for s in specs[:-1]):
            raise ValueError("pipeline stages before the last must be python: extractors")
        return PipelineGrader(specs)
    kind, _, rest = spec.partition(":")
    if kind == "python":
        return PythonGrader(rest)
    if kind == "cmd":
        return CommandGrader(rest)
    if kind == "inspect":
        from .inspect_adapter import InspectGrader
        return InspectGrader(rest)
    if kind == "lmeval":
        from .lmeval_adapter import LmEvalGrader
        return LmEvalGrader(rest)
    raise ValueError(f"unknown grader kind {kind!r} (python:, cmd:, inspect:, lmeval:)")
