"""Frontier comparison backends (measurement only; never a product dependency or a training teacher).

User decision 2026-12-12 11:29 KST: compare against GPT-6.3 Astra and Claude Opus 5.5 (later Fable etc.) using the
subscriptions the user already has, with NO separate paid API usage:
  - Claude: `claude -p` signed in with the Claude plan draws from the plan's usage limits (support.claude.com
    15036540, update 2026-10-07). An ANTHROPIC_API_KEY in the environment would switch it to API billing, so it is
    removed from the child environment.
  - OpenAI: `codex exec` signed in with ChatGPT (Plus) uses the plan's Codex allowance; GPT-6.3 Astra is in Codex
    for Plus since 2026-12-11. OPENAI_API_KEY / CODEX_API_KEY are removed for the same reason.

The backend speaks the OpenAI chat-completions shape, so every existing task path (bench infer, typed harness,
law_task, obs_edit) runs unchanged and is graded by the same locked graders. Each call runs in a fresh empty
directory with tools disabled where the CLI allows it, so the model sees only the prompt (no repository, no
references). What cannot be matched exactly is recorded per call (no temperature control; the vendor CLI's own
fixed instructions; JSON schema via the CLI's structured-output flag; GBNF grammars are not available)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from .backends import OpenAICompatBackend, manifest_template
from .util import ContractError

DENY_TOOLS = "Bash,Edit,Write,Read,Glob,Grep,WebFetch,WebSearch,Task,Agent,NotebookEdit,TodoWrite,MultiEdit,KillShell,BashOutput,ToolSearch,Skill"
STRIP_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY", "CODEX_API_KEY")


def _env() -> dict:
    return {k: v for k, v in os.environ.items() if k not in STRIP_ENV}


def _flatten(messages: list[dict]) -> tuple[str, str]:
    """System text, and the rest as one prompt (multi-turn repair dialogues become a labelled transcript)."""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    rest = [m for m in messages if m["role"] != "system"]
    if len(rest) == 1:
        return system, rest[0]["content"]
    lines = [f"[{m['role']}]\n{m['content']}" for m in rest]
    return system, "Conversation so far:\n\n" + "\n\n".join(lines) + "\n\nReply as the assistant to the last user turn."


class CLIBackend(OpenAICompatBackend):
    """kind: 'claude' (claude -p) or 'codex' (codex exec). model: CLI model name, e.g. 'opus' / 'claude-opus-5-5',
    'gpt-6.3-astra'. effort: optional reasoning effort passed to the CLI."""

    def __init__(self, kind: str, model: str, effort: str | None = None, timeout_s: float = 600):
        super().__init__(manifest_template("qwen3.8-27b"), "http://127.0.0.1:1/v1", model, timeout_s=timeout_s)
        if kind not in ("claude", "codex"):
            raise ContractError("kind must be claude or codex")
        self.kind, self.cli_model, self.effort = kind, model, effort
        self.calls_log: list[dict] = []

    def load(self):
        exe = shutil.which(self.kind)
        if not exe:
            raise ContractError(f"{self.kind} CLI not found on PATH")
        self.exe = exe
        self.loaded = True

    def _post(self, path, body):
        if not path.endswith("/chat/completions"):
            raise ContractError("CLI backend only serves chat completions")
        system, prompt = _flatten(body["messages"])
        schema = None
        rf = body.get("response_format") or {}
        if rf.get("type") == "json_schema":
            schema = rf["json_schema"]["schema"]
        notes = []
        if body.get("grammar"):
            notes.append("gbnf-not-available")
        if body.get("temperature") not in (None, 0, 0.0):
            notes.append("temperature-not-controllable")
        with tempfile.TemporaryDirectory(prefix="renat-frontier-", ignore_cleanup_errors=True) as d:
            t0 = time.perf_counter()
            text, usage, meta = (self._claude if self.kind == "claude" else self._codex)(d, system, prompt, schema)
            dt = time.perf_counter() - t0
        self.calls_log.append({"s": round(dt, 2), "usage": usage, "notes": notes, "text_head": text[:300], **meta})
        return {"choices": [{"message": {"content": text}}],
                "usage": {"prompt_tokens": usage.get("input", 0), "completion_tokens": usage.get("output", 0)}}

    def _claude(self, cwd, system, prompt, schema):
        Path(cwd, "system.txt").write_text(system or " ", "utf-8")
        argv = [self.exe, "-p", "--model", self.cli_model, "--output-format", "json", "--system-prompt-file", str(Path(cwd, "system.txt")),
                "--disallowedTools", DENY_TOOLS, "--strict-mcp-config", "--no-session-persistence", "--max-turns", "3"]
        # (empty-string arguments such as --tools "" do not survive Windows .cmd shims, so tools are denied by name;
        #  "*" also removed the structured-output tool, so --json-schema produced prose: first run 0/36, recorded)
        if self.effort:
            argv += ["--effort", self.effort]
        if schema is not None:
            argv += ["--json-schema", json.dumps(schema)]
        p = subprocess.run(argv, input=prompt, capture_output=True, text=True, encoding="utf-8", cwd=cwd, env=_env(), timeout=self.timeout_s)
        try:
            out = json.loads(p.stdout)
        except ValueError as e:
            raise ContractError(f"claude -p failed ({p.returncode}): {(p.stderr or p.stdout)[:300]}") from e
        text = out.get("result") or ""
        if schema is not None and out.get("structured_output") is not None:
            text = json.dumps(out["structured_output"])
        elif schema is not None and "{" in text:  # fall back to the outermost JSON object in the prose
            text = text[text.find("{"): text.rfind("}") + 1]
        u = out.get("usage") or {}
        usage = {"input": int(u.get("input_tokens", 0)) + int(u.get("cache_read_input_tokens", 0)) + int(u.get("cache_creation_input_tokens", 0)),
                 "output": int(u.get("output_tokens", 0))}
        meta = {"model_reported": list((out.get("modelUsage") or {}).keys()), "api_equiv_usd": out.get("total_cost_usd"),
                "is_error": out.get("is_error"), "num_turns": out.get("num_turns")}
        return text, usage, meta

    def _codex(self, cwd, system, prompt, schema):
        full = (f"Instructions (follow exactly):\n{system}\n\n" if system else "") + prompt
        # --ignore-user-config: the user's own Codex setup (e.g. an MCP server on localhost used by their parallel
        # Codex work) must neither be touched nor break the run; ChatGPT sign-in is kept in auth storage.
        argv = [self.exe, "exec", "--skip-git-repo-check", "--ephemeral", "--ignore-user-config", "--sandbox", "read-only", "--json",
                "-m", self.cli_model, "-C", cwd, "-o", str(Path(cwd, "last.txt"))]
        if self.effort:
            argv += ["-c", f"model_reasoning_effort={self.effort}"]
        if schema is not None:
            Path(cwd, "schema.json").write_text(json.dumps(schema), "utf-8")
            argv += ["--output-schema", str(Path(cwd, "schema.json"))]
        argv += ["-"]
        p = subprocess.run(argv, input=full, capture_output=True, text=True, encoding="utf-8", cwd=cwd, env=_env(), timeout=self.timeout_s)
        usage, model = {"input": 0, "output": 0}, None
        for line in p.stdout.splitlines():
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            if ev.get("type") == "turn.completed":
                u = ev.get("usage") or {}
                usage["input"] += int(u.get("input_tokens", 0))
                usage["output"] += int(u.get("output_tokens", 0))
            model = ev.get("model") or model
        lp = Path(cwd, "last.txt")
        if not lp.exists():
            raise ContractError(f"codex exec failed ({p.returncode}): {(p.stderr or p.stdout)[-300:]}")
        return lp.read_text("utf-8"), usage, {"model_reported": model, "returncode": p.returncode}


def probe() -> dict:
    """Which CLIs exist and how they are signed in (no secrets are read or printed)."""
    out = {"stripped_env_present": {k: (k in os.environ) for k in STRIP_ENV}}
    node = shutil.which("node")  # also: can this PC render Table works itself (art loop)?
    out["node"] = {"path": node}
    if node:
        try:
            out["node"]["version"] = subprocess.run([node, "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception as e:  # noqa: BLE001
            out["node"]["version"] = f"error: {e}"
    for kind in ("claude", "codex"):
        exe = shutil.which(kind)
        r = {"path": exe}
        if exe:
            extra = [[exe, "login", "status"], [exe, "models"]] if kind == "codex" else []
            for args in [[exe, "--version"], *extra]:
                try:
                    p = subprocess.run(args, capture_output=True, text=True, timeout=60, env=_env())
                    r[" ".join(args[1:])] = (p.stdout or p.stderr).strip()[:1500]
                except Exception as e:  # noqa: BLE001
                    r[" ".join(args[1:])] = f"error: {e}"
        out[kind] = r
    return out
