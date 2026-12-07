"""CacheMind-Ranger: an LLM writes pandas code that retrieves evidence from the trace database.

The prompts and the code-cleaning step are copied verbatim from the
"LLM_Retriever Experiment" section of code_files/RAG_application_OpenAI.ipynb.

The notebook ran the generated code with a plain exec(). The demo runs it in a
sandbox instead (see RangerSandbox), because a demo may take questions from
people other than its host:

* A worker process is forked as soon as the trace database is loaded, before the
  app reads any API key, and deletes API keys from its environment. Generated
  code only ever runs in children of this worker, so it cannot see the host's
  or a visitor's key.
* Each piece of generated code runs in a fresh child of the worker that cannot
  open files or sockets (every new file descriptor is refused), cannot start
  processes or write files, and is limited in CPU time and memory. Builtins
  such as open/eval/exec are removed and imports are limited to an allowlist.

This raises the bar considerably but is not a security boundary like a
container or VM: run public deployments in a container as well.
"""
import builtins
import multiprocessing
import os
import re
import resource
import select
import signal
import threading
import time
from pathlib import Path

# Verbatim value of system_prompt in the notebook (including its leading newline and indentation).
SYSTEM_PROMPT = (Path(__file__).resolve().parent / "ranger_system_prompt.txt").read_text(encoding="utf-8")


def user_prompt(query: str) -> str:
    return f"User's question: {query}\n Write only the Python code. No explanations. Directly write the code and don't write any comments. Don't mention python either."


def clean_llm_code(code: str) -> str:
    code = code.strip()
    if code.startswith("```"):
        code = re.sub(r"^```(?:python)?\n?", "", code)
        code = re.sub(r"\n?```$", "", code)
    if code.startswith(("'''", '"""')):
        code = code.strip("'''").strip('"""')
    return code.strip()


def prompt_gen(result: str, query: str) -> str:
    prompt_text = "You are an expert in computer architecture and your job is to answer questions given data from cache traces. "
    prompt_text += "Base your response on the following data and your knowledge of computer architecture.\n\n"
    prompt_text += "<CONTEXT>\n"
    prompt_text += "The following data is relevant to the question:\n"
    prompt_text += result + "\n"
    prompt_text += "</CONTEXT>\n"
    prompt_text += "Based only on the above context, answer the following question with technical precision.\n"
    prompt_text += f"\nUser's question: {query}\n"
    prompt_text += "The correct answer is, "
    return prompt_text


# --------------------------------------------------------------------------- sandbox

ALLOWED_IMPORTS = {
    "pandas", "numpy", "re", "math", "statistics", "collections", "itertools",
    "functools", "operator", "json", "datetime", "decimal", "fractions", "string", "textwrap",
}
REMOVED_BUILTINS = {
    "open", "exec", "eval", "compile", "input", "breakpoint", "help", "exit", "quit",
    "globals", "vars", "memoryview", "__loader__", "__spec__",
}
SECRET_ENV_HINTS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")
MAX_RESULT_CHARS = 50_000


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0 or name.split(".")[0] not in ALLOWED_IMPORTS:
        raise ImportError(f"import of {name!r} is not allowed in the demo sandbox")
    return builtins.__import__(name, globals, locals, fromlist, level)


def _safe_builtins() -> dict:
    safe = {k: v for k, v in vars(builtins).items() if k not in REMOVED_BUILTINS}
    safe["__import__"] = _safe_import
    return safe


def _vm_size_bytes() -> int:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmSize:"):
                return int(line.split()[1]) * 1024
    return 0


def _run_in_child(code: str, data: dict, wfd: int, cpu_seconds: int, extra_mem: int) -> None:
    """Runs in a forked grandchild; never returns."""
    try:
        vm_limit = _vm_size_bytes() + extra_mem
        devnull = os.open(os.devnull, os.O_RDWR)
        for fd in (0, 1, 2):
            os.dup2(devnull, fd)
        os.dup2(wfd, 3)
        os.closerange(4, resource.getrlimit(resource.RLIMIT_NOFILE)[0])
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_NOFILE, (4, 4))  # fds 0-3 are in use: no new files or sockets
        resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))   # no new processes
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))   # no file writes
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
        if vm_limit:
            resource.setrlimit(resource.RLIMIT_AS, (vm_limit, vm_limit))

        local_vars = {"loaded_data": data}
        try:
            exec(code, {"__builtins__": _safe_builtins()}, local_vars)
            result = local_vars.get("result", None)
        except BaseException as e:  # noqa: BLE001 - report everything back to the app
            result = f"Code execution failed: {str(e) or type(e).__name__}\n\nGenerated Code:\n{code}"
        if not isinstance(result, str):
            try:
                result = str(result)
            except Exception as e:  # noqa: BLE001
                result = f"[Unable to convert result to string: {str(e)}]"
        if len(result) > MAX_RESULT_CHARS:
            result = result[:MAX_RESULT_CHARS] + f"\n[... truncated to {MAX_RESULT_CHARS} characters by the demo]"
        payload = result.encode("utf-8", "replace")
        view = memoryview(payload)
        while view:
            n = os.write(3, view)
            view = view[n:]
    finally:
        os._exit(0)


def _execute(code: str, data: dict, cpu_seconds: int, wall_seconds: int, extra_mem: int) -> str:
    """Fork a restricted child, run the code there, and collect its result."""
    rfd, wfd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(rfd)
        _run_in_child(code, data, wfd, cpu_seconds, extra_mem)
    os.close(wfd)
    chunks, deadline, timed_out = [], time.monotonic() + wall_seconds, False
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            ready, _, _ = select.select([rfd], [], [], remaining)
            if not ready:
                continue
            chunk = os.read(rfd, 65536)
            if not chunk:
                break
            chunks.append(chunk)
    finally:
        os.close(rfd)
        if timed_out:
            os.kill(pid, signal.SIGKILL)
        _, status = os.waitpid(pid, 0)
    if timed_out:
        return f"Code execution failed: timed out after {wall_seconds} s\n\nGenerated Code:\n{code}"
    if not chunks and os.WIFSIGNALED(status):
        sig = signal.Signals(os.WTERMSIG(status)).name
        return f"Code execution failed: stopped by the sandbox ({sig}, CPU or memory limit)\n\nGenerated Code:\n{code}"
    return b"".join(chunks).decode("utf-8", "replace")


_WARMUP = """
import pandas as pd, numpy as np, re, json, math, statistics, collections
_t = next(iter(loaded_data.values()))
_df = _t["data_frame"].head(200)
_s = _df.describe(include="all").to_string() + _df.head().to_string()
_s += str(_df["evict"].value_counts(normalize=True)) + str(_df.groupby("program_counter")["is_miss"].agg(["mean", "count"]))
_s += str(pd.to_numeric(_df["accessed_address_reuse_distance"], errors="coerce").quantile([0.25, 0.5]))
_s += str(_df.query('evict == "Cache Miss"').shape) + str(_df["program_counter"].str.lower().unique()[:3])
_s += str(re.search(r"(\\d+) total misses", _t["metadata"])) + f"{np.mean([1.0, 2.0]):.2f}"
result = _s
"""


def _worker_main(conn, data: dict, cpu_seconds: int, wall_seconds: int, extra_mem: int) -> None:
    for name in list(os.environ):
        if any(h in name.upper() for h in SECRET_ENV_HINTS):
            del os.environ[name]
    # Import lazily loaded modules now: the sandboxed children cannot open files to import them.
    exec(_WARMUP, {}, {"loaded_data": data})
    while True:
        try:
            code = conn.recv()
        except EOFError:
            break
        if code is None:
            break
        try:
            conn.send(_execute(code, data, cpu_seconds, wall_seconds, extra_mem))
        except Exception as e:  # noqa: BLE001
            conn.send(f"Code execution failed: sandbox error: {e}\n\nGenerated Code:\n{code}")
    os._exit(0)


class RangerSandbox:
    """Runs generated code against the trace database in a key-free worker process.

    Create it right after loading the trace database and before reading any API key.
    """

    def __init__(self, data: dict, cpu_seconds: int = 30, wall_seconds: int = 60, extra_mem_gb: int = 8):
        ctx = multiprocessing.get_context("fork")
        self._conn, child_conn = ctx.Pipe()
        self._proc = ctx.Process(
            target=_worker_main,
            args=(child_conn, data, cpu_seconds, wall_seconds, extra_mem_gb * 2**30),
            daemon=True,
        )
        self._proc.start()
        child_conn.close()
        self._lock = threading.Lock()

    def run(self, code: str) -> str:
        with self._lock:
            if not self._proc.is_alive():
                return f"Code execution failed: the sandbox worker is not running\n\nGenerated Code:\n{code}"
            self._conn.send(code)
            return self._conn.recv()

    def close(self) -> None:
        try:
            self._conn.send(None)
        except (BrokenPipeError, OSError):
            pass


# --------------------------------------------------------------------------- retrieval

def llm_code_retrieval(query: str, sandbox: RangerSandbox, client, model_name: str = "gpt-4o"):
    """Ask the LLM for retrieval code and run it. Returns (result, generated_code)."""
    kwargs = dict(
        model=model_name,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt(query)}],
    )
    try:
        response = client.chat.completions.create(temperature=0, **kwargs)
    except Exception as e:  # reasoning models accept only the default temperature
        if "temperature" not in str(e):
            raise
        response = client.chat.completions.create(**kwargs)
    generated_code = clean_llm_code(response.choices[0].message.content)
    return sandbox.run(generated_code), generated_code
