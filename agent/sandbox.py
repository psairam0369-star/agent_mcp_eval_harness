"""Sandboxed Python executor.

Two backends, auto-selected:

  * **docker** (preferred when available): runs the snippet in a throwaway
    container with `--network none`, a memory cap, a pid cap, and a read-only
    root except for a scoped /work mount. This is the real isolation boundary.
  * **subprocess** (portable fallback, e.g. macOS without Docker): a child
    `python` process with `resource` rlimits (CPU seconds, address space) and a
    wall-clock timeout, in a scoped temp dir. **Caveat, stated honestly in the
    README:** rlimits bound CPU/memory/time but do NOT provide network
    isolation on all platforms. Never rely on the subprocess backend for
    genuinely untrusted code — it exists so the project runs anywhere.

Both enforce a hard wall-clock timeout. `prove_timeout_kills_runaway()` is a
self-test that runs `while True: pass` and asserts it is killed — the spec calls
this out as a required demonstration.
"""

from __future__ import annotations

import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass


@dataclass
class SandboxResult:
    stdout: str
    stderr: str
    returncode: int
    wall_seconds: float
    timed_out: bool
    backend: str


def _docker_available() -> bool:
    return shutil.which("docker") is not None and (
        subprocess.run(["docker", "info"], capture_output=True).returncode == 0
    )


def _run_subprocess(code: str, workdir: str, timeout_s: float,
                    mem_mb: int, cpu_s: int) -> SandboxResult:
    def _limits():
        # Child-process resource limits, applied after fork, before exec.
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        soft = mem_mb * 1024 * 1024
        try:
            resource.setrlimit(resource.RLIMIT_AS, (soft, soft))
        except (ValueError, OSError):
            pass  # RLIMIT_AS unsupported on some macOS configs; CPU+wall still apply
        try:
            resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
        except (ValueError, OSError):
            pass

    src = os.path.join(workdir, "_snippet.py")
    with open(src, "w") as f:
        f.write(code)

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-S", src],
            cwd=workdir,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            preexec_fn=_limits,
            env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0"},
        )
        return SandboxResult(proc.stdout[-8000:], proc.stderr[-4000:],
                             proc.returncode, time.perf_counter() - t0, False,
                             "subprocess")
    except subprocess.TimeoutExpired as e:
        return SandboxResult((e.stdout or b"").decode("utf-8", "replace")[-8000:]
                             if isinstance(e.stdout, bytes) else (e.stdout or "")[-8000:],
                             "TIMEOUT: exceeded wall-clock limit",
                             -9, time.perf_counter() - t0, True, "subprocess")


def _run_docker(code: str, workdir: str, timeout_s: float,
                mem_mb: int, cpu_s: int) -> SandboxResult:
    src = os.path.join(workdir, "_snippet.py")
    with open(src, "w") as f:
        f.write(code)
    cmd = [
        "docker", "run", "--rm",
        "--network", "none",
        "--memory", f"{mem_mb}m", "--memory-swap", f"{mem_mb}m",
        "--pids-limit", "64",
        "--cpus", "1",
        "--read-only",
        "-v", f"{workdir}:/work:rw",
        "-w", "/work",
        "python:3.12-slim",
        "timeout", "-s", "KILL", str(int(timeout_s)),
        "python", "-I", "-S", "_snippet.py",
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout_s + 15)
        timed = proc.returncode in (124, 137)  # timeout / SIGKILL
        return SandboxResult(proc.stdout[-8000:], proc.stderr[-4000:],
                             proc.returncode, time.perf_counter() - t0, timed,
                             "docker")
    except subprocess.TimeoutExpired:
        return SandboxResult("", "TIMEOUT: docker did not return", -9,
                             time.perf_counter() - t0, True, "docker")


class Sandbox:
    def __init__(self, backend: str = "auto", timeout_s: float = 6.0,
                 mem_mb: int = 256, cpu_s: int = 5):
        if backend == "auto":
            backend = "docker" if _docker_available() else "subprocess"
        self.backend = backend
        self.timeout_s = timeout_s
        self.mem_mb = mem_mb
        self.cpu_s = cpu_s

    def run(self, code: str, files: dict[str, str] | None = None) -> SandboxResult:
        workdir = tempfile.mkdtemp(prefix="sbx_")
        try:
            for name, content in (files or {}).items():
                # Scope writes to the workdir; reject path traversal.
                safe = os.path.basename(name)
                with open(os.path.join(workdir, safe), "w") as f:
                    f.write(content)
            runner = _run_docker if self.backend == "docker" else _run_subprocess
            return runner(code, workdir, self.timeout_s, self.mem_mb, self.cpu_s)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)


def prove_timeout_kills_runaway(backend: str = "auto") -> dict:
    """Required demonstration: a runaway loop is killed by the timeout."""
    sbx = Sandbox(backend=backend, timeout_s=3.0)
    res = sbx.run("while True:\n    pass\n")
    ok = res.timed_out and res.wall_seconds < 10
    return {
        "backend": res.backend,
        "timed_out": res.timed_out,
        "wall_seconds": round(res.wall_seconds, 2),
        "returncode": res.returncode,
        "passed": ok,
    }


if __name__ == "__main__":
    import json

    print("[sandbox] timeout proof:", json.dumps(prove_timeout_kills_runaway()))
    sbx = Sandbox()
    r = sbx.run("print(sum(range(10)))")
    print(f"[sandbox] backend={r.backend} stdout={r.stdout.strip()!r} "
          f"rc={r.returncode} t={r.wall_seconds:.3f}s")
