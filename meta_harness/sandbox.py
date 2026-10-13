"""Candidate execution sandbox and validation pipeline.

Candidate code is untrusted. Static checks alone are insufficient, so execution
happens inside an OS sandbox. Live commands use Bubblewrap only when its real
preflight passes; otherwise they fail closed. Offline contract/safety tests may
use the clearly-marked, non-secure `ProcessBackend`, which never gates live work.
"""

from __future__ import annotations

import os
import resource
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .config import ProtocolConfig
from .contracts import CandidateInput, CandidateOutput, deserialize_output, serialize_input
from .validation import OutputViolation, ValidationReport, static_validate, validate_output

BWRAP = shutil.which("bwrap") or "bwrap"
PRLIMIT = str(Path(shutil.which("prlimit") or "/usr/bin/prlimit").resolve())
_WORKER = Path(__file__).resolve().parent / "_candidate_worker.py"


@dataclass(frozen=True)
class SandboxConfig:
    cpu_limit_seconds: int = 10
    wall_limit_seconds: int = 20
    memory_limit_bytes: int = 512 * 1024 * 1024
    process_count: int = 32
    max_input_bytes: int = 1_000_000
    max_output_bytes: int = 500_000


@dataclass
class ExecutionResult:
    ok: bool
    output: CandidateOutput | None = None
    error: str | None = None
    returncode: int | None = None
    timed_out: bool = False
    raw_error: bytes = b""
    error_code: str | None = None
    error_case: str | None = None


@dataclass
class ProcResult:
    ok: bool
    out: bytes = b""
    err: bytes = b""
    returncode: int | None = None
    timed_out: bool = False
    size_exceeded: bool = False
    error: str | None = None


class SandboxUnavailable(Exception):
    pass


def _sanitized_env() -> dict:
    return {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"}


def _process_limits(cfg: SandboxConfig):
    def _apply():
        resource.setrlimit(resource.RLIMIT_CPU, (cfg.cpu_limit_seconds, cfg.cpu_limit_seconds + 1))
        resource.setrlimit(resource.RLIMIT_AS, (cfg.memory_limit_bytes, cfg.memory_limit_bytes))
        resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    return _apply


class ProcessBackend:
    """TEST-ONLY backend. Not a real OS sandbox and must never gate live work."""

    name = "process-test"
    secure = False

    def __init__(self, cfg: SandboxConfig):
        self.cfg = cfg

    @classmethod
    def available(cls) -> tuple[bool, str]:
        return True, "process test backend (not a security boundary)"

    def run(self, input_data: dict, source_path: Path, cfg: SandboxConfig) -> ExecutionResult:
        with tempfile.TemporaryDirectory(prefix="mh-sandbox-") as tmp:
            tmp = Path(tmp)
            input_path = tmp / "input.json"
            input_path.write_text(
                __import__("json").dumps(input_data, ensure_ascii=False), encoding="utf-8"
            )
            try:
                proc = subprocess.run(
                    [sys.executable, str(_WORKER), str(input_path), str(source_path), str(tmp)],
                    cwd=str(tmp),
                    env=_sanitized_env(),
                    capture_output=True,
                    timeout=cfg.wall_limit_seconds,
                    preexec_fn=_process_limits(cfg),
                )
            except subprocess.TimeoutExpired:
                return ExecutionResult(ok=False, error="candidate timed out", timed_out=True)

            if len(proc.stdout) > self.cfg.max_output_bytes:
                return ExecutionResult(
                    ok=False, error="candidate output exceeded size bound",
                    returncode=proc.returncode,
                    error_code="candidate_execution_failed",
                )

            if proc.returncode != 0:
                stderr = proc.stderr.decode("utf-8", errors="replace")[-4000:]
                first = stderr.splitlines()[0] if stderr.splitlines() else "unknown error"
                return ExecutionResult(
                    ok=False, error=f"candidate failed ({first})",
                    returncode=proc.returncode, raw_error=proc.stderr,
                    error_code="candidate_execution_failed",
                )
            try:
                data = __import__("json").loads(proc.stdout.decode("utf-8"))
                output = deserialize_output(data)
            except Exception as exc:  # noqa: BLE001
                return ExecutionResult(
                    ok=False, error=f"candidate produced invalid output: {exc}",
                    returncode=proc.returncode,
                    error_code="candidate_execution_failed",
                )
            return ExecutionResult(ok=True, output=output, returncode=0)


class BubblewrapBackend:
    """Real OS/container sandbox backed by bubblewrap (bwrap).

    Provides a minimal read-only runtime plus the worker/contracts and the
    single candidate source, one writable temporary directory, no network, full
    resource limits, and whole-sandbox termination on timeout. Host root, home,
    repository data, run-private data, SEARCH/FINAL records, and credentials are
    never mounted.

    ``available()`` reports truthfully whether the exact capabilities the run
    command requires (user namespace + mount + net isolation) are available.
    Live stages fail closed when this backend is unavailable; the insecure
    ProcessBackend is never selected as a live backend.
    """

    name = "bubblewrap"
    secure = True

    def __init__(self, cfg: SandboxConfig):
        self.cfg = cfg

    @classmethod
    def _bwrap(cls) -> str:
        return shutil.which("bwrap") or "bwrap"

    def run_proposer(
        self,
        cmd: list[str],
        *,
        timeout_seconds: float,
        max_output_bytes: int,
    ) -> "ProcResult":
        """Run an arbitrary (already fully-constructed, clearenv'd) sandbox cmd.

        ``cmd`` is expected to begin with the bwrap invocation and already carry
        the runtime mounts, read-only/writable binds, tmpfs, allowlist env, and
        resource limits. This adds process-group supervision, bounded streaming,
        and whole-group termination on timeout/output excess.
        """
        cfg = SandboxConfig(
            wall_limit_seconds=max(1, int(timeout_seconds)),
            max_output_bytes=max_output_bytes,
        )
        if not _has_post_namespace_nproc_limit(cmd, cfg):
            return ProcResult(ok=False, error="sandbox proposer command lacks the required process limit")
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
                preexec_fn=_sandbox_limits(cfg, defer_nproc=True),
            )
        except Exception as exc:  # noqa: BLE001
            return ProcResult(ok=False, error=f"sandbox proposer launch failed: {_sanitize_error(str(exc))}")

        out, err, timed_out, size_exceeded = _communicate_bounded(proc, cfg)
        if timed_out:
            _kill_process_group(proc)
            proc.wait()
            return ProcResult(ok=False, out=out, err=err, returncode=proc.returncode, timed_out=True)
        if size_exceeded:
            _kill_process_group(proc)
            proc.wait()
            return ProcResult(ok=False, out=out, err=err, returncode=proc.returncode, size_exceeded=True)
        proc.wait()
        if proc.returncode != 0:
            return ProcResult(
                ok=False, out=out, err=err, returncode=proc.returncode,
                error=f"proposer exited {proc.returncode}",
            )
        return ProcResult(ok=True, out=out, err=err, returncode=0)

    @classmethod
    def _probe_command(cls) -> list[str]:
        """Build the exact probe command used to verify run() capabilities.

        The probe clears the inherited environment, installs the same minimal
        read-only runtime/worker mounts a real run would use, and executes the
        actual interpreter that ``run()`` relies on. This verifies the user
        namespace, mount, and interpreter capabilities ``run()`` requires,
        rather than a different ``--ro-bind / /`` command.
        """
        cmd = [BWRAP, "--unshare-all", "--new-session", "--die-with-parent", "--clearenv"]
        cmd += _runtime_mounts()
        cmd += ["--tmpfs", "/tmp"]
        cmd += _dev_mounts()
        cmd += _sandbox_env_args(["/usr/bin:/bin"])
        cmd += _post_namespace_nproc_args(SandboxConfig())
        cmd += [sys.executable, "-c", "import sys, json; sys.exit(0)"]
        return cmd

    @classmethod
    def available(cls) -> tuple[bool, str]:
        bwrap = shutil.which("bwrap")
        if not bwrap:
            return False, "bwrap not installed"
        if not shutil.which("prlimit"):
            return False, "prlimit not installed"
        probe = cls._probe_command()
        try:
            proc = subprocess.run(
                probe,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=20,
                preexec_fn=_sandbox_limits(SandboxConfig(), defer_nproc=True),
            )
        except Exception as exc:  # noqa: BLE001
            return False, f"bubblewrap preflight FAILED: {_sanitize_error(str(exc))}"
        if proc.returncode == 0:
            return True, "bubblewrap secure sandbox available (clearenv + isolated runtime verified)"
        err = proc.stderr.decode("utf-8", errors="replace").strip().splitlines()
        reason = _sanitize_error((err[0] if err else f"exit {proc.returncode}")[:200])
        return False, f"bubblewrap preflight FAILED: {reason}"

    def _mounts(self, source_path: Path) -> list[str]:
        m: list[str] = []
        m += _runtime_mounts()
        # Mount the exact worker + contracts files needed, not the whole package
        # or repository. The untrusted candidate needs only the fixed worker and
        # the frozen contracts/config __init__ that it imports.
        for name in ("_candidate_worker.py", "__init__.py", "contracts.py", "config.py"):
            host = _WORKER.parent / name
            if not host.is_file():
                raise SandboxUnavailable(f"missing meta_harness runtime file: {name}")
            m += ["--ro-bind", str(host), f"/mh/meta_harness/{name}"]
        # single candidate source, read-only, at a fixed location.
        m += ["--ro-bind", str(Path(source_path).resolve()), "/candidate/harness.py"]
        # exactly one writable temporary directory.
        m += ["--tmpfs", "/tmp"]
        m += _dev_mounts()
        return m

    def run(self, input_data: dict, source_path: Path, cfg: SandboxConfig) -> ExecutionResult:
        with tempfile.TemporaryDirectory(prefix="mh-bwrap-") as host_tmp:
            host_tmp = Path(host_tmp)
            input_path = host_tmp / "input.json"
            input_path.write_text(__import__("json").dumps(input_data, ensure_ascii=False), encoding="utf-8")
            if input_path.stat().st_size > cfg.max_input_bytes:
                return ExecutionResult(
                    ok=False,
                    error="candidate input exceeded size bound",
                    error_code="candidate_execution_failed",
                )

            cmd = [BWRAP, "--unshare-all", "--new-session", "--die-with-parent", "--clearenv"]
            cmd += self._mounts(source_path)
            cmd += ["--ro-bind", str(input_path), "/input.json"]
            cmd += _sandbox_env_args([f"{sys.prefix}/bin", "/usr/bin:/bin"])
            cmd += _post_namespace_nproc_args(cfg)
            cmd += [sys.executable, "/mh/meta_harness/_candidate_worker.py",
                    "/input.json", "/candidate/harness.py", "/tmp"]

            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    start_new_session=True,
                    preexec_fn=_sandbox_limits(cfg, defer_nproc=True),
                )
            except Exception as exc:  # noqa: BLE001
                return ExecutionResult(ok=False, error=f"sandbox launch failed: {_sanitize_error(str(exc))}")

            out, err, timed_out, size_exceeded = _communicate_bounded(proc, cfg)
            if timed_out:
                _kill_process_group(proc)
                proc.wait()
                return ExecutionResult(
                    ok=False, error="candidate timed out in sandbox",
                    returncode=proc.returncode, timed_out=True,
                    raw_error=(err or b"")[-4000:],
                )
            if size_exceeded:
                _kill_process_group(proc)
                proc.wait()
                return ExecutionResult(
                    ok=False, error="candidate output exceeded size bound",
                    returncode=proc.returncode,
                    error_code="candidate_execution_failed",
                )
            if proc.returncode != 0:
                return ExecutionResult(
                    ok=False,
                    error=f"candidate failed in sandbox (exit {proc.returncode})",
                    returncode=proc.returncode,
                    raw_error=(err or b"")[-4000:],
                    error_code="candidate_execution_failed",
                )
            try:
                data = __import__("json").loads(out.decode("utf-8"))
                output = deserialize_output(data)
            except Exception as exc:  # noqa: BLE001
                return ExecutionResult(
                    ok=False,
                    error=f"candidate produced invalid output: {_sanitize_error(str(exc))}",
                    returncode=proc.returncode,
                    error_code="candidate_execution_failed",
                )
            return ExecutionResult(ok=True, output=output, returncode=0)


def _runtime_mounts() -> list[str]:
    """Minimal read-only runtime: system libs/loader plus the real interpreter."""
    m: list[str] = []
    seen = set()
    for d in ("/usr", "/lib", "/lib64", "/usr/lib64"):
        if Path(d).exists() and d not in seen:
            seen.add(d)
            m += ["--ro-bind", d, d]
    ld_cache = Path("/etc/ld.so.cache")
    if ld_cache.exists():
        m += ["--ro-bind", str(ld_cache), str(ld_cache)]
    for prefix in _interpreter_prefixes():
        if Path(prefix).exists() and prefix not in seen:
            seen.add(prefix)
            m += ["--ro-bind", prefix, prefix]
    return m


def _interpreter_prefixes() -> list[str]:
    prefixes: list[str] = []
    for attr in ("base_prefix", "prefix"):
        try:
            val = getattr(sys, attr)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(val, str) and val:
            prefixes.append(val)
    exe_dir = Path(sys.executable).resolve().parent
    prefixes.append(str(exe_dir.parent))
    return prefixes


def _dev_mounts() -> list[str]:
    m: list[str] = []
    for devname in ("null", "zero", "random", "urandom"):
        m += ["--dev-bind", f"/dev/{devname}", f"/dev/{devname}"]
    return m


def _sandbox_env_args(path_value: list[str]) -> list[str]:
    # Background starts empty (--clearenv already applied earlier in the command
    # construction); here we add only the explicit minimal allowlist.
    return [
        "--setenv", "PATH", ":".join(path_value),
        "--setenv", "LANG", "C.UTF-8",
        "--setenv", "HOME", "/nonexistent",
        "--setenv", "PYTHONNOUSERSITE", "1",
        "--setenv", "PYTHONPATH", "",
        "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
    ]


def _communicate_bounded(
    proc: subprocess.Popen, cfg: SandboxConfig
) -> tuple[bytes, bytes, bool, bool]:
    """Stream stdout/stderr incrementally with a hard bound per stream.

    Never buffers unlimited output in the parent before checking the configured
    bound: the cap is enforced while streaming, and the sandbox process group is
    terminated as soon as any stream exceeds it. Returns
    (out, err, timed_out, size_exceeded).
    """
    import select
    import time

    try:
        os.set_blocking(proc.stdout.fileno(), False)
        os.set_blocking(proc.stderr.fileno(), False)
    except (AttributeError, OSError):
        pass
    out, err = bytearray(), bytearray()
    cap = cfg.max_output_bytes
    deadline = time.monotonic() + cfg.wall_limit_seconds
    timed_out = False
    size_exceeded = False
    ready = [proc.stdout, proc.stderr]

    while True:
        now = time.monotonic()
        if now > deadline:
            timed_out = True
            break
        try:
            r, _, _ = select.select(ready, [], [], min(0.2, max(0.0, deadline - now)))
        except (InterruptedError, OSError):
            continue
        for fobj in r:
            try:
                chunk = fobj.read(65536)
            except BlockingIOError:
                continue
            if not chunk:
                continue
            if fobj is proc.stdout:
                out += chunk
            else:
                err += chunk
            if len(out) > cap or len(err) > cap:
                size_exceeded = True
                break
        if size_exceeded:
            break
        if proc.poll() is not None:
            for fobj in ready:
                while True:
                    try:
                        chunk = fobj.read(65536)
                    except BlockingIOError:
                        break
                    if not chunk:
                        break
                    if fobj is proc.stdout:
                        out += chunk
                    else:
                        err += chunk
                    if len(out) > cap or len(err) > cap:
                        size_exceeded = True
                        break
                if size_exceeded:
                    break
            break
    return bytes(out), bytes(err), timed_out, size_exceeded


def _post_namespace_nproc_args(cfg: SandboxConfig) -> list[str]:
    """Apply the process limit after bwrap's setup forks, before untrusted code."""
    return ["--", PRLIMIT, f"--nproc={cfg.process_count}:{cfg.process_count}", "--"]


def _has_post_namespace_nproc_limit(cmd: list[str], cfg: SandboxConfig) -> bool:
    """Reject proposer commands that omit the trusted in-sandbox limit wrapper."""
    marker = _post_namespace_nproc_args(cfg)
    if not cmd or cmd[0] != BWRAP:
        return False
    try:
        command_start = cmd.index("--", 1)
    except ValueError:
        return False
    return (
        cmd[command_start:command_start + len(marker)] == marker
        and len(cmd) > command_start + len(marker)
    )


def _sandbox_limits(cfg: SandboxConfig, *, defer_nproc: bool = False):
    def _apply() -> None:
        # Fail closed: if any required resource limit cannot be installed, the
        # subprocess preexec fails and the sandbox run is refused rather than
        # silently running unconstrained.
        resource.setrlimit(resource.RLIMIT_CPU, (cfg.cpu_limit_seconds, cfg.cpu_limit_seconds + 1))
        resource.setrlimit(resource.RLIMIT_AS, (cfg.memory_limit_bytes, cfg.memory_limit_bytes))
        resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
        if not defer_nproc:
            resource.setrlimit(resource.RLIMIT_NPROC, (cfg.process_count, cfg.process_count))
        try:
            resource.setrlimit(resource.RLIMIT_FSIZE, (cfg.max_output_bytes, cfg.max_output_bytes))
        except (ValueError, OSError):
            raise
        try:
            resource.setrlimit(resource.RLIMIT_MSGQUEUE, (4096, 4096))
        except (ValueError, OSError):
            pass

    return _apply


def _kill_process_group(proc) -> None:
    import signal

    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except Exception:  # noqa: BLE001
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass


def _sanitize_error(text: str, limit: int = 200) -> str:
    if not text:
        return "unknown sandbox error"
    return " ".join(text.split())[:limit]


def resolve_backend(
    cfg: SandboxConfig,
    *,
    allow_test_backend: bool,
) -> ProcessBackend | BubblewrapBackend:
    """Pick a backend. Real backend preferred; test backend only if allowed."""
    avail, reason = BubblewrapBackend.available()
    if avail:
        return BubblewrapBackend(cfg)
    if allow_test_backend:
        # Log that we are falling back to the non-secure test backend offline.
        return ProcessBackend(cfg)
    raise SandboxUnavailable(
        f"no real OS sandbox backend available and test backend disallowed: {reason}"
    )


def run_candidate_single(
    backend,
    input_obj: CandidateInput,
    source_path: Path,
    config: ProtocolConfig,
) -> ExecutionResult:
    """Run one candidate call in the backend and validate its output invariants."""
    input_data = serialize_input(input_obj)
    result = backend.run(input_data, source_path, backend.cfg)
    if result.ok and result.output is not None:
        try:
            validate_output(input_obj, result.output, config)
        except OutputViolation as exc:
            return ExecutionResult(
                ok=False,
                error=exc.code,
                error_code=exc.code,
                error_case=exc.case,
                returncode=result.returncode,
            )
    return result


@dataclass
class CandidateValidationResult:
    report: ValidationReport
    execution_error: str | None = None
    execution_code: str | None = None
    execution_case: str | None = None
    output: CandidateOutput | None = None

    @property
    def passed(self) -> bool:
        return self.report.passed and self.execution_error is None

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "static": self.report.to_dict(),
            "execution_error": self.execution_error,
            "execution_code": self.execution_code,
            "execution_case": self.execution_case,
        }


def validate_and_run(
    source_bytes: bytes,
    contract_input: CandidateInput,
    config: ProtocolConfig,
    backend,
    *,
    runs: int = 2,
) -> CandidateValidationResult:
    """Run the full offline validation pipeline for a candidate source."""
    report = static_validate(source_bytes, config)
    if not report.passed:
        return CandidateValidationResult(report=report)
    source_path = Path(tempfile.mkdtemp(prefix="mh-cand-")) / config.candidate["source_file"]
    source_path.write_bytes(source_bytes)

    outputs: list[CandidateOutput] = []
    exec_error = None
    exec_code = None
    exec_case = None
    for _ in range(runs):
        result = run_candidate_single(backend, contract_input, source_path, config)
        if not result.ok:
            exec_error = result.error
            exec_code = result.error_code or "candidate_execution_failed"
            exec_case = result.error_case
            report.add(
                "execute",
                False,
                exec_code,
                code=exec_code,
                case=exec_case,
            )
            break
        outputs.append(result.output)
    else:
        # Determinism check across repeated runs.
        serialized = {_output_key(o) for o in outputs}
        if len(serialized) > 1:
            report.add("determinism", False, "repeated runs produced different output")
        else:
            report.add("determinism", True)
        report.add("execute", True)

    result = CandidateValidationResult(
        report=report,
        execution_error=exec_error,
        execution_code=exec_code,
        execution_case=exec_case,
    )
    if result.passed:
        result.output = outputs[0] if outputs else None

    shutil.rmtree(source_path.parent, ignore_errors=True)
    if not result.passed:
        detail = "; ".join(s.detail for s in report.stages if not s.passed)
        report.error = detail or report.error
    return result


def _output_key(output: CandidateOutput) -> str:
    import json

    return json.dumps(
        {
            "user_text": output.user_text,
            "context_text": output.context_text,
            "selected_section_ids": list(output.selected_section_ids),
            "context_spans": [
                {
                    "section_id": span.section_id,
                    "start": span.start,
                    "end": span.end,
                }
                for span in output.context_spans
            ],
            "message_plan": {"layout": output.message_plan.layout},
        },
        sort_keys=True,
        ensure_ascii=False,
    )
