"""Safe local code execution engine for competitive programming and LeetCode problems.

Supports:
- Running Python code with stdin and capturing stdout/stderr
- Execution timeout enforcement (prevents infinite loops / TLE)
- Error diagnostics (SyntaxError, RuntimeException, MemoryError, TLE)
- Automatic output normalization and comparison
"""

import sys
import subprocess
import time
from typing import Dict, Any, Optional


def execute_code(
    code: str,
    stdin: str = "",
    timeout: float = 3.0,
    python_executable: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute Python code in an isolated subprocess with provided stdin.
    
    Args:
        code: Python source code to execute.
        stdin: Standard input string to supply to the process.
        timeout: Maximum seconds to allow execution before timing out.
        python_executable: Path to python interpreter (defaults to current sys.executable).
        
    Returns:
        dict with keys:
            - success: bool (exit code 0 and no unhandled exception)
            - stdout: str (stripped standard output)
            - stderr: str (stripped standard error)
            - exit_code: int
            - timed_out: bool
            - execution_time_ms: float
            - status: str ("OK", "WRONG_ANSWER", "RUNTIME_ERROR", "TIMEOUT", "SYNTAX_ERROR")
    """
    if python_executable is None:
        python_executable = sys.executable

    start_time = time.perf_counter()
    try:
        proc = subprocess.run(
            [python_executable, "-c", code],
            input=stdin,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
        stdout = proc.stdout.strip()
        stderr = proc.stderr.strip()
        exit_code = proc.returncode

        if exit_code == 0:
            status = "OK"
            success = True
        elif "SyntaxError" in stderr or "IndentationError" in stderr:
            status = "SYNTAX_ERROR"
            success = False
        else:
            status = "RUNTIME_ERROR"
            success = False

        return {
            "success": success,
            "stdout": stdout,
            "stderr": stderr,
            "exit_code": exit_code,
            "timed_out": False,
            "execution_time_ms": duration_ms,
            "status": status,
        }

    except subprocess.TimeoutExpired as e:
        duration_ms = round(timeout * 1000, 2)
        stdout = e.stdout.strip() if e.stdout else ""
        stderr = e.stderr.strip() if e.stderr else "Execution timed out (Time Limit Exceeded)"
        return {
            "success": False,
            "stdout": stdout,
            "stderr": stderr,
            "exit_code": -1,
            "timed_out": True,
            "execution_time_ms": duration_ms,
            "status": "TIMEOUT",
        }
    except Exception as e:
        duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return {
            "success": False,
            "stdout": "",
            "stderr": str(e),
            "exit_code": -1,
            "timed_out": False,
            "execution_time_ms": duration_ms,
            "status": "INTERNAL_ERROR",
        }


def normalize_output(text: str) -> str:
    """Normalize output by trimming whitespace and line-endings."""
    if not text:
        return ""
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    return "\n".join(lines)


def compare_outputs(actual: str, expected: str) -> bool:
    """Compare actual and expected output ignoring trailing/leading whitespace."""
    return normalize_output(actual) == normalize_output(expected)
