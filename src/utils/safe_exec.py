import contextlib
import io
import signal
from typing import Any


class TimeoutError(RuntimeError):
    pass


def _timeout_handler(signum: int, frame: object) -> None:
    raise TimeoutError("Execution timed out")


def run_restricted(
    code_obj: object,
    timeout_seconds: int = 3,
    extra_globals: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    safe_builtins = {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "float": float,
        "int": int,
        "isinstance": isinstance,
        "frozenset": frozenset,
        "len": len,
        "list": list,
        "locals": locals,
        "max": max,
        "min": min,
        "next": next,
        "pow": pow,
        "print": print,
        "range": range,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
    }
    globals_dict: dict[str, Any] = {"__builtins__": safe_builtins}
    if extra_globals:
        globals_dict.update(extra_globals)
    old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.setitimer(signal.ITIMER_REAL, timeout_seconds)
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            exec(code_obj, globals_dict, globals_dict)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)
    return globals_dict, stdout.getvalue(), stderr.getvalue()
