import subprocess
import io
import math
import sympy
import contextlib
import signal
from typing import Any

TIMEOUT_SECONDS = 5

BASH_ALLOWED_PREFIXES = [
    "echo ", "cat ", "wc ", "grep ", "ls ", "python3 -c", "python -c"
]

class ToolTimeoutError(Exception):
    pass

def _timeout_handler(signum, frame):
    raise ToolTimeoutError("Tool execution timed out")

def safe_calculator(expression: str) -> str:
    try:
        signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(TIMEOUT_SECONDS)
        result = sympy.sympify(expression, evaluate=True)
        signal.alarm(0)
        return str(result)
    except ToolTimeoutError:
        return "Error: calculator timed out"
    except Exception:
        try:
            allowed_names = {k: v for k, v in math.__dict__.items() if not k.startswith("_")}
            result = eval(expression, {"__builtins__": {}}, allowed_names)
            return str(result)
        except Exception as e2:
            return f"Error: {str(e2)}"

def safe_python_repl(code: str) -> str:
    BLOCKED = ["os", "sys", "subprocess", "socket", "shutil", "pathlib",
               "importlib", "builtins", "open", "__import__"]
    for blocked in BLOCKED:
        if blocked in code:
            return f"Error: use of '{blocked}' is not allowed in python_repl"

    stdout_capture = io.StringIO()
    try:
        signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(TIMEOUT_SECONDS)

        safe_globals = {
            "__builtins__": {
                "print": print, "range": range, "len": len, "sum": sum,
                "max": max, "min": min, "abs": abs, "round": round,
                "int": int, "float": float, "str": str, "list": list,
                "dict": dict, "set": set, "tuple": tuple,
                "enumerate": enumerate, "zip": zip, "map": map,
                "filter": filter, "sorted": sorted, "reversed": reversed,
                "True": True, "False": False, "None": None,
            },
            "math": math,
        }

        with contextlib.redirect_stdout(stdout_capture):
            exec(code, safe_globals)

        signal.alarm(0)
        output = stdout_capture.getvalue().strip()
        return output if output else "(no output)"
    except ToolTimeoutError:
        return "Error: python_repl timed out"
    except Exception as e:
        return f"Error: {str(e)}"

def safe_bash(command: str) -> str:
    command = command.strip()
    allowed = any(command.startswith(prefix) for prefix in BASH_ALLOWED_PREFIXES)
    if not allowed:
        return f"Error: command not allowed. Only these prefixes are permitted: {BASH_ALLOWED_PREFIXES}"

    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
        )
        output = result.stdout.strip()
        if result.returncode != 0:
            return f"Error (exit {result.returncode}): {result.stderr.strip()}"
        return output if output else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: bash command timed out"
    except Exception as e:
        return f"Error: {str(e)}"


TOOL_REGISTRY = {
    "calculator": safe_calculator,
    "python_repl": safe_python_repl,
    "bash": safe_bash,
}

def call_tool(tool_name: str, args: dict) -> str:
    if tool_name not in TOOL_REGISTRY:
        return f"Error: unknown tool '{tool_name}'. Available: {list(TOOL_REGISTRY.keys())}"

    fn = TOOL_REGISTRY[tool_name]
    if tool_name == "calculator":
        return fn(args.get("expression", ""))
    elif tool_name == "python_repl":
        return fn(args.get("code", ""))
    elif tool_name == "bash":
        return fn(args.get("command", ""))
    return "Error: bad args"
