"""Agent tools available to the ReAct loop.

Add new tools by writing a function decorated with ``@tool`` and adding
it to the ``TOOLS`` list at the bottom of this file.  The tool's docstring
becomes its description in the LLM's tool-use schema.
"""

from __future__ import annotations

import datetime
import math

from langchain_core.tools import tool


@tool
def get_current_time() -> str:
    """Return the current UTC date and time in ISO-8601 format.

    Useful when the user asks what time it is or needs a timestamp.
    """
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression and return the result as a string.

    Supports basic arithmetic (+, -, *, /), exponentiation (**), and
    common math functions (sqrt, sin, cos, tan, log, pi, e).

    Args:
        expression: A mathematical expression, e.g. "2 + 3 * 4" or "sqrt(144)".
    """
    allowed_names = {
        "sqrt": math.sqrt,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "log": math.log,
        "log10": math.log10,
        "pi": math.pi,
        "e": math.e,
        "abs": abs,
        "round": round,
        "pow": pow,
    }
    try:
        result = eval(expression, {"__builtins__": {}}, allowed_names)  # noqa: S307
        return str(result)
    except Exception as exc:
        return f"Error evaluating expression: {exc}"


@tool
def string_length(text: str) -> str:
    """Return the character length of the provided text.

    Args:
        text: The string to measure.
    """
    return str(len(text))


# ── Public list used by graph.py to bind tools to the model ──────────
TOOLS: list = [
    get_current_time,
    calculator,
    string_length,
]