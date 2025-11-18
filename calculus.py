"""
Partial Derivative (w.r.t. x) REPL

Features:
- Safe parsing of user input into a SymPy expression
- ∂/∂x only, then simplify
- Optional :latex flag to show LaTeX
- Optional :at x=... y=... z=... to evaluate derivative at a point
- Helpful errors and a simple help banner

Dependencies: sympy
"""

from __future__ import annotations  # ✅ FIXED (was _future_)

import sys
import re
from typing import Dict, List, Tuple, Optional

# Try importing sympy safely
try:
    import sympy
    from sympy import symbols, diff, simplify
    from sympy.parsing.sympy_parser import (
        parse_expr,
        standard_transformations,
        implicit_multiplication_application,
        convert_xor,
    )
except ImportError:
    print("❌ SymPy is not installed. Please run: pip install sympy")
    sys.exit(1)

# ------------------------
# Allowed symbols & funcs
# ------------------------

VAR_NAMES = ["x", "y", "z", "u", "v", "t"]
SYMBOLS = {name: symbols(name, real=True) for name in VAR_NAMES}

ALLOWED_FUNCS = {
    "sin": sympy.sin,
    "cos": sympy.cos,
    "tan": sympy.tan,
    "asin": sympy.asin,
    "acos": sympy.acos,
    "atan": sympy.atan,
    "sinh": sympy.sinh,
    "cosh": sympy.cosh,
    "tanh": sympy.tanh,
    "exp": sympy.exp,
    "log": sympy.log,  # natural log
    "sqrt": sympy.sqrt,
    "abs": sympy.Abs,
}

LOCAL_DICT = {**SYMBOLS, **ALLOWED_FUNCS}

TRANSFORMS = standard_transformations + (
    convert_xor,
    implicit_multiplication_application,
)

# ------------------------
# Helpers
# ------------------------

HELP_TEXT = r"""
Welcome to Partial d/dx!

Type a function of x (and optionally y, z, u, v, t). Examples:
  x^2*y + sin(x*y) + exp(x+y)
  (x+y)^3 / (1 + x^2)

Flags (type them after your function):
  :latex                  -> also print LaTeX form
  :at x=1 y=2             -> evaluate the derivative at a point

Allowed functions:
  sin, cos, tan, asin, acos, atan, sinh, cosh, tanh, exp, log (ln), sqrt, abs
Notes:
  - Use ^ or ** for powers (both are accepted).
  - ln(...) is supported as log(...).
  - Type 'help' to see this message again. Type 'quit' to exit.
"""


def normalize_input(s: str) -> str:
    s = s.strip()
    s = s.replace("ln(", "log(")
    return s


def split_expr_and_flags(line: str) -> Tuple[str, List[str]]:
    parts = re.split(r"\s(?=:)", line.strip())
    expr = parts[0]
    flags = parts[1:] if len(parts) > 1 else []
    return expr, [f.strip() for f in flags]


def parse_point_flag(flags: List[str]) -> Dict[str, float]:
    point: Dict[str, float] = {}
    for f in flags:
        if f.startswith(":at"):
            tail = f[3:].strip()
            for tok in tail.split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    k = k.strip()
                    v = v.strip()
                    if k in SYMBOLS:
                        try:
                            point[k] = float(v)
                        except ValueError:
                            try:
                                point[k] = float(
                                    sympy.N(
                                        parse_expr(
                                            v,
                                            local_dict=LOCAL_DICT,
                                            transformations=TRANSFORMS,
                                        )
                                    )
                                )
                            except Exception:
                                pass
    return point


def flag_present(flags: List[str], name: str) -> bool:
    return any(f.strip() == name for f in flags)


def safe_parse(expr_str: str) -> sympy.Expr:
    expr = parse_expr(
        expr_str, local_dict=LOCAL_DICT, transformations=TRANSFORMS, evaluate=True
    )
    return expr


def derivative_wrt_x(expr: sympy.Expr) -> sympy.Expr:
    x = SYMBOLS["x"]
    d = diff(expr, x)
    return simplify(d)


def format_plain(expr: sympy.Expr) -> str:
    return str(expr)


def format_latex(expr: sympy.Expr) -> str:
    return sympy.latex(expr)


def evaluate_at_point(
    expr: sympy.Expr, point: Dict[str, float]
) -> Tuple[Optional[sympy.Expr], Optional[float], Optional[str]]:
    if not point:
        return None, None, None
    try:
        subs_dict = {SYMBOLS[k]: v for k, v in point.items()}
        exact = expr.subs(subs_dict)
        numeric = None
        try:
            numeric = float(sympy.N(exact))
        except Exception:
            try:
                numeric = float(exact.evalf())
            except Exception:
                pass
        return exact, numeric, None
    except Exception as e:
        return None, None, f"Evaluation error: {e}"


def repl():
    print(HELP_TEXT)
    while True:
        try:
            line = input("f(x, y, z, ...): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not line:
            continue

        low = line.lower().strip()
        if low in {"quit", "q", "exit"}:
            print("Goodbye!")
            break
        if low == "help":
            print(HELP_TEXT)
            continue

        expr_str, flags = split_expr_and_flags(line)
        expr_str = normalize_input(expr_str)

        try:
            expr = safe_parse(expr_str)
        except Exception:
            print("Parse error. Please check syntax and allowed names.")
            continue

        try:
            d = derivative_wrt_x(expr)
        except Exception as e:
            print(f"Could not differentiate w.r.t. x: {e}")
            continue

        print("∂f/∂x =", format_plain(d))

        if flag_present(flags, ":latex"):
            try:
                print("LaTeX:", format_latex(d))
            except Exception:
                print("LaTeX: (failed to render)")

        point = parse_point_flag(flags)
        if point:
            exact, numeric, err = evaluate_at_point(d, point)
            if err:
                print(err)
            else:
                label = (
                    "Value at ("
                    + ", ".join([f"{k}={point[k]}" for k in sorted(point.keys())])
                    + "):"
                )
                if exact is not None:
                    if numeric is not None:
                        print(f"{label} {exact}  ≈  {numeric}")
                    else:
                        print(f"{label} {exact}")
                elif numeric is not None:
                    print(f"{label} {numeric}")
                else:
                    print(f"{label} (could not evaluate)")
        print()


def main():
    if len(sys.argv) > 1:
        line = " ".join(sys.argv[1:])
        expr_str, flags = split_expr_and_flags(line)
        expr_str = normalize_input(expr_str)
        try:
            expr = safe_parse(expr_str)
            d = derivative_wrt_x(expr)
            print("∂f/∂x =", format_plain(d))
            if flag_present(flags, ":latex"):
                print("LaTeX:", format_latex(d))
            point = parse_point_flag(flags)
            if point:
                exact, numeric, err = evaluate_at_point(d, point)
                if err:
                    print(err)
                else:
                    label = (
                        "Value at ("
                        + ", ".join([f"{k}={point[k]}" for k in sorted(point.keys())])
                        + "):"
                    )
                    if exact is not None and numeric is not None:
                        print(f"{label} {exact}  ≈  {numeric}")
                    elif exact is not None:
                        print(f"{label} {exact}")
                    elif numeric is not None:
                        print(f"{label} {numeric}")
        except Exception as e:
            print("Error:", e)
    else:
        repl()


if __name__ == "__main__":
    main()
