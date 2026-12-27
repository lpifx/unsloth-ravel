"""L0 Objective Symbolic Verifier for GRPO reward scoring & librmr CBR memory closure.
Supports:
- Python syntax (AST) + sandboxed subprocess unit test execution
- SymPy symbolic math verification
- Claude-like tone/clarity/anti-robotic quality heuristic for conversational warmth
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import sympy as sp


@dataclass
class VerificationOutcome:
    passed: bool
    reward: float
    error_signature: str = ""
    details: str = ""


class SymbolicL0Verifier:
    """Objective L0 verifier used both in GRPO post-training and live CBR storage."""

    def __init__(self, timeout_s: float = 3.0):
        self.timeout_s = timeout_s

    @staticmethod
    def extract_python_code(text: str) -> str:
        blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
        if blocks:
            return "\n\n".join(b.strip() for b in blocks if b.strip())
        # Handle unclosed fenced code block cleanly
        m = re.search(r"```(?:python|py)?\s*\n(.*)$", text, flags=re.DOTALL | re.IGNORECASE)
        if m:
            return m.group(1).strip()
        return text.strip()

    def verify_python(self, response: str, test_code: str = "") -> VerificationOutcome:
        code = self.extract_python_code(response)
        if not code:
            return VerificationOutcome(False, -0.5, "EMPTY_CODE", "No Python code block found")

        try:
            ast.parse(code)
        except SyntaxError as e:
            return VerificationOutcome(False, -0.3, f"SyntaxError: {e.msg}", str(e))

        if not test_code.strip():
            return VerificationOutcome(True, 0.5, "", "AST valid")

        full_script = f"{code}\n\n{test_code}\n"
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True) as tf:
                tf.write(full_script)
                tf.flush()
                proc = subprocess.run(
                    [sys.executable, tf.name],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_s,
                )
            if proc.returncode == 0:
                return VerificationOutcome(True, 1.0, "", "All unit tests passed")
            err = (proc.stderr or proc.stdout).strip().splitlines()
            sig = err[-1] if err else f"ExitCode {proc.returncode}"
            return VerificationOutcome(False, 0.1, sig[:256], (proc.stderr or "")[:500])
        except subprocess.TimeoutExpired:
            return VerificationOutcome(False, -0.2, "TimeoutExpired", "Execution timed out")
        except Exception as exc:
            return VerificationOutcome(False, -0.2, type(exc).__name__, str(exc))

    def verify_sympy_equiv(self, predicted_expr: str, target_expr: str) -> VerificationOutcome:
        try:
            a = sp.sympify(predicted_expr)
            b = sp.sympify(target_expr)
            diff = sp.simplify(a - b)
            if diff == 0:
                return VerificationOutcome(True, 1.0, "", f"SymPy exact match: {a} == {b}")
            return VerificationOutcome(False, 0.0, "SymPyMismatch", f"{a} != {b}")
        except Exception as exc:
            return VerificationOutcome(False, -0.2, f"SymPyParseError: {type(exc).__name__}", str(exc))

    @staticmethod
    def score_claude_warmth(text: str) -> float:
        """Rewards clear, natural, grounded, human-like expression; penalizes robotic boilerplate."""
        if not text or len(text.strip()) < 15:
            return -0.2
        score = 0.0
        robotic_cliches = [
            "作为一个人工智能",
            "作为AI语言模型",
            "As an AI language model",
            "I am an AI assistant",
            "希望对你有所帮助！",
            "如果您还有其他问题，请随时提问",
            "In conclusion, it is important to note",
        ]
        for c in robotic_cliches:
            if c.lower() in text.lower():
                score -= 0.25
        # Reward natural structure, direct reasoning, and non-repetitive phrasing
        lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
        if len(lines) >= 2:
            score += 0.15
        if len(set(lines)) / max(1, len(lines)) > 0.85:
            score += 0.15
        return max(-0.5, min(0.5, score))


def verify_code_and_math(response: str, test_code: str = "", target_expr: str = "") -> Dict[str, Any]:
    verifier = SymbolicL0Verifier()
    if test_code:
        out = verifier.verify_python(response, test_code)
    elif target_expr:
        out = verifier.verify_sympy_equiv(response, target_expr)
    else:
        out = verifier.verify_python(response)
    warmth = verifier.score_claude_warmth(response)
    return {
        "passed": out.passed,
        "code_reward": out.reward,
        "warmth_reward": warmth,
        "total_reward": round(out.reward + 0.3 * warmth, 4),
        "error_signature": out.error_signature,
        "details": out.details,
    }
