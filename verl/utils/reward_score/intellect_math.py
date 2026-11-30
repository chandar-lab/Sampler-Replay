"""Math rewards: DAPO and AIME (compute_score), INTELLECT-2 math (compute_score_strict).

compute_score: verl's math_verify (verl/utils/reward_score/math_verify.py), 1 iff an answer math-verify extracts from
the response equals the ground truth in \\boxed{}, checked in its spawned process pool with a 30 s timeout. A response
without a \\boxed{} can still score.

compute_score_strict: the score-centering paper's (its envs/intellect_math.py at strict=True, verifiers 0.3.1's
MathRubric): 1 iff the last \\boxed{} of the response math-verifies against the ground truth, both wrapped in \\boxed{}
and parsed; no box, more than 50,000 characters in it, or parses and check over 5 s together score 0. As the
paper's, each verify runs in a process of its own, killed after 30 s (math_verify's regexes can backtrack for ever in C,
where no alarm interrupts them): a fresh interpreter, not a fork of verl's threaded reward worker nor a multiprocessing
child (which re-runs the parent's __main__, Ray's worker script). A child that dies scores 0, as the paper's, and is
printed; the first call asserts that a child can verify at all.
"""

import functools
import json
import subprocess
import sys

from verl.utils.reward_score import math_verify

TIMEOUT_SECONDS, MAX_VERIFY_CHARS, KILL_AFTER_SECONDS = 5, 50_000, 30.0
# verifiers 0.3.1's verify_response, in the child: reads [response, answer, timeout], prints the score
_VERIFY = r"""
import json, sys, time
from math_verify import parse, verify
response, answer, timeout = json.loads(sys.stdin.read())
start = time.perf_counter()
try:
    correct = verify(parse(f"\\boxed{{{answer}}}", parsing_timeout=timeout),
                     parse(f"\\boxed{{{response}}}", parsing_timeout=timeout), timeout_seconds=timeout)
except Exception:
    correct = False
print(float(correct) if time.perf_counter() - start <= timeout else 0.0)
"""


def compute_score(data_source, solution_str, ground_truth, extra_info=None) -> float:
    return math_verify.compute_score(solution_str, ground_truth)


def last_boxed(text: str) -> str:
    """The content of the last \\boxed{...}, braces matched; "" without one (verifiers' extract_boxed_answer)."""
    start = text.rfind("\\boxed{")
    if start == -1:
        return ""
    depth = 1
    for i in range(start + len("\\boxed{"), len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            return text[start + len("\\boxed{") : i]
    return ""


def _verify(response: str, answer: str) -> float:
    try:
        out = subprocess.run(
            [sys.executable, "-I", "-c", _VERIFY],
            input=json.dumps([response, answer, TIMEOUT_SECONDS]),
            capture_output=True,
            text=True,
            timeout=KILL_AFTER_SECONDS,
        )
    except subprocess.TimeoutExpired:  # killed
        return 0.0
    if out.returncode:
        print(f"intellect_math: a verify child exited {out.returncode}: {out.stderr[-1000:]}", flush=True)
        return 0.0
    return float(out.stdout)


@functools.cache
def _check_child() -> None:
    assert _verify("0.5", "\\frac{1}{2}") == 1.0, "intellect_math: the verify child cannot verify in this environment"


def compute_score_strict(data_source, solution_str, ground_truth, extra_info=None) -> float:
    _check_child()
    response = last_boxed(solution_str)
    if not response or len(response) > MAX_VERIFY_CHARS:
        return 0.0
    return _verify(response, ground_truth)
