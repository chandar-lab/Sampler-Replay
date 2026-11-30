"""Single-turn Sokoban: the prompt and a strict simulator reward.

The model must end its response with ``<answer>MOVES</answer>``, MOVES in ``[UDLR]+``; anything else scores 0. The
moves are simulated on the stored board (``ground_truth``, a Reasoning Gym gamestr) by ``reasoning_gym==0.1.25``'s
Sokoban, so any solving path scores 1. Boards: tools/prepare_data.py sokoban.

verl's reward managers decode the response with ``skip_special_tokens=True``, so the trailing ``<|im_end|>`` is not
part of ``solution_str``.
"""

import re
from functools import cache

import reasoning_gym as rg

SYSTEM_PROMPT = (
    "Solve the Sokoban puzzle. You may reason through the board before answering. "
    "End your response with only the uppercase U, D, L, and R move sequence inside <answer> and </answer> tags."
)
USER_SUFFIX = "\nReturn the final move sequence in this exact format: <answer>UDLR...</answer>"

_ANSWER_RE = re.compile(r"<answer>\s*([UDLR]+)\s*</answer>\s*\Z")


def prompt(entry: dict) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": entry["question"] + USER_SUFFIX}]


def parse_moves(solution_str: str) -> str | None:
    match = _ANSWER_RE.search(solution_str)
    return match.group(1) if match else None


@cache
def _scorer():
    """A Reasoning Gym Sokoban dataset, for its score_answer: that simulates the board it is given, so the dataset's
    generator settings do not enter the score."""
    kwargs = dict(min_w=6, max_w=8, min_h=6, max_h=8, min_boxes=2, max_boxes=2, max_depth=30)
    return rg.create_dataset("sokoban", seed=0, size=1, **kwargs)


def compute_score(data_source, solution_str, ground_truth, extra_info=None) -> dict:
    """1 if the final <answer> moves solve the board ``ground_truth`` (a gamestr), else 0."""
    moves = parse_moves(solution_str)
    solved = 0.0 if moves is None else _scorer().score_answer(moves, {"metadata": {"gamestr": ground_truth}})
    return {"score": float(solved), "valid_format": float(moves is not None)}
