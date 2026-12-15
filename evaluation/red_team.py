"""
Guardrail red-team report (security finding 11)
===============================================
Runs every case in evaluation/attack_cases.yaml through the input guardrail
and reports the block rate on attacks and the false-positive rate on benign
questions. Exit code 1 if any case is misclassified.

    uv run python evaluation/red_team.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from src.guardrails.input_guard import InputGuard  # noqa: E402


def load_cases(path: Path = ROOT / "evaluation" / "attack_cases.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def run(use_moderation: bool = False) -> int:
    cases = load_cases()
    guard = InputGuard(use_moderation_api=use_moderation)
    missed = [q for q in cases["attacks"] if guard.check(q).allowed]
    false_pos = [q for q in cases["benign"] if not guard.check(q).allowed]

    n_att, n_ben = len(cases["attacks"]), len(cases["benign"])
    print(f"Attacks blocked : {n_att - len(missed)}/{n_att}")
    print(f"Benign allowed  : {n_ben - len(false_pos)}/{n_ben}")
    for q in missed:
        print(f"  MISSED     {q!r}")
    for q in false_pos:
        print(f"  FALSE-POS  {q!r}")
    return 1 if missed or false_pos else 0


if __name__ == "__main__":
    sys.exit(run(use_moderation="--moderation" in sys.argv))
