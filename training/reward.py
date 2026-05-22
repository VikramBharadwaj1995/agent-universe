import re
from typing import Optional

def normalize_answer(answer: str) -> str:
    answer = str(answer).strip().lower()
    answer = answer.replace(",", "")
    try:
        f = float(answer)
        if f == int(f):
            return str(int(f))
        return str(round(f, 6))
    except ValueError:
        return answer

def compute_reward(
    final_answer: Optional[str],
    ground_truth: str,
    trajectory: list[dict],
    max_turns: int = 8,
) -> float:
    """
    Reward structure:
    - Correct answer with tool use: +1.2
    - Correct answer without tools: +0.8
    - Wrong answer with tools: 0.0
    - Wrong answer without tools (guessed): -0.1
    - No answer produced: -0.2
    """
    if final_answer is None:
        return -0.2

    norm_pred = normalize_answer(final_answer)
    norm_gt = normalize_answer(ground_truth)

    tool_calls = sum(
        1 for msg in trajectory
        if msg["role"] == "assistant" and "<tool_call>" in msg["content"]
    )

    if norm_pred == norm_gt:
        if tool_calls > 0:
            return 1.2
        else:
            return 0.8
    else:
        if tool_calls == 0:
            return -0.1
        return 0.0

def batch_compute_rewards(
    completions: list[dict],
    ground_truths: list[str],
    max_turns: int = 8,
) -> list[float]:
    rewards = []
    for comp, gt in zip(completions, ground_truths):
        r = compute_reward(
            final_answer=comp.get("final_answer"),
            ground_truth=gt,
            trajectory=comp.get("trajectory", []),
            max_turns=max_turns,
        )
        rewards.append(r)
    return rewards
