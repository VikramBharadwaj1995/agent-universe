"""
Post-training evaluation.

Usage:
    python scripts/evaluate.py --model_path ./checkpoints/agent-universe-v1/grpo/final
    python scripts/evaluate.py --model_path ./checkpoints/agent-universe-v1/ppo/final
"""
import sys
sys.path.insert(0, ".")
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from env.task_loader import load_gsm8k
from env.agent_env import AgentEnv
from training.reward import normalize_answer
from training.rollout import RolloutGenerator

def load_system_prompt():
    with open("prompts/system_prompt.txt") as f:
        return f.read()

def evaluate(model_path: str, max_samples: int = 200):
    tasks = load_gsm8k(split="test", max_samples=max_samples)
    system_prompt = load_system_prompt()

    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16,
    ).to("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    rollout_gen = RolloutGenerator(
        model=model,
        tokenizer=tokenizer,
        system_prompt=system_prompt,
        temperature=0.0,
        device="cuda:0",
    )

    correct = 0
    tool_used = 0
    no_answer = 0

    for i, item in enumerate(tasks):
        rollout = rollout_gen.generate_single_rollout(item["task"], item["answer"])

        pred = rollout["final_answer"]
        gt = item["answer"]

        if pred is None:
            no_answer += 1
        elif normalize_answer(pred) == normalize_answer(gt):
            correct += 1

        tool_calls = sum(
            1 for m in rollout["trajectory"]
            if m["role"] == "assistant" and "<tool_call>" in m["content"]
        )
        if tool_calls > 0:
            tool_used += 1

        if (i + 1) % 20 == 0:
            print(f"[{i+1}/{max_samples}] Accuracy: {correct/(i+1):.2%}")

    total = len(tasks)
    print(f"\n=== Evaluation Results ===")
    print(f"Total examples: {total}")
    print(f"Correct: {correct} ({correct/total:.2%})")
    print(f"Used tools: {tool_used} ({tool_used/total:.2%})")
    print(f"No answer: {no_answer}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--max_samples", type=int, default=200)
    args = parser.parse_args()
    evaluate(args.model_path, args.max_samples)
