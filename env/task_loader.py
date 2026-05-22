from typing import Optional
from datasets import load_dataset
import json
import re
from pathlib import Path

def load_gsm8k(split: str = "train", max_samples: Optional[int] = None):
    dataset = load_dataset("openai/gsm8k", "main", split=split)
    tasks = []
    for item in dataset:
        answer_match = re.search(r"####\s*(-?[\d,]+)", item["answer"])
        if answer_match:
            answer = answer_match.group(1).replace(",", "").strip()
            tasks.append({
                "task": item["question"],
                "answer": answer,
            })
        if max_samples and len(tasks) >= max_samples:
            break
    return tasks

def load_custom_tasks(path: str = "data/custom_tasks.jsonl"):
    tasks = []
    p = Path(path)
    if not p.exists():
        return tasks
    with open(p) as f:
        for line in f:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
    return tasks

def load_all_tasks(split: str = "train", max_gsm8k: int = 5000):
    gsm8k = load_gsm8k(split=split, max_samples=max_gsm8k)
    custom = load_custom_tasks()
    return gsm8k + custom
