"""
Converts GSM8K + custom tasks into a HuggingFace Dataset
with "prompt" and "answer" columns.

For GRPO: GRPOTrainer uses this dataset directly.
For PPO: The custom trainer loads tasks and generates rollouts on the fly.
"""
import sys
sys.path.insert(0, ".")
from datasets import Dataset
from env.task_loader import load_all_tasks
import yaml

def load_system_prompt():
    with open("prompts/system_prompt.txt") as f:
        return f.read()

def build_prompt(task: str, system_prompt: str) -> str:
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{task}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

def prepare(config_path: str = "configs/train_config.yaml"):
    with open(config_path) as f:
        config = yaml.safe_load(f)

    system_prompt = load_system_prompt()
    tasks = load_all_tasks(
        split=config["data"]["split"],
        max_gsm8k=config["data"]["gsm8k_max_samples"],
    )

    print(f"Loaded {len(tasks)} tasks total")

    records = []
    for t in tasks:
        records.append({
            "prompt": build_prompt(t["task"], system_prompt),
            "answer": t["answer"],
            "task_raw": t["task"],
        })

    dataset = Dataset.from_list(records)
    dataset.save_to_disk("data/prepared_dataset")
    print(f"Saved dataset to data/prepared_dataset ({len(dataset)} examples)")

if __name__ == "__main__":
    prepare()
