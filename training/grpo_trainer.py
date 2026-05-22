import torch
import re
from typing import Optional
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import GRPOTrainer, GRPOConfig
from training.reward import compute_reward, normalize_answer

def extract_final_answer(text: str) -> Optional[str]:
    match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None

def build_reward_fn(system_prompt: str, ground_truths: list[str]):
    """
    Returns a reward function compatible with TRL's GRPOTrainer.
    TRL calls reward_fn(prompts, completions, **kwargs) -> list[float]
    """
    def reward_fn(prompts, completions, **kwargs):
        rewards = []
        for i, (prompt, completion) in enumerate(zip(prompts, completions)):
            final_answer = extract_final_answer(completion)
            gt = ground_truths[i % len(ground_truths)]

            trajectory = [
                {"role": "assistant", "content": completion}
            ]

            r = compute_reward(
                final_answer=final_answer,
                ground_truth=gt,
                trajectory=trajectory,
            )
            rewards.append(r)
        return rewards

    return reward_fn

def build_grpo_trainer(
    model_name: str,
    dataset,
    system_prompt: str,
    output_dir: str,
    config: dict,
) -> GRPOTrainer:
    """Build and return a GRPOTrainer."""
    ground_truths = dataset["answer"]
    reward_fn = build_reward_fn(system_prompt, ground_truths)

    grpo_config = GRPOConfig(
        output_dir=output_dir,
        num_train_epochs=config.get("num_epochs", 2),
        per_device_train_batch_size=config.get("batch_size", 1),
        gradient_accumulation_steps=config.get("grad_accum", 8),
        learning_rate=config.get("lr", 1e-5),
        num_generations=config.get("num_generations", 4),
        max_new_tokens=config.get("max_new_tokens", 512),
        temperature=config.get("temperature", 0.8),
        logging_steps=10,
        save_steps=100,
        bf16=True,
        gradient_checkpointing=True,
        remove_unused_columns=False,
        report_to="wandb",
    )

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
        )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    trainer = GRPOTrainer(
        model=model,
        args=grpo_config,
        train_dataset=dataset,
        reward_funcs=reward_fn,
        tokenizer=tokenizer,
    )
    return trainer
