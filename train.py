"""
Main training script — supports both PPO and GRPO.

Usage:
    # Train with GRPO (default)
    python train.py --algo grpo

    # Train with PPO
    python train.py --algo ppo

    # With wandb logging
    WANDB_PROJECT=agent-universe python train.py --algo grpo
"""
import os
import sys
import argparse
import yaml
from datasets import load_from_disk

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--algo", type=str, default="grpo", choices=["ppo", "grpo"],
        help="RL algorithm to use: 'ppo' or 'grpo'"
    )
    parser.add_argument(
        "--config", type=str, default="configs/train_config.yaml",
        help="Path to config YAML"
    )
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    with open("prompts/system_prompt.txt") as f:
        system_prompt = f.read()

    dataset_path = "data/prepared_dataset"
    if not os.path.exists(dataset_path):
        print("Dataset not found. Run: python scripts/prepare_data.py")
        sys.exit(1)

    dataset = load_from_disk(dataset_path)
    print(f"Loaded dataset: {len(dataset)} examples")
    print(f"Algorithm: {args.algo.upper()}")

    # Merge shared + algo-specific config
    train_config = {**config["training"]}
    if args.algo in config:
        train_config.update(config[args.algo])
    train_config["max_turns"] = config["env"]["max_turns"]

    output_dir = config["model"]["output_dir"] + f"/{args.algo}"

    if args.algo == "grpo":
        from training.grpo_trainer import build_grpo_trainer

        trainer = build_grpo_trainer(
            model_name=config["model"]["name"],
            dataset=dataset,
            system_prompt=system_prompt,
            output_dir=output_dir,
            config=train_config,
        )

        print("Starting GRPO training...")
        trainer.train()
        trainer.save_model(output_dir + "/final")
        print(f"GRPO training complete. Model saved to {output_dir}/final")

    elif args.algo == "ppo":
        from training.ppo_trainer import PPOAgentTrainer

        # PPO trainer takes raw tasks (it generates rollouts internally)
        tasks = [
            {"task": dataset[i]["task_raw"], "answer": dataset[i]["answer"]}
            for i in range(len(dataset))
        ]

        trainer = PPOAgentTrainer(
            model_name=config["model"]["name"],
            system_prompt=system_prompt,
            config=train_config,
            output_dir=output_dir,
            device="cuda:0",
        )

        print("Starting PPO training...")
        trainer.train(tasks)
        print(f"PPO training complete. Model saved to {output_dir}/final")

if __name__ == "__main__":
    main()
