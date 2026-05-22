import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from training.rollout import RolloutGenerator
from training.reward import compute_reward
from typing import Optional
import copy
import random
import os
import json

class ValueHead(nn.Module):
    """Small MLP that predicts scalar value from the LLM's last hidden state."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.net(hidden_states).squeeze(-1)


def compute_gae(
    rewards: list[float],
    values: list[float],
    gamma: float = 1.0,
    lam: float = 0.95,
) -> tuple[list[float], list[float]]:
    """
    Generalized Advantage Estimation.

    For agentic trajectories, we treat the entire episode as one "step"
    with a single reward at the end. Each model generation turn is a step.

    Returns:
        advantages: per-step advantages
        returns: per-step returns (for value function target)
    """
    T = len(rewards)
    advantages = [0.0] * T
    returns = [0.0] * T

    gae = 0.0
    next_value = 0.0

    for t in reversed(range(T)):
        delta = rewards[t] + gamma * next_value - values[t]
        gae = delta + gamma * lam * gae
        advantages[t] = gae
        returns[t] = advantages[t] + values[t]
        next_value = values[t]

    return advantages, returns


class PPOAgentTrainer:
    """
    PPO trainer for agentic tool-use training.

    Training loop:
    1. Generate rollouts using current policy in the environment
    2. Compute rewards (verifiable: did the answer match?)
    3. Estimate values using the value head
    4. Compute advantages via GAE
    5. Perform PPO updates (clipped surrogate + value loss + KL penalty)
    """

    def __init__(
        self,
        model_name: str,
        system_prompt: str,
        config: dict,
        output_dir: str,
        device: str = "cuda:0",
    ):
        self.config = config
        self.output_dir = output_dir
        self.device = device
        self.system_prompt = system_prompt

        # PPO hyperparameters
        self.clip_range = config.get("clip_range", 0.2)
        self.clip_range_vf = config.get("clip_range_vf", 0.2)
        self.vf_coef = config.get("vf_coef", 0.1)
        self.kl_coef = config.get("kl_coef", 0.05)
        self.gamma = config.get("gamma", 1.0)
        self.lam = config.get("lam", 0.95)
        self.ppo_epochs = config.get("ppo_epochs", 4)
        self.max_grad_norm = config.get("max_grad_norm", 1.0)

        # Training params
        self.lr = config.get("lr", 1e-5)
        self.batch_size = config.get("batch_size", 1)
        self.grad_accum = config.get("grad_accum", 8)
        self.num_epochs = config.get("num_epochs", 2)
        self.max_turns = config.get("max_turns", 8)
        self.temperature = config.get("temperature", 0.8)
        self.max_new_tokens = config.get("max_new_tokens", 512)

        # Load policy model
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
            ).to(device)
        except Exception:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16,
                attn_implementation="eager",
            ).to(device)
        self.model.gradient_checkpointing_enable()

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Frozen reference model for KL penalty
        self.ref_model = copy.deepcopy(self.model)
        self.ref_model.eval()
        for p in self.ref_model.parameters():
            p.requires_grad = False

        # Value head
        hidden_size = self.model.config.hidden_size
        self.value_head = ValueHead(hidden_size).to(device).to(torch.bfloat16)

        # Optimizer covers policy model + value head
        self.optimizer = AdamW(
            list(self.model.parameters()) + list(self.value_head.parameters()),
            lr=self.lr,
        )

        # Rollout generator uses the policy model
        self.rollout_gen = RolloutGenerator(
            model=self.model,
            tokenizer=self.tokenizer,
            system_prompt=system_prompt,
            max_turns=self.max_turns,
            temperature=self.temperature,
            max_new_tokens=self.max_new_tokens,
            device=device,
        )

    def _get_values_for_trajectory(self, trajectory: list[dict]) -> list[float]:
        """
        Compute value estimates for each model turn in a trajectory.
        Feeds the conversation up to each assistant turn through the model
        and uses the value head on the last hidden state.
        """
        values = []
        for i, msg in enumerate(trajectory):
            if msg["role"] != "assistant":
                continue

            context = trajectory[:i + 1]
            prompt = self.tokenizer.apply_chat_template(
                context, tokenize=False, add_generation_prompt=False,
            )
            inputs = self.tokenizer(
                prompt, return_tensors="pt", truncation=True, max_length=2048,
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(
                    **inputs, output_hidden_states=True,
                )
                last_hidden = outputs.hidden_states[-1][:, -1, :]
                value = self.value_head(last_hidden).item()
                values.append(value)

        return values

    def _compute_ref_log_probs(
        self, trajectory: list[dict], generated_ids_list: list[torch.Tensor]
    ) -> list[torch.Tensor]:
        """Compute log probs under the reference policy for KL penalty."""
        ref_log_probs = []
        assistant_idx = 0

        for i, msg in enumerate(trajectory):
            if msg["role"] != "assistant":
                continue

            context = trajectory[:i]
            prompt = self.tokenizer.apply_chat_template(
                context, tokenize=False, add_generation_prompt=True,
            )
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            prompt_len = inputs["input_ids"].shape[1]

            gen_ids = generated_ids_list[assistant_idx]
            full_ids = torch.cat([inputs["input_ids"][0], gen_ids])

            with torch.no_grad():
                outputs = self.ref_model(full_ids.unsqueeze(0))
                logits = outputs.logits[0, prompt_len - 1:-1, :]
                log_probs = torch.log_softmax(logits, dim=-1)
                token_log_probs = torch.gather(
                    log_probs, 1, gen_ids.unsqueeze(1)
                ).squeeze(1)
                ref_log_probs.append(token_log_probs)

            assistant_idx += 1

        return ref_log_probs

    def _ppo_step(self, rollout: dict, reward: float):
        """
        Perform one PPO update step for a single rollout.

        1. Get values and advantages
        2. Compute ratio = exp(log_pi - log_pi_old)
        3. Clipped surrogate loss
        4. Value function loss
        5. KL penalty
        """
        trajectory = rollout["trajectory"]
        old_log_probs_list = rollout["all_log_probs"]
        generated_ids_list = rollout["all_generated_ids"]

        num_assistant_turns = sum(1 for m in trajectory if m["role"] == "assistant")
        if num_assistant_turns == 0:
            return torch.tensor(0.0, device=self.device, requires_grad=True)

        # Assign reward to last turn, 0 to others
        per_turn_rewards = [0.0] * (num_assistant_turns - 1) + [reward]
        values = self._get_values_for_trajectory(trajectory)

        if len(values) != num_assistant_turns:
            return torch.tensor(0.0, device=self.device, requires_grad=True)

        advantages, returns = compute_gae(
            per_turn_rewards, values, self.gamma, self.lam,
        )

        # Normalize advantages
        adv_tensor = torch.tensor(advantages, device=self.device)
        if len(adv_tensor) > 1:
            adv_tensor = (adv_tensor - adv_tensor.mean()) / (adv_tensor.std() + 1e-8)

        # Get reference log probs for KL
        ref_log_probs_list = self._compute_ref_log_probs(trajectory, generated_ids_list)

        total_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        assistant_idx = 0

        for i, msg in enumerate(trajectory):
            if msg["role"] != "assistant":
                continue

            old_log_probs = old_log_probs_list[assistant_idx]
            gen_ids = generated_ids_list[assistant_idx]
            ref_lp = ref_log_probs_list[assistant_idx]
            adv = adv_tensor[assistant_idx]
            ret = returns[assistant_idx]

            # Recompute current log probs
            context = trajectory[:i]
            prompt = self.tokenizer.apply_chat_template(
                context, tokenize=False, add_generation_prompt=True,
            )
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            prompt_len = inputs["input_ids"].shape[1]
            full_ids = torch.cat([inputs["input_ids"][0], gen_ids])

            outputs = self.model(full_ids.unsqueeze(0), output_hidden_states=True)
            logits = outputs.logits[0, prompt_len - 1:-1, :]
            log_probs = torch.log_softmax(logits, dim=-1)
            current_log_probs = torch.gather(
                log_probs, 1, gen_ids.unsqueeze(1)
            ).squeeze(1)

            # Policy loss (clipped surrogate)
            ratio = torch.exp(current_log_probs - old_log_probs.to(self.device))
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1 - self.clip_range, 1 + self.clip_range) * adv
            policy_loss = -torch.min(surr1, surr2).mean()

            # Value loss
            last_hidden = outputs.hidden_states[-1][:, -1, :]
            current_value = self.value_head(last_hidden)
            value_target = torch.tensor([ret], device=self.device, dtype=torch.bfloat16)
            value_loss = F.mse_loss(current_value, value_target)

            # KL penalty (per-token KL between current and reference)
            kl = (current_log_probs - ref_lp).mean()

            step_loss = policy_loss + self.vf_coef * value_loss + self.kl_coef * kl
            total_loss = total_loss + step_loss

            assistant_idx += 1

        return total_loss / max(assistant_idx, 1)

    def train(self, tasks: list[dict]):
        """Main PPO training loop."""
        os.makedirs(self.output_dir, exist_ok=True)
        global_step = 0
        effective_batch = self.batch_size * self.grad_accum

        for epoch in range(self.num_epochs):
            random.shuffle(tasks)
            epoch_rewards = []

            for batch_start in range(0, len(tasks), effective_batch):
                batch_tasks = tasks[batch_start:batch_start + effective_batch]
                self.optimizer.zero_grad()
                batch_loss = 0.0
                batch_reward = 0.0

                for i, task_item in enumerate(batch_tasks):
                    # Generate rollout with current policy
                    self.model.eval()
                    rollout = self.rollout_gen.generate_single_rollout(
                        task_item["task"], task_item["answer"]
                    )
                    self.model.train()

                    # Compute reward
                    reward = compute_reward(
                        rollout["final_answer"],
                        task_item["answer"],
                        rollout["trajectory"],
                    )
                    epoch_rewards.append(reward)
                    batch_reward += reward

                    # PPO update
                    for _ in range(self.ppo_epochs):
                        loss = self._ppo_step(rollout, reward)
                        scaled_loss = loss / len(batch_tasks)
                        scaled_loss.backward()
                        batch_loss += scaled_loss.item()

                    # Gradient accumulation step
                    if (i + 1) % self.grad_accum == 0 or (i + 1) == len(batch_tasks):
                        torch.nn.utils.clip_grad_norm_(
                            list(self.model.parameters()) + list(self.value_head.parameters()),
                            self.max_grad_norm,
                        )
                        self.optimizer.step()
                        self.optimizer.zero_grad()

                global_step += 1
                avg_reward = batch_reward / len(batch_tasks)

                if global_step % 10 == 0:
                    print(
                        f"[Epoch {epoch+1}] Step {global_step} | "
                        f"Loss: {batch_loss:.4f} | "
                        f"Avg Reward: {avg_reward:.3f} | "
                        f"Tasks: {batch_start+len(batch_tasks)}/{len(tasks)}"
                    )

                if global_step % 100 == 0:
                    self._save_checkpoint(f"step-{global_step}")

            avg_epoch_reward = sum(epoch_rewards) / len(epoch_rewards) if epoch_rewards else 0
            print(f"\n=== Epoch {epoch+1} Complete | Avg Reward: {avg_epoch_reward:.3f} ===\n")

        self._save_checkpoint("final")

    def _save_checkpoint(self, name: str):
        path = os.path.join(self.output_dir, name)
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        torch.save(self.value_head.state_dict(), os.path.join(path, "value_head.pt"))
        print(f"Saved checkpoint: {path}")
