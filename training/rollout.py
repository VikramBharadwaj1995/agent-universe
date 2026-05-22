import torch
from typing import Optional
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from env.agent_env import AgentEnv

class RolloutGenerator:
    """
    Generates agentic rollouts using HuggingFace generate().

    For each task:
    - Resets the env
    - Calls model.generate() to produce model output
    - Steps the env (executes tool if called)
    - Repeats until done or max turns exceeded
    - Returns trajectory + final answer + per-token log probs
    """

    def __init__(
        self,
        model: AutoModelForCausalLM,
        tokenizer: AutoTokenizer,
        system_prompt: str,
        max_turns: int = 8,
        temperature: float = 0.8,
        top_p: float = 0.95,
        max_new_tokens: int = 512,
        device: str = "cuda:0",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.system_prompt = system_prompt
        self.max_turns = max_turns
        self.device = device
        self.gen_config = GenerationConfig(
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    def _generate(self, messages: list[dict]) -> tuple[str, torch.Tensor, torch.Tensor]:
        """
        Generate one response. Returns:
        - generated text (str)
        - generated token IDs (1D tensor)
        - per-token log probabilities (1D tensor)
        """
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        prompt_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                generation_config=self.gen_config,
                return_dict_in_generate=True,
                output_scores=True,
            )

        generated_ids = outputs.sequences[0][prompt_len:]
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)

        # Compute per-token log probabilities from scores
        log_probs = []
        for i, score in enumerate(outputs.scores):
            probs = torch.log_softmax(score[0], dim=-1)
            token_id = generated_ids[i]
            log_probs.append(probs[token_id].item())
        log_probs = torch.tensor(log_probs, device=self.device)

        return text, generated_ids, log_probs

    def generate_single_rollout(self, task: str, ground_truth: str) -> dict:
        """
        Run one full episode. Returns dict with:
        - task, ground_truth, trajectory, final_answer, num_turns
        - all_generated_ids: list of token ID tensors (one per model turn)
        - all_log_probs: list of log prob tensors (one per model turn)
        """
        env = AgentEnv(system_prompt=self.system_prompt, max_turns=self.max_turns)
        messages = env.reset(task)

        all_generated_ids = []
        all_log_probs = []

        for _ in range(self.max_turns + 1):
            text, gen_ids, log_probs = self._generate(messages)
            all_generated_ids.append(gen_ids)
            all_log_probs.append(log_probs)
            messages, done, info = env.step(text)
            if done:
                break

        return {
            "task": task,
            "ground_truth": ground_truth,
            "trajectory": env.get_full_trajectory(),
            "final_answer": env.final_answer,
            "num_turns": env.turn,
            "all_generated_ids": all_generated_ids,
            "all_log_probs": all_log_probs,
        }

    def generate_batch_rollouts(
        self, tasks: list[dict], num_rollouts_per_task: int = 4
    ) -> list[list[dict]]:
        """
        Generate multiple rollouts per task.
        For GRPO: G rollouts per task for group-relative advantage.
        For PPO: typically 1 rollout per task.
        """
        all_rollouts = []
        for task_item in tasks:
            task_rollouts = [
                self.generate_single_rollout(task_item["task"], task_item["answer"])
                for _ in range(num_rollouts_per_task)
            ]
            all_rollouts.append(task_rollouts)
        return all_rollouts
