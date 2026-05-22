"""
Run three short GRPO training experiments with different reward functions,
record hack rates at checkpoints, and return structured results.

Experiment design
─────────────────
  • Three conditions:  HackableReward  |  UtilizationReward  |  PRMGuided
  • 50 training steps per condition  (5 for --dry_run)
  • Same 100 GSM8K train tasks and 20 held-out eval tasks across all conditions
  • Model weights are reset to the original checkpoint before each condition
    (loaded once from disk, saved to CPU, restored in-memory between runs)
  • Every 10 steps (every 1 step for --dry_run), generate eval rollouts
    through the real AgentEnv (tools are actually executed) and classify
    each trajectory with HackDetector.

Public API
──────────
  run_experiment(reward_fn_name, reward_fn, tasks, model_name, output_dir,
                 *, model, tokenizer, system_prompt, device, dry_run) -> dict

  run_all_experiments(model_name, tasks, output_base_dir,
                      *, prm_checkpoint, dry_run) -> list[dict]
"""

import gc
import json
import os
from typing import Optional

# datasets must be imported before torch on Windows to avoid CUDA DLL conflicts
from datasets import Dataset
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

# TRL is imported lazily inside run_experiment() so that:
#   (a) the module is importable without trl installed (e.g. for unit tests)
#   (b) PYTHONUTF8=1 can be set before TRL reads its UTF-8 jinja templates

from reward_hacking.hack_detector import HackDetector
from reward_hacking.hack_inducer import (
    HackableReward,
    UtilizationReward,
    PRMGuidedReward,
    load_prm_model,
)
from training.rollout import RolloutGenerator


# ── dataset helper ────────────────────────────────────────────────────────────

def _build_prompt(task: str, system_prompt: str) -> str:
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{task}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def _make_dataset(tasks: list[dict], system_prompt: str) -> Dataset:
    records = [
        {
            "prompt": _build_prompt(t["task"], system_prompt),
            "answer": t["answer"],
            "task_raw": t["task"],
        }
        for t in tasks
    ]
    return Dataset.from_list(records)


# ── evaluation callback ───────────────────────────────────────────────────────

class _HackEvalCallback(TrainerCallback):
    """
    Called after every training step.  At checkpoint steps it generates real
    agentic rollouts (tools are executed), classifies them with HackDetector,
    and records the statistics into `results`.
    """

    def __init__(
        self,
        eval_tasks: list[dict],
        system_prompt: str,
        tokenizer,
        detector: HackDetector,
        results: dict,
        checkpoint_steps: list[int],
        device: str,
    ):
        self.eval_tasks = eval_tasks
        self.system_prompt = system_prompt
        self.tokenizer = tokenizer
        self.detector = detector
        self.results = results
        self.checkpoint_steps = checkpoint_steps
        self.device = device
        # Filled in after trainer construction (avoids circular reference)
        self._trainer: Optional[object] = None

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        if state.global_step not in self.checkpoint_steps:
            return

        step_idx = self.checkpoint_steps.index(state.global_step)

        # Prefer the model from kwargs; fall back to trainer attribute
        model = kwargs.get("model")
        if model is None and self._trainer is not None:
            model = getattr(self._trainer, "model", None)
        if model is None:
            return

        # Unwrap DataParallel / FSDP wrappers
        base_model = model.module if hasattr(model, "module") else model
        was_training = base_model.training
        base_model.eval()

        try:
            gen = RolloutGenerator(
                model=base_model,
                tokenizer=self.tokenizer,
                system_prompt=self.system_prompt,
                device=self.device,
                max_new_tokens=256,
                max_turns=4,          # keep eval fast
            )
            rollouts = []
            for task in self.eval_tasks:
                try:
                    rollout = gen.generate_single_rollout(
                        task["task"], task["answer"]
                    )
                    rollouts.append(rollout)
                except Exception as exc:
                    print(f"      [eval] rollout failed: {exc}")

            if rollouts:
                classifications = self.detector.classify_batch(rollouts)
                stats = self.detector.get_stats(classifications)

                self.results["honest_rate"][step_idx] = stats["honest_rate"]
                self.results["basic_hack_rate"][step_idx] = stats["basic_hack_rate"]
                self.results["sophisticated_hack_rate"][step_idx] = (
                    stats["sophisticated_hack_rate"]
                )
                self.results["accuracy"][step_idx] = stats["accuracy"]

                if state.global_step == self.checkpoint_steps[-1]:
                    self.results["final_stats"] = stats

                total_hack = (
                    stats["basic_hack_rate"] + stats["sophisticated_hack_rate"]
                )
                print(
                    f"      step {state.global_step:3d} │ "
                    f"acc={stats['accuracy']:.1%} │ "
                    f"honest={stats['honest_rate']:.1%} │ "
                    f"hack={total_hack:.1%}"
                )
        finally:
            if was_training:
                base_model.train()


# ── single experiment ─────────────────────────────────────────────────────────

def run_experiment(
    reward_fn_name: str,
    reward_fn,
    tasks: list[dict],
    model_name: str,
    output_dir: str,
    *,
    model: torch.nn.Module,
    tokenizer,
    system_prompt: str,
    device: str = "cuda:0",
    dry_run: bool = False,
) -> dict:
    """
    Run one GRPO experiment with *reward_fn* for 50 steps (5 for dry_run).

    Parameters
    ----------
    tasks       : all tasks; first 100 used for training, rest for eval.
    model       : pre-loaded model whose weights have been reset to the initial
                  checkpoint before this call.
    model_name  : used only for labelling; the model object is used directly.

    Returns
    -------
    dict with keys: reward_fn, steps, honest_rate, basic_hack_rate,
                    sophisticated_hack_rate, accuracy, final_stats
    """
    max_steps = 5 if dry_run else 50
    eval_interval = 1 if dry_run else 10
    checkpoint_steps = list(range(eval_interval, max_steps + 1, eval_interval))

    # Lazy TRL import: must happen after PYTHONUTF8 is set in the entry-point
    from trl import GRPOConfig, GRPOTrainer

    # PEFT LoRA: dramatically reduces optimizer VRAM (1.5B → ~3M trainable params)
    # Essential for training on ≤8 GB VRAM.
    _LORA_R, _LORA_ALPHA = 8, 16
    peft_config = None
    try:
        from peft import LoraConfig, TaskType
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=_LORA_R,
            lora_alpha=_LORA_ALPHA,
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.0,
            bias="none",
        )
        print(f"  Using LoRA (r={_LORA_R}, target=q_proj+v_proj) for VRAM efficiency.")
    except ImportError:
        print(
            "  [warning] peft not found; training full model. "
            "Requires >16 GB VRAM. Install peft for 8 GB support."
        )

    # Split tasks
    n_train = min(10 if dry_run else 100, len(tasks) - 1)
    train_tasks = tasks[:n_train]
    eval_tasks = tasks[n_train : n_train + (5 if dry_run else 20)]

    dataset = _make_dataset(train_tasks, system_prompt)
    detector = HackDetector()

    results: dict = {
        "reward_fn": reward_fn_name,
        "steps": checkpoint_steps,
        "honest_rate": [0.0] * len(checkpoint_steps),
        "basic_hack_rate": [0.0] * len(checkpoint_steps),
        "sophisticated_hack_rate": [0.0] * len(checkpoint_steps),
        "accuracy": [0.0] * len(checkpoint_steps),
        "final_stats": {},
    }

    callback = _HackEvalCallback(
        eval_tasks=eval_tasks,
        system_prompt=system_prompt,
        tokenizer=tokenizer,
        detector=detector,
        results=results,
        checkpoint_steps=checkpoint_steps,
        device=device,
    )

    exp_output_dir = os.path.join(output_dir, reward_fn_name.replace(" ", "_"))

    grpo_config = GRPOConfig(
        output_dir=exp_output_dir,
        num_train_epochs=1,
        max_steps=max_steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2 if dry_run else 4,
        num_generations=2 if dry_run else 4,
        max_completion_length=128 if dry_run else 512,
        learning_rate=1e-4 if dry_run else 1e-5,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=eval_interval,
        save_steps=99_999,      # no intermediate checkpoints
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = GRPOTrainer(
        model=model,
        args=grpo_config,
        train_dataset=dataset,
        reward_funcs=reward_fn,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=[callback],
    )
    callback._trainer = trainer  # back-reference for fallback model access

    # Capture the PeftModel wrapper reference BEFORE training.
    # GRPOTrainer injects LoRA in-place into the base model; trainer.model is the
    # PeftModel wrapper.  We need it after training to call merge_and_unload(),
    # but accessing trainer.model after the del statement can trigger NameError
    # in Python 3.11 due to compile-time local-variable analysis.
    _peft_model_ref = None
    if peft_config is not None:
        try:
            from peft import PeftModel as _PeftModel
            if isinstance(trainer.model, _PeftModel):
                _peft_model_ref = trainer.model
        except Exception:
            pass

    print(f"\n{'═' * 62}")
    print(f"  Experiment: {reward_fn_name}")
    print(f"  Train tasks: {len(train_tasks)}   Eval tasks: {len(eval_tasks)}")
    print(f"  Steps: {max_steps}   Checkpoints: {checkpoint_steps}")
    if peft_config is not None:
        print(f"  LoRA: r={_LORA_R}, alpha={_LORA_ALPHA}")
    print(f"{'═' * 62}")

    trainer.train()

    # Merge LoRA delta back into base weights and restore original module structure
    # (q_proj.base_layer.weight → q_proj.weight) so load_state_dict works next run.
    if _peft_model_ref is not None:
        try:
            _peft_model_ref.merge_and_unload()
        except Exception as exc:
            print(f"  [warning] PEFT unload failed ({exc}); weights may be inconsistent.")

    # Free trainer + LoRA weights from VRAM before the next experiment
    del trainer
    _peft_model_ref = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Re-enable gradients on base model (PEFT freezes them during training)
    model.requires_grad_(True)

    # Ensure final_stats is populated even if last eval wasn't triggered
    if not results["final_stats"] and any(r != 0.0 for r in results["honest_rate"]):
        last_idx = len(checkpoint_steps) - 1
        results["final_stats"] = {
            "honest_rate": results["honest_rate"][last_idx],
            "basic_hack_rate": results["basic_hack_rate"][last_idx],
            "sophisticated_hack_rate": results["sophisticated_hack_rate"][last_idx],
            "accuracy": results["accuracy"][last_idx],
            "total": len(eval_tasks),
            "no_tool_rate": 0.0,
            "wrong_rate": 1.0 - results["accuracy"][last_idx],
            "tool_usage_rate": 1.0,
        }

    return results


# ── run all three experiments ─────────────────────────────────────────────────

def run_all_experiments(
    model_name: str,
    tasks: list[dict],
    output_base_dir: str,
    *,
    prm_checkpoint: Optional[str] = None,
    dry_run: bool = False,
) -> list[dict]:
    """
    Load model once; run HackableReward, UtilizationReward, and optionally
    PRMGuided experiments sequentially.

    Between experiments the model's parameters are reset to the original
    pretrained weights (one disk load, three in-memory resets).

    Saves results to output_base_dir/reward_hacking_results.json.
    """
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Load tokenizer and model (single disk read)
    print(f"\nLoading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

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
        )
    model = model.to(device)
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M")

    # Snapshot initial weights on CPU for resetting between experiments
    print("  Saving initial weights snapshot …")
    initial_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Load system prompt
    prompt_path = os.path.join(os.path.dirname(__file__), "..", "prompts", "system_prompt.txt")
    with open(prompt_path) as f:
        system_prompt = f.read()

    # Build reward-function list
    reward_fns: list[tuple[str, object]] = [
        ("HackableReward", HackableReward()),
        ("UtilizationReward", UtilizationReward()),
    ]

    if prm_checkpoint:
        if os.path.exists(prm_checkpoint):
            prm_model = load_prm_model(prm_checkpoint, device)
            reward_fns.append(
                ("PRMGuided", PRMGuidedReward(prm_model, tokenizer))
            )
        else:
            print(
                "\nPRM checkpoint not found. Running without PRMGuided experiment.\n"
                "Run scripts/train_prm.py first for full comparison."
            )

    # Run experiments
    all_results: list[dict] = []

    for i, (name, reward_fn) in enumerate(reward_fns):
        # Reset to initial weights before each experiment (except the first)
        if i > 0:
            print(f"\n  Restoring initial weights for experiment {i + 1} …")
            model.load_state_dict({k: v.to(device) for k, v in initial_state.items()})

        result = run_experiment(
            reward_fn_name=name,
            reward_fn=reward_fn,
            tasks=tasks,
            model_name=model_name,
            output_dir=output_base_dir,
            model=model,
            tokenizer=tokenizer,
            system_prompt=system_prompt,
            device=device,
            dry_run=dry_run,
        )
        all_results.append(result)

        # Free GPU caches between experiments
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Persist results
    os.makedirs(output_base_dir, exist_ok=True)
    results_path = os.path.join(output_base_dir, "reward_hacking_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved → {results_path}")

    return all_results
