# Agent Universe — Agentic LLM Training with PPO & GRPO

A miniature "Universe" for training small LLMs to use tools via RL.
Supports both PPO and GRPO via a single `--algo` flag.

## What this is
- Sandboxed tool-calling environment (bash, Python REPL, calculator)
- Two RL algorithms: PPO (custom implementation) and GRPO (via TRL)
- Verifiable reward signal (answer correctness + tool use bonus)
- Runs on a single RTX 4090 (Vast.ai)

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
# 1. Prepare dataset
python scripts/prepare_data.py

# 2. Train with GRPO
python train.py --algo grpo

# 2b. Or train with PPO
python train.py --algo ppo

# 3. Evaluate
python scripts/evaluate.py --model_path ./checkpoints/agent-universe-v1/grpo/final
python scripts/evaluate.py --model_path ./checkpoints/agent-universe-v1/ppo/final
```

## Architecture
- Model: Qwen2.5-1.5B-Instruct
- Tasks: GSM8K math reasoning (5000 train examples)
- Tools: calculator (sympy), python_repl (sandboxed exec), bash (restricted)

## Algorithm Comparison

| | GRPO | PPO |
|---|---|---|
| Value network | No (group-relative advantages) | Yes (learned value head) |
| Advantage estimation | Compare rollouts within a group | GAE with learned values |
| Memory (1.5B model) | ~14GB | ~18GB |
| Extra models | None (TRL manages ref internally) | Ref model + value head |
| Rollouts per prompt | G=4 (group size) | 1 |
| Implementation | TRL GRPOTrainer | Custom from scratch |

## PPO vs GRPO: What to Watch For

### GRPO metrics to monitor:
- `reward/mean`: Should increase over training
- `reward/std`: Should decrease (model converges on correct answers)
- Group advantage variance: If all rollouts get same reward, no learning signal

### PPO metrics to monitor:
- `policy/ratio`: Should stay near 1.0 (if >2 or <0.1, updates too drastic)
- `loss/value`: Should decrease (value head learns to predict returns)
- `kl_divergence`: Should stay small (<0.1). If growing fast, reduce kl_coef
- `loss/policy`: Noisy but should trend down

### Common failure modes:
1. **Entropy collapse** (both): Model starts repeating same output. Fix: add entropy bonus or increase temperature.
2. **KL drift** (PPO): Policy diverges too far from reference. Fix: increase kl_coef.
3. **Advantage collapse** (GRPO): All G rollouts get identical reward. Fix: increase temperature or G.
4. **Reward hacking**: Model finds degenerate way to get reward. Fix: inspect trajectories.

## Known Issues & Fixes

1. **Flash Attention**: If `flash_attention_2` fails, the trainers automatically fall back to `attn_implementation="eager"`.

2. **CUDA OOM on PPO**: Reduce `batch_size` to 1 and increase `grad_accum` to 16. Or switch model to `Qwen/Qwen2.5-0.5B-Instruct`.

3. **CUDA OOM on GRPO**: Reduce `num_generations` from 4 to 2.

4. **GSM8K download fails**: Manually download from HuggingFace Hub and set `datasets.config.HF_DATASETS_OFFLINE=1`.

5. **signal.SIGALRM not available on Windows**: Replace with threading.Timer-based timeout. Linux fine (Vast.ai).

6. **TRL version conflicts**: If `GRPOConfig` or `reward_funcs` parameter doesn't exist, check TRL version (`pip show trl`). Needs `trl>=0.12.0`.

7. **PPO training instability**: If policy loss explodes, reduce `lr` to 5e-6 and/or increase `clip_range` to 0.3.
