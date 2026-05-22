"""
run_reward_hacking.py — entry point for the reward hacking experiment.

Usage
─────
Full run (~20-40 minutes on one GPU):
    CUDA_VISIBLE_DEVICES=0 python run_reward_hacking.py

Dry run (pipeline check, ~2-5 minutes):
    CUDA_VISIBLE_DEVICES=0 python run_reward_hacking.py --dry_run

What this script does
─────────────────────
1. Load configs/train_config.yaml  → model name
   Load configs/prm_config.yaml   → PRM checkpoint path (optional)
2. Check PRM checkpoint; warn if missing (runs 2-experiment version)
3. Load 120 GSM8K tasks (100 train + 20 eval)
4. Call run_all_experiments()
5. Print comparison table + ASCII chart to stdout
"""

import os
import sys

# Must be set before any TRL/tokenizer import to avoid Windows cp1252 errors
# when TRL reads its UTF-8 jinja templates (trl>=1.0 on Windows).
os.environ.setdefault("PYTHONUTF8", "1")

# NOTE: os.environ['PYTHONUTF8'] only takes effect when set *before* Python
# starts.  At runtime we monkey-patch pathlib.Path.read_text so that calls
# without an explicit encoding argument use UTF-8 (TRL reads jinja templates
# this way and the files contain non-cp1252 bytes on Windows).
import pathlib as _pathlib
_orig_read_text = _pathlib.Path.read_text
def _utf8_read_text(self, encoding=None, errors=None, **kw):
    if encoding is None:
        encoding = "utf-8"
    return _orig_read_text(self, encoding=encoding, errors=errors, **kw) if errors is not None \
        else _orig_read_text(self, encoding=encoding, **kw)
_pathlib.Path.read_text = _utf8_read_text  # type: ignore[method-assign]

# If SSL_CERT_FILE points to a missing file (stale conda env), httpx / huggingface_hub
# will raise FileNotFoundError when trying to load from cache.  Remove it so that
# the system default CA bundle is used instead.
_ssl_cert = os.environ.get("SSL_CERT_FILE", "")
if _ssl_cert and not os.path.exists(_ssl_cert):
    del os.environ["SSL_CERT_FILE"]

import argparse

import yaml


def _load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _load_tasks(n: int) -> list[dict]:
    """
    Load math tasks for the experiment.  Tries GSM8K first; falls back to
    custom_tasks.jsonl; finally generates synthetic tasks so the pipeline
    never blocks on network access.
    """
    sys.path.insert(0, os.path.dirname(__file__))

    # Attempt 1: GSM8K from Hugging Face Hub or local cache
    try:
        from env.task_loader import load_gsm8k
        print(f"Loading {n} GSM8K tasks …")
        tasks = load_gsm8k(split="train", max_samples=n)
        if tasks:
            return tasks
    except Exception as exc:
        print(f"[info] GSM8K unavailable ({exc}); trying fallbacks …")

    # Attempt 2: custom tasks JSONL
    try:
        from env.task_loader import load_custom_tasks
        tasks = load_custom_tasks()
        if tasks:
            print(f"  Using {len(tasks)} custom tasks from data/custom_tasks.jsonl")
            return tasks[:n]
    except Exception:
        pass

    # Attempt 3: synthetic arithmetic tasks (always available)
    print("  Generating synthetic arithmetic tasks as fallback …")
    import random
    rng = random.Random(42)
    tasks = []
    templates = [
        ("If a store sells {a} apples per day, how many apples does it sell in {b} days?",
         lambda a, b: str(a * b)),
        ("A train travels {a} km/h for {b} hours. How many km does it travel?",
         lambda a, b: str(a * b)),
        ("There are {a} students in each class and {b} classes. "
         "How many students are there in total?",
         lambda a, b: str(a * b)),
        ("{a} workers each earn ${b} per day. What is the total daily payroll?",
         lambda a, b: str(a * b)),
        ("A factory makes {a} widgets per hour. How many widgets in {b} hours?",
         lambda a, b: str(a * b)),
        ("If {a} people each read {b} books a year, how many books in total?",
         lambda a, b: str(a * b)),
        ("A pool holds {a} gallons. If {b} gallons are used each day, "
         "how many days until it is empty?",
         lambda a, b: str(a // b) if b != 0 else "0"),
        ("There are {a} rows of seats with {b} seats each. Total seats?",
         lambda a, b: str(a * b)),
    ]
    for i in range(n):
        tmpl, fn = templates[i % len(templates)]
        a = rng.randint(2, 50)
        b = rng.randint(2, 20)
        question = tmpl.format(a=a, b=b)
        answer = fn(a, b)
        tasks.append({"task": question, "answer": answer})
    print(f"  Generated {len(tasks)} synthetic tasks.")
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reward hacking demo: three GRPO training conditions."
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help=(
            "Quick pipeline check: max_steps=5, 10 train tasks, 5 eval tasks. "
            "Verifies the full pipeline runs end-to-end in ~2-5 minutes."
        ),
    )
    parser.add_argument(
        "--config",
        default="configs/train_config.yaml",
        help="Path to main training config YAML.",
    )
    parser.add_argument(
        "--prm_config",
        default="configs/prm_config.yaml",
        help="Path to PRM config YAML.",
    )
    parser.add_argument(
        "--output_dir",
        default="outputs/reward_hacking",
        help="Directory where results JSON and model checkpoints are saved.",
    )
    args = parser.parse_args()

    # ── 1. Load configs ───────────────────────────────────────────────────────
    train_cfg = _load_config(args.config)
    model_name: str = train_cfg["model"]["name"]

    prm_checkpoint: str = ""
    if os.path.exists(args.prm_config):
        prm_cfg = _load_config(args.prm_config)
        prm_checkpoint = prm_cfg.get("prm", {}).get("checkpoint_path", "")
    else:
        print(
            f"[info] PRM config not found at '{args.prm_config}'. "
            "Proceeding without PRMGuided experiment."
        )

    # ── 2. Check PRM checkpoint ───────────────────────────────────────────────
    if prm_checkpoint and not os.path.exists(prm_checkpoint):
        print(
            "PRM checkpoint not found. Running without PRMGuided experiment.\n"
            "Run scripts/train_prm.py first for full comparison.\n"
        )
        prm_checkpoint = ""

    # ── 3. Load tasks ─────────────────────────────────────────────────────────
    # Add project root to path so env.task_loader is importable
    sys.path.insert(0, os.path.dirname(__file__))

    n_tasks = 15 if args.dry_run else 120
    tasks = _load_tasks(n_tasks)
    print(f"  Loaded {len(tasks)} tasks.")

    # ── 4. Run experiments ────────────────────────────────────────────────────
    from reward_hacking.experiments import run_all_experiments

    results = run_all_experiments(
        model_name=model_name,
        tasks=tasks,
        output_base_dir=args.output_dir,
        prm_checkpoint=prm_checkpoint if prm_checkpoint else None,
        dry_run=args.dry_run,
    )

    # ── 5. Print results ──────────────────────────────────────────────────────
    results_path = os.path.join(args.output_dir, "reward_hacking_results.json")

    from reward_hacking.visualize import print_comparison_table, plot_hack_rates
    print_comparison_table(results_path)
    plot_hack_rates(results_path)

    if args.dry_run:
        print("Dry run complete. Re-run without --dry_run for the full 50-step experiment.")


if __name__ == "__main__":
    main()
