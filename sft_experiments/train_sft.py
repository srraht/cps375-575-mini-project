"""
SFT training for the CPS 375 mini-project, built on the starter evaluation/train_and_publish.py.

Reads the jsonl made by prepare_data.py, trains a LoRA adapter on Qwen/Qwen3.5-9B-Base with
shuffling, epochs, a linear learning-rate decay and periodic checkpoints, and logs
training loss plus loss on a small held-out split.

Outputs (in runs/<run_name>/):
  metrics.jsonl   one line per step (train loss, lr) and per checkpoint (val loss)
  info.json       all checkpoint paths, the arguments, and the data file used

Usage:
  python train_sft.py --data data/train_v1.jsonl --run_name v1
  python train_sft.py --data data/train_v1.jsonl --run_name v1_lr1e-4 --lr 1e-4
  python train_sft.py --data data/train_v2.jsonl --run_name v2 --epochs 2 --publish
"""

import argparse
import json
import os
import random
import time

import numpy as np
import tinker
from tinker import types
from tinker_cookbook import model_info, renderers
from tinker_cookbook.supervised.data import conversation_to_datum
from tinker_cookbook.tokenizer_utils import get_tokenizer

# Tinker API key: paste your key below, or set TINKER_API_KEY in ~/.zshrc.
# Remove it before submitting or pushing to GitHub.
os.environ.setdefault("TINKER_API_KEY", "Your api")# remember to change it to your api

MODEL = "Qwen/Qwen3.5-9B-Base"  # the only model allowed for the graded submission
ROOT = os.path.dirname(os.path.abspath(__file__))


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def mean_nll(fwd_result, batch):
    logprobs = np.concatenate([o["logprobs"].tolist() for o in fwd_result.loss_fn_outputs])
    weights = np.concatenate([d.loss_fn_inputs["weights"].tolist() for d in batch])
    return float(-np.dot(logprobs, weights) / max(weights.sum(), 1e-8))


def main():
    p = argparse.ArgumentParser(description="SFT on the mixed training set")
    p.add_argument("--data", type=str, default="data/train_v1.jsonl", help="jsonl from prepare_data.py")
    p.add_argument("--run_name", type=str, default=None, help="name for this run (default: data file + time)")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=64, help="examples per optimizer step")
    p.add_argument("--lr", type=float, default=2e-4, help="peak learning rate (linear decay to 0)")
    p.add_argument("--warmup_steps", type=int, default=5, help="linear warmup steps")
    p.add_argument("--rank", type=int, default=32, help="LoRA rank")
    p.add_argument("--max_length", type=int, default=4096, help="max tokens per example")
    p.add_argument("--val_size", type=int, default=200, help="examples held out for validation loss")
    p.add_argument("--save_every", type=int, default=50, help="save a checkpoint every N steps (0 = only final)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--publish", action="store_true", help="publish the final checkpoint")
    args = p.parse_args()

    run_name = args.run_name or (
        os.path.splitext(os.path.basename(args.data))[0] + time.strftime("-%m%d-%H%M")
    )
    run_dir = os.path.join(ROOT, "runs", run_name)
    os.makedirs(run_dir, exist_ok=True)
    metrics_path = os.path.join(run_dir, "metrics.jsonl")
    metrics_f = open(metrics_path, "a", encoding="utf-8")

    def log(rec):
        metrics_f.write(json.dumps(rec) + "\n")
        metrics_f.flush()

    # ---- Setup ----
    print(f"Model: {MODEL} | run: {run_name}")
    tokenizer = get_tokenizer(MODEL)
    renderer_name = model_info.get_recommended_renderer_name(MODEL)
    renderer = renderers.get_renderer(renderer_name, tokenizer)
    print(f"Renderer: {renderer_name}")

    # ---- Data ----
    rows = load_jsonl(args.data)
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    val_rows, train_rows = rows[: args.val_size], rows[args.val_size :]

    def to_datums(rs):
        out = []
        for r in rs:
            out.append(
                conversation_to_datum(
                    r["messages"], renderer, max_length=args.max_length,
                    train_on_what=renderers.TrainOnWhat.ALL_ASSISTANT_MESSAGES,
                )
            )
        return out

    print("Tokenizing...")
    train_data = to_datums(train_rows)
    val_data = to_datums(val_rows)
    n_tokens = sum(d.model_input.length for d in train_data)
    print(f"  train: {len(train_data)} examples, {n_tokens:,} tokens/epoch | val: {len(val_data)} examples")

    steps_per_epoch = len(train_data) // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    if total_steps == 0:
        raise SystemExit("Not enough data for one batch; lower --batch_size.")
    print(f"  {steps_per_epoch} steps/epoch x {args.epochs} epochs = {total_steps} steps")

    def lr_at(step):
        if step < args.warmup_steps:
            return args.lr * (step + 1) / args.warmup_steps
        frac = (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
        return args.lr * max(0.0, 1.0 - frac)

    # ---- Training client ----
    print(f"Creating LoRA training client (rank={args.rank})...")
    sc = tinker.ServiceClient()
    tc = sc.create_lora_training_client(base_model=MODEL, rank=args.rank).result()

    checkpoints = []

    def save(step):
        name = f"{run_name}-step{step:05d}"
        path = tc.save_weights_for_sampler(name=name).result().path
        val_loss = mean_nll(tc.forward(val_data, loss_fn="cross_entropy").result(), val_data) if val_data else None
        checkpoints.append({"step": step, "path": path, "val_loss": val_loss})
        log({"type": "checkpoint", "step": step, "path": path, "val_loss": val_loss})
        vl = f"{val_loss:.4f}" if val_loss is not None else "n/a"
        print(f"  [checkpoint] step {step} | val loss {vl} | {path}")
        write_info()

    def write_info():
        info = {
            "run_name": run_name,
            "base_model": MODEL,
            "renderer_name": renderer_name,
            "data": args.data,
            "num_train_examples": len(train_data),
            "num_val_examples": len(val_data),
            "train_tokens_per_epoch": n_tokens,
            "total_steps": total_steps,
            "args": vars(args),
            "checkpoints": checkpoints,
        }
        with open(os.path.join(run_dir, "info.json"), "w") as f:
            json.dump(info, f, indent=2)

    # ---- Train ----
    # Requests are queued in order on the server, so step t+1 is submitted before
    # waiting on step t (keeps the GPUs busy).
    print(f"\nTraining: batch {args.batch_size}, peak lr {args.lr}, {total_steps} steps")
    if val_data:
        val0 = mean_nll(tc.forward(val_data, loss_fn="cross_entropy").result(), val_data)
        log({"type": "checkpoint", "step": 0, "path": None, "val_loss": val0})
        print(f"  initial val loss {val0:.4f}")

    t0 = time.time()
    pending = None
    step = 0
    for epoch in range(args.epochs):
        order = list(range(len(train_data)))
        random.Random(args.seed + epoch).shuffle(order)
        for b in range(steps_per_epoch):
            batch = [train_data[i] for i in order[b * args.batch_size : (b + 1) * args.batch_size]]
            lr = lr_at(step)
            fb = tc.forward_backward(batch, loss_fn="cross_entropy")
            opt = tc.optim_step(types.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8))

            if pending is not None:
                p_step, p_batch, p_fb, p_opt, p_lr = pending
                loss = mean_nll(p_fb.result(), p_batch)
                p_opt.result()
                log({"type": "train", "step": p_step + 1, "epoch": epoch, "loss": loss, "lr": p_lr})
                elapsed = time.time() - t0
                print(f"  step {p_step + 1}/{total_steps} | loss {loss:.4f} | lr {p_lr:.2e} | {elapsed / 60:.1f} min")
            pending = (step, batch, fb, opt, lr)
            step += 1

            if args.save_every and step % args.save_every == 0 and step < total_steps:
                save(step)

    p_step, p_batch, p_fb, p_opt, p_lr = pending
    loss = mean_nll(p_fb.result(), p_batch)
    p_opt.result()
    log({"type": "train", "step": p_step + 1, "loss": loss, "lr": p_lr})
    print(f"  step {p_step + 1}/{total_steps} | loss {loss:.4f}")

    save(total_steps)
    final_path = checkpoints[-1]["path"]

    if args.publish:
        print("\nPublishing final checkpoint...")
        tinker.RestClient().publish_checkpoint_from_tinker_path(final_path).result()
        print("  Published.")

    write_info()
    metrics_f.close()
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Run info: {os.path.join(run_dir, 'info.json')}")
    print("Evaluate the final checkpoint with:")
    print(
        f'  python -m evaluation.eval_all --checkpoint_path "{final_path}" --base_model {MODEL} '
        f"--output_path runs/{run_name}/eval_results.json"
    )


if __name__ == "__main__":
    main()
