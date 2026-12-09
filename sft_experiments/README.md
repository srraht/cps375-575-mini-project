I didn't do the RL and distillation.

**Final submission: v4a** (`v4/` folder).
If you want to submit, please submit the `submission.jsonl` in `v4` folder.

## Results

| Model | IFEval (final_acc) | MATH-500 | MBPP |
|---|---:|---:|---:|
| Base model (published by course) | 47.5 | 17.0 | 63.8 |
| Base model (our own run) | 47.8 | 15.2 | 65.4 |
| v1 | 75.8 | 54.4 | 77.0 |
| v2 | 75.9 | 67.2 | 75.1 |
| v3 | 78.6 | 68.8 | 75.9 |
| **v4a (final)** | **79.1** | **69.0** | **75.9** |
| Threshold | 58.0 | 45.0 | 70.0 |

Each score has a standard error of about 2 points (IFEval ~1.8, MATH-500 ~2.1, MBPP ~2.7), so differences of 2–3 points between versions are within noise.
The v2 IFEval score is 75.9 in our first run and 75.85 in `v2/submission.json` (a rerun). The v4a scores come from `v4/submission.json`, the file we submitted.

## Folder layout

```
prepare_data.py              data script used for v1
prepare_data_NuminaMath.py   adds NuminaMath-CoT (--numina_mix); used for v2 and v3
prepare_data_filter.py       adds --drop_refusals; used for v4a (can reproduce all versions)
train_sft.py                 training script (all versions)
v1/  v2/  v3/  v4/           one folder per run (v4/ = run "v4a")
```

Each run folder contains:

| File | Contents |
|---|---|
| `info.json` | Training arguments, number of examples and tokens, every checkpoint path with its validation loss |
| `metrics.jsonl` | One line per training step (loss, learning rate) and per checkpoint (validation loss) |
| `eval_results.json` / `submission.json` | Scores on the three benchmarks and per-sample outputs |
| `*.eval` | Inspect evaluation logs (open with `inspect view --log-dir <folder>`) |

Notes:
- v3 has no `submission.json`
- `v1/submission.json` and `v2/submission.json` were produced by the evaluation scripts **before** the course update on Dec 2 (they do not record the renderer), so Gradescope would not accept them. They are kept as a record of the scores.

## Data

All sources use their **train split only**.

| Source (Hugging Face) | Used for | v1 | v2 / v3 | v4a |
|---|---|---:|---:|---:|
| `allenai/tulu-3-sft-mixture`, Persona instruction-following subset | Instruction following | 4,000 | 4,000 | 8,000 |
| `allenai/tulu-3-sft-mixture`, OASST1 / No Robots / WildChat subsets | General chat | 2,000 | 2,000 | 2,000 |
| `openai/gsm8k` (config `main`) | Math | 3,000 | – | – |
| `DigitalLearningGmbH/MATH-lighteval` | Math | 2,000 | – | – |
| `AI-MO/NuminaMath-CoT`, subsets `math` / `synthetic_math` / `amc_aime` | Math | – | 3,000 / 3,500 / 500 | 3,000 / 3,500 / 500 |
| `nvidia/OpenCodeInstruct` (streamed) | Code | 4,000 | 4,000 | 4,000 |
| **Total** | | **15,000** | **17,000** | **21,000** |

`train_sft.py` holds out 200 of these examples as a validation set.

Processing done by the data script:
- **No `<think>` blocks.** Examples containing `<think>` are dropped; answers are given directly.
- **Math:** the final line is always `ANSWER: <answer>`, as the MATH-500 grader expects. GSM8K calculator annotations (`<<...>>`) are removed, and `\boxed{...}` in MATH / NuminaMath solutions is unwrapped with the answer moved to the final line. 70% of math prompts use the evaluation's instruction template; 30% are the bare problem. NuminaMath multiple-choice answers (e.g. `\textbf{(B)}`) are dropped.
- **Code:** only samples with `average_test_score` = 1.0 and standard-library imports are kept. The answer is a single ```` ```python ```` block. 50% of prompts use the MBPP instruction format with up to 3 unit tests (without MBPP's few-shot examples).
- **Overlap check:** every example is compared against IFEval, MATH-500 and all MBPP problems (exact match after normalization, or ≥50% shared 8-grams). Overlapping examples are dropped.
- **Length filter:** examples longer than 2,048 tokens (v1) or 3,072 tokens (v2–v4a) are dropped.
- **v4a only:** examples whose assistant reply starts with a refusal or apology (e.g. "I'm sorry, but I can't…") are dropped (`--drop_refusals`).

## Training

`train_sft.py` is based on the course's `evaluation/train_and_publish.py`. It uses the `role_colon` renderer (the recommended renderer for this model, and the one the evaluation requires) and trains on all assistant messages.

| Setting | Value |
|---|---|
| LoRA rank | 32 |
| Batch size | 64 examples |
| Peak learning rate | 2e-4, 5 warmup steps, then linear decay to 0 |
| Max length | 4,096 tokens |
| Optimizer | Adam (β1 = 0.9, β2 = 0.95, ε = 1e-8) |
| Validation | 200 held-out examples, checked every 50 steps |
| Seed | 42 |

| Run | Data | Epochs | Steps | Train tokens / epoch | Final val loss |
|---|---|---:|---:|---:|---:|
| v1 | `train_v1` | 1 | 231 | 5.99M | 0.567 |
| v2 | `train_v2` | 1 | 262 | 8.53M | 0.454 |
| v3 | `train_v2` | 2 | 524 | 8.53M | 0.457 |
| v4a | `train_v4a` | 2 | 650 | 10.08M | 0.589 |

Validation losses are only comparable between v2 and v3, which share the same validation set.

## What changed in each version

| Version | Change from previous | Main result |
|---|---|---|
| v1 | First SFT run | Fixes the base model's format problems; all three benchmarks pass their thresholds |
| v2 | Replaced GSM8K + MATH (5,000) with NuminaMath-CoT (7,000); max length 2,048 → 3,072 | MATH-500 +12.8 |
| v3 | Same data as v2, 2 epochs instead of 1 | All three slightly up, within noise |
| v4 | From v3: Persona IF data 4,000 → 8,000, refusals dropped | No significant change |


Observations from the evaluation logs:
- **Base model:** 373/500 MATH-500 answers never stopped (the model kept writing fake `User:` / `Assistant:` turns until the token limit); 387/541 IFEval answers began with a visible `<think>` block; 70 MBPP answers had no code fence, and all of those failed.
- **v1:** these format problems are gone in all three benchmarks. MATH-500 answers are short (median about 270 characters).
- **v2:** median MATH-500 answer length grew to about 1,030 characters. The gains came mostly from levels 3–5 (level 3: 59% → 85%, level 4: 45% → 61%, level 5: 30% → 42%). Paired comparison with v1: 96 problems wrong → right, 32 right → wrong. Geometry and precalculus barely improved.
- **v3 vs v2 (paired, McNemar exact test):** IFEval 45 wrong → right vs 28 right → wrong (p = 0.06); MATH-500 44 vs 36 (p = 0.43); MBPP 8 vs 6 (p = 0.79). MATH-500 answers stuck in loops without an `ANSWER:` line dropped from 19 to 9.
- **v3 error analysis:** 55 of 62 MBPP failures fail a unit test that was shown in the prompt. The most-failed IFEval constraints are counting constraints (number of sentences 24/52, number of words 23/52) and letter frequency (20/33). About 10 IFEval answers refuse ordinary requests.
- **Evaluation noise:** between v1 and v2, IFEval had the same total score but 40 prompts flipped in each direction. Re-evaluating the same v4a checkpoint changed IFEval final_acc from 78.92 to 79.08.

## Checkpoints

| Run | Final checkpoint |
|---|---|
| v1 | `tinker://981666a4-86c4-5552-8eb2-a5393d6da468:train:0/sampler_weights/v1-step00231` |
| v2 | `tinker://33883fc3-c34b-5208-8781-0111e9f65020:train:0/sampler_weights/v2-step00262` |
| v3 | `tinker://4cc94565-c557-5459-8dce-539ece1c1764:train:0/sampler_weights/v3-step00524` |
| **v4a (submitted, published)** | `tinker://3aed0810-94c4-50e6-b251-776852b2b0f2:train:0/sampler_weights/v4a-step00650` |

## How to reproduce

1. Clone the course starter repository and set it up as in its `README.md` (Python 3.11, `pip install -r requirements.txt`).
2. Copy `prepare_data_filter.py` (rename it to `prepare_data.py`) and `train_sft.py` into the repository root.
3. Set your Tinker key in the shell: `export TINKER_API_KEY=...`. Do not write the key into any file you commit.
4. Build the data and train. The final model (v4a):

```bash
python prepare_data.py --n_if 8000 --n_chat 2000 --n_gsm8k 0 --n_math 0 --n_code 4000 \
    --numina_mix math:3000,synthetic_math:3500,amc_aime:500 --max_tokens 3072 --drop_refusals \
    --out data/train_v4a.jsonl
python train_sft.py --data data/train_v4a.jsonl --run_name v4a --epochs 2
```

Other versions:

```bash
# v1
python prepare_data.py --n_if 4000 --n_chat 2000 --n_gsm8k 3000 --n_math 2000 --n_code 4000 --out data/train_v1.jsonl
python train_sft.py --data data/train_v1.jsonl --run_name v1

# v2 (v3 uses the same data with --epochs 2)
python prepare_data.py --n_if 4000 --n_chat 2000 --n_gsm8k 0 --n_math 0 --n_code 4000 \
    --numina_mix math:3000,synthetic_math:3500,amc_aime:500 --max_tokens 3072 --out data/train_v2.jsonl
python train_sft.py --data data/train_v2.jsonl --run_name v2
python train_sft.py --data data/train_v2.jsonl --run_name v3 --epochs 2
```

5. Evaluate with the course's (updated) evaluation scripts:

```bash
python -m evaluation.eval_all --checkpoint_path "<tinker://... path>" --base_model Qwen/Qwen3.5-9B-Base \
    --temperature 0.0 --top_p 1.0 --output_path runs/v4a/submission.json
```

The data script also writes `data/train_<version>_stats.json` with the number of examples kept per source and the drop reasons.

## Reused code and tools

- `train_sft.py` extends the course's `evaluation/train_and_publish.py` and uses `tinker_cookbook` (`renderers`, `model_info`, `conversation_to_datum`, `get_tokenizer`).
- The math prompt template in the data script is copied from the MATH-500 evaluation; the code prompt template copies the MBPP evaluation instructions without its few-shot examples.
- The data and training scripts were written with help from an AI assistant
