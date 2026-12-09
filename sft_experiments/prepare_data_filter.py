"""
Build the mixed SFT training set for the CPS 375 mini-project.

Sources (train splits only):
  - allenai/tulu-3-sft-mixture        -> instruction following (Persona IF subset) + general chat
  - openai/gsm8k (main)                -> math (easy)
  - DigitalLearningGmbH/MATH-lighteval -> math (harder, competition style)
  - AI-MO/NuminaMath-CoT               -> math with detailed step-by-step solutions (optional,
                                          per-subset counts via --numina_mix)
  - nvidia/OpenCodeInstruct            -> Python code (streamed, never fully downloaded)

Every example is converted to the format the evaluation expects:
  - no <think> blocks; the answer is given directly
  - math answers end with a final line "ANSWER: <answer>"
  - code answers are a single ```python fenced block, standard library only

Every example is also checked for overlap with IFEval, MATH-500 and MBPP;
overlapping examples are dropped and counted in the stats file.

Output:
  data/train.jsonl   one {"messages": [...], "source": "..."} per line, shuffled
  data/train_stats.json  counts per source, drop reasons, and the arguments used

Usage:
  python prepare_data.py
  python prepare_data.py --n_if 5000 --n_math 3000 --out data/train_v2.jsonl
  python prepare_data.py --n_gsm8k 0 --n_math 0 \
      --numina_mix math:3000,synthetic_math:3500,amc_aime:500 --max_tokens 3072 --out data/train_v2.jsonl
"""

import argparse
import ast
import itertools
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

MODEL = "Qwen/Qwen3.5-9B-Base"

# ---------------------------------------------------------------------------
# Prompt templates (copied from the evaluation so the training format matches)
# ---------------------------------------------------------------------------

MATH_TEMPLATE = (
    'Solve the following math problem step by step. The last line of your response should be of the form '
    '"ANSWER: $ANSWER" (without quotes) where $ANSWER is the answer to the problem.\n\n'
    "{problem}\n\n"
    'Remember to put your answer on its own line at the end in the form "ANSWER: $ANSWER" (without quotes) '
    "where $ANSWER is the answer to the problem, and you do not need to use a \\boxed command."
)

# Same instructions as the MBPP evaluation, but WITHOUT its three few-shot examples
# (those examples come from MBPP, and MBPP data must not be used for training).
CODE_TEST_TEMPLATE = (
    "You are an expert Python programmer. You will be given a task, and the tests that your code must pass.\n"
    "Write the Python function to solve the task. Do not give additional explanations, just output the\n"
    "Python function. Only use imports that are included in Python's standard library.\n\n"
    "## Prompt:\n```python\n{prompt}\n```\n\n"
    "## Test Case:\n```python\n{tests}\n```\n\n"
    "## Completion:\n"
)

# Substrings used to pick tulu-3 subsets from the `source` column (case-insensitive).
# The script prints every source value with its count so you can check these.
TULU_IF_KEYS = ["ifdata", "instruction_following", "instruction-following"]
TULU_CHAT_KEYS = ["oasst1", "no_robots", "wildchat"]

# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------


def find_boxed(text):
    """Return a list of (start, end, inner) for every \\boxed{...} in text, with brace matching."""
    out = []
    i = 0
    while True:
        start = text.find("\\boxed{", i)
        if start == -1:
            return out
        j = start + len("\\boxed{")
        depth = 1
        while j < len(text) and depth > 0:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1
        if depth != 0:
            return out  # unbalanced braces: stop
        out.append((start, j, text[start + len("\\boxed{") : j - 1]))
        i = j


def math_solution_to_answer(solution):
    """MATH solution -> (solution text without \\boxed, final answer). None if no boxed answer."""
    boxes = find_boxed(solution)
    if not boxes:
        return None
    final = boxes[-1][2].strip()
    pieces, last = [], 0
    for s, e, inner in boxes:
        pieces.append(solution[last:s])
        pieces.append(inner)
        last = e
    pieces.append(solution[last:])
    return "".join(pieces).strip(), final


def gsm8k_to_answer(answer):
    """GSM8K answer field -> (reasoning without calculator annotations, final answer)."""
    if "####" not in answer:
        return None
    reasoning, final = answer.rsplit("####", 1)
    reasoning = re.sub(r"<<[^>]*>>", "", reasoning).strip()
    final = final.strip().replace(",", "")
    if not final:
        return None
    return reasoning, final


CODE_BLOCK_RE = re.compile(r"```python[ \t]*\n(.*?)```", re.DOTALL)
STDLIB = set(getattr(sys, "stdlib_module_names", ())) | {"__future__"}


def extract_python_block(text):
    m = CODE_BLOCK_RE.search(text)
    return m.group(1).strip() if m else None


def code_is_stdlib_only(code):
    """True if the code parses and imports only standard-library modules."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    if not STDLIB:  # Python < 3.10: cannot check, accept
        return True
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:  # relative import
                return False
            mods = [node.module or ""]
        else:
            continue
        for mod in mods:
            if mod.split(".")[0] not in STDLIB:
                return False
    return True


def parse_unit_tests(raw):
    if isinstance(raw, list):
        tests = raw
    else:
        try:
            tests = json.loads(raw)
        except (TypeError, ValueError):
            try:
                tests = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                return []
    return [t.strip() for t in tests if isinstance(t, str) and t.strip().startswith("assert")]


REFUSAL_RE = re.compile(
    r"^\W*(I'm sorry|I am sorry|Sorry, but|I apologize|I can't|I can’t|I cannot|I'm unable|I am unable|"
    r"I'm not able|I am not able|I won't be able|As an AI)",
    re.IGNORECASE,
)
DROP_REFUSALS = False  # set by --drop_refusals


def has_refusal(messages):
    """True if any assistant turn opens with a refusal or apology."""
    return any(m["role"] == "assistant" and REFUSAL_RE.search(m["content"][:200]) for m in messages)


def has_think(messages):
    return any("<think>" in (m.get("content") or "") or "</think>" in (m.get("content") or "") for m in messages)


def user_text(messages):
    return "\n".join(m["content"] for m in messages if m["role"] == "user")


# ---------------------------------------------------------------------------
# Overlap check against the evaluation sets
# ---------------------------------------------------------------------------


def _norm_words(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).split()


class OverlapChecker:
    """Flags a training prompt if it matches an eval prompt exactly (after normalization)
    or contains at least `threshold` of that eval prompt's word n-grams."""

    def __init__(self, eval_prompts, n=8, threshold=0.5):
        self.n = n
        self.threshold = threshold
        self.exact = {}
        self.grams = []
        self.index = defaultdict(set)
        for name, text in eval_prompts:
            words = _norm_words(text)
            self.exact[" ".join(words)] = name
            g = self._grams(words)
            idx = len(self.grams)
            self.grams.append((name, g))
            for x in g:
                self.index[x].add(idx)

    def _grams(self, words):
        if len(words) < self.n:
            return {tuple(words)} if words else set()
        return {tuple(words[i : i + self.n]) for i in range(len(words) - self.n + 1)}

    def check(self, text):
        """Return the name of the overlapping eval set, or None."""
        words = _norm_words(text)
        key = " ".join(words)
        if key in self.exact:
            return self.exact[key]
        hits = Counter()
        for g in self._grams(words):
            for idx in self.index.get(g, ()):
                hits[idx] += 1
        for idx, h in hits.items():
            name, g = self.grams[idx]
            if g and h / len(g) >= self.threshold:
                return name
        return None


def load_eval_prompts():
    from datasets import load_dataset

    prompts = []
    ifeval = load_dataset("google/IFEval", split="train")  # IFEval's only split = the 541 eval prompts
    prompts += [("ifeval", x["prompt"]) for x in ifeval]
    math500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    prompts += [("math500", x["problem"]) for x in math500]
    # All MBPP problems (every split, both configs), to be safe.
    for config, field in [("full", "text"), ("sanitized", "prompt")]:
        for split in ["train", "validation", "test", "prompt"]:
            ds = load_dataset("google-research-datasets/mbpp", config, split=split)
            prompts += [("mbpp", x[field]) for x in ds]
    counts = Counter(n for n, _ in prompts)
    print(f"Loaded eval prompts for overlap check: {dict(counts)}")
    return prompts


# ---------------------------------------------------------------------------
# Length check
# ---------------------------------------------------------------------------


class LengthChecker:
    def __init__(self, max_tokens):
        self.max_tokens = max_tokens
        try:
            from tinker_cookbook.tokenizer_utils import get_tokenizer

            self.tok = get_tokenizer(MODEL)
            print(f"Length filter: <= {max_tokens} tokens ({MODEL} tokenizer)")
        except Exception as e:  # fall back to a rough estimate
            self.tok = None
            print(f"Tokenizer unavailable ({e}); estimating tokens as characters / 3.5")

    def ok(self, messages):
        text = "\n\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in messages)
        n = len(self.tok.encode(text, add_special_tokens=False)) if self.tok else len(text) / 3.5
        return n + 8 <= self.max_tokens  # small margin for the stop sequence


# ---------------------------------------------------------------------------
# Sampling loop shared by all sources
# ---------------------------------------------------------------------------


def collect(name, candidates, n, convert, overlap, length, stats):
    """Take up to n examples from `candidates` (already shuffled), applying all filters."""
    st = stats[name] = Counter()
    out = []
    if n <= 0:
        return out
    for raw in candidates:
        st["scanned"] += 1
        msgs = convert(raw)
        if msgs is None:
            st["dropped_bad_format"] += 1
            continue
        if has_think(msgs):
            st["dropped_think"] += 1
            continue
        if DROP_REFUSALS and has_refusal(msgs):
            st["dropped_refusal"] += 1
            continue
        if not length.ok(msgs):
            st["dropped_too_long"] += 1
            continue
        hit = overlap.check(user_text(msgs))
        if hit:
            st[f"dropped_overlap_{hit}"] += 1
            continue
        out.append({"messages": msgs, "source": name})
        if len(out) >= n:
            break
    st["kept"] = len(out)
    flag = "" if len(out) >= n else f"   <-- WARNING: wanted {n}"
    print(f"  {name:12s} kept {len(out):6d} / scanned {st['scanned']:7d}{flag}")
    return out


# ---------------------------------------------------------------------------
# Per-source converters
# ---------------------------------------------------------------------------


def tulu_convert(x, max_user_turns=3):
    msgs = []
    for m in x["messages"]:
        role, content = m.get("role"), (m.get("content") or "").strip()
        if role not in ("system", "user", "assistant") or not content:
            return None
        msgs.append({"role": role, "content": content})
    if not msgs or msgs[-1]["role"] != "assistant":
        return None
    if sum(m["role"] == "user" for m in msgs) > max_user_turns:
        return None
    return msgs


def make_math_prompt(problem, rng, template_frac):
    return MATH_TEMPLATE.format(problem=problem) if rng.random() < template_frac else problem


def gsm8k_convert_fn(rng, template_frac):
    def convert(x):
        r = gsm8k_to_answer(x["answer"])
        if r is None:
            return None
        reasoning, final = r
        return [
            {"role": "user", "content": make_math_prompt(x["question"].strip(), rng, template_frac)},
            {"role": "assistant", "content": f"{reasoning}\n\nANSWER: {final}"},
        ]

    return convert


def math_convert_fn(rng, template_frac):
    def convert(x):
        r = math_solution_to_answer(x["solution"])
        if r is None:
            return None
        solution, final = r
        return [
            {"role": "user", "content": make_math_prompt(x["problem"].strip(), rng, template_frac)},
            {"role": "assistant", "content": f"{solution}\n\nANSWER: {final}"},
        ]

    return convert


MC_ANSWER_RE = re.compile(r"\\textbf|\\text\{\s*\(?[A-E]\)?\s*\}|^\(?[A-E]\)?$|^\\mathrm\{\(?[A-E]\)?\}$")


def numina_convert_fn(rng, template_frac):
    """NuminaMath-CoT row -> messages. Drops rows without a \\boxed answer and
    multiple-choice answers such as \\textbf{(B)} (MATH-500 has no answer options)."""

    def convert(x):
        r = math_solution_to_answer(x["solution"] or "")
        if r is None:
            return None
        solution, final = r
        if not final or MC_ANSWER_RE.search(final.strip()):
            return None
        return [
            {"role": "user", "content": make_math_prompt(x["problem"].strip(), rng, template_frac)},
            {"role": "assistant", "content": f"{solution}\n\nANSWER: {final}"},
        ]

    return convert


def parse_mix(spec):
    """'math:3000,synthetic_math:3500' -> {'math': 3000, 'synthetic_math': 3500}"""
    mix = {}
    for part in filter(None, (s.strip() for s in spec.split(","))):
        name, _, n = part.partition(":")
        if not n.strip().isdigit():
            raise SystemExit(f"Bad --numina_mix entry '{part}'; expected subset:count")
        mix[name.strip()] = int(n)
    return mix


def code_convert_fn(rng, test_prompt_frac, min_score):
    def convert(x):
        score = x.get("average_test_score")
        if score is None or float(score) < min_score:
            return None
        code = extract_python_block(x["output"] or "")
        if not code or not code_is_stdlib_only(code):
            return None
        question = (x["input"] or "").strip()
        if not question:
            return None
        tests = parse_unit_tests(x.get("unit_tests"))
        if tests and rng.random() < test_prompt_frac:
            prompt = CODE_TEST_TEMPLATE.format(prompt=question, tests="\n".join(tests[:3]))
        else:
            prompt = question
        return [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": f"```python\n{code}\n```"},
        ]

    return convert


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def shuffled(ds, seed):
    return ds.shuffle(seed=seed)


def main():
    p = argparse.ArgumentParser(description="Build the mixed SFT training set")
    p.add_argument("--n_if", type=int, default=4000, help="tulu-3 Persona instruction-following examples")
    p.add_argument("--n_chat", type=int, default=2000, help="tulu-3 general chat examples")
    p.add_argument("--n_gsm8k", type=int, default=3000, help="GSM8K examples")
    p.add_argument("--n_math", type=int, default=2000, help="MATH (train split) examples")
    p.add_argument("--n_code", type=int, default=4000, help="OpenCodeInstruct examples")
    p.add_argument("--numina_mix", type=str, default="",
                   help="NuminaMath-CoT subsets and counts, e.g. math:3000,synthetic_math:3500,amc_aime:500 "
                        "(subsets: math, synthetic_math, amc_aime, synthetic_amc, olympiads, aops_forum, "
                        "cn_k12, orca_math, gsm8k). Empty = not used")
    p.add_argument("--math_template_frac", type=float, default=0.7,
                   help="share of math prompts wrapped in the eval's ANSWER-line instructions")
    p.add_argument("--code_test_prompt_frac", type=float, default=0.5,
                   help="share of code prompts shown with unit tests in the MBPP-style template")
    p.add_argument("--min_code_score", type=float, default=1.0,
                   help="minimum OpenCodeInstruct average_test_score")
    p.add_argument("--code_scan_limit", type=int, default=300000,
                   help="max OpenCodeInstruct rows to stream before giving up")
    p.add_argument("--max_tokens", type=int, default=2048, help="drop examples longer than this")
    p.add_argument("--drop_refusals", action="store_true",
                   help="drop examples whose assistant reply opens with a refusal or apology "
                        "(e.g. \"I'm sorry, but I can't...\")")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default="data/train.jsonl")
    args = p.parse_args()
    global DROP_REFUSALS
    DROP_REFUSALS = args.drop_refusals

    from datasets import load_dataset

    rng = random.Random(args.seed)
    stats = {}
    overlap = OverlapChecker(load_eval_prompts())
    length = LengthChecker(args.max_tokens)
    data = []

    # --- tulu-3: instruction following + general chat ---
    if args.n_if or args.n_chat:
        print("Loading allenai/tulu-3-sft-mixture (train)...")
        tulu = load_dataset("allenai/tulu-3-sft-mixture", split="train")
        src_counts = Counter(tulu["source"])
        print("tulu-3 sources:")
        for s, c in src_counts.most_common():
            print(f"    {c:7d}  {s}")

        def pick(keys):
            names = [s for s in src_counts if any(k in s.lower() for k in keys)]
            return names

        if_sources, chat_sources = pick(TULU_IF_KEYS), pick(TULU_CHAT_KEYS)
        print(f"  instruction-following sources: {if_sources}")
        print(f"  general chat sources: {chat_sources}")
        if args.n_if and not if_sources:
            raise SystemExit("No tulu-3 source matched TULU_IF_KEYS; check the source list above and edit the keys.")

        print("Collecting:")
        if_set, chat_set = set(if_sources), set(chat_sources)
        if_ds = tulu.filter(lambda s: s in if_set, input_columns="source")
        chat_ds = tulu.filter(lambda s: s in chat_set, input_columns="source")
        data += collect("tulu_if", shuffled(if_ds, args.seed), args.n_if, tulu_convert, overlap, length, stats)
        data += collect("tulu_chat", shuffled(chat_ds, args.seed), args.n_chat, tulu_convert, overlap, length, stats)
        del tulu

    # --- math ---
    if args.n_gsm8k:
        gsm = load_dataset("openai/gsm8k", "main", split="train")
        data += collect("gsm8k", shuffled(gsm, args.seed), args.n_gsm8k,
                        gsm8k_convert_fn(rng, args.math_template_frac), overlap, length, stats)
    if args.n_math:
        math_ds = load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train")
        data += collect("math_train", shuffled(math_ds, args.seed), args.n_math,
                        math_convert_fn(rng, args.math_template_frac), overlap, length, stats)

    numina_mix = parse_mix(args.numina_mix)
    if numina_mix:
        print("Loading AI-MO/NuminaMath-CoT (train)...")
        numina = load_dataset("AI-MO/NuminaMath-CoT", split="train")
        available = Counter(numina["source"])
        unknown = [s for s in numina_mix if s not in available]
        if unknown:
            raise SystemExit(f"Unknown NuminaMath subsets {unknown}; available: {dict(available)}")
        convert = numina_convert_fn(rng, args.math_template_frac)
        for sub, n in numina_mix.items():
            sub_ds = numina.filter(lambda s, sub=sub: s == sub, input_columns="source")
            data += collect(f"numina_{sub}", shuffled(sub_ds, args.seed), n, convert, overlap, length, stats)
        del numina

    # --- code (streamed: the full dataset is ~5M rows / ~7 GB) ---
    if args.n_code:
        print("Streaming nvidia/OpenCodeInstruct (train)...")
        code_ds = load_dataset("nvidia/OpenCodeInstruct", split="train", streaming=True)
        code_ds = code_ds.shuffle(seed=args.seed, buffer_size=10000)
        code_iter = itertools.islice(code_ds, args.code_scan_limit)
        data += collect("opencode", code_iter, args.n_code,
                        code_convert_fn(rng, args.code_test_prompt_frac, args.min_code_score),
                        overlap, length, stats)

    # --- write ---
    rng.shuffle(data)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for ex in data:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    stats_path = os.path.splitext(args.out)[0] + "_stats.json"
    summary = {
        "total": len(data),
        "per_source": dict(Counter(ex["source"] for ex in data)),
        "filtering": {k: dict(v) for k, v in stats.items()},
        "args": vars(args),
    }
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nWrote {len(data)} examples to {args.out}")
    print(f"Per source: {summary['per_source']}")
    print(f"Stats (drop reasons, arguments): {stats_path}")


if __name__ == "__main__":
    main()