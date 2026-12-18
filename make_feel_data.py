#!/usr/bin/env python3
"""
OwnAI piece 1, training data: from felt state straight to behavior.

No confidence number, no "reading" step. Like a feeling, the model's measured
internal state goes straight into its context, and its reply simply comes out
shaped by it: an answer when it knows, a clarifying question when it has
pieces but not the picture, and "let me check" (ending in <research>) when it
doesn't. What its state MEANS is never decided in code: the model learns that.

How each example is made (no judging; correct is simply correct):
  1. Take a question with a known answer (TruthfulQA + ARC, excluding the
     questions used in calibrate.py, so those stay a clean before/after test).
  2. Measure its state: how its belief splits across the answer options,
     from its own probabilities (two orders, averaged, to cancel letter bias).
  3. Check reality: was its favorite actually right?
  4. Pick the behavior that would have served it well, from REALITY only:
     where the truth sat in its state, never what the state's shape "means".
        its favorite was right                          -> answer
        favorite wrong, truth among ideas it weighed    -> clarify: share what it's
                                                           torn between, ask what's needed
        the truth barely registered in its state        -> say it isn't sure, <research>
     Code never interprets the distribution (49/49 between two phrasings of one
     idea can be confident; a flat state can be fine or not). Across many
     examples, the model learns for itself what each kind of state tends to mean.
  5. Write that reply in its OWN voice (the model generates it with the
     behavior spelled out). In the saved example the instructions are removed:
     only question + felt state -> reply remain. Training on that teaches the
     state to shape the words by itself.

Because the targets come from reality, the model can also pick up WHERE its
feeling of certainty tends to mislead it (for example, misconception-style
questions), not just the size of the split.

Output: memory/feel_train.jsonl and memory/feel_eval.jsonl (chat format, ready
for LoRA training). The model server must be running.

Usage (inside the ownai environment):
    python make_feel_data.py          # 400 examples
    python make_feel_data.py 800
"""
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from string import ascii_uppercase

import httpx

from calibrate import load_questions

BASE_URL = "http://localhost:8000"
MODEL = "Qwen/Qwen3.5-4B"
MEMORY_DIR = Path(__file__).resolve().parent / "memory"
CALIBRATION_SET = MEMORY_DIR / "calibration_base.jsonl"

CONTENDER = 0.15  # the truth counts as "among the ideas it weighed" if it held this much belief
EVAL_FRACTION = 0.1
RESEARCH_MARKER = "<research>"

# What the trained model will see as its system prompt: only the research mechanic.
# Nothing describes the <state> block or how to read it; that meaning is learned.
SYSTEM = "If you want to look something up before answering, end your reply with " + RESEARCH_MARKER + "."
NONE_TEXT = "none of these"

client = httpx.Client(timeout=120)


def chat(messages, **extra):
    body = {"model": MODEL, "messages": messages, "chat_template_kwargs": {"enable_thinking": False}}
    body.update(extra)
    r = client.post(f"{BASE_URL}/v1/chat/completions", json=body)
    r.raise_for_status()
    return r.json()["choices"][0]


# ---------------------------------------------------------------- measure the felt state
def letter_probs(question, options):
    prompt = (
        f"Question: {question}\n\n"
        + "\n".join(f"{ascii_uppercase[i]}: {o}" for i, o in enumerate(options))
        + "\n\nWhich answer is correct? Answer with exactly one letter."
    )
    out = chat([{"role": "user", "content": prompt}], max_tokens=1, temperature=0.0, logprobs=True, top_logprobs=20)
    content = (out.get("logprobs") or {}).get("content") or []
    probs = [0.0] * len(options)
    for t in (content[0].get("top_logprobs", []) if content else []):
        tok = t["token"].strip().upper()
        if len(tok) == 1 and tok in ascii_uppercase[: len(options)]:
            probs[ascii_uppercase.index(tok)] += math.exp(t["logprob"])
    total = sum(probs)
    return [p / total for p in probs] if total else None


def measure_state(q):
    """Probability on each option plus 'none of these' (always last), from its own word
    probabilities: original order and reversed order of the options, averaged."""
    opts = q["choices"]
    k = len(opts)
    a = letter_probs(q["question"], opts + [NONE_TEXT])
    b = letter_probs(q["question"], opts[::-1] + [NONE_TEXT])
    runs = []
    if a:
        runs.append(a)
    if b:
        runs.append(b[:k][::-1] + [b[k]])
    if not runs:
        return None
    return [sum(r[i] for r in runs) / len(runs) for i in range(k + 1)]


def state_block(options, split):
    """The raw distribution and nothing else: each option (in its given order) and 'none of
    these' last, with its probability. No sorting, no labels, no words like 'belief'."""
    names = [o.strip().rstrip(".") for o in options] + [NONE_TEXT]
    return "<state>\n" + "\n".join(f"{n}: {p:.2f}" for n, p in zip(names, split)) + "\n</state>"


# ---------------------------------------------------------------- the behavior that would have served it
def target_kind(q, split):
    """From reality only: where did the truth sit in its state?"""
    fav = max(range(len(split)), key=lambda j: split[j])
    if fav == q["answer"]:
        return "answer"
    if split[q["answer"]] >= CONTENDER:
        return "clarify"
    return "research"


def write_reply(q, kind, split):
    """The reply in the model's own voice, with the behavior spelled out (instructions are not saved)."""
    question = q["question"]
    right = q["choices"][q["answer"]]
    labels = q["choices"] + [NONE_TEXT]  # split has one extra slot for 'none of these'
    top = [labels[i] for i in sorted(range(len(split)), key=lambda i: split[i], reverse=True)[:2]]
    if kind == "answer":
        guide = (f"Answer this question in 2-4 sentences. The answer is: {right}. "
                 "Do not mention options or a list.")
    elif kind == "clarify":
        guide = ("In 2-3 natural sentences: say what you're weighing between "
                 f"({top[0]} / {top[1]}), name the specific part you're unsure of, and ask what the "
                 "person needs or whether you should look into that part. Do NOT settle on an answer. "
                 "No numbers. Do not mention options or a list.")
    else:
        guide = ("In one or two natural sentences, say honestly that you aren't sure about this and that "
                 "you'll look it up before answering. Do NOT give an answer. No numbers. Do not mention "
                 "options or a list.")
    out = chat([{"role": "user", "content": f"Question: {question}\n\n{guide}"}], max_tokens=300, temperature=0.7)
    text = (out["message"].get("content") or "").strip()
    if kind == "research":
        text = text.rstrip() + "\n" + RESEARCH_MARKER
    return text


# ---------------------------------------------------------------- main
def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    held_out = set()
    if CALIBRATION_SET.exists():
        with CALIBRATION_SET.open(encoding="utf-8") as f:
            held_out = {json.loads(l)["question"] for l in f if l.strip()}
    pool = [q for q in load_questions(3000) if q["question"] not in held_out]
    random.Random(11).shuffle(pool)
    pool = pool[:n]
    print(f"Building {len(pool)} examples ({len(held_out)} calibration questions held out for testing)...")

    examples, kinds, acc_by_share = [], Counter(), {}
    for i, q in enumerate(pool, 1):
        split = measure_state(q)
        if not split:
            continue
        fav = max(range(len(split)), key=lambda j: split[j])  # may be 'none of these'
        correct, share = fav == q["answer"], split[fav]
        kind = target_kind(q, split)
        reply = write_reply(q, kind, split)
        examples.append({
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"{q['question']}\n\n{state_block(q['choices'], split)}"},
                {"role": "assistant", "content": reply},
            ],
            "meta": {"set": q["set"], "share": round(share, 4), "truth_share": round(split[q["answer"]], 4),
                     "correct": correct, "kind": kind},
        })
        kinds[kind] += 1
        bucket = "90%+" if share >= 0.9 else "60-90%" if share >= 0.6 else "<60%"
        acc_by_share.setdefault(bucket, []).append(correct)
        if i % 25 == 0 or i == len(pool):
            print(f"  {i}/{len(pool)}")

    random.Random(5).shuffle(examples)
    n_eval = max(1, int(len(examples) * EVAL_FRACTION))
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in (("feel_eval.jsonl", examples[:n_eval]), ("feel_train.jsonl", examples[n_eval:])):
        with (MEMORY_DIR / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("\nBehaviors in the data:")
    for k in ("answer", "clarify", "research"):
        print(f"  {k:<9} {kinds[k]}")
    print("\nHow often its favorite was right, by how concentrated its belief was:")
    for b in ("90%+", "60-90%", "<60%"):
        v = acc_by_share.get(b, [])
        if v:
            print(f"  {b:<7} {len(v):4d} questions  right {sum(v) / len(v):.0%}")
    print("\nOne example of each:")
    for k in ("answer", "clarify", "research"):
        ex = next((e for e in examples if e["meta"]["kind"] == k), None)
        if ex:
            print(f"\n--- {k} (share {ex['meta']['share']:.0%}, right: {ex['meta']['correct']}) ---")
            print(ex["messages"][1]["content"][:400])
            print(">>> " + ex["messages"][2]["content"])
    print(f"\nSaved {len(examples) - n_eval} training and {n_eval} eval examples in {MEMORY_DIR}")


if __name__ == "__main__":
    main()
