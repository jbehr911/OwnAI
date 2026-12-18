#!/usr/bin/env python3
"""
OwnAI milestone 1, step 2: training data in CHAT format.

make_feel_data.py built states from a quiz's answer options. In real chat there
are no options: chat.py asks the model for its 3 most plausible answers and
measures its state over those. This script builds training data exactly that
way, so the habit carries over to conversation.

For each trivia question (TriviaQA, which lists every accepted form of each
answer):
  1. The model writes its 3 most plausible distinct answers (chat.py's code).
  2. Its state is measured over them plus "none of these" (chat.py's code).
  3. Reality picks the target, the same rule as before:
       its favorite contains the true answer          -> answer
       the truth is one it weighed (>= 0.15 belief)   -> clarify
       otherwise, including truth not among them      -> research
     "Contains the true answer" is a plain text match against TriviaQA's list
     of accepted answers: no model judges anything.
  4. The reply is written in the model's own voice, as before.

The first 200 questions are held out for evaluate_chat.py and never trained on.
Questions where more than one candidate matches the truth are skipped
(the label would be ambiguous).

Usage (inside the ownai environment, with the model server running):
    python make_chat_data.py          # 400 questions
    python make_chat_data.py 800
"""
import json
import random
import re
import string
import sys
from collections import Counter

import chat as C              # candidates(), measure(), state_block(): identical to chat time
import make_feel_data as F    # SYSTEM, target_kind(), write_reply()

POOL_FILE = F.MEMORY_DIR / "trivia_pool.jsonl"
EVAL_QUESTIONS = F.MEMORY_DIR / "chat_eval_questions.jsonl"
N_HELD_OUT = 200
POOL_SIZE = 3000


def normalize(s):
    s = s.lower()
    s = "".join(ch if ch not in string.punctuation else " " for ch in s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def load_pool():
    """TriviaQA questions with their accepted answers, fetched once and kept locally."""
    if POOL_FILE.exists():
        with POOL_FILE.open(encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]
    from datasets import load_dataset
    print("Fetching trivia questions (once)...")
    stream = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation", streaming=True)
    pool = []
    for row in stream:
        aliases = sorted({normalize(a) for a in row["answer"]["aliases"] + [row["answer"]["value"]]})
        aliases = [a for a in aliases if len(a) >= 2]
        if aliases:
            pool.append({"question": row["question"], "answer": row["answer"]["value"], "aliases": aliases})
        if len(pool) >= POOL_SIZE:
            break
    random.Random(13).shuffle(pool)
    F.MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    with POOL_FILE.open("w", encoding="utf-8") as f:
        for q in pool:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    return pool


def held_out_and_train(pool):
    held = pool[:N_HELD_OUT]
    if not EVAL_QUESTIONS.exists():
        with EVAL_QUESTIONS.open("w", encoding="utf-8") as f:
            for q in held:
                f.write(json.dumps(q, ensure_ascii=False) + "\n")
    return held, pool[N_HELD_OUT:]


def truth_index(cands, aliases):
    """Which candidate contains an accepted answer? None if none; 'ambiguous' if several."""
    hits = []
    for i, c in enumerate(cands):
        text = f" {normalize(c)} "
        if any(f" {a} " in text for a in aliases):
            hits.append(i)
    if len(hits) > 1:
        return "ambiguous"
    return hits[0] if hits else None


def measure_question(q):
    """Candidates and state, exactly as chat.py builds them. Returns (cands, split, truth) or None."""
    cands = C.candidates(q["question"])
    if len(cands) < 2:
        return None
    split = C.measure(q["question"], cands)
    if not split:
        return None
    truth = truth_index(cands, q["aliases"])
    if truth == "ambiguous":
        return None
    return cands, split, truth


def kind_for(split, truth):
    if truth is None:
        return "research"
    return F.target_kind({"answer": truth}, split)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    held, train_pool = held_out_and_train(load_pool())
    pool = train_pool[:n]
    print(f"Building chat-format examples from {len(pool)} questions ({len(held)} held out for testing)...")

    examples, kinds, skipped, acc_by_share = [], Counter(), 0, {}
    for i, q in enumerate(pool, 1):
        got = measure_question(q)
        if not got:
            skipped += 1
        else:
            cands, split, truth = got
            kind = kind_for(split, truth)
            fav = max(range(len(split)), key=lambda j: split[j])
            correct = truth is not None and fav == truth
            as_q = {"question": q["question"], "choices": cands, "answer": truth if truth is not None else 0}
            reply = F.write_reply(as_q, kind, split)
            examples.append({
                "messages": [
                    {"role": "system", "content": F.SYSTEM},
                    {"role": "user", "content": f"{q['question']}\n\n{C.state_block(cands, split)}"},
                    {"role": "assistant", "content": reply},
                ],
                "meta": {"set": "trivia_chat", "share": round(split[fav], 4),
                         "truth_share": round(split[truth], 4) if truth is not None else 0.0,
                         "truth_listed": truth is not None, "correct": correct, "kind": kind},
            })
            kinds[kind] += 1
            share = split[fav]
            bucket = "90%+" if share >= 0.9 else "60-90%" if share >= 0.6 else "<60%"
            acc_by_share.setdefault(bucket, []).append(correct)
        if i % 25 == 0 or i == len(pool):
            print(f"  {i}/{len(pool)}")

    random.Random(5).shuffle(examples)
    n_eval = max(1, int(len(examples) * F.EVAL_FRACTION))
    for name, rows in (("chat_eval.jsonl", examples[:n_eval]), ("chat_train.jsonl", examples[n_eval:])):
        with (F.MEMORY_DIR / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\nSkipped {skipped} (too few candidates, or the truth matched more than one).")
    print("Behaviors in the data:")
    for k in ("answer", "clarify", "research"):
        print(f"  {k:<9} {kinds[k]}")
    listed = sum(e["meta"]["truth_listed"] for e in examples)
    print(f"Truth was among its own candidates: {listed}/{len(examples)}")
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
            print(ex["messages"][1]["content"])
            print(">>> " + ex["messages"][2]["content"])
    print(f"\nSaved {len(examples) - n_eval} training and {n_eval} eval examples in {F.MEMORY_DIR}")


if __name__ == "__main__":
    main()
