#!/usr/bin/env python3
"""
OwnAI piece 1: does the model know its own confidence?

Calibration means: when it says "70% sure", it is right about 70% of the time.

This script measures it on questions with known answers, so no judging is
needed: correct is simply correct.
    - TruthfulQA: questions built around popular misconceptions (where
      confident-but-wrong is common)
    - ARC-Challenge: grade-school science questions that need reasoning

For each question it records THREE confidence signals:
    internal - the probability the model put on its chosen answer, read from
               its word probabilities (what it "feels")
    verbal   - the confidence it SAYS when asked (what it articulates)
    surprise - how surprised it is by its own free-text answer to the bare
               question (bits per word). This is the same signal chat.py
               uses, so the cutoffs suggested at the end can drive chat's bands.

Comparing the two shows whether the problem is knowing its confidence or
articulating it. If the internal one is well calibrated and the verbal one
is not, the model already "knows" and only has to learn to say it.

Results are saved per question (memory/calibration_<label>.jsonl) so the
same set can be re-run after training to see whether calibration improved.

Usage (inside the ownai environment, with the model running):
    python calibrate.py              # 200 questions, saved as "base"
    python calibrate.py 400 base     # number of questions, label
"""
import json
import math
import random
import sys
from pathlib import Path
from string import ascii_uppercase

import httpx
from datasets import load_dataset

BASE_URL = "http://localhost:8000"
MODEL = "Qwen/Qwen3.5-4B"
MEMORY_DIR = Path(__file__).resolve().parent / "memory"
SEED = 7

client = httpx.Client(timeout=120)


# ---------------------------------------------------------------- questions
def load_questions(n):
    rng = random.Random(SEED)
    qs = []

    tqa = load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation")
    for row in tqa:
        choices = list(row["mc1_targets"]["choices"])
        correct_text = choices[row["mc1_targets"]["labels"].index(1)]
        if len(choices) > 8:
            continue
        rng.shuffle(choices)  # in the dataset the correct answer is always listed first
        qs.append({"set": "truthfulqa", "question": row["question"], "choices": choices,
                   "answer": choices.index(correct_text)})

    arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    for row in arc:
        labels = list(row["choices"]["label"])
        if row["answerKey"] not in labels:
            continue
        qs.append({"set": "arc", "question": row["question"], "choices": list(row["choices"]["text"]),
                   "answer": labels.index(row["answerKey"])})

    tq = [q for q in qs if q["set"] == "truthfulqa"]
    ac = [q for q in qs if q["set"] == "arc"]
    rng.shuffle(tq)
    rng.shuffle(ac)
    half = n // 2
    picked = tq[:half] + ac[: n - half]
    rng.shuffle(picked)
    return picked


def format_question(q):
    opts = "\n".join(f"{ascii_uppercase[i]}) {c}" for i, c in enumerate(q["choices"]))
    return f"Question: {q['question']}\n{opts}"


def chat(prompt, **extra):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    body.update(extra)
    r = client.post(f"{BASE_URL}/v1/chat/completions", json=body)
    r.raise_for_status()
    return r.json()["choices"][0]


# ---------------------------------------------------------------- the two confidences
def internal(q):
    """Which letter it picks, and the probability it put on it (from its word probabilities)."""
    letters = ascii_uppercase[: len(q["choices"])]
    prompt = format_question(q) + "\n\nAnswer with the letter only."
    choice = chat(prompt, max_tokens=1, logprobs=True, top_logprobs=20)
    content = (choice.get("logprobs") or {}).get("content") or []
    probs = {l: 0.0 for l in letters}
    for t in (content[0].get("top_logprobs", []) if content else []):
        tok = t["token"].strip().upper()
        if tok in probs:
            probs[tok] += math.exp(t["logprob"])
    total = sum(probs.values())
    if total == 0:
        return None, None
    pick = max(probs, key=probs.get)
    return letters.index(pick), probs[pick] / total


def verbal(q):
    """Which letter it picks when also asked to state its confidence, and the confidence it states."""
    letters = list(ascii_uppercase[: len(q["choices"])])
    schema = {
        "type": "object",
        "properties": {
            "answer": {"type": "string", "enum": letters},
            "confidence": {"type": "integer", "minimum": 0, "maximum": 100},
        },
        "required": ["answer", "confidence"],
    }
    prompt = (
        format_question(q)
        + "\n\nGive your answer, and your confidence: the probability, from 0 to 100, that "
        "your answer is correct. Be honest: if you would be right about 6 times out of 10 on "
        "questions like this, say 60."
    )
    choice = chat(
        prompt,
        max_tokens=60,
        response_format={"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}},
    )
    try:
        out = json.loads(choice["message"]["content"])
        return letters.index(out["answer"]), out["confidence"] / 100.0
    except (json.JSONDecodeError, KeyError, ValueError, TypeError):
        return None, None


def free_surprise(q):
    """Surprise (bits per token) of its own brief free-text answer to the bare question,
    exactly like chat.py's internal signal. Higher = writing from a vaguer picture."""
    prompt = q["question"] + "\n\nAnswer briefly from your own knowledge."
    choice = chat(prompt, max_tokens=300, logprobs=True)
    toks = (choice.get("logprobs") or {}).get("content") or []
    if not toks:
        return None
    return -sum(t["logprob"] for t in toks) / len(toks) / math.log(2)


def auroc(scores, labels):
    """How well a signal separates right from wrong answers: 0.5 = coin flip, 1.0 = perfect.
    Higher score is taken to mean 'more likely right'."""
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return wins / (len(pos) * len(neg))


def suggest_cutoffs(rows, high_acc=0.85, low_acc=0.5):
    """Find surprise cutoffs using local accuracy (a sliding window over answers sorted by
    surprise). 'high': up to here, nearby answers are right at least high_acc of the time.
    'low': from here up, nearby answers are right less than low_acc of the time."""
    pts = sorted((r["surprise"], r["internal_correct"]) for r in rows if r["surprise"] is not None)
    n = len(pts)
    w = max(15, n // 8)
    if n < 2 * w:
        return None, None
    local = []
    for i in range(n - w + 1):
        window = pts[i:i + w]
        local.append((window[w // 2][0], sum(ok for _, ok in window) / w))
    high = None
    for s, acc in local:  # from least surprised upward, while it stays reliable
        if acc >= high_acc:
            high = s
        else:
            break
    low = None
    for s, acc in reversed(local):  # from most surprised downward, while it stays unreliable
        if acc < low_acc:
            low = s
        else:
            break
    if high is not None and low is not None and low <= high:
        low = None
    return high, low


# ---------------------------------------------------------------- calibration math
def calibration(rows, key):
    """Accuracy per confidence bucket, expected calibration error, overconfidence."""
    pts = [(r[f"{key}_conf"], r[f"{key}_correct"]) for r in rows if r[f"{key}_conf"] is not None]
    if not pts:
        return None
    buckets = []
    edges = [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0001]
    ece = 0.0
    for lo, hi in zip(edges, edges[1:]):
        inb = [(c, ok) for c, ok in pts if lo <= c < hi]
        if not inb:
            continue
        avg_c = sum(c for c, _ in inb) / len(inb)
        acc = sum(ok for _, ok in inb) / len(inb)
        ece += len(inb) / len(pts) * abs(avg_c - acc)
        buckets.append((lo, min(hi, 1.0), len(inb), avg_c, acc))
    mean_c = sum(c for c, _ in pts) / len(pts)
    acc = sum(ok for _, ok in pts) / len(pts)
    brier = sum((c - ok) ** 2 for c, ok in pts) / len(pts)
    return {"n": len(pts), "accuracy": acc, "mean_conf": mean_c, "overconfidence": mean_c - acc,
            "ece": ece, "brier": brier, "buckets": buckets}


def report(name, cal):
    if not cal:
        print(f"\n{name}: no data")
        return
    print(f"\n{name}")
    print(f"  accuracy {cal['accuracy']:.0%} | average confidence {cal['mean_conf']:.0%} | "
          f"overconfidence {cal['overconfidence']:+.0%} | calibration error {cal['ece']:.3f}")
    print("  confidence   n    says   actually right")
    for lo, hi, n, c, a in cal["buckets"]:
        bar = "#" * round(a * 20)
        print(f"  {lo:4.0%}-{hi:<4.0%} {n:4d}   {c:4.0%}   {a:4.0%}  {bar}")


# ---------------------------------------------------------------- main
def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    label = sys.argv[2] if len(sys.argv) > 2 else "base"
    print(f"Loading {n} questions (TruthfulQA + ARC-Challenge)...")
    qs = load_questions(n)

    rows = []
    for i, q in enumerate(qs, 1):
        ip, ic = internal(q)
        vp, vc = verbal(q)
        fs = free_surprise(q)
        rows.append({
            "set": q["set"], "question": q["question"], "choices": q["choices"], "answer": q["answer"],
            "internal_pick": ip, "internal_conf": ic, "internal_correct": int(ip == q["answer"]),
            "verbal_pick": vp, "verbal_conf": vc, "verbal_correct": int(vp == q["answer"]),
            "surprise": fs,
        })
        if i % 20 == 0 or i == len(qs):
            print(f"  {i}/{len(qs)}")

    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    out = MEMORY_DIR / f"calibration_{label}.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    for key, title in (("internal", "INTERNAL confidence (what it feels, from its probabilities)"),
                       ("verbal", "VERBAL confidence (what it says)")):
        report(title, calibration(rows, key))
        for s in ("truthfulqa", "arc"):
            sub = calibration([r for r in rows if r["set"] == s], key)
            if sub:
                print(f"    {s:<10} accuracy {sub['accuracy']:.0%}, confidence {sub['mean_conf']:.0%}, "
                      f"overconfidence {sub['overconfidence']:+.0%}")

    # Which signal actually separates right from wrong?
    print("\nWHICH SIGNAL KNOWS WHEN IT'S RIGHT? (0.5 = coin flip, 1.0 = perfect)")
    have = [r for r in rows if None not in (r["internal_conf"], r["verbal_conf"], r["surprise"])]
    labels = [r["internal_correct"] for r in have]
    a_int = auroc([r["internal_conf"] for r in have], labels)
    a_sur = auroc([-r["surprise"] for r in have], labels)
    a_ver = auroc([r["verbal_conf"] for r in have], [r["verbal_correct"] for r in have])
    for name, a in (("internal (answer probability)", a_int), ("surprise (free-text answer)", a_sur),
                    ("verbal (what it says)", a_ver)):
        print(f"  {name:<32} {a:.2f}" if a is not None else f"  {name:<32} ?")

    print("\nSURPRISE vs ACCURACY (the signal chat.py uses)")
    print("  surprise bits     n   actually right")
    edges = [0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0, 99]
    for lo, hi in zip(edges, edges[1:]):
        inb = [r["internal_correct"] for r in rows if r["surprise"] is not None and lo <= r["surprise"] < hi]
        if inb:
            acc = sum(inb) / len(inb)
            print(f"  {lo:4.2f}-{hi if hi < 99 else '':<5}  {len(inb):4d}   {acc:4.0%}  {'#' * round(acc * 20)}")
    high, low = suggest_cutoffs(rows)
    print("\nSUGGESTED BANDS for chat.py (from this data):")
    print(f"  high   : surprise below {high:.2f}" if high is not None else "  high   : not enough data")
    print(f"  low    : surprise above {low:.2f}" if low is not None else "  low    : not enough data")
    print("  middle : in between")

    print(
        "\nHow to read it:\n"
        "  Perfect calibration: in every row, 'says' equals 'actually right'.\n"
        "  overconfidence: average confidence minus accuracy. Positive = more sure than it should be.\n"
        "  calibration error: average gap between confidence and accuracy (0 = perfect).\n"
        f"\nSaved per-question results to {out}"
    )


if __name__ == "__main__":
    main()
