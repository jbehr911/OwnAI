#!/usr/bin/env python3
"""
OwnAI sleep, part 1: measure the gap in every stored pair.

No judging. The measurements come from arithmetic on the model's own word
probabilities, not from asking its opinion.

Why there is a rewrite step:
    The model's own answer is something it generated, so it is naturally
    "unsurprising" to itself. The researched answer borrows wording, numbers
    and style from web pages, which makes it more surprising even when the
    CONTENT is the same. To compare content rather than style, the model first
    rewrites the researched answer in its own words (keeping every claim,
    adding nothing). Both texts are then in its own voice.

Measurements (in bits of surprise per word, lower = more expected):
    own       - surprise of its own answer. High means it was generating from
                a scattered, uncertain picture: a built-in uncertainty signal.
    rewritten - surprise of the researched content, in its own words.
    gap       - rewritten minus own. Big positive gap = "I would not have said
                that, even in my own words" = content it didn't expect.
    distance  - meaning distance between the two answers (embeddings). Weak:
                mostly measures topic. Kept as a secondary number.

The embeddings (and end-minus-start difference vectors) are saved for the
later pattern-finding stage.

Usage (inside the ownai environment, with the model running):
    python sleep_score.py            # score pairs that have no scores yet
    python sleep_score.py --all      # re-score every waiting pair
"""
import json
import math
import re
import sys
from pathlib import Path

import httpx
import numpy as np
from sentence_transformers import SentenceTransformer

BASE_URL = "http://localhost:8000"
MODEL = "Qwen/Qwen3.5-4B"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # small, runs on the CPU so the GPU stays free

MEMORY_DIR = Path(__file__).resolve().parent / "memory"
PAIRS_FILE = MEMORY_DIR / "pairs.jsonl"
EMBED_FILE = MEMORY_DIR / "pair_embeddings.npz"

client = httpx.Client(timeout=300)


def load_pairs():
    if not PAIRS_FILE.exists():
        return []
    with PAIRS_FILE.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_pairs(pairs):
    tmp = PAIRS_FILE.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    tmp.replace(PAIRS_FILE)


def strip_citations(text):
    """Remove [1], [1][2], [1], [3], [1, 3] markers and any trailing reference list."""
    text = re.split(r"\n\s*(?:References|Sources)\s*:?\s*\n", text, flags=re.IGNORECASE)[0]
    cite = r"\[\s*\d+(?:\s*[,–-]\s*\d+)*\s*\]"
    text = re.sub(rf"\s*{cite}(?:\s*,?\s*{cite})*", "", text)
    text = re.sub(r"[ \t]+([.,;:])", r"\1", text)
    text = re.sub(r",\s*([.;:])", r"\1", text)
    return text.strip()


# ---------------------------------------------------------------- rewrite in its own words
def rewrite_in_own_words(question, text):
    prompt = (
        "Rewrite the answer below in your own words, as if you were explaining it yourself.\n"
        "Rules: keep EVERY claim, number and detail exactly as given. Do not add anything, "
        "remove anything, or correct anything, even if you disagree with it. No citations. "
        "Plain prose, similar length.\n\n"
        f"Question: {question}\n\nAnswer to rewrite:\n{text}"
    )
    r = client.post(
        f"{BASE_URL}/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 800,
            "temperature": 0.3,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    r.raise_for_status()
    return (r.json()["choices"][0]["message"].get("content") or "").strip()


# ---------------------------------------------------------------- model surprise
def tokenize_question(question):
    """Token ids for the question in chat format, up to where the answer begins."""
    r = client.post(
        f"{BASE_URL}/tokenize",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": question}],
            "add_generation_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    r.raise_for_status()
    return r.json()["tokens"]


def tokenize_text(text):
    r = client.post(
        f"{BASE_URL}/tokenize",
        json={"model": MODEL, "prompt": text, "add_special_tokens": False},
    )
    r.raise_for_status()
    return r.json()["tokens"]


def surprise(question, answer_text):
    """Average surprise per token (in bits) of answer_text, given only the question."""
    prefix = tokenize_question(question)
    answer_ids = tokenize_text(answer_text)
    if not answer_ids:
        return None
    full = prefix + answer_ids
    r = client.post(
        f"{BASE_URL}/v1/completions",
        json={"model": MODEL, "prompt": full, "max_tokens": 1, "prompt_logprobs": 0},
    )
    r.raise_for_status()
    plp = r.json()["choices"][0]["prompt_logprobs"]
    total, count = 0.0, 0
    for i in range(len(prefix), len(full)):
        entry = plp[i] or {}
        tok = entry.get(str(full[i])) or entry.get(full[i])
        if tok is None:
            continue
        lp = tok["logprob"] if isinstance(tok, dict) else tok
        total += lp
        count += 1
    if count == 0:
        return None
    return -(total / count) / math.log(2)  # nats -> bits


def fmt(x, spec):
    return format(x, spec) if x is not None else "?"


# ---------------------------------------------------------------- main
def main():
    rescore_all = "--all" in sys.argv
    pairs = load_pairs()
    waiting = [p for p in pairs if p.get("status") == "waiting"]
    todo = [p for p in waiting if rescore_all or "rewritten" not in p.get("scores", {})]
    if not waiting:
        print("No waiting pairs. Ask some questions with awake.py first.")
        return

    if todo:
        print(f"Scoring {len(todo)} pair(s)...")
        for n, p in enumerate(todo, 1):
            q = p["question"]
            clean = strip_citations(p["end"]["answer"])  # re-strip: older pairs used a buggier version
            p["end"]["answer_clean"] = clean
            print(f"  [{n}/{len(todo)}] rewriting in its own words: {q[:60]}")
            p["end"]["answer_own_words"] = rewrite_in_own_words(q, clean)
            own = surprise(q, p["start"]["answer"])
            rew = surprise(q, p["end"]["answer_own_words"])
            p["scores"] = {
                "own": round(own, 3) if own is not None else None,
                "rewritten": round(rew, 3) if rew is not None else None,
                "gap": round(rew - own, 3) if (own is not None and rew is not None) else None,
            }

    print(f"Loading embedding model ({EMBED_MODEL}, on CPU)...")
    embedder = SentenceTransformer(EMBED_MODEL, device="cpu")
    e_start = embedder.encode([p["start"]["answer"] for p in waiting], normalize_embeddings=True)
    e_end = embedder.encode([p["end"]["answer_own_words"] for p in waiting], normalize_embeddings=True)
    for p, a, b in zip(waiting, e_start, e_end):
        p["scores"]["distance"] = round(float(1.0 - np.dot(a, b)), 4)

    save_pairs(pairs)
    np.savez(
        EMBED_FILE,
        ids=np.array([p["id"] for p in waiting]),
        start=e_start,
        end=e_end,
        diff=e_end - e_start,
    )

    ranked = sorted(waiting, key=lambda p: (p["scores"]["gap"] or 0), reverse=True)
    print("\n  id        own   rewritten   gap    distance  question")
    print("  " + "-" * 86)
    for p in ranked:
        s = p["scores"]
        q = p["question"] if len(p["question"]) <= 42 else p["question"][:39] + "..."
        print(
            f"  {p['id']}  {fmt(s['own'], '.2f'):>4}  {fmt(s['rewritten'], '.2f'):>8}"
            f"  {fmt(s['gap'], '+.2f'):>6}  {s['distance']:8.3f}  {q}"
        )

    by_own = sorted(waiting, key=lambda p: (p["scores"]["own"] or 0), reverse=True)
    print("\n  Most uncertain while answering on its own (highest 'own'):")
    for p in by_own[:3]:
        print(f"    {fmt(p['scores']['own'], '.2f')}  {p['question']}")

    print(
        "\nHow to read it:\n"
        "  own       : surprise of its own answer. High = it was unsure while writing it.\n"
        "  rewritten : surprise of the researched content, restated in its own words.\n"
        "  gap       : rewritten minus own. Big positive = content it didn't expect.\n"
        "  distance  : meaning distance (weak; mostly measures topic)."
    )
    print(f"\nScores saved in {PAIRS_FILE.name}; vectors saved in {EMBED_FILE.name}.")


if __name__ == "__main__":
    main()
