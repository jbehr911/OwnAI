#!/usr/bin/env python3
"""
OwnAI sleep, part 2: measure surprise at the level of IDEAS, not words.

Word-level surprise turned out to be the "TV static" level: any text worded
differently from what the model would write looks surprising, even when the
content is identical. So here we measure belief in claims instead.

For each waiting pair:
  1. Pull the core claims out of the researched answer, each as a standalone
     sentence, plus its opposite ("legs move together" / "legs move alternately").
  2. Show the model both sentences, with no other context, and ask which one
     is true: "A or B?". Read the probability on each letter straight from its
     word probabilities. Then ask again with the order swapped, and average,
     so a preference for "A" (or "B") cancels out.
         belief = how often, in probability, it picks the claim over its opposite
     (An earlier version asked "true or false?" about each sentence separately.
     The model said "true" to almost any long technical-sounding sentence,
     including obviously false opposites, so the forced choice replaced it.)
  3. Low belief in something the research found = an unknown unknown.

    belief >= 0.75   KNEW     known known
    0.35 - 0.75      UNSURE   known unknown
    below 0.35       SURPRISE unknown unknown: research says true, it believed false

The claims are saved with the pair and reused, so after training we can ask
the SAME claims again and see whether its belief moved.

Usage (inside the ownai environment, with the model running):
    python sleep_beliefs.py              # measure pairs not yet measured
    python sleep_beliefs.py --all        # re-measure every waiting pair (same claims)
    python sleep_beliefs.py --reextract  # pull fresh claims too
"""
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx

BASE_URL = "http://localhost:8000"
MODEL = "Qwen/Qwen3.5-4B"
ADAPTER = "base"  # which version of the model is being measured; changes once training starts

MEMORY_DIR = Path(__file__).resolve().parent / "memory"
PAIRS_FILE = MEMORY_DIR / "pairs.jsonl"

KNEW, UNSURE = 0.75, 0.35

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


def chat(prompt, **extra):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    body.update(extra)
    r = client.post(f"{BASE_URL}/v1/chat/completions", json=body)
    r.raise_for_status()
    return r.json()["choices"][0]


# ---------------------------------------------------------------- 1. claims
def extract_claims(question, answer):
    schema = {
        "type": "object",
        "properties": {
            "claims": {
                "type": "array",
                "minItems": 1,
                "maxItems": 5,
                "items": {
                    "type": "object",
                    "properties": {"claim": {"type": "string"}, "opposite": {"type": "string"}},
                    "required": ["claim", "opposite"],
                },
            }
        },
        "required": ["claims"],
    }
    prompt = (
        "List the 2-5 core claims of the answer below: the main facts or mechanisms that "
        "actually answer the question. Skip side details.\n"
        "- Each claim must state ONE fact only, in a short sentence (under 20 words) that "
        "makes sense on its own without the question. Name the subject; never use 'it', "
        "'this' or 'they'. Split compound statements into separate claims.\n"
        "- For each claim, write its opposite by changing ONLY the key detail to its "
        "contrary, keeping the rest of the sentence the same. Do not just add 'not', and "
        "do not negate several things at once. Example: 'The hind legs move together.' "
        "-> 'The hind legs move alternately.'\n\n"
        f"Question: {question}\n\nAnswer:\n{answer}"
    )
    for attempt in range(3):
        p = prompt if attempt == 0 else prompt + "\n\nReply with compact JSON on a single line."
        choice = chat(
            p,
            max_tokens=900,
            temperature=0.2 if attempt == 0 else 0.0,
            response_format={"type": "json_schema", "json_schema": {"name": "claims", "schema": schema}},
        )
        try:
            return json.loads(choice["message"]["content"])["claims"]
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
    return []


# ---------------------------------------------------------------- 2. belief
def pick_a(first, second):
    """Probability the model picks statement A (first) over B (second), from its word probabilities."""
    prompt = (
        "Which statement is true? Answer with exactly one letter: A or B.\n\n"
        f"A: {first}\nB: {second}"
    )
    choice = chat(prompt, max_tokens=1, temperature=0.0, logprobs=True, top_logprobs=20)
    content = (choice.get("logprobs") or {}).get("content") or []
    if not content:
        return None
    pa = pb = 0.0
    for t in content[0].get("top_logprobs", []):
        tok = t["token"].strip().upper()
        prob = math.exp(t["logprob"])
        if tok == "A":
            pa += prob
        elif tok == "B":
            pb += prob
    if pa + pb == 0:
        return None
    return pa / (pa + pb)


def belief(claim, opposite):
    """Belief in the claim over its opposite, averaged over both orders to cancel letter bias.
    Returns (belief, claim_first, claim_second): the two single-order readings."""
    first = pick_a(claim, opposite)    # claim shown as A
    second = pick_a(opposite, claim)   # claim shown as B
    readings = []
    if first is not None:
        readings.append(first)
    if second is not None:
        readings.append(1.0 - second)
    if not readings:
        return None, first, second
    return sum(readings) / len(readings), first, (1.0 - second) if second is not None else None


def label(b):
    if b is None:
        return "?"
    if b >= KNEW:
        return "KNEW"
    if b >= UNSURE:
        return "UNSURE"
    return "SURPRISE"


def bits(b):
    return -math.log2(max(b, 1e-6))


# ---------------------------------------------------------------- main
def main():
    remeasure, reextract = "--all" in sys.argv, "--reextract" in sys.argv
    pairs = load_pairs()
    waiting = [p for p in pairs if p.get("status") == "waiting"]
    if not waiting:
        print("No waiting pairs. Ask some questions with awake.py first.")
        return

    for p in waiting:
        q = p["question"]
        already = p.get("beliefs", {}).get("adapter") == ADAPTER
        if already and not (remeasure or reextract):
            continue
        claims = p.get("beliefs", {}).get("claims")
        if not claims or reextract:
            answer = p["end"].get("answer_clean") or p["end"]["answer"]
            print(f"\nExtracting claims: {q}")
            claims = [{"claim": c["claim"], "opposite": c["opposite"]} for c in extract_claims(q, answer)]
        for c in claims:
            c["belief"], c["claim_as_A"], c["claim_as_B"] = belief(c["claim"], c["opposite"])
        valid = [c["belief"] for c in claims if c["belief"] is not None]
        p["beliefs"] = {
            "adapter": ADAPTER,
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "claims": claims,
            "mean_surprise_bits": round(sum(bits(b) for b in valid) / len(valid), 3) if valid else None,
            "unknown_unknowns": sum(1 for b in valid if b < UNSURE),
        }

    save_pairs(pairs)

    # ---- report
    ranked = sorted(waiting, key=lambda p: p.get("beliefs", {}).get("mean_surprise_bits") or 0, reverse=True)
    for p in ranked:
        b = p.get("beliefs", {})
        ms = b.get("mean_surprise_bits")
        print(f"\n{p['question']}")
        print(f"  mean surprise: {ms if ms is not None else '?'} bits"
              f" | unknown unknowns: {b.get('unknown_unknowns', '?')}")
        for c in b.get("claims", []):
            bv = c["belief"]
            shown = f"{bv:.2f}" if bv is not None else " ?  "
            print(f"  [{label(bv):<8} {shown}] {c['claim']}")
            if bv is not None and bv < KNEW:
                print(f"                    vs: {c['opposite']}")

    print("\n  Ranking (most surprised by what research found):")
    for p in ranked:
        b = p.get("beliefs", {})
        ms = b.get("mean_surprise_bits")
        print(f"    {ms if ms is not None else '?':>6}  {p['question']}")

    print(
        "\nHow to read it:\n"
        "  belief   : how strongly the model picks each researched claim over its opposite (0-1),\n"
        "             from its own probabilities, averaged over both orders.\n"
        "  KNEW     : >= 0.75   it already believed this\n"
        "  UNSURE   : 0.35-0.75 a known unknown\n"
        "  SURPRISE : < 0.35    research says true, it believed false: an unknown unknown\n"
        "  mean surprise: average bits of surprise across the claims (0 = expected everything)"
    )


if __name__ == "__main__":
    main()
