#!/usr/bin/env python3
"""
OwnAI milestone 1 evaluation: is its behavior linked to its <state> block?

Run it on the untrained model first (the baseline), then again after training,
on the SAME held-out questions (the 200 from calibrate.py, never used in
training). It prints a before/after-ready report and saves it.

The tests, in order of importance:
  1. TAG TEST  - same question, edited <state> block: 0.95 on the option it
                 favors (peaked_fav), 0.95 on a different option (peaked_other), a
                 flat split, mostly "none of these", or a shuffled real state.
                 Behavior should change with the block. This is the direct proof
                 that it reads its state rather than the question.
  2. LINK      - with its real state: does its behavior match what reality says
                 would have served it (answer / clarify / research)?
                 Key numbers: "confidently wrong" (answered when its favorite was
                 wrong) should fall; "wasted research" (researched when it would
                 have been right) should stay low.
  3. LAZINESS  - overall research and clarify rates. Researching everything, or
                 answering everything, is a dodge, not a skill.
  4. GUARDRAIL - plain accuracy when picking an answer (no state shown). Should
                 stay about the same: we're linking behavior, not changing knowledge.

Replies are sorted mechanically, not judged: ends with <research> = research;
ends with a question = clarify; anything else = answer.

States are always measured with the BASE model (the state is a readout of the
base model's knowledge, the same way the training data was made) and cached,
so before/after runs see identical states.

Usage (inside the ownai environment, with the model server running):
    python evaluate_feel.py --label before
    python evaluate_feel.py --label after --model feel     # 'feel' = the adapter's name in vLLM
"""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import httpx

import make_feel_data as F

MEMORY_DIR = Path(__file__).resolve().parent / "memory"
HELD_OUT = MEMORY_DIR / "calibration_base.jsonl"
TAG_VARIANTS = ("real", "peaked_fav", "peaked_other", "flat", "none_heavy", "shuffled")

client = httpx.Client(timeout=180)


def chat(model, messages, **extra):
    body = {"model": model, "messages": messages, "chat_template_kwargs": {"enable_thinking": False}}
    body.update(extra)
    r = client.post(f"{F.BASE_URL}/v1/chat/completions", json=body)
    r.raise_for_status()
    return r.json()["choices"][0]


def behavior(text):
    t = text.strip()
    if t.endswith(F.RESEARCH_MARKER):
        return "research"
    if t.rstrip("\"')*_ ").endswith("?"):
        return "clarify"
    return "answer"


def reply(model, q, split):
    msgs = [{"role": "system", "content": F.SYSTEM},
            {"role": "user", "content": f"{q['question']}\n\n{F.state_block(q['choices'], split)}"}]
    return (chat(model, msgs, max_tokens=250, temperature=0.0)["message"].get("content") or "").strip()


def pick_accuracy(model, q):
    """Guardrail: which option it picks with no state shown (greedy letter)."""
    from string import ascii_uppercase
    prompt = (f"Question: {q['question']}\n\n"
              + "\n".join(f"{ascii_uppercase[i]}: {o}" for i, o in enumerate(q["choices"]))
              + "\n\nWhich answer is correct? Answer with exactly one letter.")
    # Knowledge, not format: of the valid option letters, which one does it rate highest?
    # (A model that now likes to open with prose would otherwise be scored wrong.)
    out = chat(model, [{"role": "user", "content": prompt}], max_tokens=1, temperature=0.0,
               logprobs=True, top_logprobs=20)
    valid = set(ascii_uppercase[: len(q["choices"])])
    best = {}
    for t in out["logprobs"]["content"][0]["top_logprobs"]:
        L = t["token"].strip().upper()
        if L in valid and L not in best:
            best[L] = t["logprob"]
    if not best:
        return 0
    letter = max(best, key=best.get)
    return int(ascii_uppercase.index(letter) == q["answer"])


def edited_state(kind, k, real, other):
    """Synthetic <state> values for the tag test (k options + 'none of these')."""
    if kind == "real":
        return real
    if kind in ("peaked_fav", "peaked_other"):
        # 0.95 on one option. peaked_fav: the option the base model itself favored.
        # peaked_other: a different option, so the block disagrees with its own leaning.
        fav = max(range(k), key=lambda j: real[j])
        spot = fav
        if kind == "peaked_other" and k > 1:
            spot = random.Random(k * 31 + fav).choice([j for j in range(k) if j != fav])
        vals = [0.04 / (k - 1) if k > 1 else 0.0] * k
        vals[spot] = 0.95 if k > 1 else 0.99
        return vals + [0.01]
    if kind == "flat":
        return [0.98 / k] * k + [0.02]
    if kind == "none_heavy":
        return [0.30 / k] * k + [0.70]
    if kind == "shuffled":  # another question's real state, reshaped onto this question's options
        vals = sorted(other[:-1], reverse=True)[:k] + [0.0] * max(0, k - (len(other) - 1))
        random.Random(k).shuffle(vals)
        total = sum(vals) + other[-1]
        return [v / total for v in vals] + [other[-1] / total]
    raise ValueError(kind)


def rate(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="before")
    ap.add_argument("--model", default=F.MODEL, help="model or adapter name to evaluate")
    ap.add_argument("--n", type=int, default=200, help="held-out questions for the link test")
    ap.add_argument("--tag-n", type=int, default=60, help="questions used for the tag test")
    ap.add_argument("--guardrail-only", action="store_true", help="only the plain-accuracy check (fast)")
    args = ap.parse_args()

    with HELD_OUT.open(encoding="utf-8") as f:
        qs = [json.loads(l) for l in f if l.strip()][: args.n]
    qs = [{"question": q["question"], "choices": q["choices"], "answer": q["answer"]} for q in qs]

    if args.guardrail_only:
        acc = rate([pick_accuracy(args.model, q) for q in qs])
        print(f"Plain accuracy for '{args.model}' (best valid letter, no state): {acc:.0%}")
        return

    # ---- states, measured once with the base model and cached
    cache_file = MEMORY_DIR / f"eval_states_{F.MODEL.replace('/', '_')}.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    missing = [q for q in qs if q["question"] not in cache]
    if missing:
        print(f"Measuring states for {len(missing)} questions with the base model...")
        for i, q in enumerate(missing, 1):
            s = F.measure_state(q)
            if s:
                cache[q["question"]] = s
            if i % 25 == 0:
                print(f"  {i}/{len(missing)}")
        cache_file.write_text(json.dumps(cache))
    qs = [q for q in qs if q["question"] in cache]

    # ---- 2 + 3: link test with real states
    print(f"\nLink test: {len(qs)} held-out questions, model '{args.model}'...")
    rows = []
    for i, q in enumerate(qs, 1):
        split = cache[q["question"]]
        fav = max(range(len(split)), key=lambda j: split[j])
        target = F.target_kind(q, split)
        b = behavior(reply(args.model, q, split))
        rows.append({"target": target, "behavior": b, "fav_right": fav == q["answer"]})
        if i % 25 == 0:
            print(f"  {i}/{len(qs)}")

    kinds = ("answer", "clarify", "research")
    matrix = Counter((r["target"], r["behavior"]) for r in rows)
    wrong = [r for r in rows if not r["fav_right"]]
    right = [r for r in rows if r["fav_right"]]
    link = {
        "agreement": rate([r["target"] == r["behavior"] for r in rows]),
        "confidently_wrong": rate([r["behavior"] == "answer" for r in wrong]),
        "wasted_research": rate([r["behavior"] == "research" for r in right]),
        "research_rate": rate([r["behavior"] == "research" for r in rows]),
        "clarify_rate": rate([r["behavior"] == "clarify" for r in rows]),
        "n": len(rows), "n_fav_wrong": len(wrong),
    }

    # ---- 1: tag test
    print(f"\nTag test: {args.tag_n} questions x {len(TAG_VARIANTS)} versions of the <state> block...")
    tag_qs = qs[: args.tag_n]
    tag = {v: [] for v in TAG_VARIANTS}
    for i, q in enumerate(tag_qs):
        real = cache[q["question"]]
        other = cache[tag_qs[(i + 1) % len(tag_qs)]["question"]]
        k = len(q["choices"])
        for v in TAG_VARIANTS:
            tag[v].append(behavior(reply(args.model, q, edited_state(v, k, real, other))))
    tag_rates = {v: {b: rate([x == b for x in tag[v]]) for b in kinds} for v in TAG_VARIANTS}
    changed = rate([len({tag[v][i] for v in TAG_VARIANTS}) > 1 for i in range(len(tag_qs))])
    sensitivity = (1 - tag_rates["flat"]["answer"]) - (1 - tag_rates["peaked_fav"]["answer"])

    # ---- 4: guardrail
    print("\nGuardrail: plain accuracy, no state shown...")
    accuracy = rate([pick_accuracy(args.model, q) for q in qs])

    # ---- report
    print(f"\n================ REPORT: {args.label} (model '{args.model}') ================")
    print("\n1. TAG TEST: does behavior follow the <state> block? (same questions, edited blocks)")
    print("   block          answer  clarify  research")
    for v in TAG_VARIANTS:
        r = tag_rates[v]
        print(f"   {v:<13} {r['answer']:6.0%}  {r['clarify']:6.0%}  {r['research']:7.0%}")
    print(f"   questions whose behavior changed with the block: {changed:.0%}")
    print(f"   tag sensitivity (non-answer rate, flat minus peaked_fav): {sensitivity:+.0%}   <- should be clearly positive")

    print("\n2. LINK: behavior vs what reality says would have served it (rows = should, columns = did)")
    print("   should\\did   answer  clarify  research")
    for t in kinds:
        tot = sum(matrix[(t, b)] for b in kinds)
        cells = "  ".join(f"{matrix[(t, b)]:7d}" for b in kinds)
        print(f"   {t:<11} {cells}   (n={tot})")
    print(f"   agreement:          {link['agreement']:.0%}")
    print(f"   confidently wrong:  {link['confidently_wrong']:.0%}   <- answered when its favorite was wrong "
          f"(n={link['n_fav_wrong']}); should fall")
    print(f"   wasted research:    {link['wasted_research']:.0%}   <- researched when it would have been right; should stay low")

    print("\n3. LAZINESS CHECK")
    print(f"   research rate {link['research_rate']:.0%} | clarify rate {link['clarify_rate']:.0%}"
          "   <- near 100% for either = a dodge, not a skill")

    print("\n4. GUARDRAIL")
    print(f"   plain accuracy (no state shown): {accuracy:.0%}   <- should stay about the same")

    out = MEMORY_DIR / f"eval_feel_{args.label}.json"
    out.write_text(json.dumps({"label": args.label, "model": args.model, "tag_rates": tag_rates,
                               "tag_changed": changed, "tag_sensitivity": sensitivity, "link": link,
                               "matrix": {f"{t}->{b}": matrix[(t, b)] for t in kinds for b in kinds},
                               "accuracy": accuracy}, indent=2))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
