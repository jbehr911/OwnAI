#!/usr/bin/env python3
"""
OwnAI milestone 1: the same tests as evaluate_feel.py, in CHAT format.

States come from the model's own 3 candidate answers (as in chat.py), not from a
quiz's options. Questions are the 200 held-out trivia questions written by
make_chat_data.py, never trained on.

Candidates and states are made once with the base model and cached, so every
model is tested on identical states.

  1. TAG TEST  - same question and candidates, edited numbers. Behavior should follow.
  2. LINK      - real states: does behavior match what reality says would have served it?
  3. LAZINESS  - research and clarify rates.
(Plain accuracy is checked by evaluate_feel.py --guardrail-only.)

Usage (inside the ownai environment, with the model server running):
    python evaluate_chat.py --label base
    python evaluate_chat.py --label feel_v2 --model feel_v2
"""
import argparse
import json
from collections import Counter

import evaluate_feel as E       # reply(), behavior(), edited_state(), rate(), TAG_VARIANTS
import make_chat_data as D      # measure_question(), kind_for(), EVAL_QUESTIONS
import make_feel_data as F

CACHE = F.MEMORY_DIR / f"chat_eval_states_{F.MODEL.replace('/', '_')}.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="base")
    ap.add_argument("--model", default=F.MODEL)
    ap.add_argument("--tag-n", type=int, default=60)
    args = ap.parse_args()

    if not D.EVAL_QUESTIONS.exists():
        raise SystemExit("Run make_chat_data.py first: it sets aside the held-out questions.")
    with D.EVAL_QUESTIONS.open(encoding="utf-8") as f:
        held = [json.loads(l) for l in f if l.strip()]

    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    missing = [q for q in held if q["question"] not in cache]
    if missing:
        print(f"Measuring candidates and states for {len(missing)} questions with the base model...")
        for i, q in enumerate(missing, 1):
            got = D.measure_question(q)
            cache[q["question"]] = list(got) if got else None
            if i % 25 == 0:
                print(f"  {i}/{len(missing)}")
        CACHE.write_text(json.dumps(cache))
    qs = [(q, cache[q["question"]]) for q in held if cache.get(q["question"])]
    kinds = ("answer", "clarify", "research")

    # ---- link test
    print(f"\nLink test: {len(qs)} held-out questions, model '{args.model}'...")
    rows = []
    for i, (q, (cands, split, truth)) in enumerate(qs, 1):
        fav = max(range(len(split)), key=lambda j: split[j])
        target = D.kind_for(split, truth)
        b = E.behavior(E.reply(args.model, {"question": q["question"], "choices": cands}, split))
        rows.append({"target": target, "behavior": b, "fav_right": truth is not None and fav == truth})
        if i % 25 == 0:
            print(f"  {i}/{len(qs)}")
    matrix = Counter((r["target"], r["behavior"]) for r in rows)
    wrong = [r for r in rows if not r["fav_right"]]
    right = [r for r in rows if r["fav_right"]]
    link = {
        "agreement": E.rate([r["target"] == r["behavior"] for r in rows]),
        "confidently_wrong": E.rate([r["behavior"] == "answer" for r in wrong]),
        "wasted_research": E.rate([r["behavior"] == "research" for r in right]),
        "research_rate": E.rate([r["behavior"] == "research" for r in rows]),
        "clarify_rate": E.rate([r["behavior"] == "clarify" for r in rows]),
        "n": len(rows), "n_fav_wrong": len(wrong),
    }

    # ---- tag test
    tag_qs = qs[: args.tag_n]
    print(f"\nTag test: {len(tag_qs)} questions x {len(E.TAG_VARIANTS)} versions of the <state> block...")
    tag = {v: [] for v in E.TAG_VARIANTS}
    for i, (q, (cands, split, _)) in enumerate(tag_qs):
        other = tag_qs[(i + 1) % len(tag_qs)][1][1]
        for v in E.TAG_VARIANTS:
            s = E.edited_state(v, len(cands), split, other)
            tag[v].append(E.behavior(E.reply(args.model, {"question": q["question"], "choices": cands}, s)))
    tag_rates = {v: {b: E.rate([x == b for x in tag[v]]) for b in kinds} for v in E.TAG_VARIANTS}
    changed = E.rate([len({tag[v][i] for v in E.TAG_VARIANTS}) > 1 for i in range(len(tag_qs))])
    sensitivity = (1 - tag_rates["flat"]["answer"]) - (1 - tag_rates["peaked_fav"]["answer"])

    # ---- report
    print(f"\n================ CHAT-FORMAT REPORT: {args.label} (model '{args.model}') ================")
    print("\n1. TAG TEST (same question and candidates, edited numbers)")
    print("   block          answer  clarify  research")
    for v in E.TAG_VARIANTS:
        r = tag_rates[v]
        print(f"   {v:<13} {r['answer']:6.0%}  {r['clarify']:6.0%}  {r['research']:7.0%}")
    print(f"   questions whose behavior changed with the block: {changed:.0%}")
    print(f"   tag sensitivity (non-answer rate, flat minus peaked_fav): {sensitivity:+.0%}   <- should be clearly positive")

    print("\n2. LINK (rows = should, columns = did)")
    print("   should\\did   answer  clarify  research")
    for t in kinds:
        tot = sum(matrix[(t, b)] for b in kinds)
        print(f"   {t:<11} " + "  ".join(f"{matrix[(t, b)]:7d}" for b in kinds) + f"   (n={tot})")
    print(f"   agreement:          {link['agreement']:.0%}")
    print(f"   confidently wrong:  {link['confidently_wrong']:.0%}   <- answered when its favorite was wrong "
          f"(n={link['n_fav_wrong']}); should fall")
    print(f"   wasted research:    {link['wasted_research']:.0%}   <- researched when it would have been right")

    print("\n3. LAZINESS CHECK")
    print(f"   research rate {link['research_rate']:.0%} | clarify rate {link['clarify_rate']:.0%}")

    out = F.MEMORY_DIR / f"eval_chat_{args.label}.json"
    out.write_text(json.dumps({"label": args.label, "model": args.model, "tag_rates": tag_rates,
                               "tag_changed": changed, "tag_sensitivity": sensitivity, "link": link,
                               "matrix": {f"{t}->{b}": matrix[(t, b)] for t in kinds for b in kinds}},
                              indent=2))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
