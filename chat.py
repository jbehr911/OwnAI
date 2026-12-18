#!/usr/bin/env python3
"""
OwnAI chat, version 3: the raw state, and nothing else.

Each turn:
  1. MEASURE its state. It lists its 3 most plausible distinct answers; then we
     read, from its own word probabilities, how much probability it puts on
     each, plus "none of these" (candidates rotated through every position and
     averaged, so no letter is favored).
  2. Put the raw numbers in its context as a <state> block, in the same format
     as the training data. No framing words, no explanation of what they mean,
     no confidence number, no verdict. What the numbers mean is learned.
  3. It REPLIES. If its reply ends with <research>, it looks the question up and
     answers from the sources. That's the only mechanic it's told about.
  4. Everything is LOGGED (state -> reply -> researched or not). Research turns
     also store a start/end pair for sleep.

Before training, expect it to mostly ignore the <state> block: nothing has told
it what the block is. After training, its behavior should follow it.

Usage (inside the ownai environment, with the model and SearXNG running):
    python chat.py
"""
import json
import math
import re
from datetime import datetime, timezone
from string import ascii_uppercase

import awake  # reuses research, researched_answer, strip_citations, store_pair

MODEL = awake.MODEL
CHAT_URL = awake.MODEL_URL
LOG_FILE = awake.MEMORY_DIR / "chat_log.jsonl"
RESEARCH_MARKER = "<research>"
NONE_TEXT = "none of these"
# Identical to the training data's system prompt: only the research mechanic.
SYSTEM = "If you want to look something up before answering, end your reply with " + RESEARCH_MARKER + "."

client = awake.client


def call(messages, max_tokens=700, temperature=0.6, schema=None, logprobs=False):
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if schema:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}}
    if logprobs:
        body["logprobs"] = True
        body["top_logprobs"] = 20
    r = client.post(CHAT_URL, json=body)
    r.raise_for_status()
    return r.json()["choices"][0]


def call_json(prompt, schema, max_tokens=400, temperature=0.2):
    for attempt in range(3):
        p = prompt if attempt == 0 else prompt + "\n\nReply with compact JSON on a single line."
        out = call([{"role": "user", "content": p}], max_tokens=max_tokens,
                   temperature=temperature if attempt == 0 else 0.0, schema=schema)
        try:
            return json.loads(out["message"]["content"])
        except (json.JSONDecodeError, TypeError):
            continue
    return None


def transcript(history, n=6):
    return "\n".join(f"{m['role']}: {m['content']}" for m in history[-n:])


# ---------------------------------------------------------------- 1. measure the state
def standalone(question, history):
    """The latest message as a self-contained question (follow-ups like 'yes, look into it')."""
    if not history:
        return question
    schema = {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]}
    out = call_json(
        f"Conversation so far:\n{transcript(history)}\n\nLatest message: {question}\n\n"
        "Rewrite the latest message as one self-contained question that makes sense without the conversation.",
        schema, max_tokens=150)
    return (out or {}).get("question") or question


def candidates(question):
    schema = {
        "type": "object",
        "properties": {"answers": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 3}},
        "required": ["answers"],
    }
    out = call_json(
        "List the 3 most plausible DISTINCT answers to this question: different core answers or "
        "explanations, not rewordings of one idea. One short sentence each.\n\n"
        f"Question: {question}", schema, temperature=0.7)
    return (out or {}).get("answers") or []


def letter_probs(question, options):
    prompt = (f"Question: {question}\n\n"
              + "\n".join(f"{ascii_uppercase[i]}: {o}" for i, o in enumerate(options))
              + "\n\nWhich answer is correct? Answer with exactly one letter.")
    out = call([{"role": "user", "content": prompt}], max_tokens=1, temperature=0.0, logprobs=True)
    content = (out.get("logprobs") or {}).get("content") or []
    probs = [0.0] * len(options)
    for t in (content[0].get("top_logprobs", []) if content else []):
        tok = t["token"].strip().upper()
        if len(tok) == 1 and tok in ascii_uppercase[: len(options)]:
            probs[ascii_uppercase.index(tok)] += math.exp(t["logprob"])
    total = sum(probs)
    return [p / total for p in probs] if total else None


def measure(question, cands):
    """Probability on each candidate plus 'none of these' (always last), averaged over every rotation
    of the candidates."""
    k = len(cands)
    totals, runs = [0.0] * (k + 1), 0
    for shift in range(k):
        order = [(i + shift) % k for i in range(k)]
        probs = letter_probs(question, [cands[i] for i in order] + [NONE_TEXT])
        if not probs:
            continue
        for pos, idx in enumerate(order):
            totals[idx] += probs[pos]
        totals[k] += probs[k]
        runs += 1
    return [t / runs for t in totals] if runs else None


def state_block(cands, split):
    """Same format as the training data: each candidate in order, 'none of these' last, plain numbers."""
    names = [c.strip().rstrip(".") for c in cands] + [NONE_TEXT]
    return "<state>\n" + "\n".join(f"{n}: {p:.2f}" for n, p in zip(names, split)) + "\n</state>"


# ---------------------------------------------------------------- 2-3. reply, research if it asks
def reply(history, msg, block):
    msgs = [{"role": "system", "content": SYSTEM}] + history[-6:] + [{"role": "user", "content": f"{msg}\n\n{block}"}]
    return (call(msgs, max_tokens=800)["message"].get("content") or "").strip()


def wants_research(text):
    return text.rstrip().endswith(RESEARCH_MARKER)


def do_research(question, start_answer):
    print("  (researching...)")
    _, sources = awake.research(question)
    if not sources:
        return "I tried to look this up but couldn't find usable sources just now.", None
    final = awake.researched_answer(question, sources)
    text = final + "\n" + "\n".join(f"  [{i + 1}] {s['url']}" for i, s in enumerate(sources))
    if len(sources) >= awake.MIN_SOURCES:
        awake.store_pair({
            "id": awake.uuid.uuid4().hex[:8],
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "question": question,
            "start": {"reasoning": "", "answer": start_answer},
            "end": {"answer": final, "answer_clean": awake.strip_citations(final)},
            "sources": [{"title": s["title"], "url": s["url"]} for s in sources],
            "status": "waiting",
            "origin": "chat",
        })
    return text, [s["url"] for s in sources]


def log_turn(record):
    awake.MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- the conversation
def main():
    print("OwnAI chat v3 (raw state). Type a message (or 'quit').")
    history = []
    while True:
        try:
            msg = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if msg.lower() in {"quit", "exit", "q"}:
            break
        if not msg:
            continue

        question = standalone(msg, history)
        cands = candidates(question)
        split = measure(question, cands) if len(cands) >= 2 else None
        if not split:
            cands, split = [], [1.0]
        block = state_block(cands, split)
        print("  " + block.replace("\n", "\n  "))

        text = reply(history, msg, block)
        researched, urls = False, None
        if wants_research(text):
            before = re.sub(re.escape(RESEARCH_MARKER) + r"\s*$", "", text).strip()
            if before:
                print(f"\nAI: {before}")
            start = cands[max(range(len(cands)), key=lambda i: split[i])] if cands else before
            found, urls = do_research(question, start)
            text, researched = (before + "\n\n" if before else "") + found, True
            print(f"\nAI: {found}")
        else:
            print(f"\nAI: {text}")

        history += [{"role": "user", "content": msg}, {"role": "assistant", "content": text}]
        log_turn({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "message": msg,
                  "question": question, "candidates": cands, "split": [round(s, 4) for s in split],
                  "reply": text, "researched": researched, "sources": urls})


if __name__ == "__main__":
    main()
