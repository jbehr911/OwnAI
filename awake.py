#!/usr/bin/env python3
"""
OwnAI awake loop (v3).

    guess (with its reasoning) -> research -> researched answer -> store the pair

No judging, no lesson writing. Each question leaves behind a pair:
    where it started  - its own reasoning and answer, before any research
    where it ended up - the answer it wrote after reading sources

The pairs wait in memory/pairs.jsonl. Sleep (sleep_score.py, and later
training) measures the distance between the two and learns from the biggest
gaps. Once a pair has been learned, it is deleted.

Usage (inside the ownai environment, with the model and SearXNG running):
    python awake.py "Why does a moving bicycle stay upright?"
    python awake.py            # interactive
"""
import json
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx
import trafilatura

# ---------------------------------------------------------------- settings
MODEL_URL = "http://localhost:8000/v1/chat/completions"
MODEL = "Qwen/Qwen3.5-4B"
SEARX_URL = "http://localhost:8888/search"

MEMORY_DIR = Path(__file__).resolve().parent / "memory"
PAIRS_FILE = MEMORY_DIR / "pairs.jsonl"

MIN_SOURCES = 2   # light filter: don't keep a pair built on fewer sources than this
MAX_PAGES = 4     # pages read per question
PAGE_CHARS = 6000 # characters kept per page (~1,500 tokens)
ANSWER_RULES = "Give your answer in plain prose, under 250 words. Answer only what was asked."

client = httpx.Client(timeout=300)


# ---------------------------------------------------------------- model calls
def chat(prompt, thinking=False, max_tokens=1024, temperature=0.7, schema=None):
    """Call the local model. Returns (content, reasoning)."""
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    if schema:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "output", "schema": schema},
        }
    r = client.post(MODEL_URL, json=body)
    r.raise_for_status()
    m = r.json()["choices"][0]["message"]
    return (m.get("content") or "").strip(), (m.get("reasoning") or "").strip()


def answer(prompt, temperature=0.6):
    """Think, then answer. If thinking uses up the budget, answer without it."""
    content, reasoning = chat(prompt, thinking=True, max_tokens=6000, temperature=temperature)
    if not content:
        content, _ = chat(prompt, thinking=False, max_tokens=800, temperature=temperature)
    return content, reasoning


# ---------------------------------------------------------------- 1. where it starts
def guess(question):
    prompt = (
        "Answer this question from your own knowledge only. Think it through, then give "
        f"your best answer. {ANSWER_RULES}\n\nQuestion: {question}"
    )
    return answer(prompt, temperature=0.7)


# ---------------------------------------------------------------- 2. research
def make_queries(question):
    schema = {
        "type": "object",
        "properties": {
            "queries": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 2}
        },
        "required": ["queries"],
    }
    prompt = (
        "Write 2 short, different web search queries (3-8 words each) likely to find "
        f"reliable sources that answer this question.\n\nQuestion: {question}"
    )
    for attempt in range(3):
        content, _ = chat(prompt, max_tokens=200, temperature=0.2 if attempt == 0 else 0.0, schema=schema)
        try:
            return json.loads(content)["queries"]
        except (json.JSONDecodeError, KeyError):
            prompt += "\n\nReply with compact JSON on a single line."
    return [question]


def search(query):
    r = client.get(SEARX_URL, params={"q": query, "format": "json"})
    r.raise_for_status()
    return r.json().get("results", [])


def fetch(url):
    try:
        r = client.get(
            url,
            timeout=20,
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (personal research assistant)"},
        )
        if r.status_code != 200:
            return None
        text = trafilatura.extract(r.text, include_comments=False, include_tables=False)
        return text[:PAGE_CHARS] if text else None
    except Exception:
        return None


def research(question):
    queries = make_queries(question)
    seen, sources = set(), []
    for q in queries:
        for result in search(q)[:10]:
            url = result.get("url")
            if not url or url in seen:
                continue
            seen.add(url)
            text = fetch(url)
            if text and len(text) > 300:
                sources.append({"title": result.get("title", ""), "url": url, "text": text})
            if len(sources) >= MAX_PAGES:
                return queries, sources
    return queries, sources


# ---------------------------------------------------------------- 3. where it ends up
def researched_answer(question, sources):
    blocks = "\n\n".join(
        f"[{i + 1}] {s['title']}\nURL: {s['url']}\n{s['text']}" for i, s in enumerate(sources)
    )
    prompt = (
        "Answer the question using the sources below. Sources can be wrong or low quality "
        "(some may be AI-written filler), so prefer explanations that are specific and that "
        "agree across sources. Cite sources like [1]. If the sources disagree or do not "
        f"settle the question, say so plainly. {ANSWER_RULES}\n\n"
        f"Question: {question}\n\nSources:\n{blocks}"
    )
    content, _ = answer(prompt, temperature=0.6)
    return content


def strip_citations(text):
    """Remove [1], [1][2], [1, 3] markers and any trailing reference list, so the
    researched answer reads like something the model could say on its own."""
    text = re.split(r"\n\s*(?:References|Sources)\s*:?\s*\n", text, flags=re.IGNORECASE)[0]
    cite = r"\[\s*\d+(?:\s*[,–-]\s*\d+)*\s*\]"
    text = re.sub(rf"\s*{cite}(?:\s*,?\s*{cite})*", "", text)  # [1], [1][2], [1], [3], [1, 3]
    text = re.sub(r"[ \t]+([.,;:])", r"\1", text)
    text = re.sub(r",\s*([.;:])", r"\1", text)
    return text.strip()


def store_pair(record):
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    with PAIRS_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- the loop
def run(question):
    print("\n1) Where it starts: answering from its own model (thinking)...")
    g_answer, g_reasoning = guess(question)
    print(f"\n=== ITS OWN ANSWER ===\n{g_answer}")

    print("\n2) Researching...")
    queries, sources = research(question)
    print(f"   Queries: {' | '.join(queries)}")
    for i, s in enumerate(sources):
        print(f"   [{i + 1}] {s['title']} - {s['url']}")
    if len(sources) < MIN_SOURCES:
        print(f"   Only {len(sources)} usable source(s); need {MIN_SOURCES}. Nothing stored.")
        return

    print("\n3) Where it ends up: answering from the sources (thinking)...")
    final = researched_answer(question, sources)
    print(f"\n=== RESEARCHED ANSWER ===\n{final}")

    pair_id = uuid.uuid4().hex[:8]
    store_pair(
        {
            "id": pair_id,
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "question": question,
            "start": {"reasoning": g_reasoning, "answer": g_answer},
            "end": {"answer": final, "answer_clean": strip_citations(final)},
            "sources": [{"title": s["title"], "url": s["url"]} for s in sources],
            "status": "waiting",  # waiting -> learned (then deleted)
        }
    )
    print(f"\n   -> Pair {pair_id} stored. Run sleep_score.py to measure the gap.")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run(" ".join(sys.argv[1:]))
    else:
        print("OwnAI awake loop. Type a question (or 'quit').")
        while True:
            try:
                q = input("\nAsk: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q.lower() in {"quit", "exit", "q"}:
                break
            if q:
                run(q)
