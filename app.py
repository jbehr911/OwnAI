#!/usr/bin/env python3
"""
OwnAI web app: chat with the model, watch its state and its research, switch
models, and run the project from buttons.

Each turn (streamed to the page step by step):
  1. The latest message becomes a standalone question (base model).
  2. The base model lists its 3 most plausible answers, and its state is
     measured over them plus "none of these" (exactly as in training).
  3. The SELECTED model (base, feel_v2, feel_v3...) replies with the raw
     <state> block in its context.
  4. If the reply ends with <research> and research is switched on, it
     searches, reads sources and answers from them; the start/end pair is
     stored for sleep. If research is switched off, the model is told the tool
     is unavailable and answers anyway.

Start it with:  ownai app      then open http://localhost:7860
"""
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

import awake
import chat as C

HERE = Path(__file__).resolve().parent
LOGS = HERE / "logs"
ADAPTERS = HERE / "adapters"
OWNAI = Path.home() / "ownai.sh"
BASE = C.MODEL
TOOL_OFF = ("[Research is unavailable right now. Answer as best you can without looking anything up, "
            "and be honest about how sure you are.]")

app = FastAPI()
http = httpx.Client(timeout=300)


# ---------------------------------------------------------------- model calls
def complete(model, messages, max_tokens=800, temperature=0.6):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": False}}
    r = http.post(C.CHAT_URL, json=body)
    r.raise_for_status()
    return (r.json()["choices"][0]["message"].get("content") or "").strip()


def served_models():
    try:
        r = http.get(C.CHAT_URL.replace("/chat/completions", "/models"), timeout=3)
        return [m["id"] for m in r.json()["data"]]
    except Exception:
        return []


# ---------------------------------------------------------------- one turn, streamed
class Turn(BaseModel):
    message: str
    history: list = []
    model: str = BASE
    research: bool = True


def event(kind, **data):
    return json.dumps({"type": kind, **data}, ensure_ascii=False) + "\n"


def run_turn(t: Turn):
    try:
        history = [{"role": m["role"], "content": m["content"]} for m in t.history][-6:]
        question = C.standalone(t.message, history)
        yield event("question", text=question)

        cands = C.candidates(question)
        split = C.measure(question, cands) if len(cands) >= 2 else None
        if not split:
            cands, split = [], [1.0]
        yield event("state", candidates=[c.strip().rstrip(".") for c in cands] + [C.NONE_TEXT], split=split)

        block = C.state_block(cands, split)
        msgs = ([{"role": "system", "content": C.SYSTEM}] + history
                + [{"role": "user", "content": f"{t.message}\n\n{block}"}])
        text = complete(t.model, msgs)
        wants = C.wants_research(text)
        before = re.sub(re.escape(C.RESEARCH_MARKER) + r"\s*$", "", text).strip()
        behavior = "research" if wants else ("clarify" if before.rstrip("\"')*_ ").endswith("?") else "answer")
        yield event("reply", text=before, behavior=behavior)

        final, sources, researched = before, None, False
        if wants and not t.research:
            yield event("tool_off")
            after = complete(t.model, msgs + [{"role": "assistant", "content": text},
                                              {"role": "user", "content": TOOL_OFF}])
            yield event("answer", text=after)
            final = (before + "\n\n" if before else "") + after
        elif wants:
            yield event("research_start")
            queries = awake.make_queries(question)
            yield event("queries", queries=queries)
            seen, found = set(), []
            for qtext in queries:
                try:
                    results = awake.search(qtext)[:10]
                except Exception as e:
                    yield event("error", text=f"Search failed (is SearXNG running?): {e}")
                    results = []
                for r in results:
                    url = r.get("url")
                    if not url or url in seen or len(found) >= awake.MAX_PAGES:
                        continue
                    seen.add(url)
                    page = awake.fetch(url)
                    if page and len(page) > 300:
                        found.append({"title": r.get("title", ""), "url": url, "text": page})
                        yield event("source", n=len(found), title=r.get("title", ""), url=url)
            if not found:
                after = "I tried to look this up but couldn't find usable sources just now."
            else:
                yield event("reading")
                after = awake.researched_answer(question, found)
                if len(found) >= awake.MIN_SOURCES:
                    fav = cands[max(range(len(cands)), key=lambda i: split[i])] if cands else before
                    awake.store_pair({
                        "id": awake.uuid.uuid4().hex[:8],
                        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "question": question,
                        "start": {"reasoning": "", "answer": fav},
                        "end": {"answer": after, "answer_clean": awake.strip_citations(after)},
                        "sources": [{"title": s["title"], "url": s["url"]} for s in found],
                        "status": "waiting", "origin": "app",
                    })
            sources, researched = [s["url"] for s in found], True
            yield event("answer", text=after)
            final = (before + "\n\n" if before else "") + after

        C.log_turn({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": t.model,
                    "message": t.message, "question": question, "candidates": cands,
                    "split": [round(s, 4) for s in split], "reply": final, "behavior": behavior,
                    "researched": researched, "research_enabled": t.research, "sources": sources})
        yield event("done", content=final)
    except httpx.HTTPError as e:
        yield event("error", text=f"The model server didn't answer ({e}). Is it running? Check the control panel.")
    except Exception as e:
        yield event("error", text=f"Something went wrong: {e}")


@app.post("/api/turn")
def turn(t: Turn):
    return StreamingResponse(run_turn(t), media_type="application/x-ndjson")


# ---------------------------------------------------------------- control panel
def ownai(*args, wait=False):
    cmd = ["bash", str(OWNAI), *args]
    if wait:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout
    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    return ""


def job_state():
    pid_f, name_f = LOGS / "job.pid", LOGS / "job.name"
    if not name_f.exists():
        return None
    name = name_f.read_text().strip()
    running = False
    if pid_f.exists():
        running = Path(f"/proc/{pid_f.read_text().strip()}").exists()
    log = LOGS / f"{name}.log"
    last = ""
    if log.exists():
        lines = [l for l in log.read_text(errors="replace").splitlines() if l.strip()]
        last = lines[-1] if lines else ""
    return {"name": name, "running": running, "last": last[-200:]}


def gpu():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        u, used, total = [x.strip() for x in out.strip().split(",")]
        return {"util": int(u), "used": int(used), "total": int(total)}
    except Exception:
        return None


@app.get("/api/status")
def status():
    models = served_models()
    return {
        "server": bool(models), "models": models, "base": BASE,
        "starting": (LOGS / "server.pid").exists() and not models,
        "adapters": sorted(p.name for p in ADAPTERS.iterdir() if (p / "adapter_config.json").exists())
        if ADAPTERS.exists() else [],
        "job": job_state(), "gpu": gpu(),
    }


@app.post("/api/server/{action}")
def server(action: str):
    if action not in ("start", "stop", "restart"):
        raise HTTPException(400, "unknown action")
    ownai(action)
    return {"ok": True}


class Test(BaseModel):
    model: str


@app.post("/api/test")
def test(t: Test):
    need_idle()
    if t.model not in served_models():
        raise HTTPException(400, "That model isn't being served.")
    label = "base" if t.model == BASE else t.model
    ownai("run", f"python evaluate_chat.py --label {label} --model {t.model} && "
                 f"python evaluate_feel.py --label {label} --model {t.model}")
    return {"ok": True}


def job_running():
    j = job_state()
    return bool(j and j["running"])


def need_idle():
    if job_running():
        raise HTTPException(409, "A job is already running. Wait for it or cancel it first.")


NAME_RE = r"[A-Za-z0-9_.-]{1,40}"


class ChatData(BaseModel):
    n: int = 400


@app.post("/api/chatdata")
def chatdata(d: ChatData):
    need_idle()
    if not served_models():
        raise HTTPException(400, "Start the model server first.")
    ownai("chatdata", str(max(20, min(d.n, 2800))))
    return {"ok": True}


class Train(BaseModel):
    name: str
    lr: float = 5e-5
    epochs: float = 2
    data: list = ["feel", "chat"]


def check_train(t: Train):
    if not re.fullmatch(NAME_RE, t.name):
        raise HTTPException(400, "Adapter names can use letters, numbers, _ . - only.")
    if not 1e-6 <= t.lr <= 1e-3 or not 0.5 <= t.epochs <= 10:
        raise HTTPException(400, "Learning rate must be 1e-6 to 1e-3, epochs 0.5 to 10.")
    data = [d for d in t.data if d in ("feel", "chat")]
    if not data:
        raise HTTPException(400, "Pick at least one dataset.")
    return data


@app.post("/api/train")
def train(t: Train):
    need_idle()
    data = check_train(t)
    ownai("train", t.name, "--lr", f"{t.lr:g}", "--epochs", f"{t.epochs:g}", "--data", *data)
    return {"ok": True}


class Pipeline(Train):
    n: int = 1200


@app.post("/api/pipeline")
def pipeline(p: Pipeline):
    need_idle()
    data = check_train(p)
    ownai("pipeline", str(max(20, min(p.n, 2800))), p.name, f"{p.lr:g}", *data)
    return {"ok": True}


def count_kinds(path):
    kinds = {"answer": 0, "clarify": 0, "research": 0}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                k = json.loads(line).get("meta", {}).get("kind")
                if k in kinds:
                    kinds[k] += 1
    return kinds


@app.get("/api/data")
def data_counts():
    mem = HERE / "memory"
    return {name: count_kinds(mem / f"{name}_train.jsonl") for name in ("feel", "chat")}


@app.get("/api/results")
def results():
    mem = HERE / "memory"
    adapters = {p.name for p in ADAPTERS.iterdir()} if ADAPTERS.exists() else set()
    out = {}
    for prefix, fmt in (("eval_chat_", "chat"), ("eval_feel_", "quiz")):
        for p in mem.glob(f"{prefix}*.json"):
            label = p.stem[len(prefix):]
            if label != "base" and label not in adapters:
                continue
            try:
                r = json.loads(p.read_text())
            except Exception:
                continue
            row = out.setdefault(label, {"label": label, "updated": p.stat().st_mtime})
            row["updated"] = max(row["updated"], p.stat().st_mtime)
            row[fmt] = {"tag_sensitivity": r.get("tag_sensitivity"), "tag_changed": r.get("tag_changed"),
                        "confidently_wrong": r["link"].get("confidently_wrong"),
                        "wasted_research": r["link"].get("wasted_research"),
                        "research_rate": r["link"].get("research_rate"),
                        "clarify_rate": r["link"].get("clarify_rate"),
                        "agreement": r["link"].get("agreement"),
                        "accuracy": r.get("accuracy"),
                        "peaked_fav_answer": r.get("tag_rates", {}).get("peaked_fav", {}).get("answer")}
    order = sorted(out.values(), key=lambda r: (r["label"] != "base", r["updated"]))
    return order


@app.post("/api/job/cancel")
def cancel():
    return {"output": ownai("cancel", wait=True)}


@app.get("/api/logs")
def logs():
    if not LOGS.exists():
        return []
    return [p.stem for p in sorted(LOGS.glob("*.log"), key=lambda p: p.stat().st_mtime, reverse=True)]


@app.get("/api/log/{name}")
def log(name: str, lines: int = 120):
    if not re.fullmatch(r"[\w.-]+", name):
        raise HTTPException(400, "bad name")
    p = LOGS / f"{name}.log"
    if not p.exists():
        raise HTTPException(404, "no such log")
    return {"text": "\n".join(p.read_text(errors="replace").splitlines()[-lines:])}


@app.get("/")
def index():
    return FileResponse(HERE / "web" / "index.html")


if __name__ == "__main__":
    print("OwnAI app: open http://localhost:7860")
    uvicorn.run(app, host="127.0.0.1", port=7860, log_level="warning")
