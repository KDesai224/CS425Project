"""Web app: a chat that reads a contract and answers questions about it in plain English.

    uvicorn app:app --host 0.0.0.0 --port 8000     (docker compose up does this)

The models load in a background thread, so the page opens at once and shows when
they are ready. Contracts can be uploaded meanwhile; reading them needs no GPU.

JSON API (the page uses it; another frontend can too):
    GET    /api/health                       {"ready", "status", "error", "gemma", "calibrated"}
    POST   /api/documents                    multipart "file" -> {"doc_id", "name", "pages", "topics_found"}
    POST   /api/documents/{doc_id}/ask       {"question": "..."}, or {"category": "<CUAD category>"} with an
                                             optional "question" (a suggestion's wording) -> reply
    POST   /api/documents/{doc_id}/simplify  {"evidence": "<id of a quoted clause>"} -> Run 6's plain-English version
    DELETE /api/documents/{doc_id}
    GET    /api/topics                       the 10 categories and their display names

Replies carry only what the chat shows. Add ?debug=1 to a POST for everything the pipeline
knows (scores, checks, retrieval, routing, timings), as the evaluation scripts do.
"""
import os
import threading
import time
import traceback
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from jargonaut.config import CATEGORIES, TOPIC_LABELS
from jargonaut.ingest import IngestError
from jargonaut.pipeline import Conversation, Jargonaut, open_contract

STATIC = Path(__file__).resolve().parent / "static"
# Contracts are kept in memory until they have been idle this long. The cap only guards
# memory: the least recently used contract goes first, so a user's open contract is not
# pushed out by other people's uploads (before 2026-11-09 the last 20 uploads were kept).
IDLE_SECONDS = 60 * int(os.environ.get("CONTRACT_IDLE_MINUTES", 120))
MAX_CONTRACTS = 100
STATE = {"system": None, "error": None, "status": "starting"}
CONTRACTS = OrderedDict()      # doc_id -> [Contract, Conversation | None, last used], least recently used first
LOCK = threading.Lock()


def load_models():
    try:
        STATE["system"] = Jargonaut(load_simplifier=os.environ.get("LOAD_GEMMA", "1") != "0",
                                    log=lambda msg: (STATE.update(status=msg), print(msg)))
        STATE["status"] = "ready"
    except Exception as e:   # shown in the UI; the server keeps running
        traceback.print_exc()
        STATE["error"], STATE["status"] = f"{type(e).__name__}: {e}", "failed"


@asynccontextmanager
async def lifespan(_):
    threading.Thread(target=load_models, daemon=True).start()
    yield


app = FastAPI(title="Jargonaut", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class AskRequest(BaseModel):
    question: str | None = None
    category: str | None = None


class SimplifyRequest(BaseModel):
    evidence: str       # an evidence item's "id" from a reply: "<start>-<end>" in the contract's text


def _forget_idle():
    """Drop contracts idle for longer than IDLE_SECONDS, and the least recently used beyond the cap.
    Call with LOCK held."""
    now = time.time()
    while CONTRACTS:
        _, (_, _, used) = next(iter(CONTRACTS.items()))
        if now - used > IDLE_SECONDS or len(CONTRACTS) > MAX_CONTRACTS:
            CONTRACTS.popitem(last=False)
        else:
            break


def public_answer(a):
    """What the chat shows: the reply, the clauses it comes from and where, a note if the
    reply needs care, and what to ask next. The definitions the answer step used, scores,
    checks, retrieval, routing and timings stay on the server (?debug=1 has them)."""
    return {"kind": a.kind, "message": a.message, "topic": a.topic, "caution": a.caution or [],
            "evidence": [{"id": f"{e['start']}-{e['end']}", "clause": e["clause"], "highlight": e["highlight"],
                          "section": e["section"], "pages": e["pages"]} for e in a.evidence or []],
            "options": a.options, "suggestions": a.suggestions or []}


def _conversation(doc_id):
    """(Contract, Conversation) for doc_id, marked as just used."""
    system = STATE["system"]
    if system is None:
        raise HTTPException(503, STATE["error"] or "The models are still loading. Try again in a minute.")
    with LOCK:
        if doc_id not in CONTRACTS:
            raise HTTPException(404, "I no longer have that contract. Please attach it again.")
        entry = CONTRACTS[doc_id]
        if entry[1] is None:
            entry[1] = Conversation(system, entry[0])
        entry[2] = time.time()
        CONTRACTS.move_to_end(doc_id)
        return entry[0], entry[1]


@app.get("/")
def index():
    # no-cache: browsers check for a newer page each time (a cheap 304), so an update shows at once
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/health")
def health():
    system = STATE["system"]
    return {"ready": system is not None, "status": STATE["status"], "error": STATE["error"],
            "gemma": bool(system and system.simplifier),
            "calibrated": bool(system and system.extractor.calibration)}


@app.get("/api/topics")
def topics():
    return [{"category": c, "topic": TOPIC_LABELS[c]} for c in CATEGORIES]


@app.post("/api/documents")
async def upload(file: UploadFile = File(...), debug: bool = False):
    data = await file.read()
    try:
        contract = await run_in_threadpool(open_contract, data, file.filename or "contract")
    except IngestError as e:
        raise HTTPException(422, str(e))
    with LOCK:
        CONTRACTS[contract.doc_id] = [contract, None, time.time()]
        _forget_idle()
    system = STATE["system"]
    # Which topics it covers: DeBERTa on all 10, about 2 s; kept for the questions that follow.
    found = await run_in_threadpool(system.found_topics, contract) if system else None
    out = {"doc_id": contract.doc_id, "name": contract.doc.name, "pages": contract.doc.n_pages, "topics_found": found}
    if debug:
        out.update(contract.summary())
        out["outline"] = [{"level": h.level, "text": h.text, "page": contract.doc.page_at(h.start)}
                          for h in contract.doc.headings[:300]]
    return out


@app.post("/api/documents/{doc_id}/ask")
def ask(doc_id: str, req: AskRequest, debug: bool = False):
    _, conversation = _conversation(doc_id)
    question = " ".join((req.question or "").split())[:1000] or None
    if req.category:
        if req.category not in CATEGORIES:
            raise HTTPException(422, f"Unknown category: {req.category}")
        answer = conversation.reply_category(req.category, question)
    elif question:
        answer = conversation.reply(question)
    else:
        raise HTTPException(422, "Empty question.")
    return answer.to_dict() if debug else public_answer(answer)


@app.post("/api/documents/{doc_id}/simplify")
def simplify(doc_id: str, req: SimplifyRequest, debug: bool = False):
    """Run 6's plain-English version of a quoted clause (the chat's "In plain English")."""
    contract, _ = _conversation(doc_id)
    try:
        start, end = (int(x) for x in req.evidence.split("-"))
    except ValueError:
        raise HTTPException(422, "Unknown clause.")
    if not 0 <= start < end <= len(contract.doc.text):
        raise HTTPException(422, "Unknown clause.")
    a = STATE["system"].simplify(contract, start, end)
    if debug:
        return a.to_dict()
    return {"kind": a.kind, "message": a.message, "rewrite": a.rewrite if a.kind == "answer" else None,
            "caution": [c for c in a.caution or [] if c != "unsure_clause"]}


@app.delete("/api/documents/{doc_id}")
def forget(doc_id: str):
    with LOCK:
        CONTRACTS.pop(doc_id, None)
    return {"deleted": doc_id}
