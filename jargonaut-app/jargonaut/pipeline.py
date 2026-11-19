"""The whole system: contract in, question in, a grounded answer out.

    upload ──► 1 ingest + chunk ──► (per question) 2 route to a topic
           ──► 3 BM25 top 10 ──► 4 DeBERTa spans + score ──(below threshold)──► "I couldn't find anything about ..."
           ──► 5 each accepted clause, inside its section, + the contract's definitions of its terms
           ──► 5b Gemma + Run 6 adapter rewrites each clause in plain English, checked
           ──► 6 Gemma (adapter off) answers the question from the rewrites if every one
                 passed its checks, else from the clauses (config.ANSWER_FROM)
           ──► 7 check the answer against the clauses
           ──► answer + the clauses it comes from, with section and page
               (check failed: the clauses with a warning; weak support: the answer with a note)
    "In plain English" under a clause shows its rewrite (kept from 5b, or made on request)

Steps 3-4 run once per contract and topic and are kept, so after the upload scan (app.py)
every topic's evidence is known; the replies use that to suggest only topics the contract
has. The question routes to a topic, and the topic's fixed CUAD question finds the
evidence, since that is what BM25 and DeBERTa were tuned and trained on. The user's own
question goes to the answer step (since 2026-11-09; see CHANGES.md).

Conversation adds the "lightweight dialogue" from the proposal: it keeps the active
topic and question, asks which topic was meant when the router is torn between two, and
answers "anything else?" from the next accepted clause.
"""
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field

from .answer import build_answer_messages, clean_answer, declined, definitions_for, find_definitions
from .checks import NLIScorer, check_answer, check_rewrite
from .chunking import chunk_text
from .config import (ANSWER_FROM, ANSWER_MAX_CLAUSES, ANSWER_MAX_DEFINITIONS, ANSWER_MAX_NEW_TOKENS, ANSWER_PROMPT,
                     ANSWER_REWRITE_VERDICTS, CATEGORIES, CUAD_QUESTIONS, SUGGESTED_QUESTIONS, TOPIC_LABELS,
                     UNSURE_BELOW)
from .expand import inline_heading, section_clause_span
from .extractor import Extractor, Span
from .ingest import read_document
from .retrieval import ChunkIndex
from .router import GemmaRouter, RuleRouter, rule_hits

NO_EVIDENCE = "I couldn't find anything about {topic} in this contract."
NOT_ANSWERED_MESSAGE = "The clause I found about {topic} doesn't directly answer that. Here is what it says."
ANSWER_WARNING = ("I couldn't answer that reliably from the contract, so here is exactly what it says. "
                  "Read it carefully, or ask a lawyer.")
CHECK_WARNING = ("I couldn't put this clause into plain English reliably, so read the contract text itself, "
                 "or ask a lawyer.")
MAX_SUGGESTIONS = 3


@dataclass
class Answer:
    kind: str           # answer | unchecked | no_evidence | out_of_scope | clarify | help
    message: str        # the reply shown; for kind "answer", the answer itself
    category: str | None = None
    topic: str | None = None
    question: str | None = None         # the question the answer step was given
    answer: str | None = None           # the answer step's reply, also when it was not shown
    answer_checks: dict | None = None   # checks.check_answer, or {"verdict": "declined"}
    evidence: list | None = None        # the clauses: [{"start", "end", "clause", "highlight", "section", "pages"}], best first
    definitions: list | None = None     # [{"term", "text"}]: the contract's definitions of terms the clauses use
    rewrite: str | None = None          # Run 6's plain-English clause (explain / simplify only)
    checks: dict | None = None          # checks.check_rewrite on that rewrite
    clause: str | None = None           # the first clause, as in evidence[0] (kept for the eval scripts)
    span: str | None = None
    highlight: list | None = None       # [start, end] of the span inside `clause`
    section: list | None = None         # heading path, outermost first
    pages: list | None = None           # pages of the evidence span
    confidence: dict | None = None      # {"score", "threshold", "probability"} of the best span
    caution: list | None = None         # notes shown with the reply: "answer_unverified", "answer_may_omit",
                                        # "may_be_incomplete" (a plain-English clause), "unsure_clause"
    answer_from: str | None = None      # what the answer step read: "clause", "rewrite" or "both" (config.ANSWER_FROM)
    plain: list | None = None           # Run 6's plain-English versions it read, one per evidence item
    suggestions: list | None = None     # topics to offer next: [{"category", "topic", "question", "pages"}]
    retrieved: list | None = None       # BM25 top 10: chunk, rank, score, pages
    route: dict | None = None
    options: list | None = None         # for clarify: [{"category", "topic"}]
    timings: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


@dataclass
class Contract:
    doc_id: str
    doc: object         # ingest.Document
    chunks: list
    index: ChunkIndex
    extractions: dict = field(default_factory=dict)    # category -> (BM25 candidates, Extraction)
    rewrites: dict = field(default_factory=dict)       # clause -> Run 6's rewrite and its check (plain_english)
    _definitions: dict | None = None

    def definitions(self):
        """{term: (start, end)} of the terms the contract defines, found once (answer.find_definitions)."""
        if self._definitions is None:
            self._definitions = find_definitions(self.doc.text)
        return self._definitions

    def summary(self):
        d = self.doc
        return {"doc_id": self.doc_id, "name": d.name, "kind": d.kind, "pages": d.n_pages,
                "words": len(d.text.split()), "chunks": len(self.chunks), "headings": len(d.headings),
                "warnings": d.warnings}


def open_contract(data, name):
    """Step 1: read the file, chunk it and index the chunks. Needs no models."""
    doc = read_document(data, name)
    doc_id = uuid.uuid4().hex[:12]
    chunks = chunk_text(doc.text, doc_id)
    return Contract(doc_id, doc, chunks, ChunkIndex(chunks))


def _highlight(clause, span):
    """Where the span sits inside the (whitespace-normalised) clause, or None. If the span
    starts with text the clause leaves out (a section heading), its remainder is found."""
    norm = re.sub(r"\s*\n\s*", "\n", span).strip()
    i = clause.find(norm)
    if i >= 0:
        return [i, i + len(norm)]
    words = span.split()
    for skip in range(max(1, min(len(words) - 3, 12))):
        pattern = r"\s+".join(map(re.escape, words[skip:]))
        m = re.search(pattern, clause) if pattern else None
        if m:
            return [m.start(), m.end()]
    return None


def section_path(doc, offset):
    """The headings the text at offset falls under, outermost first. A numbered heading the
    PDF left inside a paragraph replaces the one before it (expand.inline_heading)."""
    path = doc.section(offset)
    inline = inline_heading(doc.text, offset, doc.headings)
    if inline:
        return [h.text for h in path if h.level < inline[0]] + [inline[1]]
    return [h.text for h in path]


def where(item):
    """'6. TERMINATION, page 7' for an evidence item."""
    parts = [item["section"][-1]] if item.get("section") else []
    if item.get("pages"):
        p = item["pages"]
        parts.append(f"page {p[0]}" if len(p) == 1 else f"pages {p[0]}-{p[-1]}")
    return ", ".join(parts)


def topic_list(topics):
    """"governing law, renewal and insurance requirements" from [{"topic": ...}, ...]."""
    names = [t["topic"].lower() for t in topics]
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + " and " + names[-1]


class Jargonaut:
    """Loads the models once and answers questions about any number of contracts."""

    def __init__(self, load_simplifier=True, log=print):
        t = time.time()
        log("Loading the NLI model (checks) ...")
        self.nli = NLIScorer()
        log("Loading DeBERTa ...")
        self.extractor = Extractor()
        self.simplifier = None
        if load_simplifier:
            from .simplifier import Simplifier

            log("Loading Gemma 4 E4B + adapter ...")
            self.simplifier = Simplifier()
        # Gemma (adapter off) routes and answers questions; without it, keyword rules + NLI route.
        self.router = GemmaRouter(self.simplifier) if self.simplifier else RuleRouter(self.nli)
        self.lock = threading.Lock()   # one GPU: one request at a time
        log(f"Models ready in {time.time() - t:.0f} s.")

    # --- Steps 3-4, once per contract and topic ------------------------------------
    def extraction_for(self, contract, category):
        """(BM25 candidates, Extraction) for one topic, computed on first use and kept."""
        if category not in contract.extractions:
            question = CUAD_QUESTIONS[category]
            candidates = contract.index.top_k(question)
            with self.lock:
                extraction = self.extractor.extract(question, candidates)
            contract.extractions[category] = (candidates, extraction)
        return contract.extractions[category]

    def found_topics(self, contract):
        """The topics this contract has accepted evidence for, in the order they appear in it."""
        found = []
        for category in CATEGORIES:
            _, e = self.extraction_for(contract, category)
            if e.accepted:
                found.append((e.best.start, {"category": category, "topic": TOPIC_LABELS[category],
                                             "question": SUGGESTED_QUESTIONS[category],
                                             "pages": contract.doc.pages(e.best.start, e.best.end)}))
        return [t for _, t in sorted(found, key=lambda x: x[0])]

    # --- Steps 3-7 for a known topic ---------------------------------------------
    def answer_category(self, contract, category, route=None, question=None):
        """(Answer, Extraction): the answer to question (default: the topic's suggested
        question) from the topic's accepted clauses, or "couldn't find anything"."""
        question = question or SUGGESTED_QUESTIONS[category]
        timings, t = {}, time.time()
        candidates, extraction = self.extraction_for(contract, category)
        timings["bm25_deberta"] = time.time() - t
        retrieved = [{"chunk_id": c.chunk_id, "rank": r, "bm25": round(s, 4),
                      "pages": contract.doc.pages(c.char_start, c.char_end)}
                     for r, (c, s) in enumerate(candidates, 1)]
        base = dict(category=category, topic=TOPIC_LABELS[category], retrieved=retrieved, route=route)
        if not extraction.accepted:
            return Answer("no_evidence", NO_EVIDENCE.format(topic=TOPIC_LABELS[category].lower()), question=question,
                          confidence=self._confidence(extraction, extraction.best), timings=timings, **base), extraction
        spans = [extraction.best] + extraction.alternatives[:ANSWER_MAX_CLAUSES - 1]
        return self.answer_spans(contract, question, spans, extraction, base, timings), extraction

    def evidence_for(self, contract, spans):
        """Step 5: the clause around each span, kept inside its section, best first. A clause
        that overlaps one already taken is left out."""
        doc, items, taken = contract.doc, [], []
        for span in spans:
            got = section_clause_span(doc.text, span.start, span.end, doc.headings)
            clause, s, e = got if got else (span.text.strip(), span.start, span.end)
            if any(s < te and e > ts for ts, te in taken):
                continue
            taken.append((s, e))
            items.append({"start": span.start, "end": span.end, "clause": clause,
                          "highlight": _highlight(clause, span.text), "section": section_path(doc, span.start),
                          "pages": doc.pages(span.start, span.end)})
        return items

    def answer_spans(self, contract, question, spans, extraction, base, timings=None, answer_from=None,
                     rewrite_verdicts=None, prompt=None):
        """Steps 5-7: the evidence around spans, the answer to question from it, its check.

        answer_from, rewrite_verdicts and prompt override config.ANSWER_FROM,
        ANSWER_REWRITE_VERDICTS and ANSWER_PROMPT (scripts/compare_answer_inputs.py). The
        answer is checked against the clauses, whatever the answer step read."""
        timings = dict(timings or {})
        doc = contract.doc
        evidence = self.evidence_for(contract, spans)
        definitions = definitions_for([e["clause"] for e in evidence], doc.text, contract.definitions(),
                                      ANSWER_MAX_DEFINITIONS)
        confidence = self._confidence(extraction, spans[0])
        caution = ["unsure_clause"] if (confidence["probability"] is not None
                                        and confidence["probability"] < UNSURE_BELOW) else []
        first = evidence[0]
        common = dict(question=question, evidence=evidence, definitions=[{"term": t, "text": d} for t, d in definitions],
                      clause=first["clause"], span=spans[0].text, highlight=first["highlight"], section=first["section"],
                      pages=first["pages"], confidence=confidence, **base)
        if self.simplifier is None:
            return Answer("unchecked", "Here is what the contract says.", caution=caution, timings=timings, **common)
        answer_from = answer_from or ANSWER_FROM
        plain = None
        if answer_from in ("rewrite", "both"):
            t = time.time()
            made = [self.plain_english(contract, e["clause"]) for e in evidence]
            timings["rewrite"] = time.time() - t
            if all(m["checks"]["verdict"] in (rewrite_verdicts or ANSWER_REWRITE_VERDICTS) for m in made):
                plain = [m["rewrite"] for m in made]
        if plain is None:
            answer_from = "clause"
        if answer_from == "rewrite":
            extracts = [(where(e), p) for e, p in zip(evidence, plain)]
        elif answer_from == "both":
            extracts = [(where(e), e["clause"], p) for e, p in zip(evidence, plain)]
        else:
            extracts = [(where(e), e["clause"]) for e in evidence]
        common.update(answer_from=answer_from, plain=plain)
        messages = build_answer_messages(question, extracts, definitions, prompt=prompt or ANSWER_PROMPT)
        t = time.time()
        with self.lock:
            reply = clean_answer(self.simplifier.chat(messages, adapter=False, max_new_tokens=ANSWER_MAX_NEW_TOKENS))
            timings["answer"] = time.time() - t
            if declined(reply):
                checks = {"verdict": "declined", "reasons": ["not_in_extracts"]}
            else:
                t = time.time()
                checks = check_answer([e["clause"] for e in evidence] + [d for _, d in definitions], reply, self.nli,
                                      span=spans[0].text)
                timings["answer_checks"] = time.time() - t
        if checks["verdict"] == "declined":
            return Answer("unchecked", NOT_ANSWERED_MESSAGE.format(topic=base["topic"].lower()), answer=reply,
                          answer_checks=checks, caution=caution, timings=timings, **common)
        if checks["verdict"] == "fail":
            return Answer("unchecked", ANSWER_WARNING, answer=reply, answer_checks=checks, caution=caution,
                          timings=timings, **common)
        if "support" in checks["reasons"]:
            caution.append("answer_unverified")
        if "exception" in checks["reasons"]:
            caution.append("answer_may_omit")
        return Answer("answer", reply, answer=reply, answer_checks=checks, caution=caution, timings=timings, **common)

    # --- Run 6's plain-English clause (on request, and in the evaluation) ----------
    def explain(self, contract, span, extraction, base, timings=None):
        """The clause around span, rewritten in plain English by Run 6 and checked (steps 5-7
        of the rewrite). extraction may be None (a clause asked for by its offsets)."""
        timings = dict(timings or {})
        doc = contract.doc
        clause = (section_clause_span(doc.text, span.start, span.end, doc.headings) or (span.text.strip(),))[0]
        confidence = self._confidence(extraction, span)
        caution = []
        if confidence["probability"] is not None and confidence["probability"] < UNSURE_BELOW:
            caution.append("unsure_clause")
        common = dict(clause=clause, span=span.text, highlight=_highlight(clause, span.text),
                      section=section_path(doc, span.start), pages=doc.pages(span.start, span.end),
                      confidence=confidence, **base)
        if self.simplifier is None:
            return Answer("unchecked", "Here is what the contract says.", caution=caution, timings=timings, **common)
        made = self.plain_english(contract, clause)
        rewrite, checks = made["rewrite"], made["checks"]
        # seconds spent now: none if the rewrite was already made (for the answer step)
        timings["gemma"], timings["checks"] = (0.0, 0.0) if made["cached"] else (made["t_gemma"], made["t_checks"])
        if checks["verdict"] == "fail":
            return Answer("unchecked", CHECK_WARNING, rewrite=rewrite, checks=checks, caution=caution,
                          timings=timings, **common)
        if checks["verdict"] == "flag":
            caution.append("may_be_incomplete")
        return Answer("answer", rewrite, rewrite=rewrite, checks=checks, caution=caution, timings=timings, **common)

    def plain_english(self, contract, clause):
        """Run 6's rewrite of clause and its check, made once per clause and kept on the
        contract: {"rewrite", "checks", "t_gemma", "t_checks", "cached"}."""
        made = contract.rewrites.get(clause)
        if made is not None:
            return {**made, "cached": True}
        t = time.time()
        with self.lock:
            rewrite = self.simplifier.rewrite(clause)
            t_gemma = time.time() - t
            t = time.time()
            checks = check_rewrite(clause, rewrite, self.nli)
        made = contract.rewrites[clause] = {"rewrite": rewrite, "checks": checks, "t_gemma": t_gemma,
                                            "t_checks": time.time() - t}
        return {**made, "cached": False}

    def simplify(self, contract, start, end):
        """Run 6's plain-English version of the clause around text[start:end] (an evidence item)."""
        span = Span(0.0, contract.doc.text[start:end], start, end, "", 0)
        return self.explain(contract, span, None, {"category": None, "topic": None})

    def _confidence(self, extraction, span):
        if extraction is None:
            return {"score": None, "threshold": None, "probability": None}
        if span is None:
            return {"score": None, "threshold": extraction.threshold, "probability": None}
        return {"score": round(span.diff, 3), "threshold": extraction.threshold,
                "probability": self.extractor.probability(span.diff)}

    # --- Step 2 + the rest ------------------------------------------------------
    def route(self, question):
        with self.lock:
            return self.router.route(question)

    def ask(self, contract, question):
        """One question, no conversation state."""
        return Conversation(self, contract).reply(question)


# Whole-message matches only: "help me with the insurance clause" is a question, not a request for help.
_HELP = re.compile(r"^\s*(?:hi|hello|hey|help|\?+|what can (?:you|i) (?:do|ask)|what do you (?:do|know)|topics|menu)"
                   r"(?: please)?\s*[.!?]*\s*$", re.I)
_MORE = re.compile(r"^\s*(?:more|show (?:me )?more|tell me more|anything else|what else|any others?"
                   r"|other (?:clauses?|parts?|places?|ones?)|next|another(?: one)?|is there (?:more|anything else))"
                   r"(?: please)?\s*[.!?]*\s*$", re.I)
_ORDINALS = {"1": 0, "one": 0, "first": 0, "the first": 0, "the first one": 0, "2": 1, "two": 1, "second": 1,
             "the second": 1, "the second one": 1}


class Conversation:
    """Dialogue state for one contract: active topic and question, pending clarification,
    accepted clauses not yet shown."""

    def __init__(self, system, contract):
        self.system, self.contract = system, contract
        self.active = None          # category of the last answer
        self.question = None        # the question it answered
        self.pending = None         # categories offered in a clarification question
        self.pending_question = None
        self.alternatives = []      # further accepted spans for the active topic
        self.last_extraction = None

    def _found(self, exclude=None):
        return [t for t in self.system.found_topics(self.contract) if t["category"] != exclude]

    def _found_sentence(self, found):
        if found:
            return f"In this contract I found clauses about {topic_list(found)}."
        return ("I didn't find any of the topics I can explain in this contract: "
                f"{topic_list([{'topic': TOPIC_LABELS[c]} for c in CATEGORIES])}.")

    def help(self):
        found = self._found()
        return Answer("help", f"Ask me about this contract in your own words. {self._found_sentence(found)}",
                      suggestions=found[:MAX_SUGGESTIONS])

    def reply(self, message):
        text = " ".join(message.split())
        if not text:
            return self.help()
        if self.pending:
            options, question, self.pending, self.pending_question = self.pending, self.pending_question, None, None
            choice = _ORDINALS.get(text.lower().rstrip(".!"))
            if choice is not None and choice < len(options):
                return self._answer(options[choice], {"method": "clarified"}, question)
            picked = [c for c in rule_hits(text) if c in options] or [
                c for c in options if TOPIC_LABELS[c].lower() in text.lower() or c.lower() in text.lower()]
            if len(picked) == 1:
                return self._answer(picked[0], {"method": "clarified"}, question)
        if _HELP.match(text):
            return self.help()
        if _MORE.match(text) and self.active:
            return self._more()
        t = time.time()
        route = self.system.route(text)
        route_info = {"method": route.method, "rule_hits": route.rule_hits,
                      "scores": {c: round(s, 3) for c, s in route.scores.items()},
                      "best_distractor": route.best_distractor, "seconds": round(time.time() - t, 3)}
        if route.category:
            return self._answer(route.category, route_info, text)
        if route.method == "clarify":
            self.pending, self.pending_question = route.options, text
            a, b = (TOPIC_LABELS[c].lower() for c in route.options)
            return Answer("clarify", f"Do you mean (1) {a} or (2) {b}?", route=route_info,
                          options=[{"category": c, "topic": TOPIC_LABELS[c]} for c in route.options])
        found = self._found()
        return Answer("out_of_scope", "I can only explain a few topics, and that question isn't one of them. "
                      + self._found_sentence(found), route=route_info, suggestions=found[:MAX_SUGGESTIONS])

    def reply_category(self, category, question=None):
        """Answer a topic chosen directly (a suggestion or clarification button), skipping the
        router. question: the button's wording; after a clarification, the question asked."""
        question = question or self.pending_question
        self.pending, self.pending_question = None, None
        return self._answer(category, {"method": "chosen"}, question)

    def _answer(self, category, route_info, question):
        answer, extraction = self.system.answer_category(self.contract, category, route_info, question)
        self.active, self.question, self.last_extraction = category, answer.question or question, extraction
        self.alternatives = list(extraction.alternatives[ANSWER_MAX_CLAUSES - 1:]) if extraction.accepted else []
        if answer.kind == "no_evidence":
            found = self._found(exclude=category)
            if found:
                answer.message += f" I did find clauses about {topic_list(found)}."
            answer.suggestions = found[:MAX_SUGGESTIONS]
        return answer

    def _more(self):
        topic = TOPIC_LABELS[self.active].lower()
        if not self.alternatives:
            return Answer("no_evidence", f"That was everything I found about {topic}.",
                          category=self.active, topic=TOPIC_LABELS[self.active])
        span = self.alternatives.pop(0)
        base = dict(category=self.active, topic=TOPIC_LABELS[self.active], route={"method": "more"})
        return self.system.answer_spans(self.contract, self.question or SUGGESTED_QUESTIONS[self.active], [span],
                                        self.last_extraction, base)
