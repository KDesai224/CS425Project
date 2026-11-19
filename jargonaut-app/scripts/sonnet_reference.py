"""Claude Sonnet in Model 2's place: a reference comparison, not part of the app (2026-11-18).

Model 2 (Gemma 4 E4B) does three jobs in the app: it routes the question to a topic (adapter
off, router.py), rewrites a clause in plain English (Run 6 adapter, simplifier.py) and answers
the question from the clauses (adapter off, answer.py). Here each job is given to Claude Sonnet,
run as Claude Code agents, with the same instructions, the same inputs and the same kind of
output. No LLM API is called, and nothing in the app changes: the course guidelines rule out
LLM APIs in the system, so Sonnet is only a yardstick. It is also the model whose rewrites
Run 6 was trained on (gemma-training/README.md, step 10), so this measures teacher against student.

What the agents get (agent_briefs/ holds each brief word for word):
  router     the 220 router questions and the 60 fictional-set questions, shuffled, under
             neutral ids, with router.gemma_messages' prompt: "Answer with the letter only."
  simplegal  the 20 validation and 40 test SimpLegal paragraphs, without their references,
             with simplifier.SYSTEM_PROMPT (Run 6's training and inference prompt)
  cuad       the clause behind each of the 380 topics DeBERTa accepts on the CUAD test PDFs
             (the clause Run 6 rewrote on 9 November), with SYSTEM_PROMPT; and each topic's
             suggested question answered from its clauses and definitions, with
             answer.ANSWER_SYSTEM and its three worked examples (the 9 November answer run)
  round2     the 70 topics of eval/answer_inputs_2026-11-09 whose Sonnet rewrites all pass
             the gate, answered from those rewrites (config.ANSWER_FROM = "rewrite"), and the
             fictional-set questions Sonnet routed in scope, answered from that topic's clauses

Everything is scored with the app's own checks (checks.check_rewrite, check_answer, declined,
FKGL) and compared item by item with Gemma's saved outputs from the same inputs. Extraction
is deterministic, so the clauses are the ones Gemma saw; prepare-gpu confirms it.

    python scripts/sonnet_reference.py prepare-host     router and SimpLegal agent inputs (no GPU)
    python scripts/sonnet_reference.py prepare-gpu      CUAD and fictional evidence + agent inputs (Docker, GPU)
    python scripts/sonnet_reference.py check            are the agents' outputs complete and well formed?
    python scripts/sonnet_reference.py fictional-task   agent inputs: fictional questions Sonnet routed right
    python scripts/sonnet_reference.py sample-task      agent inputs: the 70-topic sample from Sonnet's rewrites (after scoring cuad)
    python scripts/sonnet_reference.py score            score everything there are outputs for (Docker, GPU)
    python scripts/sonnet_reference.py readability      words per sentence and syllables per word behind the grades (Docker)
"""
import argparse
import json
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from jargonaut.answer import build_answer_messages, clean_answer, declined
from jargonaut.config import ANSWER_MAX_CLAUSES, ANSWER_MAX_DEFINITIONS, CATEGORIES, SUGGESTED_QUESTIONS, TOPIC_LABELS
from jargonaut.router import _LETTERS, GEMMA_OPTIONS, OOS, decide_gemma, gemma_messages
from jargonaut.simplifier import SYSTEM_PROMPT

APP = Path(__file__).resolve().parent.parent
OUT = APP / "eval" / "sonnet_reference_2026-11-18"
INPUTS, OUTPUTS, BRIEFS, KEYS = OUT / "agent_inputs", OUT / "agent_outputs", OUT / "agent_briefs", OUT / "keys"
RUN9 = APP / "eval" / "end_to_end"
SAMPLE70 = APP / "eval" / "answer_inputs_2026-11-09"
FICTIONAL = APP / "eval" / "fictional"
# SimpLegal splits: Grpproj's data folder (mounted at /grpproj in the app container)
SIMPLEGAL = next((p for p in (Path("/grpproj/data/processed"), APP.parent.parent / "Grpproj" / "data" / "processed")
                  if p.is_dir()), None)
SEED = 20261118
PART_LINES = {"router": 70}     # lines per output part file; 25 for every other task


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def shards(rows, size):
    """Split rows into near-equal shards of at most size."""
    n = max(1, -(-len(rows) // size))
    step = -(-len(rows) // n)
    return [rows[i:i + step] for i in range(0, len(rows), step)]


# --- The agent brief ---------------------------------------------------------------------

BRIEF = """You are standing in for a language model in the evaluation of a contract-explanation app \
(a university project). The app normally sends each item below, one at a time, to a small local model \
(Gemma 4 E4B). Your replies will be scored with the same automatic checks as that model's and compared \
with its replies, so do exactly the task described: nothing more, nothing less.

INPUT: {input_path}
A JSONL file with {n} items, one per line: {{"id": ..., "{field}": ...}}.

THE TASK. For every item, the model is given this system prompt, word for word:
<system_prompt>
{system}
</system_prompt>
{examples}
Then it receives one message, and its reply is the output. The message is:
<message>
{message}
</message>

RULES
- Do every item yourself, one at a time, as if it were the only one. Do not refer to other items or let them change your reply.
- Write each reply directly, in your own words. Do not write or run any code or scripts to produce, edit or check replies. Use only the Read tool (for the input file) and the Write tool (for your output files).
- Read only the input file. Do not open, list or search any other file or folder: other files hold reference answers and other systems' replies, and seeing them would spoil the test.
- The output is the reply text only, exactly as the model would send it: no labels, quotes, notes or commentary.

OUTPUT. Write your replies as JSONL, one line per item, in input order:
{{"id": "<the item's id>", "output": "<your reply>"}}
Every line must be valid JSON: escape double quotes as \\" and line breaks as \\n. Write at most {part} lines per \
file, one Write call per file: {out_prefix}.part01.jsonl, {out_prefix}.part02.jsonl, and so on.
When all {n} items are written, reply with one line: how many items you wrote, and the exact model name you are \
running as."""


def render_examples(messages):
    """The worked examples (user/assistant pairs after the system prompt), as the brief shows them."""
    pairs = list(zip(messages[1::2], messages[2::2]))
    if not pairs:
        return ""
    lines = ["Before the real message, the model is shown these worked examples, each as a message and the reply "
             "it should give:"]
    for i, (user, assistant) in enumerate(pairs, 1):
        lines += [f"<example_{i}>", "<message>", user["content"], "</message>", "<reply>", assistant["content"],
                  "</reply>", f"</example_{i}>"]
    return "\n".join(lines) + "\n"


def write_brief(name, input_path, rows, field, system, message, examples=""):
    task = name.split("_")[0]
    text = BRIEF.format(input_path=input_path.resolve(), n=len(rows), field=field, system=system, examples=examples,
                        message=message, part=PART_LINES.get(task, 25),
                        out_prefix=(OUTPUTS / name).resolve())
    BRIEFS.mkdir(parents=True, exist_ok=True)
    (BRIEFS / f"{name}.md").write_text(text, encoding="utf-8")


def write_task(name, rows, field, system, message, examples=""):
    """Agent input file + brief for one shard."""
    path = INPUTS / f"{name}.jsonl"
    write_jsonl(path, [{"id": r["id"], field: r[field]} for r in rows])
    write_brief(name, path, rows, field, system, message, examples)
    return path


ROUTER_MESSAGE = gemma_messages("{question}")
REWRITE_MESSAGE = "{clause}    (the clause text itself, nothing else)"


def answer_examples():
    """ANSWER_SYSTEM, its worked examples and the shape of the message, as build_answer_messages makes them."""
    messages = build_answer_messages("{question}", [("{section and page}", "{extract text}"),
                                                    ("{section and page}", "{extract text}")],
                                     [("{term}", "{definition sentence}")])
    message = (messages[-1]["content"] + "\n\n(Each message has one to three extracts. The definitions part is "
               "there only when the contract defines terms the extracts use.)")
    return messages[0]["content"], render_examples(messages[:-1]), message


# --- prepare-host: router and SimpLegal ----------------------------------------------------

def prepare_host(args):
    rng = random.Random(SEED)
    # Router: the 220 benchmark questions and the 60 fictional-set questions, shuffled
    bench = read_jsonl(APP / "eval" / "router_questions.jsonl")
    fictional = read_jsonl(FICTIONAL / "questions.jsonl")
    pool = ([{"set": "benchmark", "ref": q["id"], "question": q["question"]} for q in bench]
            + [{"set": "fictional", "ref": i, "question": q["question"]} for i, q in enumerate(fictional)])
    rng.shuffle(pool)
    for i, q in enumerate(pool, 1):
        q["id"] = f"r{i:03d}"
    KEYS.mkdir(parents=True, exist_ok=True)
    (KEYS / "router.json").write_text(json.dumps({q["id"]: [q["set"], q["ref"]] for q in pool}, indent=0), encoding="utf-8")
    system = ROUTER_MESSAGE[0]["content"]
    message = ROUTER_MESSAGE[1]["content"]
    write_task("router", pool, "question", system, message)
    print(f"router: {len(pool)} questions")

    # SimpLegal: validation + test paragraphs without references, shuffled
    if SIMPLEGAL is None:
        sys.exit("SimpLegal splits not found (Grpproj/data/processed)")
    paras = []
    for split in ("val", "test"):
        for r in read_jsonl(SIMPLEGAL / f"simplegal_{split}.jsonl"):
            paras.append({"split": split, "ref": r["id"], "clause": r["source"]})
    rng.shuffle(paras)
    for i, p in enumerate(paras, 1):
        p["id"] = f"s{i:03d}"
    (KEYS / "simplegal.json").write_text(json.dumps({p["id"]: [p["split"], p["ref"]] for p in paras}, indent=0), encoding="utf-8")
    for k, part in enumerate(shards(paras, 30), 1):
        write_task(f"simplegal_{k}", part, "clause", SYSTEM_PROMPT, REWRITE_MESSAGE)
    print(f"simplegal: {len(paras)} paragraphs")


# --- prepare-gpu: the evidence for CUAD and the fictional set -------------------------------

def evidence_item(system, contract, extraction):
    """The answer step's inputs for an accepted topic, as Jargonaut.answer_spans builds them."""
    from jargonaut.answer import definitions_for
    from jargonaut.pipeline import where

    spans = [extraction.best] + extraction.alternatives[:ANSWER_MAX_CLAUSES - 1]
    evidence = system.evidence_for(contract, spans)
    definitions = definitions_for([e["clause"] for e in evidence], contract.doc.text, contract.definitions(),
                                  ANSWER_MAX_DEFINITIONS)
    return {"span": spans[0].text, "score": round(spans[0].diff, 3),
            "evidence": [{"where": where(e), "clause": e["clause"]} for e in evidence],
            "definitions": [list(d) for d in definitions]}


def prepare_gpu(args):
    from eval_end_to_end import PREP, find_pdfs, read_jsonl_gz
    from jargonaut.expand import section_clause_span
    from jargonaut.pipeline import Jargonaut, open_contract

    system = Jargonaut(load_simplifier=False)

    # CUAD test PDFs: every accepted topic, checked against the 9 November run
    earlier = {(r["contract_id"], r["category"]): r for r in read_jsonl(RUN9 / "per_question.jsonl")}
    contracts = {r["contract_id"]: r for r in read_jsonl_gz(PREP / "processed/contracts.jsonl.gz") if r["split"] == "test"}
    pdfs = find_pdfs({cid: r["title"] for cid, r in contracts.items()})
    items, mismatches = [], []
    for n, cid in enumerate(sorted(c for c in contracts if c in pdfs), 1):
        contract = open_contract(pdfs[cid].read_bytes(), pdfs[cid].name)
        doc = contract.doc
        for category in CATEGORIES:
            _, extraction = system.extraction_for(contract, category)
            before = earlier[(cid, category)]
            same = extraction.accepted == before["accepted"] and (
                not extraction.accepted or round(extraction.best.diff, 3) == before["score"])
            if not same:
                mismatches.append([cid, category])
            if not extraction.accepted:
                continue
            best = extraction.best
            clause = (section_clause_span(doc.text, best.start, best.end, doc.headings) or (best.text.strip(),))[0]
            item = {"contract_id": cid, "category": category, "question": SUGGESTED_QUESTIONS[category],
                    "hit": before["hit"], "clause": clause, **evidence_item(system, contract, extraction)}
            assert item["evidence"][0]["clause"] == clause
            items.append(item)
        print(f"[{n}] {cid}: {sum(i['contract_id'] == cid for i in items)} accepted", flush=True)
    write_jsonl(OUT / "cuad_items.jsonl", items)
    print(f"cuad: {len(items)} accepted topics; {len(mismatches)} differ from 9 November: {mismatches}")

    # The fictional set: every doc x topic, so any routing can be answered
    pairs = {(r["doc"], r["category"]): r for r in read_jsonl(FICTIONAL / "per_pair.jsonl")}
    fic = []
    for d in sorted({doc for doc, _ in pairs}):
        contract = open_contract((FICTIONAL / "pdfs" / f"{d}.pdf").read_bytes(), f"{d}.pdf")
        for category in CATEGORIES:
            _, extraction = system.extraction_for(contract, category)
            p = pairs[(d, category)]
            row = {"doc": d, "category": category, "accepted": extraction.accepted, "has_answer": p["has_answer"],
                   "hit": p["hit"], "same_as_9_nov": extraction.accepted == p["accepted"]}
            if extraction.accepted:
                row.update(evidence_item(system, contract, extraction))
            fic.append(row)
    write_jsonl(OUT / "fictional_items.jsonl", fic)
    print(f"fictional: {len(fic)} pairs, {sum(not r['same_as_9_nov'] for r in fic)} differ from 9 November")
    make_cuad_tasks()


def make_cuad_tasks():
    """Agent inputs for the CUAD rewrites (one per distinct clause) and answers (one per topic)."""
    rng = random.Random(SEED + 1)
    items = read_jsonl(OUT / "cuad_items.jsonl")
    sample = {(s["contract_id"], s["category"]) for s in json.load(open(SAMPLE70 / "sample.json", encoding="utf-8"))}
    # Rewrites: each topic's best clause (Run 6 rewrote it on 9 November), plus the other
    # evidence clauses of the 70-topic sample (the rewrite-input answers need them all)
    clauses = []
    for it in items:
        clauses.append(it["clause"])
        if (it["contract_id"], it["category"]) in sample:
            clauses += [e["clause"] for e in it["evidence"]]
    distinct = sorted(set(clauses))
    rng.shuffle(distinct)
    rewrites = [{"id": f"w{i:03d}", "clause": c} for i, c in enumerate(distinct, 1)]
    (KEYS / "cuad_rewrite.json").write_text(json.dumps({r["id"]: r["clause"] for r in rewrites}, ensure_ascii=False), encoding="utf-8")
    for k, part in enumerate(shards(rewrites, 50), 1):
        write_task(f"cuadrewrite_{k:02d}", part, "clause", SYSTEM_PROMPT, REWRITE_MESSAGE)
    # Answers from the clauses (the 9 November answer run): the user turn build_answer_messages makes
    system, examples, message = answer_examples()
    asks = []
    for it in items:
        extracts = [(e["where"], e["clause"]) for e in it["evidence"]]
        turn = build_answer_messages(it["question"], extracts, [tuple(d) for d in it["definitions"]])[-1]["content"]
        asks.append({"key": [it["contract_id"], it["category"]], "message": turn})
    rng.shuffle(asks)
    for i, a in enumerate(asks, 1):
        a["id"] = f"a{i:03d}"
    (KEYS / "cuad_answer.json").write_text(json.dumps({a["id"]: a["key"] for a in asks}), encoding="utf-8")
    for k, part in enumerate(shards(asks, 95), 1):
        write_task(f"cuadanswer_{k:02d}", part, "message", system, message, examples)
    words = [len(c.split()) for c in distinct]
    print(f"cuad tasks: {len(rewrites)} clauses to rewrite (mean {statistics.mean(words):.0f} words), "
          f"{len(asks)} questions to answer")


# --- Agent outputs --------------------------------------------------------------------------

def load_outputs(prefix):
    """{id: output} from every part file of the shards whose name starts with prefix
    ("router" for one shard, "cuadrewrite_" for all of a task's shards)."""
    got = {}
    for path in sorted(OUTPUTS.glob(f"{prefix}*.part*.jsonl")):
        for n, line in enumerate(open(path, encoding="utf-8"), 1):
            if line.strip():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError as e:
                    raise SystemExit(f"{path.name}:{n}: {e}")
                got[r["id"]] = r["output"]
    return got


def check(args):
    """For every agent input file: ids answered, missing, extra, empty."""
    for path in sorted(INPUTS.glob("*.jsonl")):
        want = [r["id"] for r in read_jsonl(path)]
        try:
            got = load_outputs(path.stem)
        except SystemExit as e:
            print(f"{path.stem:16} BROKEN {e}")
            continue
        missing = [i for i in want if i not in got]
        empty = [i for i in want if i in got and not str(got[i]).strip()]
        extra = [i for i in got if i not in set(want)]
        state = "done" if got and not missing else "partial" if got else "-"
        print(f"{path.stem:16} {state:8} {len(got):4}/{len(want):<4} missing {len(missing)} empty {len(empty)} "
              f"extra {len(extra)}" + (f"  e.g. {missing[:3]}" if missing else ""))


# --- round 2: answers from Sonnet's rewrites (sample of 70) and the fictional questions -------

def answer_task(name, prefix, asks, seed):
    """Agent input + brief for answer-step items [{"key", "message"}], shuffled under neutral ids."""
    random.Random(seed).shuffle(asks)
    for i, a in enumerate(asks, 1):
        a["id"] = f"{prefix}{i:03d}"
    (KEYS / f"{name}.json").write_text(json.dumps({a["id"]: a["key"] for a in asks}), encoding="utf-8")
    system, examples, message = answer_examples()
    write_task(name, asks, "message", system, message, examples)


def fictional_task(args):
    """The fictional-set questions Sonnet routed to the right topic, where that topic has
    accepted evidence, answered from the topic's clauses (as the 9 November run did)."""
    routes = json.loads((OUT / "router_routes.json").read_text(encoding="utf-8"))
    fic = {(r["doc"], r["category"]): r for r in read_jsonl(OUT / "fictional_items.jsonl")}
    asks = []
    for i, q in enumerate(read_jsonl(FICTIONAL / "questions.jsonl")):
        routed = routes["fictional"][str(i)]
        if q["expected"] != "none" and routed == q["expected"] and fic[(q["doc"], routed)]["accepted"]:
            it = fic[(q["doc"], routed)]
            extracts = [(e["where"], e["clause"]) for e in it["evidence"]]
            turn = build_answer_messages(q["question"], extracts, [tuple(d) for d in it["definitions"]])[-1]["content"]
            asks.append({"key": i, "message": turn})
    answer_task("fictanswer", "f", asks, SEED + 2)
    print(f"fictional: {len(asks)} questions to answer")


def sample_task(args):
    """The 70 topics of eval/answer_inputs_2026-11-09 whose Sonnet rewrites all pass the
    gate, answered from those rewrites (config.ANSWER_FROM = "rewrite")."""
    scored = {r["clause"]: r for r in read_jsonl(OUT / "cuad_rewrite_checks.jsonl")}
    items = {(it["contract_id"], it["category"]): it for it in read_jsonl(OUT / "cuad_items.jsonl")}
    asks = []
    for s in json.load(open(SAMPLE70 / "sample.json", encoding="utf-8")):
        it = items[(s["contract_id"], s["category"])]
        made = [scored[e["clause"]] for e in it["evidence"]]
        if all(m["verdict"] == "pass" for m in made):
            extracts = [(e["where"], m["rewrite"]) for e, m in zip(it["evidence"], made)]
            turn = build_answer_messages(it["question"], extracts, [tuple(d) for d in it["definitions"]])[-1]["content"]
            asks.append({"key": [s["contract_id"], s["category"]], "message": turn})
    answer_task("sampleanswer", "p", asks, SEED + 3)
    print(f"sample of 70: {len(asks)} topics whose rewrites all pass")


# --- Scoring ---------------------------------------------------------------------------------

def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 3) if xs else None


def median(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 3) if xs else None


def boot(diffs, n=4000, seed=0):
    """Mean of paired differences with a bootstrap 95% interval (as compare_answer_inputs.paired)."""
    diffs = [d for d in diffs if d is not None]
    if not diffs:
        return None
    rng = random.Random(seed)
    b = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return {"n": len(diffs), "mean": round(statistics.mean(diffs), 3),
            "ci95": [round(b[int(0.025 * n)], 3), round(b[int(0.975 * n) - 1], 3)]}


def letter_to_route(text):
    """The routed category (or OOS) from a reply that should be a letter, else None."""
    m = re.match(r"^\W*([A-K])\b", text.strip())
    return GEMMA_OPTIONS[_LETTERS.index(m.group(1))][0] if m else None


def score_router():
    out = load_outputs("router")
    key = json.loads((KEYS / "router.json").read_text(encoding="utf-8"))
    bench = {q["id"]: q for q in read_jsonl(APP / "eval" / "router_questions.jsonl")}
    fictional = read_jsonl(FICTIONAL / "questions.jsonl")
    fic_saved = read_jsonl(FICTIONAL / "per_question.jsonl")
    routes = {"benchmark": {}, "fictional": {}}
    for rid, (which, ref) in key.items():
        routes[which][str(ref)] = letter_to_route(out.get(rid, ""))
    (OUT / "router_routes.json").write_text(json.dumps(routes, indent=0), encoding="utf-8")

    def ok(pred, label, also=()):
        return pred == label or pred in also

    result = {}
    for split in ("dev", "test"):
        cache = json.loads((APP / f"eval/router_cache_gemma_{split}.json").read_text(encoding="utf-8"))
        rows = []
        for qid, q in bench.items():
            if q["split"] != split:
                continue
            probs = cache[qid]
            gemma_letter = max(probs, key=probs.get)          # what Gemma answers when asked for one letter
            app = decide_gemma(probs)                         # the app's decision (asks back when torn)
            app_pred = "clarify" if app.method == "clarify" else (app.category or OOS)
            app_ok = (q["label"] in app.options) if app.method == "clarify" else ok(app_pred, q["label"], q["also_acceptable"])
            sonnet = routes["benchmark"][qid]
            rows.append({"id": qid, "question": q["question"], "label": q["label"], "sonnet": sonnet,
                         "sonnet_ok": ok(sonnet, q["label"], q["also_acceptable"]), "gemma_letter": gemma_letter,
                         "gemma_letter_ok": ok(gemma_letter, q["label"], q["also_acceptable"]),
                         "gemma_app": app_pred, "gemma_app_ok": app_ok})
        result[split] = {"n": len(rows), **{f"{k}_accuracy": round(sum(r[f"{k}_ok"] for r in rows) / len(rows), 3)
                                            for k in ("sonnet", "gemma_letter", "gemma_app")}}
        for k in ("sonnet", "gemma_letter", "gemma_app"):
            ins = [r for r in rows if r["label"] != OOS]
            oos = [r for r in rows if r["label"] == OOS]
            pred = "gemma_app" if k == "gemma_app" else k
            result[split][k] = {
                "in_scope_right": sum(r[f"{k}_ok"] for r in ins), "in_scope_n": len(ins),
                "in_scope_wrong_topic": sum(not r[f"{k}_ok"] and r[pred] not in (OOS, "clarify") for r in ins),
                "in_scope_said_oos": sum(r[pred] == OOS for r in ins),
                "oos_rejected": sum(r[pred] == OOS for r in oos), "oos_n": len(oos)}
        result[split]["errors"] = [r for r in rows if not (r["sonnet_ok"] and r["gemma_letter_ok"] and r["gemma_app_ok"])]
        result[split]["unparsed"] = sum(r["sonnet"] is None for r in rows)
    # The fictional questions: routing only (answers are scored in round 2)
    fr = []
    for i, q in enumerate(fictional):
        sonnet = routes["fictional"][str(i)]
        exp = OOS if q["expected"] == "none" else q["expected"]
        g = fic_saved[i]
        gemma_letter = max(g["scores"], key=g["scores"].get) if g.get("scores") else None
        fr.append({"i": i, "doc": q["doc"], "question": q["question"], "expected": exp, "sonnet": sonnet,
                   "sonnet_ok": sonnet == exp, "gemma_letter": gemma_letter, "gemma_letter_ok": gemma_letter == exp,
                   "gemma_app": g["routed"], "gemma_app_ok": g["route_ok"], "gemma_clarified": g["clarified"]})
    ins = [r for r in fr if r["expected"] != OOS]
    oos = [r for r in fr if r["expected"] == OOS]
    result["fictional"] = {k: {"in_scope_right": sum(r[f"{k}_ok"] for r in ins), "in_scope_n": len(ins),
                               "oos_rejected": sum(r[f"{k}_ok"] for r in oos), "oos_n": len(oos)}
                           for k in ("sonnet", "gemma_letter", "gemma_app")}
    result["fictional"]["errors"] = [r for r in fr if not (r["sonnet_ok"] and r["gemma_app_ok"])]
    (OUT / "router.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "errors"} for k, v in result.items()}, indent=1))


def score_simplegal():
    """Prediction files in 05_evaluate.py's format, next to Gemma's, for gemma-training/scripts/05_evaluate.py."""
    out = load_outputs("simplegal_")
    key = json.loads((KEYS / "simplegal.json").read_text(encoding="utf-8"))
    by_split = defaultdict(list)
    refs = {split: {r["id"]: r for r in read_jsonl(SIMPLEGAL / f"simplegal_{split}.jsonl")} for split in ("val", "test")}
    for sid, (split, ref) in key.items():
        r = refs[split][ref]
        by_split[split].append({"id": ref, "source": r["source"], "prediction": out[sid].strip(), "reference": r["reference"]})
    for split, rows in by_split.items():
        rows.sort(key=lambda r: r["id"])
        write_jsonl(OUT / f"simplegal_{split}_sonnet.jsonl", rows)
    print({k: len(v) for k, v in by_split.items()})


def rewrite_row(clause, rewrite, checks, fkgl):
    c = checks
    return {"rewrite": rewrite, "verdict": c["verdict"], "reasons": c["reasons"],
            "numbers_ok": c["numbers"]["passed"], "numbers_missing": c["numbers"].get("missing"),
            "numbers_added": c["numbers"].get("added"), "negation_ok": c["negation"]["passed"],
            "negation_applies": c["negation"].get("kept") is not None,
            "nli_coverage": c["nli"].get("nli_coverage"), "nli_supported": c["nli"].get("nli_supported"),
            "nli_contradicted": c["nli"].get("nli_contradicted"), "nli_ok": c["nli"].get("passed"),
            "fkgl_clause": fkgl(clause), "fkgl_rewrite": fkgl(rewrite),
            "clause_words": len(clause.split()), "rewrite_words": len(rewrite.split())}


def answer_row(texts, answer, nli, span, fkgl):
    from jargonaut.checks import check_answer

    reply = clean_answer(answer)
    if declined(reply):
        checks = {"verdict": "declined", "reasons": ["not_in_extracts"]}
    else:
        checks = check_answer(texts, reply, nli, span=span)
    v = checks["verdict"]
    return {"answer": reply, "verdict": v, "reasons": checks.get("reasons"), "support": checks.get("support"),
            "numbers_added": checks.get("numbers", {}).get("added"),
            "words": len(reply.split()) if v != "declined" else None,
            "fkgl": fkgl(reply) if reply and v != "declined" else None}


def verdict_summary(rows, key="verdict", words="words", fk="fkgl"):
    v = Counter(r[key] for r in rows)
    shown = [r for r in rows if r[key] in ("pass", "flag")]
    return {"n": len(rows), **{k: v[k] for k in ("pass", "flag", "fail", "declined") if k in v or k != "declined"},
            "shown": len(shown), "shown_pct": round(100 * len(shown) / len(rows), 1) if rows else None,
            "words_median": median([r[words] for r in rows]), "words_mean": mean([r[words] for r in rows]),
            "fkgl_mean": mean([r[fk] for r in rows]), "fkgl_median": median([r[fk] for r in rows])}


def score_cuad(nli, fkgl):
    from jargonaut.checks import check_rewrite

    items = read_jsonl(OUT / "cuad_items.jsonl")
    earlier = {(r["contract_id"], r["category"]): r for r in read_jsonl(RUN9 / "per_question.jsonl")}
    # Rewrites: every distinct clause
    rw_out = load_outputs("cuadrewrite_")
    rw_key = json.loads((KEYS / "cuad_rewrite.json").read_text(encoding="utf-8"))
    checked = {}
    for wid, clause in rw_key.items():
        if wid in rw_out:
            rewrite = rw_out[wid].strip()
            checked[clause] = {"id": wid, "clause": clause, **rewrite_row(clause, rewrite, check_rewrite(clause, rewrite, nli), fkgl)}
    write_jsonl(OUT / "cuad_rewrite_checks.jsonl", list(checked.values()))
    # Answers
    an_out = load_outputs("cuadanswer_")
    an_key = {tuple(v): k for k, v in json.loads((KEYS / "cuad_answer.json").read_text(encoding="utf-8")).items()}
    rows = []
    for it in items:
        k = (it["contract_id"], it["category"])
        g = earlier[k]
        row = {"contract_id": k[0], "category": k[1], "hit": it["hit"],
               "gemma": {"verdict": g.get("verdict"), "numbers_ok": g.get("numbers_ok"), "negation_ok": g.get("negation_ok"),
                         "negation_applies": g.get("negation_applies"), "nli_coverage": g.get("nli_coverage"),
                         "nli_ok": g.get("nli_ok"), "fkgl_clause": g.get("fkgl_clause"), "fkgl_rewrite": g.get("fkgl_rewrite"),
                         "clause_words": g.get("clause_words"), "rewrite_words": g.get("rewrite_words"),
                         "answer_verdict": g.get("answer_verdict"), "answer_words": g.get("answer_words"),
                         "fkgl_answer": g.get("fkgl_answer"), "t_gemma": g.get("t_gemma"), "t_answer": g.get("t_answer")}}
        if it["clause"] in checked:
            row["sonnet_rewrite"] = {kk: vv for kk, vv in checked[it["clause"]].items() if kk not in ("clause", "id")}
        aid = an_key.get(k)
        if aid in an_out:
            texts = [e["clause"] for e in it["evidence"]] + [d for _, d in it["definitions"]]
            row["sonnet_answer"] = answer_row(texts, an_out[aid], nli, it["span"], fkgl)
        rows.append(row)
    write_jsonl(OUT / "cuad.jsonl", rows)
    return rows


def summarise_cuad(rows):
    s = {}
    rw = [r for r in rows if "sonnet_rewrite" in r]
    if rw:
        def rewrites(get):
            xs = [get(r) for r in rw]
            n = len(xs)
            return {"n": n, "verdicts": dict(Counter(x["verdict"] for x in xs)),
                    "shown_pct": round(100 * sum(x["verdict"] != "fail" for x in xs) / n, 1),
                    "pass_pct": round(100 * sum(x["verdict"] == "pass" for x in xs) / n, 1),
                    "numbers_ok_pct": round(100 * sum(bool(x["numbers_ok"]) for x in xs) / n, 1),
                    "negation_ok_when_negated_pct": round(100 * mean([float(bool(x["negation_ok"])) for x in xs if x["negation_applies"]]), 1),
                    "nli_coverage_mean": mean([x["nli_coverage"] for x in xs]),
                    "fkgl_clause_mean": mean([x["fkgl_clause"] for x in xs]),
                    "fkgl_rewrite_mean": mean([x["fkgl_rewrite"] for x in xs]),
                    "fkgl_rewrite_median": median([x["fkgl_rewrite"] for x in xs]),
                    "length_ratio_mean": mean([x["rewrite_words"] / max(1, x["clause_words"]) for x in xs]),
                    "on_correct_spans_pass_pct": round(100 * mean([float(x["verdict"] == "pass") for x, r in zip(xs, rw) if r["hit"]]), 1)}
        s["rewrites"] = {"gemma_run6": rewrites(lambda r: r["gemma"]), "sonnet": rewrites(lambda r: r["sonnet_rewrite"])}
        both = [(r["gemma"], r["sonnet_rewrite"]) for r in rw]
        s["rewrites"]["paired"] = {
            "verdicts_gemma_x_sonnet": dict(Counter(f"{g['verdict']}>{x['verdict']}" for g, x in both)),
            "fkgl_rewrite_sonnet_minus_gemma": boot([x["fkgl_rewrite"] - g["fkgl_rewrite"] for g, x in both
                                                     if x["fkgl_rewrite"] is not None and g["fkgl_rewrite"] is not None]),
            "nli_coverage_sonnet_minus_gemma": boot([x["nli_coverage"] - g["nli_coverage"] for g, x in both
                                                     if x["nli_coverage"] is not None and g["nli_coverage"] is not None]),
            "length_ratio_sonnet_minus_gemma": boot([x["rewrite_words"] / max(1, x["clause_words"])
                                                     - g["rewrite_words"] / max(1, g["clause_words"]) for g, x in both]),
            "shown_sonnet_minus_gemma": boot([float(x["verdict"] != "fail") - float(g["verdict"] != "fail") for g, x in both]),
        }
    an = [r for r in rows if "sonnet_answer" in r]
    if an:
        g_rows = [{"verdict": r["gemma"]["answer_verdict"], "words": r["gemma"]["answer_words"]
                   if r["gemma"]["answer_verdict"] != "declined" else None, "fkgl": r["gemma"]["fkgl_answer"]} for r in an]
        x_rows = [r["sonnet_answer"] for r in an]
        s["answers"] = {"gemma": verdict_summary(g_rows), "sonnet": verdict_summary(x_rows)}
        s["answers"]["paired"] = {
            "verdicts_gemma_x_sonnet": dict(Counter(f"{g['verdict']}>{x['verdict']}" for g, x in zip(g_rows, x_rows))),
            "fkgl_sonnet_minus_gemma": boot([x["fkgl"] - g["fkgl"] for g, x in zip(g_rows, x_rows)
                                             if x["fkgl"] is not None and g["fkgl"] is not None]),
            "words_sonnet_minus_gemma": boot([x["words"] - g["words"] for g, x in zip(g_rows, x_rows)
                                              if x["words"] is not None and g["words"] is not None]),
            "shown_sonnet_minus_gemma": boot([float(x["verdict"] in ("pass", "flag")) - float(g["verdict"] in ("pass", "flag"))
                                              for g, x in zip(g_rows, x_rows)]),
        }
        s["answers"]["on_correct_spans_shown_pct"] = {
            "gemma": round(100 * mean([float(g["verdict"] in ("pass", "flag")) for g, r in zip(g_rows, an) if r["hit"]]), 1),
            "sonnet": round(100 * mean([float(x["verdict"] in ("pass", "flag")) for x, r in zip(x_rows, an) if r["hit"]]), 1)}
    return s


def score_sample(nli, fkgl):
    """The 70-topic sample: Sonnet's answer from its rewrites where they all pass (as
    ANSWER_FROM = "rewrite" does), else its answer from the clauses, against Gemma's the same way."""
    out = load_outputs("sampleanswer")
    if not out:
        return None
    by_key = {tuple(v): k for k, v in json.loads((KEYS / "sampleanswer.json").read_text(encoding="utf-8")).items()}
    items = {(it["contract_id"], it["category"]): it for it in read_jsonl(OUT / "cuad_items.jsonl")}
    cuad = {(r["contract_id"], r["category"]): r for r in read_jsonl(OUT / "cuad.jsonl")}
    sample = []
    for g in read_jsonl(SAMPLE70 / "per_question.jsonl"):
        k = (g["contract_id"], g["category"])
        it = items[k]
        pid = by_key.get(k)
        if pid:
            texts = [e["clause"] for e in it["evidence"]] + [d for _, d in it["definitions"]]
            x = {**answer_row(texts, out[pid], nli, it["span"], fkgl), "read": "rewrite"}
        else:
            x = {**cuad[k]["sonnet_answer"], "read": "clause"}
        ga = g["arms"]["rewrite_gated"]
        sample.append({"contract_id": k[0], "category": k[1], "sonnet": x,
                       "gemma": {"verdict": ga["verdict"], "words": ga["words"], "fkgl": ga["fkgl"],
                                 "answer": ga["answer"], "read": "rewrite" if g["all_pass"] else "clause"},
                       "gemma_clause": g["arms"]["clause"]})
    write_jsonl(OUT / "sample70.jsonl", sample)
    return {"sonnet_gated": verdict_summary([r["sonnet"] for r in sample]),
            "sonnet_read_rewrite": sum(r["sonnet"]["read"] == "rewrite" for r in sample),
            "gemma_gated": verdict_summary([r["gemma"] for r in sample]),
            "gemma_read_rewrite": sum(r["gemma"]["read"] == "rewrite" for r in sample),
            "fkgl_sonnet_minus_gemma": boot([r["sonnet"]["fkgl"] - r["gemma"]["fkgl"] for r in sample
                                             if r["sonnet"]["fkgl"] is not None and r["gemma"]["fkgl"] is not None])}


def score_fictional(nli, fkgl):
    """The 60 fictional-set questions: Sonnet's routing, evidence and answers against Gemma's 9 November run."""
    out = load_outputs("fictanswer")
    if not out:
        return None
    by_key = {v: k for k, v in json.loads((KEYS / "fictanswer.json").read_text(encoding="utf-8")).items()}
    fic_items = {(r["doc"], r["category"]): r for r in read_jsonl(OUT / "fictional_items.jsonl")}
    routes = json.loads((OUT / "router_routes.json").read_text(encoding="utf-8"))
    saved = read_jsonl(FICTIONAL / "per_question.jsonl")
    fic = []
    for i, q in enumerate(read_jsonl(FICTIONAL / "questions.jsonl")):
        routed = routes["fictional"][str(i)]
        exp = q["expected"]
        row = {"i": i, "doc": q["doc"], "question": q["question"], "expected": exp, "sonnet_routed": routed or "unparsed",
               "route_ok": (routed == OOS) if exp == "none" else routed == exp, "gemma": saved[i]}
        if exp != "none" and row["route_ok"]:
            p = fic_items[(q["doc"], exp)]
            row["evidence_ok"] = (p["accepted"] and p["hit"]) if p["has_answer"] else not p["accepted"]
            fid = by_key.get(i)
            if fid:
                texts = [e["clause"] for e in p["evidence"]] + [d for _, d in p["definitions"]]
                row["sonnet_answer"] = answer_row(texts, out[fid], nli, p["span"], fkgl)
        fic.append(row)
    write_jsonl(OUT / "fictional.jsonl", fic)
    ins = [r for r in fic if r["expected"] != "none"]
    oos = [r for r in fic if r["expected"] == "none"]
    fa = [r["sonnet_answer"] for r in ins if "sonnet_answer" in r]
    ga = [r["gemma"] for r in ins if "answer_verdict" in r["gemma"]]
    return {"sonnet": {"in_scope_routed_right": sum(r["route_ok"] for r in ins), "in_scope_n": len(ins),
                       "oos_rejected": sum(r["route_ok"] for r in oos), "oos_n": len(oos),
                       "right_evidence": sum(bool(r.get("evidence_ok")) for r in ins),
                       "answers": verdict_summary(fa) if fa else None},
            "gemma_9_nov": {"in_scope_routed_right": sum(r["gemma"]["route_ok"] for r in ins),
                            "oos_rejected": sum(r["gemma"]["route_ok"] for r in oos),
                            "right_evidence": sum(bool(r["gemma"].get("evidence_ok")) for r in ins),
                            "answers": verdict_summary([{"verdict": g["answer_verdict"],
                                                         "words": len(g["answer"].split()) if g["answer_verdict"] != "declined" else None,
                                                         "fkgl": fkgl(g["answer"]) if g["answer_verdict"] != "declined" else None}
                                                        for g in ga])}}


def readability(args):
    """Why one system reads harder than another: words per sentence and syllables per word
    (FKGL = 0.39 x words/sentence + 11.8 x syllables/word - 15.59), counted with textstat and
    averaged over texts, as gemma-training/TRAINING_PROGRESS.md does for Run 6."""
    import textstat

    def stats(texts):
        per = []
        for t in texts:
            words, sents = textstat.lexicon_count(t, removepunct=True), max(1, textstat.sentence_count(t))
            if words:
                per.append((words / sents, textstat.syllable_count(t) / words, textstat.flesch_kincaid_grade(t), words))
        return {"n": len(per), "words_per_sentence": mean([p[0] for p in per]),
                "syllables_per_word": mean([p[1] for p in per]), "fkgl": mean([p[2] for p in per]),
                "words": mean([p[3] for p in per])}

    preds = OUT / "simplegal_scoring" / "predictions" / "simplegal"
    out = {"simplegal_test": {f.stem: stats([r["prediction"] for r in read_jsonl(f)])
                              for f in sorted(preds.glob("*.jsonl"))}}
    # The 70-topic sample: Gemma's Run 6 rewrites of every evidence clause (saved by
    # compare_answer_inputs.py) against Sonnet's rewrites of the same clauses
    sonnet = {r["clause"]: r["rewrite"] for r in read_jsonl(OUT / "cuad_rewrite_checks.jsonl")}
    pairs = [(rw, sonnet[c]) for r in read_jsonl(SAMPLE70 / "per_question.jsonl")
             for c, rw in zip(r["clauses"], r["rewrites"]) if c in sonnet]
    clauses = [c for r in read_jsonl(SAMPLE70 / "per_question.jsonl") for c in r["clauses"] if c in sonnet]
    out["cuad_sample70_clauses"] = {"clause": stats(clauses), "gemma_run6": stats([g for g, _ in pairs]),
                                    "sonnet": stats([s for _, s in pairs])}
    (OUT / "readability.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def score(args):
    summary = {}
    if load_outputs("router"):
        score_router()
        summary["router"] = {k: v for k, v in json.loads((OUT / "router.json").read_text(encoding="utf-8")).items()}
    if SIMPLEGAL and load_outputs("simplegal_"):
        score_simplegal()
    if load_outputs("cuadrewrite_") or load_outputs("cuadanswer_") or load_outputs("fictanswer"):
        from jargonaut.checks import NLIScorer, fkgl

        nli = NLIScorer()
        if load_outputs("cuadrewrite_") or load_outputs("cuadanswer_"):
            summary["cuad"] = summarise_cuad(score_cuad(nli, fkgl))
            summary["sample70"] = score_sample(nli, fkgl)
        summary["fictional"] = score_fictional(nli, fkgl)
    (OUT / "summary.json").write_text(json.dumps({k: v for k, v in summary.items() if k != "router"}, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "router"}, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["prepare-host", "prepare-gpu", "cuad-tasks", "fictional-task", "sample-task",
                                         "check", "score", "readability"])
    args = parser.parse_args()
    {"prepare-host": prepare_host, "prepare-gpu": prepare_gpu, "cuad-tasks": lambda a: make_cuad_tasks(),
     "fictional-task": fictional_task, "sample-task": sample_task, "check": check, "score": score,
     "readability": readability}[args.step](args)


if __name__ == "__main__":
    main()
