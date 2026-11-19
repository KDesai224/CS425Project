# Jargonaut app: the whole system

A chat: attach a contract (PDF, DOCX or TXT), ask a question in your own words, and
get a short plain-English answer to that question, with the clauses it comes from and
their section and page. The app joins the project's components (data preparation, BM25, DeBERTa and the Gemma
adapter) into one system. No model is retrained here. What was measured is in
[FINDINGS.md](FINDINGS.md).

```text
attach contract (PDF/DOCX/TXT)
   │  1. Ingest: text with page numbers and section headings kept,
   │     chunked as in the data preparation (300 words, 60 overlap)
   │  3-4 for all 10 topics once (about 2 s): which topics the contract has, offered as suggestions
   ▼
user question ──► 2. Route to one of the 10 CUAD categories (or "out of scope")
   │
   ▼  3. BM25: top 10 chunks for that category's CUAD question
   ▼  4. DeBERTa: accepted spans + confidence score
   │        below the threshold ──► "I couldn't find anything about ... in this contract." (Gemma never runs)
   ▼  5. Evidence: up to 3 accepted clauses, each inside its own section,
   │     + the contract's definitions of the terms they use
   ▼  5b. Plain English: Gemma 4 E4B + Run 6 adapter rewrites each clause (training system
   │     prompt), checked (numbers, negations, contradiction, NLI coverage and support)
   ▼  6. Answer: Gemma 4 E4B, adapter off, answers the user's own question from the rewrites
   │     if every one passed its checks, otherwise from the clauses (+ the definitions)
   ▼  7. Check, against the clauses: no number of its own, nothing they contradict, every
   │     sentence backed, no exception in the found span left out
   ▼
reply = answer + the clauses (folded), each with section/page and "In plain English"
        (a number or contradiction: the clauses with a warning; weak backing or a missing
         exception: the answer with a note; the evidence doesn't answer it: the clauses)

"In plain English" under a clause shows its rewrite from step 5b at once, or makes it for a
clause the answer did not use. Step 5b is the default (ANSWER_FROM=rewrite).
```

The chat shows only that. Scores, checks, retrieval and timings stay on the server
(add `?debug=1` to an API call to get them).

## Run it

Like `deberta-docker/` and `gemma-eval-docker/`, this needs Docker Desktop with
GPU support, and it mounts models that are already on this machine (see
`docker-compose.yml`):

| Mount | From |
|---|---|
| DeBERTa model and `threshold.json` | `../deberta-docker/runs/deberta-v3-large-squad2_all0_syn0_neg3/` |
| Gemma adapter (Run 6) | `../outputs/e4b-r16-lr0.0002-e2-s42-syn/best/` |
| Gemma 4 E4B and the NLI model | `../gemma-training/.cache/huggingface/` (offline, nothing is downloaded) |

From this folder:

```powershell
docker compose build
docker compose up          # open http://localhost:8765 once the log says "Models ready" (about 2 minutes)
```

The page opens at once. The status pill turns green when the models have loaded.
With all three models loaded the GPU holds about 14 GB.
The port is 8765 because another local web server already uses 8000 on this
machine; set `APP_PORT` to change it.

From the command line, copy the contract into this folder first. The container
sees this folder as its working directory.

```powershell
docker compose run --rm jargonaut-app python ask.py contract.pdf "Can I cancel this early?"
docker compose run --rm jargonaut-app python ask.py contract.pdf --topic Insurance --json
docker compose run --rm jargonaut-app python ask.py contract.pdf --topic Insurance --plain   # Run 6's plain-English clause
docker compose run --rm jargonaut-app python ask.py contract.pdf          # interactive conversation
```

`LOAD_GEMMA=0` starts without Gemma. Replies then show the clauses only, and
keyword rules with NLI route the questions.

## How each step is done

| Step | What happens | Where it comes from |
|---|---|---|
| 1 Ingest | Text is rebuilt one paragraph per line, as in CUAD's text. Wrapped lines are rejoined, and running headers, footers and page numbers are removed, also where web pages printed to PDF (most EDGAR filings) leave them in mid-page; a sentence they cut is joined again. Page breaks and headings are kept as character offsets, so any span maps back to its page and section path. | New: `jargonaut/ingest.py` |
| 1 Chunk | Windows of 300 words with a 240-word stride | `make_chunks.py` of the data preparation, unchanged |
| 2 Route | Gemma, with its adapter switched off, picks one of 11 options (the 10 topics or "none of these") in a single forward pass. If the runner-up topic has at least 25% probability, the app asks which one was meant. | New: `jargonaut/router.py` |
| 3 BM25 | Query form B (category name + description), NLTK stopwords minus no/nor/not/without, Porter stemming, k1=1.5, b=0.75, one index per contract | `BM25_Retrieval_and_Evaluation.ipynb`, final setup |
| 4 DeBERTa | Full CUAD question with each chunk in 512-token windows (stride 128), top 20 start/end logits, spans up to 256 tokens. Score = best span − null score; accepted at ≥ 6.25. | `deBERTa_training.ipynb` `predict()` and the local run's `threshold.json` |
| 5 Expand | Whole paragraphs until 40 words, but only inside the span's section (between its heading and the next, also a numbered heading a PDF left inside a paragraph), then cut back to 300 words around the span. Heading text is left out; the section is cited separately. | The growth rule of `../gemma-training/scripts/02_build_pipeline_set.py`, which also built Run 6's training sources. `expand.section_clause_span` stops at section headings. |
| 5 Evidence | The best span and up to 2 more accepted ones (`ANSWER_MAX_CLAUSES`), each expanded as above; a clause overlapping one already taken is dropped. Up to 3 of the contract's own definitions of capitalised terms the clauses use (`"X" means ...`, `(the "X")`), one sentence each. | New: `jargonaut/answer.py` `find_definitions`, `definitions_for` |
| 6 Answer | Gemma 4 E4B with the Run 6 adapter switched off (as the router uses it), thinking off, greedy, ≤ 200 new tokens. The prompt (`ANSWER_SYSTEM`): answer in 1-3 short sentences in everyday words; Yes / No only for yes-no questions, Only if / It depends for conditional ones; keep every condition, exception, amount and date; digits for numbers; nothing that is not in the extracts; `NOT_IN_EXTRACTS` if they do not answer it. Three worked examples on invented clauses go before the question. | New: `jargonaut/answer.py`, `Simplifier.chat` |
| 6 Plain English (on request) | Run 6's rewrite of one quoted clause: `SYSTEM_PROMPT`, chat template with thinking off, 4-bit NF4, greedy, ≤ 512 new tokens | `../gemma-training/jargonaut/common.py` |
| 7 Check the answer | **Clauses shown instead** if the answer has a number no evidence text has, or a sentence the evidence contradicts (contradiction p > 0.5 and no entailment ≥ 0.5). **Shown with a note** if a sentence is entailed by no evidence text with ≥ 0.7, or the found span has an exception (except, unless, subject to ...) and the answer no exception wording. An opening Yes / No / It depends is taken off before NLI. | New: `checks.check_answer`. Each claim is scored against each evidence text separately, so nothing is cut to the NLI window. 0.7 is the same bar as below, not tuned. |
| 7 Check the plain-English clause | **Held back** if a number in the clause is dropped or one is added, a negation is lost, or the clause contradicts a sentence of the rewrite. **Shown with a note** if NLI coverage or support is below 0.7. Otherwise shown. | `../gemma-training/jargonaut/metrics.py`, extended in `checks.check_rewrite` to handle spelled-out figures ("Five Million Dollars ($5,000,000)"), number words like "eighteen" and "The exception is ...". 0.7 is the bar step 10 of the training scripts used for the "synthetic strict" set. |

The proposal also asks for "a lightweight dialogue" that "tracks the active
contract/topic for follow ups and requests clarification when needed".
`Conversation` in `jargonaut/pipeline.py` does this:

- It asks which topic was meant when two are close; a reply of "1", "2", a topic name or a
  button resolves it, and the answer step then answers the question first asked.
- "Anything else?" answers the same question from the next accepted clause the answer did not use.
- It lists the topics this contract has on "help", and suggests up to three of them (as buttons)
  after an upload and whenever a question is out of scope or finds nothing. A button sends its
  wording ("Can it be ended early without a reason?") as the question.

The topic still decides what evidence is searched for: BM25 and DeBERTa get the topic's
fixed CUAD question, because that is what they were tuned and trained on. The user's own
words go to the answer step.

## Tests and findings

```powershell
docker compose run --rm jargonaut-app python -m pytest -q tests          # 51 unit tests, no GPU
python eval/real_sample/ask_sample.py                                     # 140 questions on 10 real contracts, app running
```

What was measured, how, and how to rerun it is in [FINDINGS.md](FINDINGS.md). The
test on real contracts outside CUAD is in
[eval/real_sample/README.md](eval/real_sample/README.md). In short:

- **Parity:** the reused components give the saved outputs back exactly (6 of 6 parity checks).
- **Routing:** 96.4% of held-out test questions go to the right topic, and none in scope goes to a wrong one.
- **Reading PDFs:** this costs nothing measurable. The best span is on gold evidence for 81.9% of answerable test questions, against 82.2% on CUAD's own text.
- **Answers:** on CUAD's test PDFs, 95% are shown (19 of 380 held back or declined). They are a median 35 words, take 3.3 s, and read at grade 13 on average, against 19 for the clauses.
  - In a reading of 40 answers against the clauses each was given, 35 were right, 3 left out or blurred a condition and 2 were loose.
  - Model 2's plain-English clause, on request, is shown 84% of the time and reads at grade 8.
  - These figures are for answers read from the clauses. With the default setting the answer step reads Model 2's rewrite when it passes its checks. On 70 of those topics, that gives 91.4% shown, grade 12.9 and 14.3 s per question, against 92.9%, 13.8 and 3.2 s from the clauses ([eval/answer_inputs_2026-11-09](eval/answer_inputs_2026-11-09/README.md)).

## API

The page uses this JSON API, which another frontend can call too:

| Request | Returns |
|---|---|
| `GET /api/health` | `{"ready", "status", "error", "gemma", "calibrated"}` |
| `GET /api/topics` | the 10 categories with their display names |
| `POST /api/documents` (multipart `file`) | `doc_id`, `name`, `pages`, `topics_found` (the topics it has, with a suggested question and page; `null` while the models load) |
| `POST /api/documents/{doc_id}/ask` with `{"question": "..."}`, or `{"category": "Insurance"}` and an optional `"question"` (a suggestion's wording) | a reply (below) |
| `POST /api/documents/{doc_id}/simplify` with `{"evidence": "<id>"}` | Run 6's plain-English version of a quoted clause: `kind` (`answer` or `unchecked`), `rewrite`, `message`, `caution` |
| `DELETE /api/documents/{doc_id}` | forgets the contract |

A reply has a `kind`, which is one of:

- `answer`: `message` is the answer. `caution` may hold `answer_unverified` (a sentence the
  evidence does not clearly back), `answer_may_omit` (an exception in the found span the answer
  does not mention) or `unsure_clause` (calibrated probability under 0.8).
- `unchecked`: the answer did not pass its check, or the evidence does not answer the question;
  `message` says which, and the clauses are given instead
- `no_evidence`
- `out_of_scope`
- `clarify`: `options` holds the two topics
- `help`

The rest is `topic`, `evidence` (the clauses, best first: `id`, `clause`, `highlight`
(the span's position in the clause), `section` (heading path) and `pages`) and
`suggestions` (topics to offer next). The chat shows only the answer, with the clauses
folded under it; a held-back answer shows its clauses open.

With `?debug=1` a POST returns everything instead: for a reply, the question the answer
step was given, `answer` (also when held back), the `definitions` it was given (not shown
in the chat), `answer_checks` (`verdict`, `reasons`,
`claims`, `support` per claim), `confidence` (`score`, `threshold`, `probability`),
`retrieved` (the BM25 top 10), `route` and `timings`; for `/simplify`, `rewrite` also when
held back and `checks`; for an upload, words, chunks, headings, warnings and the outline.
The evaluation scripts use it.

Contracts are kept in memory until they have been unused for `CONTRACT_IDLE_MINUTES`
(least recently used first beyond 100).

## Files

| Path | Contents |
|---|---|
| `jargonaut/` | the pipeline: `ingest`, `chunking`, `router`, `retrieval`, `extractor`, `expand`, `answer`, `simplifier`, `checks`, `pipeline`, `config` |
| `app.py`, `static/index.html` | web app and chat page (no external resources) |
| `ask.py` | command line |
| `scripts/` | `check_parity.py`, `calibrate.py`, `eval_router.py`, `eval_end_to_end.py` (`--answers` for the answer step), `eval_fictional.py` |
| `tests/` | unit tests: ingestion of generated PDF/DOCX/TXT files, chunking, expansion, BM25, rules, both gates, definitions, the answer prompt, the dialogue |
| `eval/` | the router question set and results, `calibration.json` (read by the app), end-to-end results, `fictional/` (the fictional contracts, blinded, with gold labels, questions and results) and `real_sample/` (10 real contracts and a 140-question probe) |
| `FINDINGS.md` | what was measured: parity, routing, confidence, end to end |

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `APP_PORT` | 8765 | host port of the web app |
| `LOAD_GEMMA` | 1 | 0 = no Gemma: clauses only, rule + NLI routing |
| `NLI_COVERAGE_MIN` | 0.7 | NLI coverage and support below which a rewrite is shown with a note |
| `CONTRACT_IDLE_MINUTES` | 120 | how long an unused contract is kept in memory |
| `ANSWER_FROM` | rewrite | what the answer step reads: `rewrite` (Run 6's rewrite of each clause, used only when every one passes its checks; otherwise the clauses), `clause` (about 11 s faster per question) or `both` ([eval/answer_inputs_2026-11-09](eval/answer_inputs_2026-11-09/README.md)) |
| `ANSWER_PROMPT` | default | `plain` asks for sentences of at most 15 words and everyday words (same experiment) |
| `DEBERTA_RUN_DIR`, `ADAPTER`, `GRPPROJ` | sibling folders | where the models are |
| `DATA_PREP`, `EVIDENCE`, `CUAD_PDF` | sibling folders | data for `scripts/` only |

## Scope

- **Ten topics.** The ten CUAD topics are covered; any other question is out of scope, by design.
- **The answer step** is the base Gemma 4 E4B with a prompt and three worked examples; Run 6 is trained only to rewrite clauses. The topic's fixed CUAD question finds the clauses, so the answer is about the clause found.
- **Definitions** are found by pattern (`"X" means ...`, `(the "X")`) and cut at 80 words.
- **Checks** are rules plus NLI: the answer check judges each sentence against the evidence and catches an omission when it is an exception in the found span.
- **Speed.** A question takes about 14 s at the median (70 CUAD test topics) because Run 6 first rewrites the clause; with `ANSWER_FROM=clause` it takes about 3 s. Gemma runs in 4-bit with the adapter unmerged, one request at a time. The checks take about 0.1 s per question.
- **Files.** Scanned PDFs (no OCR) and legacy `.doc` files are refused with a message. Multi-column layouts are read in the order the PDF stores them. Word files show page numbers only when Word saved its page layout (`w:lastRenderedPageBreak`).
- **Router questions** were written by a language model.
- **Not legal advice.** The UI says so.
