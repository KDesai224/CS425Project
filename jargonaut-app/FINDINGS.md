# Jargonaut app: findings

This is what was measured on the app in this folder, the whole pipeline
described in [README.md](README.md). It covers five things:

- whether the reused components are unchanged
- how well questions are routed
- whether the confidence score can be trusted
- how the whole pipeline does on CUAD's own PDF files of the test contracts
- how it does on the team's fictional test contracts (`docs/test-data/`)

Every threshold was fixed before the test runs.

## End-to-end results with the answer step

Both end-to-end evaluations were run with the app as described in the README. The results are in
`eval/end_to_end/` and `eval/fictional/`. No threshold was tuned on either run.

The answer figures below were measured with the answer step reading the clauses. With the
default `ANSWER_FROM=rewrite` (Run 6's rewrite of each clause when every rewrite passes its
checks, the clauses otherwise), 70 of the same topics gave 91.4% shown, reading grade 12.9 and
14.3 s per question ([eval/answer_inputs_2026-11-09](eval/answer_inputs_2026-11-09/README.md)).

### CUAD test PDFs (102 contracts, 1,020 questions)

Extraction: all 1,020 accept/abstain decisions and spans match the saved Model 1 run: precision 97.4%, recall 83.5%, span hit 81.9%, and gold in BM25's top 10 for
90.1% of answerable questions.

For each of the 380 accepted topics, the answer step was asked that topic's suggested
question ("Which law applies?", "Can it be ended early without a reason?", ...), as a
suggestion button asks it:

| Answers | |
|---|---|
| Shown as written | 289 (76.1%) |
| Shown with a note (a sentence backed below 0.7, or an exception in the span left out) | 72 (18.9%) |
| Held back: a number not in the clause, or a contradiction | 11 (2.9%) |
| Declined: the clause does not answer the question | 8 (2.1%) |
| Shown, where the span is on gold evidence | 348 of 363 (95.9%) |
| Words, median (mean) | 35 (38.8); the clauses: 74 |
| Reading grade (FKGL), mean (median) | 12.8 (12.4); the clauses: 19.2 (18.1) |
| Seconds per answer, median (mean) | 3.3 (3.6) |

Model 2's plain-English clause, which the app makes on request:

| | Result |
|---|---|
| Shown | 83.7%: 258 as written, 60 with a note; 62 held back |
| Numbers kept, none added | 97.1% |
| NLI coverage, mean | 0.87 |
| Reading grade, clause → rewrite (means) | 19.2 → 8.3 |
| Seconds per rewrite, mean | 10.4 |

**What the user reads.** The reply is the answer if it is shown, and the clause otherwise.
Its reading grade averages 13.1 (median 12.8), and 95% of replies are in plain English.

**Reading 40 answers.** The first 40 accepted topics, read against the clauses each answer was
given (the side-by-side reading is in
[eval/sonnet_reference_2026-11-18/README.md](eval/sonnet_reference_2026-11-18/README.md)).
- 35 answer the question correctly.
- 3 leave out or soften a condition.
- 2 are loosely worded.
- None is wrong.

### The fictional contracts

- **Extraction is unchanged:** precision 19/19, recall 19/28, no trap sentence accepted,
  and each contract's own clause found 10 times out of 10.
- **Through the app, 60 questions:**
  - **Routing:** 38 of 40 in-scope questions went to the right topic.
  - 19 of 20 out-of-scope questions were rejected, and 30 of 40 got the right evidence.
  - **Answers, 30 in all:**
    - 23 shown as written, 4 with a note, 2 held back, 1 declined.
    - The two held back were scored by NLI as contradictions. One was "The first year
      ends on March 31, 2028." against "The initial term begins April 1, 2027 and ends March
      31, 2028."
  - **Speed:** 1.9 s per question, against 4.9 s when the reply was a rewrite.

### Routing after the wording change

Test 106/110 (96.4%), dev 109/110.

## Summary

- **The reused components are unchanged.** All six parity checks give the
  saved outputs back exactly, including DeBERTa's 1,020 test answers.
- **Routing works.** Gemma, with its adapter off, routes 97.3% of 110 held-out
  test questions correctly. No in-scope question goes to a wrong topic, and
  28 of 30 out-of-scope questions are rejected. The keyword + NLI fallback
  gets 76.4%.
- **The confidence score is calibrated.** After Platt scaling on validation,
  the expected calibration error on test is 0.039, and 95.3% of accepted
  answers are real evidence.
- **Reading the PDF costs nothing measurable.** On the 102 test PDFs, the best
  span is on gold evidence for 81.9% of answerable questions, against 82.2%
  on CUAD's own text. Every accepted answer has a section and a page.
- **On the team's fictional contracts, nothing false is accepted.** Over 100
  contract × topic pairs, precision is 19/19 and no trap sentence is accepted,
  and each contract's own clause is found 10 times out of 10 (recall 19/28).

## The reused parts are unchanged

`scripts/check_parity.py` re-runs each component against the saved
outputs. All six checks pass:

| Check | Result |
|---|---|
| The 10 CUAD questions in `config.py` vs `qa.jsonl.gz` | 5,100 rows, 0 mismatches |
| Chunking every contract vs the saved `chunks.jsonl.gz` | 510 contracts, 16,824 chunks, all identical |
| BM25 top 10 vs `bm25_top10_{train,val,test}.jsonl.gz` | 5,090 questions, same chunks in the same order, same scores to 4 decimals |
| DeBERTa vs the local run's `test_preds.jsonl` | 1,020 test questions, 0 accept/abstain disagreements, 0 different spans, largest score difference 0.0000 |
| Reused Gemma-training code (prompt, output cleanup, number/negation/NLI checks, clause expansion) | 20 definitions, character-identical |
| Clause expansion with offsets vs the original function | 4,260 gold spans, same passage every time |

```powershell
docker compose run --rm jargonaut-app python scripts/check_parity.py      # about 7 minutes
```

## Routing (step 2)

CUAD has no user questions, so a separate agent wrote 220 of them from the 10
category descriptions alone, without seeing the router
(`eval/router_questions.jsonl`):

- **In scope:** 16 per topic, written the way non-lawyers type, many avoiding
  the topic's keyword.
- **Out of scope:** 60 questions. 40 are near-misses about other contract
  topics (late fees, indemnities, termination for breach, non-solicitation…)
  and 20 are unrelated to the contract.
- **Split:** 110 dev / 110 test. The router was designed on dev and run on
  test once.

| Router | Dev accuracy | Test accuracy | Test: in-scope routed right | Test: out-of-scope rejected |
|---|---|---|---|---|
| **Gemma multiple choice (the app's)** | 98.2% | **97.3%** | 79 / 80 (none to a wrong topic) | 28 / 30 |
| Keyword rules + zero-shot NLI (fallback without Gemma) | 83.6% | 76.4% | 57 / 80 (22 wrongly rejected) | 27 / 30 |

- **Methods tried on dev:** zero-shot NLI with three hypothesis wordings (61–76%), rules + NLI (82%), and Gemma multiple choice (93% at first, 98% after one round of option wording on dev).
- **Why NLI routing is weak:** questions are not statements, so the NLI model gave "which state's courts would I have to go to?" a Governing Law entailment of 0.002.
- **Cost:** routing with Gemma takes about 0.2 s and no extra memory.

```powershell
docker compose run --rm jargonaut-app python scripts/eval_router.py --split test --errors
docker compose run --rm jargonaut-app python scripts/eval_router.py --split test --fallback
```

## Confidence (step 4)

DeBERTa's score is a logit margin (accepted at ≥ 6.25), which a user cannot
read. `scripts/calibrate.py` fits Platt scaling on the validation split, the
split the threshold was tuned on. The fitted value is the probability that the
best span overlaps gold evidence, with unanswerable questions counted as misses.
The mapping is monotone, so no accept/abstain decision changes.

- **Fit:** P = 1 / (1 + e^-(0.326·score − 1.012)), which gives 0.74 at the threshold.
- **On test:** expected calibration error 0.039, Brier score 0.045.
- **Accepted answers on test:** 95.3% are real evidence, against a mean predicted 92.8%.
- **Labels:** the UI calls only a confidence ≥ 0.8 "High".

```powershell
docker compose run --rm jargonaut-app python scripts/calibrate.py         # writes eval/calibration.json
```

## End to end on the CUAD test contracts' PDFs

`scripts/eval_end_to_end.py` runs steps 1 and 3–7 on CUAD's own PDF files of the
102 test contracts, read the way an upload is read, for all 10 categories. That
is 1,020 questions, 443 of them with gold evidence. Routing is left out, since
CUAD has no user questions (see above). Gold spans are offsets into CUAD's
text, so they are found again in the app's text by matching letters and digits
only. No threshold was tuned on this run.

### Steps 1 to 5

| Step | Measure | Result |
|---|---|---|
| 1 Ingest | Words, relative to CUAD's text of the same contract | 98.9% (CUAD's text keeps the page numbers of 49 of these contracts and EDGAR's "Source:" lines of 35) |
| | Gold evidence spans found again in the app's text | 813 / 815 |
| | Contracts with headings found | 102 / 102 (68 headings on average) |
| | Time per contract | 0.06 s on average; the slowest took 0.33 s (106 pages), not counting a one-off 1 s start-up on the first file |
| 3 BM25 | Answerable questions with a gold span inside the top 10 chunks | 90.1% |
| 4 DeBERTa | Accepted answers that have gold evidence (precision) | 97.4% |
| | Answerable questions accepted (recall) / with the best span on gold evidence | 83.5% / 81.9% |
| 5 Expand | Accepted answers with a section path / with page numbers | 100% / 100% |

- **Reading the PDF costs nothing measurable.** On CUAD's text the same model
  (the DeBERTa run's own test predictions) gets precision 97.4%, recall 84.0% and
  span hit 82.2%, and 1,004 of the 1,020 accept/abstain decisions are the same.

```powershell
docker compose run --rm jargonaut-app python scripts/eval_end_to_end.py --gemma-contracts -1   # about 80 minutes
```

## The fictional contract test set

The team's `test` branch adds ten invented one-page contracts
(`Fictional_Contract_Test_Set/`), each written around one of the 10 topics.
They come without answers. Their README says they are for demonstration, not a
substitute for held-out CUAD evaluation. The set is small: one of its 28
answerable pairs moves recall by 3.6 points, so counts are given with the rates,
and the brackets are 95% Wilson intervals.

### How it was run

- **Blind:** the PDFs are read as `doc_a.pdf` … `doc_j.pdf`, in shuffled order
  (`eval/fictional/blind_map.json`).
- **Gold labels came before any model ran.** All 100 contract × topic pairs were
  labelled, not just each contract's own topic, following a written guide
  (`eval/fictional/labeling_guide.md`).
  - Under the guide, a sentence that only denies a topic is not evidence. Examples
    are "There is no automatic renewal" and a "nonexclusive license". Such
    sentences are listed as near-misses: the set's traps.
  - Two annotators labelled independently. Both were Claude agents, not people.
    The second saw only the guide and the contracts' text.
  - They made the same call on all 100 pairs (28 with evidence, Cohen's κ = 1.0),
    and their quoted evidence overlaps on all 28.
  - In 2 pairs one quoted more than the other, and `gold.jsonl` keeps both quotes.
  - The label files were hashed before the run (`frozen.sha256`).
- **Settings:** the app's own, unchanged (accept at a score of 6.25).
- **Retrieval is not tested.** Each contract is about 400 words, which makes 2
  chunks, so BM25's top 10 is always the whole contract. The set tests DeBERTa
  and its decision to answer or abstain.

### Extraction: 100 contract × topic pairs

The full CUAD question for each topic, scored as in `deBERTa_training.ipynb`
section 8:

| Measure | Fictional set | CUAD test PDFs (above) |
|---|---|---|
| Precision: accepted answers that are evidence | **100%** (19/19) [83–100%] | 97.4% |
| Recall: answerable pairs accepted | **67.9%** (19/28) [49–82%] | 83.5% |
| Span hit | 67.9% (19/28) | 81.9% |
| Exact match / token F1 (abstentions score 0) | 64.3% / 66.3% | |
| Answerability average precision | 0.995 | |

- **Each contract's own clause: 10 of 10 found**, all on the gold sentence.
- **No false accepts.** None of the 72 pairs without evidence was accepted,
  including the 26 that have a trap sentence. The highest score among them was
  −2.28, far below 6.25.
- **Every miss is an abstention on the right sentence.** For all 28 answerable
  pairs, the best span is the gold sentence; the 9 misses are scores below the threshold.
- **By topic:**
  - Governing Law: 2/10.
  - Expiration Date: 8/9.
  - Termination For Convenience: 2/2.
  - Every other topic: 1/1.
- **Topics a contract mentions in passing** are found 9 times out of 18.

### Questions through the whole app

The second annotator also wrote 60 plain-English questions (`questions.jsonl`):

- For each contract, 4 about topics the contract covers and 2 out of scope: one
  about something else in the contract (fees, warranty, confidentiality), one
  unrelated.
- Each question goes through the router, extraction, the Gemma rewrite and the
  checks, as in the app.
- When the router asks which topic was meant, the right one is picked, as a user
  would.

| Measure | Result |
|---|---|
| In-scope questions routed to the right topic | 39 / 40 (1 after a clarification) |
| Out-of-scope questions rejected | 19 / 20 |
| In-scope questions shown the right evidence | 31 / 40: 8 governing-law abstentions, 1 routing miss |
| Rewrites that pass all three checks (distinct clauses) | 16 / 19 |
| Time per question | mean 4.9 s, longest 17.2 s |

- **The 3 rewrites held back** have NLI coverage just under 0.7 (two) or fail the numbers check (one).

### Scope of this set

- It has ten contracts by one author, with one target clause each: a sanity
  check, not a benchmark.
- Both annotators and the question writer were language-model agents.

```powershell
docker compose run --rm jargonaut-app python scripts/eval_fictional.py            # about 8 minutes with model loading; --no-gemma for extraction only
```

## Where the numbers come from

- **Saved results:**
  - `eval/router_results_{gemma,fallback}_{dev,test}.json`
  - `eval/calibration.json`
  - `eval/end_to_end/`: `summary.json`, `per_question.jsonl`, `documents.jsonl`, and `examples.json` with the first 40 answers in full (`answer_step`)
  - `eval/fictional/`:
    - inputs: the blinded PDFs, `blind_map.json`, `labeling_guide.md`, `gold_a.jsonl`, `gold_b.jsonl`, `gold.jsonl`, `questions.jsonl` and `frozen.sha256`
    - results: `summary.json`, `per_pair.jsonl`, `per_question.jsonl` and `documents.jsonl`
  - Commands:
    - `scripts/eval_end_to_end.py --gemma-contracts -1 --answers --out eval/end_to_end` (about 95 minutes)
    - `scripts/eval_fictional.py --dir eval/fictional` (about 8 minutes)
    - Stop the app first, because a second Gemma does not fit on the GPU.
- **The reading of 40 answers** is of `answer_step` in `eval/end_to_end/examples.json`.
- **Parity table:** what `scripts/check_parity.py` prints. It saves no file; rerun it to regenerate the table.
- **Run 6's scores:** `../gemma-training/outputs/metrics/simplegal_val/summary.md`.
- **Coverage of the synthetic pairs:** `../gemma-training/TRAINING_PROGRESS.md`.
