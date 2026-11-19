# Claude Sonnet in Model 2's place: a reference comparison

**Not part of the app.** The course guidelines rule out LLM APIs in the system, and nothing here
changes the app or calls an API. Claude Sonnet was run as Claude Code agents (the `sonnet` agent
model, which reported itself as Claude Sonnet 5.5, `claude-sonnet-5-5`) to see how far Model 2
(Gemma 4 E4B, with and without the Run 6 adapter) is from a large model on the same jobs. Sonnet
is also the model whose rewrites Run 6 was trained on (`gemma-training/README.md`, step 10), so in
part this is the teacher against its student.

## How it was run

`scripts/sonnet_reference.py` builds the agents' inputs, checks their outputs and scores them.

- **Same task, same inputs, same kind of output.** Each Gemma job was given to Sonnet agents with
  Gemma's prompt word for word (`agent_briefs/` holds every brief). The router question set, the
  SimpLegal paragraphs, the CUAD clauses and the answer-step messages are byte-for-byte what Gemma
  was given. `prepare-gpu` re-ran extraction on the CUAD test PDFs and the fictional set: all 380
  accepted topics, their scores and the 100 fictional pairs are identical to the end-to-end runs.
- **Blind inputs.** The agents saw only their input file: no references, labels or Gemma outputs,
  shuffled, under neutral ids (`keys/` maps them back). They were told not to open any other file
  and not to write code to produce replies.
- **Scored like Gemma.** The app's own checks (`checks.check_rewrite`, `check_answer`, `declined`,
  FKGL), the training project's `05_evaluate.py` for SimpLegal, and `eval_router.py`'s scoring.
  Gemma's figures are its saved outputs on the same items, so every comparison is paired.
  Re-scoring Gemma's saved SimpLegal rewrites here reproduced the saved numbers exactly.

| Job | Items | Sonnet agents | Compared with |
|---|---|---|---|
| Route the question (letter only) | 220 router questions + 60 fictional-set questions | 1 | Gemma's option probabilities (the letter it ranks first; the app's decision gives the same counts here) |
| Rewrite a paragraph | 40 SimpLegal test + 20 validation paragraphs | 2 | Zero-shot Gemma, Run 6 and Runs 1-2 (`05_evaluate.py`) |
| Rewrite a CUAD clause | the clause behind each of the 380 accepted topics (379 distinct clauses) | 8 | Run 6's rewrites of the same clauses |
| Answer the topic's suggested question from its clauses | 380 topics | 4 | Gemma's answers (clause input) |
| Answer from Sonnet's own rewrites where all pass (the app's default) | 70-topic sample of `answer_inputs_2026-11-09` (54 read rewrites) | 1 | Gemma's `rewrite_gated` arm |
| Answer the fictional-set questions Sonnet routed right | 30 | 1 | Gemma's fictional run |

## Results

### Routing

| Questions | Gemma (app) | Sonnet |
|---|---|---|
| Router dev set (110) | 109 | 109 |
| Router test set (110) | 106 | 109 |
| ... in scope, right topic (80) | 79 | 79 |
| ... out of scope, rejected (30) | 27 | 30 |
| Fictional set, in scope (40) | 38 | 38 |
| Fictional set, out of scope (20) | 19 | 20 |

- No in-scope question went to a wrong topic with either model.

### Rewriting SimpLegal paragraphs (test, 40)

Means from `05_evaluate.py` (`simplegal_scoring/metrics/simplegal/summary.md`):

| System | SARI | Grade (FKGL) | Length vs source | Numbers kept | Numbers not in source | Negation kept | NLI support | NLI coverage |
|---|---|---|---|---|---|---|---|---|
| Zero-shot Gemma | 47.8 | 8.4 | 0.79 | 0.77 | 0.06 | 0.90 | 0.90 | 0.77 |
| Run 6 (Model 2) | 41.5 | 9.7 | 0.82 | 0.81 | 0.03 | 1.00 | 0.96 | 0.84 |
| Sonnet | 41.2 | 12.2 | 0.95 | 0.89 | 0.10 | 0.97 | 0.98 | 0.99 |

- Against zero-shot (paired bootstrap), Sonnet's coverage (+0.22), support (+0.08), number recall
  (+0.12) and length (+0.16) are higher and its grade is 3.8 higher, all significant; SARI is 6.6
  lower, about the same as Run 6's gap, because SARI rewards the human references' cuts.
- **Why Sonnet reads harder here: sentence length.** Sonnet writes 21.8 words a sentence, against
  15.4 for Run 6 and zero-shot. Its words are as long as Run 6's (1.63 syllables a word; zero-shot
  1.52), which is the word length Run 6 learned from Sonnet-written targets (`readability.json`).
- "Numbers not in source" is mostly number words: Sonnet writes "two documents" where the source
  lists two, and the check counts "two" as a new quantity.
- Validation (20): Sonnet SARI 40.8, grade 11.8, coverage 0.97, length 0.93.

### Rewriting the 380 CUAD clauses

| | Run 6 (Model 2) | Sonnet |
|---|---|---|
| Shown (passed, or passed with a note) | 83.7% (258 + 60) | 82.4% (304 + 9) |
| Passed every check | 67.9% | 80.0% |
| Held back | 62 | 67 |
| Numbers kept, none added | 97.1% | 90.3% |
| Negation kept (clauses with one) | 94.8% | 95.9% |
| NLI coverage, mean | 0.87 | 0.96 |
| Reading grade, mean (clauses: 19.2) | 8.3 | 9.8 |
| Length, rewrite / clause | 0.85 | 0.95 |

- Paired: grade +1.5 [+1.3, +1.8], coverage +0.10 [+0.08, +0.12], shown -1.3 points [-6.3, +3.4]
  (not significant). Sonnet passes more clauses in 8 of the 10 topics (not Termination For
  Convenience or Insurance).
- **What holds Sonnet's rewrites back is mostly the checks.** Of its 69 held back (379 distinct
  clauses), 36 fail only the number check, 28 of them only because the rewrite introduces a list
  with "in two cases" or "two things". The other holds are NLI contradictions (23) and lost
  negations (12): all 13 read (7 and 6) keep the meaning, for example "without regard to conflicts
  of law" rewritten as "rules about which state's law to use are ignored". Of Run 6's 62 holds, 11
  changed a number, 14 lost a negation and 38 failed only the contradiction check.
- Sentence length again: on the 82 clauses of the 70-topic sample, Sonnet writes 17.8 words a
  sentence against Run 6's 13.3, with slightly shorter words (1.60 against 1.63 syllables).

### Answers on the CUAD test PDFs (380 topics, from the clauses)

| | Gemma (adapter off) | Sonnet |
|---|---|---|
| Shown | 95.0% (289 + 72 with a note) | 95.8% (313 + 51 with a note) |
| Held back by the check | 11 | 14 |
| Declined ("the clause does not say") | 8 | 2 |
| Words, median | 35 | 33 |
| Reading grade, mean | 12.8 | 12.7 |

- Paired differences are all small and not significant: shown +0.8 points [-1.8, +3.7], grade
  -0.1 [-0.5, +0.4], words -0.9 [-2.5, +0.7].
- 12 of Sonnet's 14 holds are NLI contradictions on answers that open with "Only the Company can."
  or "Only with the other party's consent.": the check strips an opening Yes / No / It depends
  before scoring, but not "Only ...". Two answers comment on the extract ("the dates are blank in
  the extract"), which the prompt rules out.

**Reading the first 40 side by side** (the same 40 as in `FINDINGS.md`; read by a Claude model). Item numbers
are positions in `../end_to_end/examples.json`.

- Gemma: 35 right. 3 leave out or blur a condition (#2 "agree in writing" without "to extend", #8
  drops "during the term", #24 drops "not unreasonably withheld"); 2 are loose (#5 says "either
  party can end the Agreement", where the clause only says it may be ended as set out below; #19
  "an indefinite period" becomes "forever"). 5 of its 8 transfer answers open with "No" where the
  answer is "only with consent" (#7, #24, #26, #31, #36).
- Sonnet: 39 right, often with one more condition than Gemma gives. 1 ties a merger exception,
  which the second extract gives for the License Rights, to assigning the whole Agreement (#38).
  Its transfer answers open "Only with ...", as the prompt asks.
- Neither says anything the clauses contradict.

### Answers from the rewrites (the app's current default), 70-topic sample

| | Gemma | Sonnet |
|---|---|---|
| Topics where every rewrite passed, so the answer read them | 47 | 54 |
| Shown | 91.4% (64) | 90.0% (63) |
| Reading grade, mean | 12.9 | 13.0 |

### The fictional contracts, end to end (60 questions)

| | Gemma | Sonnet |
|---|---|---|
| In scope, routed right | 38 / 40 | 38 / 40 |
| Out of scope, rejected | 19 / 20 | 20 / 20 |
| Right evidence | 30 / 40 | 30 / 40 |
| Answers shown | 27 / 30 (2 held back; 1 declined) | 30 / 30 (3 with a note) |
| Reading grade, mean | 10.9 | 12.4 |

## What it shows

- **Routing and answering are not where Model 2 falls short.** On the app's checks, Gemma's
  answers are as often shown, as long and as easy to read as Sonnet's. The differences show up only
  when the answers are read: Gemma more often drops a condition or opens with the wrong Yes / No.
- **Rewriting is where the large model differs**, and not in the direction of easier reading:
  Sonnet keeps nearly all of each clause (coverage 0.96 to 0.99) and writes longer sentences, so it
  reads 1.5 to 2.4 grades harder than Run 6. Run 6 sits between zero-shot Gemma and Sonnet on
  completeness, and took Sonnet's long words from its training targets.
- **The checks hold back a similar share for both models** (near 17%), mostly on number words, negations rephrased without "not" and short sentences.

## Notes on the comparison

- **Agents are not API calls.** Each agent saw many items in one context with Claude Code's own
  instructions around the brief, could see its earlier replies, and had no token limit. Gemma saw
  each item alone, decoded greedily, with 512 (rewrite) or 200 (answer) new tokens at most.
  Agents' replies are not repeatable run to run.
- **No timing or cost comparison.** Agents ran in batches; nothing here measures Sonnet's speed.
- **Who wrote the test data.** The router questions and the fictional-set questions and labels were
  written by Claude agents, which may favour a Claude model.
- The checks measure faithfulness proxies, not legal correctness.

## Files

| Path | Contents |
|---|---|
| `agent_briefs/`, `agent_inputs/`, `agent_outputs/` | what each agent was told and given, and what it wrote |
| `keys/` | neutral ids back to the original items (not shown to the agents) |
| `cuad_items.jsonl`, `fictional_items.jsonl` | the evidence the answer step reads, re-extracted |
| `router.json`, `router_routes.json` | routing results, both models, with every miss |
| `simplegal_scoring/` | `05_evaluate.py` inputs (Gemma's saved predictions + Sonnet's) and its `metrics/` |
| `cuad_rewrite_checks.jsonl`, `cuad.jsonl` | every Sonnet rewrite and answer with its checks, next to Gemma's figures |
| `sample70.jsonl`, `fictional.jsonl` | the rewrite-input sample and the fictional set, both models |
| `summary.json`, `readability.json` | the figures above |

## Re-run

```powershell
python scripts/sonnet_reference.py prepare-host                                        # router + SimpLegal inputs
docker compose run --rm jargonaut-app python scripts/sonnet_reference.py prepare-gpu   # CUAD + fictional evidence and inputs
# run one agent per agent_briefs/*.md (the brief is the whole prompt), then:
python scripts/sonnet_reference.py check
python scripts/sonnet_reference.py fictional-task        # after the router agent
docker compose run --rm jargonaut-app python scripts/sonnet_reference.py score
python scripts/sonnet_reference.py sample-task           # after the CUAD rewrites are scored; then its agent, then score again
docker compose run --rm jargonaut-app python scripts/sonnet_reference.py readability
```

SimpLegal is scored with the training project's own script, with its folders mounted so nothing in
`gemma-training/` changes:

```powershell
docker run --rm --gpus all -v E:\CS425\grprepo\gemma-training:/workspace:ro -v <this folder>\simplegal_scoring:/workspace/outputs -v E:\CS425\Grpproj\.cache:/hf-cache:ro -e HF_HOME=/hf-cache/huggingface -e HF_HUB_OFFLINE=1 jargonaut:latest python scripts/05_evaluate.py --testset simplegal --baseline zeroshot-e4b
```
