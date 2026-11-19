# What the answer step reads: an experiment

The answer step (`jargonaut/answer.py`) gives Gemma, with the Run 6 adapter off, the
clauses DeBERTa found and asks it to answer the question. Its answers read at about grade
13, against grade 8 for Run 6's plain-English rewrites. The question was whether answers
would read better if the answer step read Run 6's rewrite first: find the clause, rewrite it,
then answer from the rewrite.

**Result:**
- **Reading from the rewrite barely helps,** and each question takes about 11 s longer.
- **A prompt for shorter sentences and everyday words** halves the reading grade at no cost in
  time, but its answers leave out conditions more often.
- **Default:** the gated rewrite-first design (`ANSWER_FROM=rewrite`, `rewrite_gated` below),
  with the original prompt (`ANSWER_PROMPT=default`). The checks take about 0.1 s per question.

## Set-up

- **Sample:** 70 accepted topics from the CUAD test PDFs, 7 per topic. They were drawn with
  seed 425 from the 380 accepted topics of the end-to-end run
  (`eval/end_to_end/`), across 44 contracts.
- **Question:** each was asked its topic's suggested question, as a suggestion button asks it.
- **Arms:** the same question, clauses and definitions went to the answer step four times.
  Only what it read changed:

| Arm | What the answer step read |
|---|---|
| `clause` | the clauses |
| `plain_prompt` | the clauses, with `ANSWER_SYSTEM_PLAIN`: sentences of at most 15 words, everyday words, plainer example answers |
| `rewrite` | Run 6's rewrite of each clause instead of the clause, whatever its check said |
| `both` | each clause followed by its rewrite, whatever its check said |
| `rewrite_gated`, `both_gated` | as above, but only when every rewrite passed its checks; otherwise the clauses. This is what `ANSWER_FROM=rewrite` / `both` do. |

- **Checks:** every answer was checked against the clauses, whatever the answer step read.
- **Times:** they include making and checking the rewrite where one was needed.
- **Prompt:** `ANSWER_SYSTEM_PLAIN` and the plain-English worked examples were written before the run.
- **Sanity checks:**
  - The `clause` arm repeated the end-to-end answer for all 70 questions.
  - For the first 3 questions, the gated code path gave the same answers as the derived
    `_gated` results.

## Results

| Arm | Shown | As written / with a note | Held back | Declined | Words, median | Reading grade, mean | Seconds per question, median |
|---|---|---|---|---|---|---|---|
| `clause` | 65 (92.9%) | 45 / 20 | 3 | 2 | 36.5 | 13.8 | 3.2 |
| `plain_prompt` | 62 (88.6%) | 46 / 16 | 7 | 1 | 24 | **7.1** | **2.2** |
| `rewrite` | 64 (91.4%) | 48 / 16 | 5 | 1 | 39 | 12.3 | 14.8 |
| `both` | 65 (92.9%) | 50 / 15 | 4 | 1 | 41 | 13.9 | 14.3 |
| `rewrite_gated` | 64 (91.4%) | 47 / 17 | 6 | 0 | 36.5 | 12.9 | 14.3 |
| `both_gated` | 64 (91.4%) | 49 / 15 | 5 | 1 | 42 | 13.9 | 13.9 |

Change in reading grade against `clause`, on the same questions (paired mean, bootstrap 95% interval):

| Arm | Reading grade | Words |
|---|---|---|
| `plain_prompt` | **-6.7** [-7.8, -5.7] | -15.3 [-19.9, -11.0] |
| `rewrite` | -1.6 [-2.5, -0.7] | -0.6 [-4.3, +3.0] |
| `rewrite_gated` | -0.9 [-1.6, -0.3] | -1.3 [-4.2, +1.3] |
| `both` | +0.1 [-0.7, +1.0] | +4.2 [+0.2, +8.4] |
| `both_gated` | +0.1 [-0.5, +0.6] | +2.9 [-0.2, +6.5] |

**The rewrites:**
- There were 82 clauses: 58 rewrites passed, 14 were flagged and 10 failed.
- Every rewrite passed for 47 of the 70 questions.
- A rewrite and its check took 10.6 s at the median (mean 12.4 s).
- The clauses read at grade 21.2 on average, the rewrites at 8.7.

## What this means

- **Reading the rewrite first gains little for its time.** The reading grade drops by 0.9
  (gated) to 1.6 (ungated), and each question takes about 11 s longer. It is the default,
  in the gated form (see Result). Gemma's answers read hard
  mostly because of how it answers: long sentences that carry every condition. The
  vocabulary of the input matters less. Giving it the clause and the rewrite together
  changes nothing.
- **The plainer prompt** halves the reading grade (13.8 to 7.1) and is faster, but capping
  sentences at 15 words makes it leave out conditions more often, and the answer check judges
  only what is said.

## Files

- `sample.json`: the 70 (contract, topic) pairs
- `per_question.jsonl`: per question, the clauses, rewrites and their verdicts, and every
  arm's answer, verdict, words, reading grade and time
- `summary.json`: the tables above
- `answers.md`: every question with its clauses, rewrites and the four answers, for reading

To run it again (about 35 minutes on the RTX 3090; stop the app first, since a second Gemma
does not fit on the GPU):

```
docker compose run --rm jargonaut-app python scripts/compare_answer_inputs.py --out eval/answer_inputs_2026-11-09
```
