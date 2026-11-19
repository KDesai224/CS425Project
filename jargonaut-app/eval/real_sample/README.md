# Real-contract sample (frontend and pipeline testing)

Ten real contracts for trying the app the way a user would. None of them was used to train the
extractor or the simplifier:

- `01`-`08`: NDAs from the ContractNLI **test** split (CC BY 4.0), as the PDFs their owners
  published (companies, a museum, a university, government bodies). Gemma's synthetic training pairs
  came from ContractNLI's train and dev splits only. CUAD has almost no NDAs, so these are a new
  contract type for DeBERTa.
- `09`-`10`: two CUAD **test** contracts, as in-distribution controls.

`sources.json` gives each file's origin and URL. There are no gold labels: this is a probe set,
not a benchmark.

## Re-run

With the app running (`docker compose up -d` in `jargonaut-app/`):

```powershell
python eval/real_sample/ask_sample.py            # 140 questions, about 20 minutes
```

It asks every contract the same 14 questions (10 topics in everyday words, including the UI's two
examples, and 4 typical NDA questions outside the 10 topics) and writes one JSON line per question.

## Results

- `results.jsonl`: the 140 answers from the app as described in the README
  (the reply is an answer to the question, from the accepted clauses and their definitions).
- `deberta_spans.json`: DeBERTa only, every contract x topic, with the best
  distinct spans and their scores.

Summary of the final run:
- Routing: all 100 in-scope questions went to the expected topic, and all 40 NDA questions
  outside the 10 topics were rejected as out of scope.
- 26 replies carry a clause; 24 are shown as answers (1 with a note) and 2 show the clause instead.
- Answers: median 20 words, reading grade 11.0, 4.0 s per question.
- Of the 24 answers, 21 answer the question correctly and directly, 2 answer part of it and
  1 describes the other party's limit.
