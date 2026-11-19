"""Would answers read better if the answer step read Run 6's plain-English clause? (2026-11-09)

The idea: find the clause as now, have Run 6 rewrite it in plain English, then let Gemma
(adapter off) answer the question from that rewrite. This runs the answer step four times
on the same questions, clauses and definitions, changing only what it reads:

  clause        the clauses, as the app does now (config.ANSWER_FROM = "clause")
  plain_prompt  the clauses, with answer.ANSWER_SYSTEM_PLAIN: at most 15 words a sentence,
                everyday words (config.ANSWER_PROMPT = "plain")
  rewrite       Run 6's rewrite of each clause instead of the clause, whatever its check said
  both          each clause followed by its rewrite, whatever its check said

ANSWER_FROM = "rewrite" / "both" read the rewrites only when every one passes its checks,
and the clauses otherwise. Those "gated" results (rewrite_gated, both_gated) are derived
here: the rewrite / both answer where every rewrite passed, the clause answer elsewhere.
The first --confirm questions are also run through the gated code path to confirm that.

Every answer is checked against the contract's clauses (checks.check_answer), whatever the
answer step read. A gated or rewrite answer's time includes making and checking the rewrite.

The sample: --per-topic accepted topics per category, drawn with --seed from the accepted
topics of the 9 November run (eval/end_to_end/per_question.jsonl), each asked the
topic's suggested question, as a suggestion button asks it. Nothing here was tuned on it:
ANSWER_SYSTEM_PLAIN and the plain-English worked examples were written before the run.

    python scripts/compare_answer_inputs.py [--per-topic 7] [--seed 425] [--out eval/answer_inputs_2026-11-09]
"""
import argparse
import json
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from jargonaut.checks import fkgl
from jargonaut.config import ANSWER_MAX_CLAUSES, CATEGORIES, SUGGESTED_QUESTIONS, TOPIC_LABELS
from jargonaut.pipeline import Jargonaut, open_contract, where

APP = Path(__file__).resolve().parent.parent
RUN = APP / "eval" / "end_to_end"
PDF_ROOT = Path("/data/cuad_v1/full_contract_pdf")
ANY = ("pass", "flag", "fail")
ARMS = {    # run in this order: "rewrite" makes the rewrites, "both" reuses them
    "rewrite": dict(answer_from="rewrite", rewrite_verdicts=ANY),
    "both": dict(answer_from="both", rewrite_verdicts=ANY),
    "clause": dict(answer_from="clause"),
    "plain_prompt": dict(answer_from="clause", prompt="plain"),
}
REPORTED = ["clause", "plain_prompt", "rewrite", "both", "rewrite_gated", "both_gated"]


def mean(xs):
    return round(statistics.mean(xs), 2) if xs else None


def median(xs):
    return round(statistics.median(xs), 2) if xs else None


def outcome(a):
    ac = a.answer_checks or {}
    text = a.answer or ""
    verdict = ac.get("verdict")
    return {"verdict": verdict, "kind": a.kind, "answer": text, "read": a.answer_from,
            "words": len(text.split()) if verdict != "declined" else None,
            "fkgl": fkgl(text) if text and verdict != "declined" else None,
            "reasons": ac.get("reasons"), "caution": a.caution, "t_answer": round(a.timings.get("answer", 0), 2)}


def arm_summary(rows, arm):
    xs = [r["arms"][arm] for r in rows]
    v = Counter(x["verdict"] for x in xs)
    shown = [x for x in xs if x["verdict"] in ("pass", "flag")]
    fk = [x["fkgl"] for x in xs if x["fkgl"] is not None]
    words = [x["words"] for x in xs if x["words"] is not None]
    return {"n": len(xs), "pass": v["pass"], "flag": v["flag"], "fail": v["fail"], "declined": v["declined"],
            "shown": len(shown), "shown_pct": round(100 * len(shown) / len(xs), 1) if xs else None,
            "words_median": median(words), "words_mean": mean(words),
            "fkgl_mean": mean(fk), "fkgl_median": median(fk),
            "fkgl_shown_mean": mean([x["fkgl"] for x in shown if x["fkgl"] is not None]),
            "t_total_median": median([x["t_total"] for x in xs]), "t_total_mean": mean([x["t_total"] for x in xs])}


def paired(rows, arm, metric, base="clause", n=4000, seed=0):
    """Mean of (arm - base) over questions where both have the metric, with a bootstrap 95% interval."""
    diffs = [r["arms"][arm][metric] - r["arms"][base][metric] for r in rows
             if r["arms"][arm][metric] is not None and r["arms"][base][metric] is not None]
    if not diffs:
        return None
    rng = random.Random(seed)
    boot = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return {"n": len(diffs), "mean": round(statistics.mean(diffs), 2),
            "ci95": [round(boot[int(0.025 * n)], 2), round(boot[int(0.975 * n) - 1], 2)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-topic", type=int, default=7)
    parser.add_argument("--seed", type=int, default=425)
    parser.add_argument("--confirm", type=int, default=3, help="questions also run through the gated code path")
    parser.add_argument("--out", default="eval/answer_inputs_2026-11-09")
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    earlier = [json.loads(line) for line in open(RUN / "per_question.jsonl", encoding="utf-8")]
    pdf_names = {d["contract_id"]: d["pdf"] for d in map(json.loads, open(RUN / "documents.jsonl", encoding="utf-8"))}
    by_category = defaultdict(list)
    for r in earlier:
        if r.get("answer_verdict"):
            by_category[r["category"]].append(r)
    rng = random.Random(args.seed)
    sample = []
    for category in CATEGORIES:
        sample += rng.sample(sorted(by_category[category], key=lambda r: r["contract_id"]), args.per_topic)
    with open(out_dir / "sample.json", "w", encoding="utf-8") as f:
        json.dump([{"contract_id": r["contract_id"], "category": r["category"]} for r in sample], f, indent=1)
    pdfs = {p.name: p for p in PDF_ROOT.rglob("*") if p.suffix.lower() == ".pdf"}
    by_contract = defaultdict(list)
    for r in sample:
        by_contract[r["contract_id"]].append(r)
    print(f"{len(sample)} questions on {len(by_contract)} contracts", flush=True)

    system = Jargonaut()
    rows, skipped, t0 = [], [], time.time()
    for cid in sorted(by_contract):
        contract = open_contract(pdfs[pdf_names[cid]].read_bytes(), pdf_names[cid])
        for before in by_contract[cid]:
            category = before["category"]
            question = SUGGESTED_QUESTIONS[category]
            _, extraction = system.extraction_for(contract, category)
            if not extraction.accepted:
                skipped.append({"contract_id": cid, "category": category})
                continue
            spans = [extraction.best] + extraction.alternatives[:ANSWER_MAX_CLAUSES - 1]
            base = dict(category=category, topic=TOPIC_LABELS[category])
            got = {arm: system.answer_spans(contract, question, spans, extraction, base, **kw) for arm, kw in ARMS.items()}
            evidence = got["clause"].evidence
            made = [contract.rewrites[e["clause"]] for e in evidence]
            t_rewrite = round(sum(m["t_gemma"] + m["t_checks"] for m in made), 2)
            arms = {arm: outcome(a) for arm, a in got.items()}
            for arm, x in arms.items():
                x["t_total"] = round(x["t_answer"] + (t_rewrite if arm in ("rewrite", "both") else 0), 2)
            all_pass = all(m["checks"]["verdict"] == "pass" for m in made)
            for arm in ("rewrite", "both"):
                x = dict(arms[arm] if all_pass else arms["clause"])
                x["t_total"] = round(x["t_answer"] + t_rewrite, 2)    # the rewrite is made either way
                arms[arm + "_gated"] = x
            row = {"contract_id": cid, "category": category, "question": question,
                   "where": [where(e) for e in evidence], "clauses": [e["clause"] for e in evidence],
                   "definitions": [d["text"] for d in got["clause"].definitions or []],
                   "rewrites": [m["rewrite"] for m in made], "rewrite_verdicts": [m["checks"]["verdict"] for m in made],
                   "rewrite_reasons": [m["checks"].get("reasons") for m in made], "all_pass": all_pass,
                   "t_rewrite": t_rewrite, "fkgl_clause": fkgl(" ".join(e["clause"] for e in evidence)),
                   "fkgl_rewrite": fkgl(" ".join(m["rewrite"] for m in made)), "arms": arms,
                   # the clause arm should repeat the 9 November answer (greedy decoding)
                   "same_as_9_nov": (arms["clause"]["verdict"] == before["answer_verdict"]
                                     and (before["answer_verdict"] == "declined"
                                          or arms["clause"]["words"] == before["answer_words"]))}
            if len(rows) < args.confirm:
                row["confirm"] = {arm: system.answer_spans(contract, question, spans, extraction, base,
                                                           answer_from=arm).answer == arms[arm + "_gated"]["answer"]
                                  for arm in ("rewrite", "both")}
            rows.append(row)
            print(f"[{len(rows)}/{len(sample)}] {cid} {category}: rewrite {'/'.join(row['rewrite_verdicts'])} "
                  f"{t_rewrite:.1f}s | " + " | ".join(f"{arm} {arms[arm]['verdict']} "
                                                      f"{arms[arm]['fkgl'] if arms[arm]['fkgl'] is not None else '-'}"
                                                      for arm in ARMS)
                  + f" | {time.time() - t0:.0f}s", flush=True)

    with open(out_dir / "per_question.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "questions": len(rows), "skipped": skipped, "per_topic": args.per_topic, "seed": args.seed,
        "clause_arm_same_as_9_nov": sum(r["same_as_9_nov"] for r in rows),
        "gated_path_confirmed": [r["confirm"] for r in rows if "confirm" in r],
        "rewrites": {"verdicts": dict(Counter(v for r in rows for v in r["rewrite_verdicts"])),
                     "questions_all_pass": sum(r["all_pass"] for r in rows),
                     "t_rewrite_median": median([r["t_rewrite"] for r in rows]),
                     "t_rewrite_mean": mean([r["t_rewrite"] for r in rows]),
                     "fkgl_clause_mean": mean([r["fkgl_clause"] for r in rows]),
                     "fkgl_rewrite_mean": mean([r["fkgl_rewrite"] for r in rows])},
        "arms": {arm: arm_summary(rows, arm) for arm in REPORTED},
        "vs_clause": {arm: {"fkgl": paired(rows, arm, "fkgl"), "words": paired(rows, arm, "words")}
                      for arm in REPORTED if arm != "clause"},
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)

    # every question with its clauses, rewrites and the four answers, for reading
    lines = ["# Answers by input, 2026-11-09", "",
             "Verdicts are check_answer's against the clauses; the number after each verdict is the reading grade (FKGL).", ""]
    for n, r in enumerate(rows, 1):
        lines += [f"## {n}. {r['contract_id']} · {r['category']} · {r['question']}", ""]
        for w, c, rw, v in zip(r["where"], r["clauses"], r["rewrites"], r["rewrite_verdicts"]):
            words = c.split()
            lines += [f"**Clause** ({w}): {' '.join(words[:220])}{' ...' if len(words) > 220 else ''}", "",
                      f"**Rewrite** [{v}]: {rw}", ""]
        for arm in ARMS:
            x = r["arms"][arm]
            lines.append(f"- **{arm}** [{x['verdict']}, {x['fkgl'] if x['fkgl'] is not None else '-'}]: {x['answer']}")
        lines.append("")
    (out_dir / "answers.md").write_text("\n".join(lines), encoding="utf-8")

    print("\narm            shown  pass flag fail decl  words  FKGL mean (shown)  time median (mean)")
    for arm in REPORTED:
        s = summary["arms"][arm]
        print(f"{arm:14} {s['shown_pct']:5}% {s['pass']:4} {s['flag']:4} {s['fail']:4} {s['declined']:4}  "
              f"{s['words_median']:5}  {s['fkgl_mean']} ({s['fkgl_shown_mean']})  {s['t_total_median']} ({s['t_total_mean']})")
    print(json.dumps({k: summary[k] for k in ("clause_arm_same_as_9_nov", "gated_path_confirmed", "rewrites", "vs_clause")},
                     indent=1))


if __name__ == "__main__":
    main()
