"""Ask every contract in pdfs/ the same 14 questions through the running app's API.

    python ask_sample.py [results.jsonl]        (app at http://127.0.0.1:8765, or set JARGONAUT_URL)

Each question gets a fresh upload, so the answers are independent. A clarification is
answered with the expected topic, as scripts/eval_fictional.py does. The app keeps only
the last 20 uploads, so contracts open in the browser are forgotten while this runs.
Results already in the output file are skipped, so an interrupted run can be resumed.
"""
import json
import os
import sys
import time
import urllib.request
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = os.environ.get("JARGONAUT_URL", "http://127.0.0.1:8765")
QUESTIONS = [
    ("Which law applies?", "Governing Law"),                      # the UI's own example
    ("Can I cancel this early?", "Termination For Convenience"),  # the UI's own example
    ("How long does this agreement last?", "Expiration Date"),
    ("Does it renew automatically?", "Renewal Term"),
    ("Can they transfer this agreement to another company?", "Anti-Assignment"),
    ("Am I allowed to work with their competitors?", "Non-Compete"),
    ("Who owns the ideas or inventions we share?", "Ip Ownership Assignment"),
    ("Is there a limit on how much I could be sued for?", "Cap On Liability"),
    ("Do I need to have insurance?", "Insurance"),
    ("Do I have to work with them exclusively?", "Exclusivity"),
    ("What counts as confidential information?", "none"),
    ("How long do I have to keep the information secret?", "none"),
    ("Can I share the information with my employees?", "none"),
    ("What happens if I break this agreement?", "none"),
]


def call(method, path, body=None, headers=None):
    req = urllib.request.Request(BASE + path, data=body, method=method, headers=headers or {})
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read().decode("utf-8"))


def upload(name, data):
    b = uuid.uuid4().hex
    body = (f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
            "Content-Type: application/octet-stream\r\n\r\n").encode() + data + f"\r\n--{b}--\r\n".encode()
    return call("POST", "/api/documents?debug=1", body, {"Content-Type": f"multipart/form-data; boundary={b}"})


def ask(doc_id, question):
    # debug=1: the full answer (checks, scores, routing), not just what the chat shows
    return call("POST", f"/api/documents/{doc_id}/ask?debug=1", json.dumps({"question": question}).encode(),
                {"Content-Type": "application/json"})


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / f"results_{time.strftime('%Y-%m-%d')}.jsonl"
    done = set()
    if out.exists():
        done = {(r["file"], r["question"]) for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())}
    with open(out, "a", encoding="utf-8") as f:
        for pdf in sorted((HERE / "pdfs").glob("*.pdf")):
            data = pdf.read_bytes()
            for q, expected in QUESTIONS:
                if (pdf.name, q) in done:
                    continue
                t = time.time()
                doc = upload(pdf.name, data)
                a = ask(doc["doc_id"], q)
                first_kind, clarified = a["kind"], None
                if a["kind"] == "clarify":
                    offered = [o["category"] for o in a["options"]]
                    clarified = expected in offered
                    if clarified:
                        a = ask(doc["doc_id"], str(offered.index(expected) + 1))
                # the whole debug reply (answer, answer_checks, evidence, definitions, rewrite, checks, ...)
                row = {"file": pdf.name, "question": q, "expected": expected, "first_kind": first_kind,
                       "clarified": clarified, **a, "doc_words": doc["words"], "doc_pages": doc["pages"],
                       "doc_headings": doc["headings"], "doc_warnings": doc["warnings"],
                       "seconds": round(time.time() - t, 2)}
                row["question"] = q   # the reply's own "question" is what the answer step was given
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(f"{pdf.name[:32]:32} {a['kind']:12} {str(a.get('category'))[:24]:24} {q}", flush=True)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
