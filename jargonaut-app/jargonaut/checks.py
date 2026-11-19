"""Step 7: check that the rewrite kept the clause's meaning before it is shown.

The number, negation and NLI functions in the first block are copied unchanged from
Grpproj/jargonaut/metrics.py, which scored every Gemma run (scripts/check_parity.py
compares them). The app's gate, check_rewrite at the end, uses fixed versions of the
number and negation checks and gives one of three verdicts:

  fail  not shown (the user gets the original clause): the rewrite is empty, drops or
        adds a quantity, loses a negation, or the clause contradicts one of its sentences
  flag  shown with a note: rewrite and clause entail each other less than
        NLI_COVERAGE_MIN (coverage: something may be left out; support: something may
        have been added)
  pass  shown as it is

Until 2026-11-09 any coverage below the bar held a rewrite back; on real contracts most
of those were faithful paraphrases (eval/real_sample/README.md).

check_answer, at the very end, is the gate for the answer to the user's question
(answer.py): every sentence must be backed by the evidence, and no number may be new.
"""
import re

import textstat

from .config import NLI_COVERAGE_MIN, NLI_ID

# --- Copied from Grpproj/jargonaut/metrics.py ---------------------------------------

_NUMBER_WORDS = {
    "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
    "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "fourteen": "14", "fifteen": "15",
    "twenty": "20", "thirty": "30", "forty-five": "45", "sixty": "60", "ninety": "90",
}
_LEADING_NUMBERING = re.compile(r"^\s*\(?\d+(\.\d+)*\)?\.?\s*(?=[A-Za-z(])")
# Clause headings inside a passage: "14.2 STAAR shall", "7. Amendments.", '1.21 "Products" means'.
# A dotted number, or a one- or two-digit integer followed by a period, preceded by whitespace
# and followed by a capital letter, quote or bracket. Years, "$1.5 Million" and "(30) Days" are
# not matched: the integer form needs a trailing period and nothing may precede the number but space.
_CLAUSE_HEADING = re.compile(r"(?<![\w$.,/])(?:\d+(?:\.\d+)+\.?|(?!(?:19|20)\d\d\.)\d{1,2}\.)\s+(?=[A-Z\"“(])")
# Cross-references, including lists: "Sections 6.2, 6.3, 6.4, and 6.5", "Articles 7, 8 and 9",
# "Section 1.21 through 1.24", "(Chapter 10)". A continuation number followed by a unit word,
# as in "Section 7 and 9 days", is a quantity and is kept.
_REF_WORD = (r"\b(?:sections?|articles?|clauses?|paragraphs?|sub-?sections?|sub-?paragraphs?|exhibits?|schedules?"
             r"|annex(?:es)?|appendi(?:x|ces)|chapters?|items?|rules?|parts?)")
_NOT_UNIT = (r"(?!\s*(?:\(\d+\)\s*)?(?:(?:calendar|business|working|consecutive)\s+)?"
             r"(?:days?|months?|years?|weeks?|hours?|minutes?|percent|dollars?|times|copies|units?)\b)(?!\s*%)")
_CROSS_REFERENCE = re.compile(
    _REF_WORD + r"\s+\d+(?:\.\d+)*"
    + r"(?:(?:\s*,\s*(?:and\s+|or\s+)?|\s+(?:and|or|through|to|&)\s+|\s*[-–]\s*)(?:" + _REF_WORD + r"\s+)?\d+(?:\.\d+)*"
    + _NOT_UNIT + r")*",
    re.I,
)
_NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
_NEGATION = re.compile(r"\b(not|no|never|neither|nor|without|unless|except|cannot)\b|n't", re.I)
# Phrases that contain a negation word but negate nothing. "not less than thirty (30) days"
# is faithfully rewritten as "at least 30 days", so these do not make a source count as negated.
_NEGATION_IDIOMS = re.compile(
    r"\b(?:without\s+limit(?:ation|ing)|but\s+not\s+limited\s+to|not?\s+(?:less|later|more|earlier|fewer)\s+than"
    r"|not\s+to\s+exceed)\b", re.I
)


def numbers(text):
    """Quantities in the text (amounts, periods, percentages, years).

    Clause numbering, inline clause headings ("14.2 Licensee shall") and
    cross-references ("Section 8.1", "Sections 6.2, 6.3 and 6.4") are ignored,
    because a rewrite can drop them without changing the meaning. Number words
    are mapped to digits so "thirty (30) days" and "30 days" compare equal.
    """
    text = _CLAUSE_HEADING.sub(" ", _CROSS_REFERENCE.sub(" ", _LEADING_NUMBERING.sub("", text)))
    found = {m.replace(",", "") for m in _NUMBER.findall(text)}
    lowered = text.lower()
    found |= {digit for word, digit in _NUMBER_WORDS.items() if re.search(rf"\b{word}\b", lowered)}
    return found


def number_recall(source, output):
    """Share of the source's quantities that survive in the output. None if the source has none."""
    src = numbers(source)
    return len(src & numbers(output)) / len(src) if src else None


def number_precision(source, output):
    """Share of the output's quantities that come from the source. Low means invented numbers."""
    out = numbers(output)
    return len(out & numbers(source)) / len(out) if out else None


def negation_kept(source, output):
    """1 if a source containing a negation cue yields an output that also has one. None if no cue."""
    if not _NEGATION.search(_NEGATION_IDIOMS.sub(" ", source)):
        return None
    return 1.0 if _NEGATION.search(output) else 0.0


def split_sentences(text):
    """Rough sentence splitter; fragments under four words are merged into the previous sentence."""
    sentences = []
    for line in text.split("\n"):
        for piece in re.split(r"(?<=[.!?;])\s+(?=[A-Z(\"“])", line.strip()):
            piece = piece.strip(" -•*")
            if not piece:
                continue
            if sentences and len(piece.split()) < 4:
                sentences[-1] += " " + piece
            else:
                sentences.append(piece)
    return sentences


class NLIScorer:
    """Two-way entailment between a source clause and its rewrite.

    nli_supported   : mean P(source entails output sentence)   - low means added content
    nli_contradicted: share of output sentences the source contradicts
    nli_coverage    : mean P(output entails source sentence)   - low means dropped content
    """

    def __init__(self, model_name=NLI_ID, batch_size=8):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        labels = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.entail, self.contra = labels["entailment"], labels["contradiction"]
        self.batch_size = batch_size

    def _encode(self, batch, truncation):
        return self.tokenizer(
            [p for p, _ in batch], [h for _, h in batch],
            return_tensors="pt", padding=True, truncation=truncation, max_length=1024,
        ).to(self.device)

    def _probs(self, pairs):
        probs = []
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start : start + self.batch_size]
            try:
                enc = self._encode(batch, "only_first")
            except Exception:
                # A single "sentence" longer than the window (a run-on legal sentence) cannot
                # be fitted by trimming the premise alone; trim both sides instead, as the
                # gemma-eval notebook does. Only these batches are affected.
                enc = self._encode(batch, "longest_first")
            with self.torch.inference_mode():
                probs.extend(self.model(**enc).logits.softmax(-1).tolist())
        return probs

    def score(self, source, output):
        out_sents, src_sents = split_sentences(output), split_sentences(source)
        if not out_sents or not src_sents:
            return {"nli_supported": None, "nli_contradicted": None, "nli_coverage": None}
        forward = self._probs([(source, s) for s in out_sents])
        backward = self._probs([(output, s) for s in src_sents])
        return {
            "nli_supported": sum(p[self.entail] for p in forward) / len(forward),
            "nli_contradicted": sum(max(range(len(p)), key=p.__getitem__) == self.contra for p in forward) / len(forward),
            "nli_coverage": sum(p[self.entail] for p in backward) / len(backward),
        }


# --- The pipeline's pass/fail rule -------------------------------------------------

def fkgl(text):
    return textstat.flesch_kincaid_grade(text) if text.strip() else None


# --- The app's gate (2026-11-09) ------------------------------------------------------
# Fixes for three false alarms the copied checks raise on real contracts:
#   - "Five Million Dollars ($5,000,000)" counted a 5 as well as 5000000, so a rewrite that
#     kept "$5,000,000" had "dropped" a number. Words that spell out the figure in the
#     brackets after them now count once, and number words cover 2-99 ("eighteen").
#   - "EXCEPT ..." rewritten as "The exception is ..." or "not ... without consent" as
#     "only with consent" had "lost" its negation. Exception and restriction wording now
#     counts as keeping it.
#   - NLI coverage just under the bar held back faithful paraphrases. It now flags.

_UNIT_WORDS = ["two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
               "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS_WORDS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_DIGIT_WORDS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
_WORD_NUMBER = re.compile(
    r"\b(?:(?P<tens>" + "|".join(_TENS_WORDS) + r")(?:[\s-]+(?P<unit>" + "|".join(_DIGIT_WORDS) + r"))?"
    r"|(?P<small>" + "|".join(sorted(_UNIT_WORDS, key=len, reverse=True)) + r"))\b", re.I)
# "one" is mostly a pronoun ("one party"); it counts only before a unit
_ONE_UNIT = re.compile(r"\bone\s+(?=(?:(?:full|calendar|business|working)\s+)?(?:years?|months?|weeks?|days?|hours?"
                       r"|percent|hundred|thousand|million|billion|dollars?)\b)", re.I)
_ANY_NUMBER_WORD = (r"(?:" + "|".join(["one", *_UNIT_WORDS, *_TENS_WORDS, "hundred", "thousand", "million", "billion"]) + r")")
# Number words directly before the same figure in brackets: "thirty (30)", "Five Million Dollars ($5,000,000)"
_SPELLED_BEFORE_FIGURE = re.compile(
    r"\b" + _ANY_NUMBER_WORD + r"(?:[\s-]+(?:and[\s-]+)?" + _ANY_NUMBER_WORD + r")*"
    r"(?:\s+(?:u\.?s\.?\s+)?(?:dollars?|euros?|pounds?|percent|per\s+cent))?\s*(?=\(\s*(?:us|u\.s\.)?\s*[$€£]?\s*\d)", re.I)
_KEEPS_NEGATION = re.compile(
    r"\b(?:not|no|never|neither|nor|without|unless|except|cannot|exceptions?|excluding|exclude[sd]?|other\s+than"
    r"|apart\s+from|only\s+(?:if|when|with|after|by|to|for|upon|until|where|as|once))\b|n't", re.I)


def gate_numbers(text):
    """numbers(), with spelled-out duplicates of a bracketed figure counted once and number
    words from two to ninety-nine (and "one" before a unit) mapped to digits."""
    # Leading clause numbering first: once "Thirty " is gone, "(30) days" would look like a clause number
    text = _SPELLED_BEFORE_FIGURE.sub(" ", _LEADING_NUMBERING.sub("", text))
    text = _CLAUSE_HEADING.sub(" ", _CROSS_REFERENCE.sub(" ", text))
    found = {re.sub(r"\.0+$", "", m.replace(",", "")) for m in _NUMBER.findall(text)}
    for m in _WORD_NUMBER.finditer(text):
        if m.group("small"):
            found.add(str(_UNIT_WORDS.index(m.group("small").lower()) + 2))
        else:
            unit = m.group("unit")
            found.add(str(_TENS_WORDS[m.group("tens").lower()] + (_DIGIT_WORDS.index(unit.lower()) + 1 if unit else 0)))
    if _ONE_UNIT.search(text):
        found.add("1")
    return found


def gate_negation_kept(source, output):
    """negation_kept(), also accepting exception and restriction wording in the output."""
    if not _NEGATION.search(_NEGATION_IDIOMS.sub(" ", source)):
        return None
    return 1.0 if _KEEPS_NEGATION.search(output) else 0.0


def check_rewrite(source, rewrite, nli, coverage_min=NLI_COVERAGE_MIN):
    """The gate. Returns {"verdict": "pass" | "flag" | "fail", "reasons": [...], "passed": verdict == "pass",
    "numbers": {...}, "negation": {...}, "nli": {...}, "fkgl": {...}} (see the module docstring)."""
    if not rewrite or not rewrite.strip():
        return {"verdict": "fail", "reasons": ["empty"], "passed": False, "numbers": {"passed": False},
                "negation": {"passed": False}, "nli": {"passed": False}}
    src_nums, out_nums = gate_numbers(source), gate_numbers(rewrite)
    negation = gate_negation_kept(source, rewrite)
    nli_scores = nli.score(source, rewrite)
    coverage, support, contradicted = (nli_scores["nli_coverage"], nli_scores["nli_supported"],
                                       nli_scores["nli_contradicted"])
    fail, flag = [], []
    if src_nums != out_nums:
        fail.append("numbers")
    if negation == 0.0:
        fail.append("negation")
    if contradicted:
        fail.append("contradiction")
    if coverage is None or coverage < coverage_min:
        flag.append("coverage")
    if support is not None and support < coverage_min:
        flag.append("support")
    verdict = "fail" if fail else "flag" if flag else "pass"
    return {
        "verdict": verdict,
        "reasons": fail or flag,
        "passed": verdict == "pass",
        "numbers": {"passed": src_nums == out_nums,
                    "recall": len(src_nums & out_nums) / len(src_nums) if src_nums else None,
                    "precision": len(src_nums & out_nums) / len(out_nums) if out_nums else None,
                    "missing": sorted(src_nums - out_nums), "added": sorted(out_nums - src_nums)},
        "negation": {"passed": negation != 0.0, "kept": negation},
        "nli": {"passed": not flag and not contradicted, "threshold": coverage_min, **nli_scores},
        "fkgl": {"source": fkgl(source), "rewrite": fkgl(rewrite)},
    }


# --- The answer's gate (2026-11-09) ----------------------------------------------------
# An answer is meant to be partial ("Yes, with 15 days' notice"), so the rewrite's
# checks do not fit it: NLI coverage would punish everything it rightly leaves out, and a
# negation in the clause need not appear in the answer. What must hold is the other
# direction: every sentence of the answer is backed by the evidence it was given.

_LEADING_VERDICT = re.compile(r"^\s*(?:yes|no|it\s+depends)\b[\s,.:;!\-–—]*", re.I)


def answer_claims(answer):
    """The answer's sentences as statements to check. An opening "Yes,", "No," or "It depends:"
    is taken off: NLI cannot judge a bare yes or no, but it can judge the statement after it."""
    sentences = split_sentences(answer)
    if sentences:
        first = _LEADING_VERDICT.sub("", sentences[0])
        sentences[0] = first[:1].upper() + first[1:]
    return [s for s in sentences if len(s.split()) >= 3]


# An exception in the evidence ("EXCEPT WITH RESPECT TO PARAGRAPH 9, ...") and wording in an
# answer that carries one. The answer is only expected to keep an exception that sits in
# the span DeBERTa found, the sentence that answers the topic, not every one in the clause.
_EXCEPTION = re.compile(r"\b(?:except(?:ing)?|unless|provided\s+(?:that|however)|subject\s+to|other\s+than|excluding"
                        r"|save\s+(?:for|as)|notwithstanding)\b", re.I)
_KEEPS_EXCEPTION = re.compile(r"\b(?:except(?:ion|ions|ing)?|unless|only\s+(?:if|when|after|with|to|for|as)|provided"
                              r"|subject\s+to|other\s+than|excluding|apart\s+from|as\s+long\s+as|but\s+(?:not|only))\b", re.I)


def check_answer(evidence, answer, nli, support_min=NLI_COVERAGE_MIN, span=None):
    """The gate for an answer. evidence: the texts it was given (clauses and definitions);
    span: the text DeBERTa found, the part that answers the topic. Each claim is scored
    against each text separately, so no text is cut to fit the NLI window.

      fail  a number the evidence does not have, or a claim the evidence contradicts (some
            text contradicts it with p > 0.5 and none entails it with p >= 0.5)
      flag  a claim no text entails with at least support_min, nothing checkable at all
            ("support"), or the span has an exception and the answer no exception wording
            at all ("exception": an omission NLI support cannot see)
      pass  every claim entailed

    Returns {"verdict", "reasons", "claims", "support" (per claim), "contradicted" (per claim),
    "numbers": {"added"}}.
    """
    claims = answer_claims(answer)
    known = set().union(*(gate_numbers(t) for t in evidence)) if evidence else set()
    added = sorted(gate_numbers(answer) - known)
    support, contradicted = [], []
    for claim in claims:
        probs = nli._probs([(t, claim) for t in evidence]) if evidence else []
        entail = max((p[nli.entail] for p in probs), default=0.0)
        contra = max((p[nli.contra] for p in probs), default=0.0)
        support.append(round(entail, 3))
        contradicted.append(contra > 0.5 and entail < 0.5)
    fail = (["numbers"] if added else []) + (["contradiction"] if any(contradicted) else [])
    flag = [] if claims and min(support) >= support_min else ["support"]
    if span and _EXCEPTION.search(span) and not _KEEPS_EXCEPTION.search(answer):
        flag.append("exception")
    verdict = "fail" if fail else "flag" if flag else "pass"
    return {"verdict": verdict, "reasons": fail or flag, "claims": claims, "support": support,
            "contradicted": contradicted, "threshold": support_min, "numbers": {"added": added}}
