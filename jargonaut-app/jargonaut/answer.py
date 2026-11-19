"""Step 6: answer the user's question from the contract text the extractor found.

Added 2026-11-09 (see CHANGES.md). Until then the reply to a question was Run 6's
rewrite of the clause DeBERTa found: a faithful plain-English version of the whole
clause, which often did not address what was asked. "Who owns the work the contractor
creates?" got four sentences about ending the contract for breach, with the answer in
the last one. The routed topic replaced the question, so nothing downstream saw it.

Now the question itself is answered:

  evidence     every clause DeBERTa accepted for the topic (up to ANSWER_MAX_CLAUSES),
               each kept inside its own section (expand.section_clause_span), and the
               contract's definitions of the capitalised terms they use (find_definitions)
  answer       Gemma 4 E4B with the Run 6 adapter switched off, the way the router already
               uses it (no extra memory), given only the question and that evidence
               (ANSWER_SYSTEM below), greedy decoding
  check        checks.check_answer: no sentence may be contradicted by the evidence or
               bring a number the evidence does not have; a sentence the evidence does
               not clearly back gets a note

Run 6's rewrite of a whole clause is still made, when the user opens "In plain English"
under the quoted clause, and checked as before (checks.check_rewrite).

Since later on 2026-11-09 the answer step reads that rewrite instead of the clause, when
every clause's rewrite passes its checks (config.ANSWER_FROM = "rewrite"; the experiment is
in eval/answer_inputs_2026-11-09). The answer is still checked against the clauses.
"""
import re

ANSWER_SYSTEM = (
    "You answer questions about a contract for a reader with no legal training. "
    "Use only the contract extracts in the message. "
    "Answer in one to three short sentences, in your own everyday words, not the contract's legal wording. "
    "Start with Yes or No only when the question asks for a yes or no (Can ...? Is there ...? Do I have to ...?). "
    "If the answer depends on a condition, start with Only if or It depends, and say what it depends on. "
    "For any other question, just give the answer. "
    "Include every condition and exception the extracts attach to the answer. "
    "Name the parties the way the contract does (for example the Contractor, or either party); "
    "do not guess which party the reader is. "
    "Write numbers as digits (15 days, $1,000,000) and keep every amount, time period and date as the extracts give it. "
    "Do not say where in the contract the answer comes from; the reader sees the extracts. "
    "Do not add advice or anything that is not in the extracts. "
    "If the extracts do not answer the question, reply with exactly: NOT_IN_EXTRACTS"
)
NOT_ANSWERED = "NOT_IN_EXTRACTS"

# The experiment of 2026-11-09 (config.ANSWER_FROM, ANSWER_PROMPT). Both variants change
# ANSWER_SYSTEM in one place, so the default prompt stays exactly as it was.
_STYLE = "Answer in one to three short sentences, in your own everyday words, not the contract's legal wording. "
_PLAIN_STYLE = ("Answer in one to three short sentences of at most 15 words each. "
                "Use everyday words a 12-year-old knows instead of the contract's legal words "
                "(end, not terminate; hand over, not assign; permission, not consent). ")
assert _STYLE in ANSWER_SYSTEM
ANSWER_SYSTEM_PLAIN = ANSWER_SYSTEM.replace(_STYLE, _PLAIN_STYLE)
_LAST_RULE = "If the extracts do not answer the question"
PLAIN_VERSION_RULE = ("Some extracts are followed by a plain-English version of the same text. Use its everyday words "
                      "where you can, but where the two differ, follow the contract text. ")

# Worked examples, shown to the model before the question (few-shot). The clauses are
# invented, so no test contract is in the prompt. One example each for a plain question,
# an answer that depends on a condition, and a yes with an exception.
ANSWER_SHOTS = [
    ("Which country's law applies?",
     [("12. GENERAL, page 9", "12.3 This Agreement shall be governed by and construed in accordance with the laws of "
                              "England and Wales.")],
     "The laws of England and Wales apply to this contract."),
    ("Can I hand this contract over to another company?",
     [("15. ASSIGNMENT, page 11", "Neither party may assign or transfer this Agreement without the prior written consent "
                                  "of the other party, such consent not to be unreasonably withheld.")],
     "Only with the other side's written consent, and the other side cannot refuse without a good reason."),
    ("Is there a limit on what the Supplier has to pay if something goes wrong?",
     [("8. LIABILITY, page 6", "Except for breaches of Clause 9 (Confidentiality), the Supplier's total liability under "
                               "this Agreement shall not exceed the fees paid in the twelve (12) months before the claim.")],
     "Yes. The Supplier never has to pay more than the fees paid in the 12 months before the claim, "
     "except when it breaks the confidentiality clause."),
]
# For the experiment: each example clause in plain English, in the style of Run 6's
# rewrites (shown when the extracts carry plain-English versions), and the answers in the
# style ANSWER_SYSTEM_PLAIN asks for.
SHOT_PLAIN_VERSIONS = [
    ["The laws of England and Wales apply to this Agreement and decide what it means."],
    ["Neither party can hand this Agreement over to someone else without the other party's written permission first. "
     "The other party cannot refuse without a good reason."],
    ["The most the Supplier has to pay under this Agreement is the fees paid in the 12 months before the claim. "
     "This limit does not apply if the Supplier breaks Clause 9 (Confidentiality)."],
]
SHOT_PLAIN_ANSWERS = [
    "The laws of England and Wales apply to this contract.",
    "Only if the other side agrees in writing. They cannot say no without a good reason.",
    "Yes. The most the Supplier pays is the fees from the 12 months before the claim. "
    "This limit does not apply if it breaks the confidentiality clause.",
]


def _user_turn(question, extracts, definitions=()):
    lines = [f"Question: {question}", "", "Contract extracts:"]
    for i, (where, text, *plain) in enumerate(extracts, 1):
        lines += ["", f"[{i}]" + (f" {where}" if where else ""), text]
        if plain and plain[0]:
            lines.append(f"In plain English: {plain[0]}")
    if definitions:
        lines += ["", "Definitions in the contract:"] + [f"- {text}" for _, text in definitions]
    return "\n".join(lines)


def build_answer_messages(question, extracts, definitions=(), prompt="default"):
    """Chat messages for the answer step: the rules, the worked examples, then the question.

    extracts    [(where, text)]: each clause with its section and page ("6. TERMINATION, page 7"),
                or [(where, text, plain)] with Run 6's plain-English version of the text
                (config.ANSWER_FROM = "both")
    definitions [(term, text)]: the contract's own definitions of terms the clauses use
    prompt      "default", or "plain" for ANSWER_SYSTEM_PLAIN and its example answers
    """
    with_plain = any(len(x) > 2 and x[2] for x in extracts)
    system = ANSWER_SYSTEM_PLAIN if prompt == "plain" else ANSWER_SYSTEM
    if with_plain:
        system = system.replace(_LAST_RULE, PLAIN_VERSION_RULE + _LAST_RULE)
    messages = [{"role": "system", "content": system}]
    for (shot_question, shot_extracts, shot_answer), plain, plain_answer in zip(ANSWER_SHOTS, SHOT_PLAIN_VERSIONS,
                                                                                 SHOT_PLAIN_ANSWERS):
        if with_plain:
            shot_extracts = [(w, t, p) for (w, t), p in zip(shot_extracts, plain)]
        messages += [{"role": "user", "content": _user_turn(shot_question, shot_extracts)},
                     {"role": "assistant", "content": plain_answer if prompt == "plain" else shot_answer}]
    return messages + [{"role": "user", "content": _user_turn(question, extracts, definitions)}]


def clean_answer(text):
    """The model's reply without a leading "Answer:" or wrapping quotes."""
    text = re.sub(r"^\s*(?:\*\*)?answer(?:\*\*)?\s*:\s*", "", text.strip(), flags=re.I)
    return text.strip().strip('"“”').strip()


# The model sometimes declines in its own words ("The contract extracts do not say who owns
# the ideas or inventions shared.") instead of with NOT_IN_EXTRACTS. A short reply that says
# the text does not say something is treated the same way.
_DECLINE = re.compile(r"\b(?:extracts?|excerpts?|contract|text|clauses?|agreement)\b[^.]{0,40}?"
                      r"\b(?:do(?:es)?\s+not|don't|doesn't)\s+(?:say|state|mention|specify|address|answer|tell|explain"
                      r"|indicate)\b", re.I)


def declined(reply):
    """True if the reply says the extracts do not answer the question."""
    return not reply.strip() or NOT_ANSWERED in reply or (len(reply.split()) <= 30 and bool(_DECLINE.search(reply)))


# --- Definitions -------------------------------------------------------------------
# '"Confidential Information" means ...', '“Works” shall mean ...', and inline ones:
# '... all work product (collectively, the "Works")'. Generic or party terms add noise.
_TERM = r"[\"“‘']([A-Z][A-Za-z0-9&/\-]*(?:\s+(?:of\s+|and\s+|the\s+)?[A-Z0-9][A-Za-z0-9&/\-]*){0,5})[\"”’']"
_MEANS = re.compile(_TERM + r"\s*,?\s*(?:means|shall\s+mean|will\s+mean|has\s+the\s+meaning|shall\s+have\s+the\s+meaning"
                    r"|refers\s+to|shall\s+refer\s+to|includes|shall\s+include)\b")
_INLINE = re.compile(r"\(\s*(?:(?:hereinafter|collectively|each|individually|together)[,\s]+)?(?:(?:the|a|an)\s+)?"
                     + _TERM + r"\s*\)")
_SKIP_TERMS = {"Agreement", "This Agreement", "Party", "Parties", "Effective Date"}
_DEFINITION_WORDS = 80


def _sentence_around(text, a, b):
    """The sentence holding text[a:b], within its paragraph (one line of the document text)."""
    s = text.rfind("\n", 0, a) + 1
    e = text.find("\n", b)
    e = len(text) if e < 0 else e
    stops = [m.end() for m in re.finditer(r"[.;]\s+(?=[A-Z(\"“])", text[s:a])]
    if stops:
        s += stops[-1]
    m = re.search(r"\.\s+(?=[A-Z(\"“])", text[b:e])
    if m:
        e = b + m.start() + 1
    return s, e


def find_definitions(text):
    """{term: (start, end)}: the terms the contract defines, with the sentence that defines
    each. A '"X" means ...' definition wins over an inline '(the "X")' one."""
    found = {}
    for pattern in (_MEANS, _INLINE):
        for m in pattern.finditer(text):
            term = " ".join(m.group(1).split())
            if term in found or term in _SKIP_TERMS or len(term) < 3:
                continue
            found[term] = _sentence_around(text, m.start(), m.end())
    return found


def definitions_for(passages, text, definitions, limit=3):
    """[(term, definition)] for the defined terms the passages use, in the order the contract
    defines them, leaving out definitions the passages already contain. A sentence that
    defines several terms ('between X (the "Company") and Y (the "Contractor")') is given
    once, under the first. Long ones are cut."""
    joined = "\n".join(passages)
    flat = " ".join(joined.split())
    out, seen = [], set()
    for term, (s, e) in sorted(definitions.items(), key=lambda kv: kv[1][0]):
        if len(out) >= limit:
            break
        if (s, e) in seen or not re.search(r"(?<![A-Za-z])" + re.escape(term) + r"(?![a-z])", joined):
            continue
        words = text[s:e].split()
        definition = " ".join(words[:_DEFINITION_WORDS]) + (" ..." if len(words) > _DEFINITION_WORDS else "")
        if definition and " ".join(words) not in flat:
            out.append((term, definition))
            seen.add((s, e))
    return out
