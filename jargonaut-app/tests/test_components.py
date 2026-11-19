"""Chunking, clause expansion, BM25 tokenisation, routing rules, checks and highlighting (no models needed)."""
import re

from jargonaut.answer import (ANSWER_SHOTS, ANSWER_SYSTEM, ANSWER_SYSTEM_PLAIN, NOT_ANSWERED, PLAIN_VERSION_RULE,
                              build_answer_messages, clean_answer, definitions_for, find_definitions)
from jargonaut.checks import (answer_claims, check_answer, check_rewrite, gate_negation_kept, gate_numbers,
                              negation_kept, number_recall, numbers)
from jargonaut.chunking import chunk_spans, chunk_text
from jargonaut.config import CATEGORIES, CUAD_QUESTIONS
from jargonaut.expand import clause_span, expand_to_clause, inline_heading, section_clause_span
from jargonaut.ingest import Heading
from jargonaut.pipeline import _highlight
from jargonaut.retrieval import ChunkIndex, query_form_b, tokenize
from jargonaut.router import OOS, decide_gemma, rule_hits


def test_chunk_windows_overlap_by_60_words():
    text = " ".join(f"w{i}" for i in range(700))
    spans = chunk_spans(text)
    words = [text[s:e].split() for s, e in spans]
    assert [len(w) for w in words] == [300, 300, 220]
    assert words[0][240:] == words[1][:60] and words[1][-1] == "w539" and words[2][-1] == "w699"
    assert chunk_text(text, "doc")[1].chunk_id == "doc_c0001"


def test_clause_span_matches_expand_to_clause_in_both_branches():
    short = "Heading\nThe term is two years.\nIt renews for one year unless a party gives notice.\n" + "Other text here. " * 10
    long_par = "Preamble words. " * 200 + "The Licensee shall not assign this Agreement. " + "More words follow here. " * 200
    for text, needle in [(short, "renews for one year"), (long_par, "shall not assign")]:
        s = text.index(needle)
        e = s + len(needle)
        passage, ps, pe = clause_span(text, s, e)
        assert passage == expand_to_clause(text, s, e)
        assert re.sub(r"\s+", " ", text[ps:pe]) == re.sub(r"\s+", " ", passage)
        assert len(passage.split()) <= 310


def test_bm25_tokeniser_keeps_negations_and_stems():
    tokens = tokenize("The Licensee shall not assign without consent")
    assert "the" not in tokens and "not" in tokens and "without" in tokens
    assert tokenize("assignment") == tokenize("assign") == ["assign"]
    q = query_form_b(CUAD_QUESTIONS["Governing Law"])
    assert q.startswith("Governing Law Which state/country's law") and "Highlight" not in q


def test_bm25_ranks_the_matching_chunk_first():
    # Long enough for realistic IDF: the clause sits in 1-2 of about 12 chunks
    chunks = chunk_text(" ".join(["filler words about payment schedules and invoices"] * 200)
                        + " This Agreement shall be governed by the laws of the State of New York. "
                        + " ".join(["more filler about delivery logistics and shipping"] * 200), "c")
    top = ChunkIndex(chunks).top_k(CUAD_QUESTIONS["Governing Law"], k=3)
    assert "governed by the laws" in top[0][0].text


def test_router_rules_and_vetoes():
    assert rule_hits("Do they need to carry insurance?") == ["Insurance"]
    assert rule_hits("Which law governs this agreement?") == ["Governing Law"]
    assert "Termination For Convenience" in rule_hits("Can I cancel the contract whenever I want?")
    assert "Termination For Convenience" not in rule_hits("If they breach, can I terminate the contract?")
    assert "Exclusivity" not in rule_hits("Do the courts of Delaware have exclusive jurisdiction?")
    assert "Cap On Liability" not in rule_hits("Do I have to indemnify them for third-party claims and liability?")


def test_gemma_decision():
    p = dict.fromkeys(CATEGORIES + [OOS], 0.0)
    assert decide_gemma({**p, "Insurance": 0.9, OOS: 0.1}).category == "Insurance"
    assert decide_gemma({**p, OOS: 0.6, "Insurance": 0.4}).method == "out_of_scope"
    r = decide_gemma({**p, "Non-Compete": 0.6, "Exclusivity": 0.4})
    assert r.method == "clarify" and r.options == ["Non-Compete", "Exclusivity"]


class FakeNLI:
    def __init__(self, coverage):
        self.coverage = coverage

    def score(self, source, output):
        return {"nli_supported": 0.9, "nli_contradicted": 0.0, "nli_coverage": self.coverage}


CLAUSE = ("Either party may terminate this Agreement upon thirty (30) days written notice, "
          "except that the Licensee may not terminate during the first twelve (12) months.")


def test_checks_pass_and_fail():
    good = "Either side can end the deal with 30 days' written notice. But the Licensee cannot end it in the first 12 months."
    assert numbers(CLAUSE) == {"30", "12"} and number_recall(CLAUSE, good) == 1.0
    assert check_rewrite(CLAUSE, good, FakeNLI(0.8))["passed"]
    dropped = "Either side can end the deal with written notice. But the Licensee cannot end it in the first 12 months."
    r = check_rewrite(CLAUSE, dropped, FakeNLI(0.8))
    assert not r["passed"] and r["numbers"]["missing"] == ["30"]
    flipped = "Either side can end the deal with 30 days' written notice, and the Licensee can end it in the first 12 months."
    assert negation_kept(CLAUSE, flipped) == 0.0 and not check_rewrite(CLAUSE, flipped, FakeNLI(0.8))["passed"]
    assert not check_rewrite(CLAUSE, good, FakeNLI(0.5))["passed"]          # NLI coverage below 0.7
    assert not check_rewrite(CLAUSE, "", FakeNLI(0.9))["passed"]


def test_highlight_finds_the_span_inside_the_clause():
    clause = "Section 9.2\nEither party may terminate this Agreement\nupon notice."
    assert clause[slice(*_highlight(clause, "terminate this Agreement upon"))] == "terminate this Agreement\nupon"
    assert _highlight(clause, "not in the clause") is None
    # a span that starts with a heading the clause leaves out still gets highlighted
    clause = "This Agreement shall be governed by the laws of Singapore."
    assert clause[slice(*_highlight(clause, "7.1 Governing Law. This Agreement shall be governed by"))] == \
        "This Agreement shall be governed by"


def test_gate_counts_spelled_out_figures_once_and_reads_more_number_words():
    assert gate_numbers("not less than Five Million Dollars ($5,000,000) per occurrence") == {"5000000"}
    assert gate_numbers("thirty (30) days and one hundred twenty (120) days") == {"30", "120"}
    assert gate_numbers("for eighteen months, then twenty-four months") == {"18", "24"}
    assert gate_numbers("for one year") == {"1"} and gate_numbers("one party may terminate") == set()
    assert gate_numbers("$5.00 fee") == {"5"}


def test_gate_accepts_exception_wording_as_keeping_a_negation():
    source = "EXCEPT WITH RESPECT TO PARAGRAPH 9, LIABILITY SHALL NOT EXCEED THE FEES PAID."
    assert gate_negation_kept(source, "Liability is limited to the fees paid. The exception is Paragraph 9.") == 1.0
    assert gate_negation_kept("may not be assigned without consent", "It can be assigned only with consent.") == 1.0
    assert gate_negation_kept("may not be assigned without consent", "It can be assigned.") == 0.0


class ScoresNLI:
    def __init__(self, coverage, supported=0.95, contradicted=0.0):
        self.s = {"nli_supported": supported, "nli_contradicted": contradicted, "nli_coverage": coverage}

    def score(self, source, output):
        return self.s


def test_gate_verdicts():
    good = "Either side can end the deal with 30 days' written notice. But the Licensee cannot end it in the first 12 months."
    assert check_rewrite(CLAUSE, good, ScoresNLI(0.9))["verdict"] == "pass"
    r = check_rewrite(CLAUSE, good, ScoresNLI(0.6))                       # a faithful paraphrase NLI under-rates
    assert r["verdict"] == "flag" and r["reasons"] == ["coverage"] and not r["passed"]
    assert check_rewrite(CLAUSE, good, ScoresNLI(0.9, supported=0.5))["reasons"] == ["support"]
    assert check_rewrite(CLAUSE, good, ScoresNLI(0.9, contradicted=0.5))["verdict"] == "fail"
    dropped = "Either side can end the deal with written notice. But the Licensee cannot end it in the first 12 months."
    assert check_rewrite(CLAUSE, dropped, ScoresNLI(0.9))["reasons"] == ["numbers"]
    flipped = "Either side can end the deal with 30 days' written notice, and the Licensee can end it in the first 12 months."
    assert check_rewrite(CLAUSE, flipped, ScoresNLI(0.9))["reasons"] == ["negation"]


def test_section_clause_span_stays_inside_its_section():
    text = ("8. Governing Law. This Agreement shall be governed by the internal laws of the State of Minnesota.\n"
            "9. Entire Agreement. This Agreement is the whole agreement of the parties and may only be changed in a "
            "writing signed by both of them, and it replaces every earlier understanding between them.")
    headings = [Heading(0, 1, "8. Governing Law"), Heading(text.index("9."), 1, "9. Entire Agreement")]
    s = text.index("This Agreement shall")
    e = text.index("Minnesota.") + len("Minnesota.")
    passage, ps, pe = section_clause_span(text, s, e, headings)
    assert passage == "This Agreement shall be governed by the internal laws of the State of Minnesota."
    assert text[ps:pe].startswith("8. Governing Law") and pe <= text.index("9.")
    # Grpproj's rule, kept for parity, pads the same span with the next section
    assert "Entire Agreement" in expand_to_clause(text, s, e)
    # without headings the app's rule is Grpproj's
    assert section_clause_span(text, s, e)[0] == clause_span(text, s, e)[0]
    # a heading on its own line is left out, and paragraphs of the same section are added
    text = "14. INSURANCE\nThe Contractor shall maintain general liability insurance.\nIt shall name the Company as insured.\n15. NOTICES\nNotices go by mail."
    headings = [Heading(0, 1, "14. INSURANCE"), Heading(text.index("15."), 1, "15. NOTICES")]
    s = text.index("The Contractor")
    passage = section_clause_span(text, s, s + 20, headings)[0]
    assert passage == "The Contractor shall maintain general liability insurance.\nIt shall name the Company as insured."


def test_section_clause_span_stops_at_headings_a_pdf_left_inside_a_paragraph():
    text = ("10. NONASSIGNABILITY. Neither party shall assign this Agreement without the other party's consent. "
            "11. SEVERABILITY; GOVERNING LAW. If any term is invalid, the rest stays in force. Arizona law governs.")
    s = text.index("Neither")
    e = text.index("consent.") + len("consent.")
    assert section_clause_span(text, s, e)[0] == "Neither party shall assign this Agreement without the other party's consent."
    s = text.index("Arizona")
    assert section_clause_span(text, s, len(text))[0] == "If any term is invalid, the rest stays in force. Arizona law governs."
    assert inline_heading(text, s) == (1, "11. SEVERABILITY; GOVERNING LAW")     # cited under 11, not 10
    assert inline_heading(text, text.index("Neither")) is None
    # the next clause's title left at the end of the paragraph
    text = "12 Assignment The Recipient shall not assign any right under this Agreement, in whole or in part. 13 Cumulative rights"
    s = text.index("The Recipient")
    passage = section_clause_span(text, s, text.index("in part.") + 8)[0]
    assert passage.endswith("in whole or in part.") and gate_numbers(passage) == set()
    # quantities after a sentence are not mistaken for a title
    text = "Either party may terminate this Agreement. 30 days' written notice is required."
    assert section_clause_span(text, 0, 20)[0] == text


# --- The answer step (answer.py) and its gate (checks.check_answer) --------------------

DEFS_TEXT = ('1. Definitions\n"Confidential Information" means any information disclosed by one party to the other. '
             'This is a second sentence.\n'
             'The Contractor shall deliver all work product (collectively, the "Works") to the Company.\n'
             'This Agreement (the "Agreement") is made today.')


def test_find_definitions():
    d = find_definitions(DEFS_TEXT)
    assert set(d) == {"Confidential Information", "Works"}            # "Agreement" is too generic to help
    s, e = d["Confidential Information"]
    assert DEFS_TEXT[s:e] == '"Confidential Information" means any information disclosed by one party to the other.'
    s, e = d["Works"]
    assert DEFS_TEXT[s:e] == 'The Contractor shall deliver all work product (collectively, the "Works") to the Company.'


def test_definitions_for_only_terms_the_clauses_use():
    d = find_definitions(DEFS_TEXT)
    assert [t for t, _ in definitions_for(["Upon termination the Works belong to the Company."], DEFS_TEXT, d)] == ["Works"]
    # left out when the clause already contains the definition
    assert definitions_for(['The Contractor shall deliver all work product (collectively, the "Works") to the Company.'],
                           DEFS_TEXT, d) == []


def test_answer_prompt_has_the_question_the_extracts_and_the_definitions():
    m = build_answer_messages("Can I end it early?", [("6. TERMINATION, page 7", "Either party may terminate on 15 days notice.")],
                              [("Works", '"Works" means the deliverables.')])
    assert m[0]["role"] == "system" and NOT_ANSWERED in m[0]["content"]
    # the worked examples come first, as user / assistant turns, then the real question
    assert len(m) == 2 + 2 * len(ANSWER_SHOTS) and [x["role"] for x in m[1:3]] == ["user", "assistant"]
    user = m[-1]["content"]
    assert user.startswith("Question: Can I end it early?") and "[1] 6. TERMINATION, page 7" in user
    assert "Either party may terminate on 15 days notice." in user and '- "Works" means the deliverables.' in user
    assert clean_answer('Answer: "Yes, with 15 days notice."') == "Yes, with 15 days notice."


def test_answer_prompt_variants_for_the_experiment():
    extracts = [("6. TERMINATION, page 7", "Either party may terminate on 15 days notice.")]
    default = build_answer_messages("Can I end it early?", extracts)
    assert default[0]["content"] == ANSWER_SYSTEM and "In plain English" not in "".join(x["content"] for x in default)
    # a plainer style and plainer example answers; the other rules are the same
    plain = build_answer_messages("Can I end it early?", extracts, prompt="plain")
    assert plain[0]["content"] == ANSWER_SYSTEM_PLAIN != ANSWER_SYSTEM and "15 words" in ANSWER_SYSTEM_PLAIN
    assert plain[0]["content"].endswith(NOT_ANSWERED) and plain[4]["content"] != default[4]["content"]
    # each extract followed by its plain-English version, in the examples too
    both = build_answer_messages("Can I end it early?", [extracts[0] + ("Either side can end it with 15 days' notice.",)])
    assert PLAIN_VERSION_RULE in both[0]["content"] and both[0]["content"].endswith(NOT_ANSWERED)
    assert "In plain English: Either side can end it with 15 days' notice." in both[-1]["content"]
    assert "In plain English:" in both[1]["content"] and both[2]["content"] == default[2]["content"]


class PairNLI:
    """_probs from a table of (premise contains, hypothesis contains) -> (contradiction, neutral, entailment)."""
    contra, entail = 0, 2

    def __init__(self, table):
        self.table = table

    def _probs(self, pairs):
        out = []
        for premise, hypothesis in pairs:
            probs = [0.1, 0.8, 0.1]
            for (p, h), v in self.table.items():
                if p in premise and h in hypothesis:
                    probs = list(v)
            out.append(probs)
        return out


def test_answer_claims_drop_a_bare_yes_or_no():
    assert answer_claims("Yes, either party can end it with 15 days' notice.") == ["Either party can end it with 15 days' notice."]
    assert answer_claims("No. The Contractor needs the Company's written consent first.") == \
        ["The Contractor needs the Company's written consent first."]


def test_answer_gate():
    clause = "Either party may terminate this Agreement for any reason upon fifteen (15) days notice."
    backed = PairNLI({("terminate", "end it"): (0.0, 0.05, 0.95)})
    assert check_answer([clause], "Yes, either party can end it with 15 days' notice.", backed)["verdict"] == "pass"
    r = check_answer([clause], "Yes, either party can end it with 30 days' notice.", backed)
    assert r["verdict"] == "fail" and r["numbers"]["added"] == ["30"]                 # a number of its own
    contradicted = PairNLI({("terminate", "end it"): (0.9, 0.05, 0.05)})
    assert check_answer([clause], "No, neither party can end it early at all.", contradicted)["reasons"] == ["contradiction"]
    assert check_answer([clause], "Either party can end it whenever it likes.", PairNLI({}))["verdict"] == "flag"
    # each evidence text is scored on its own: the definition can back a claim the clause does not
    definition = '"Works" means all deliverables made under this Agreement.'
    by_definition = PairNLI({("deliverables", "Works are"): (0.0, 0.1, 0.9)})
    assert check_answer([clause, definition], "The Works are the deliverables.", by_definition)["verdict"] == "pass"


def test_a_sentence_defining_several_terms_is_given_once():
    text = 'This Agreement is between Acme Ltd (the "Company") and Bolt LLC (the "Contractor").\nThe Contractor shall pay the Company.'
    d = find_definitions(text)
    assert set(d) == {"Company", "Contractor"}
    got = definitions_for(["The Contractor shall pay the Company."], text, d)
    assert len(got) == 1 and got[0][1].startswith("This Agreement is between Acme Ltd")


def test_answer_gate_flags_an_exception_the_answer_drops():
    span = "EXCEPT WITH RESPECT TO PARAGRAPH 9, CONTRACTOR'S LIABILITY SHALL BE LIMITED TO THE FEES PAID."
    backed = PairNLI({("LIABILITY", "pay"): (0.0, 0.05, 0.95)})
    r = check_answer([span], "Yes. The Contractor never has to pay more than the fees paid.", backed, span=span)
    assert r["verdict"] == "flag" and r["reasons"] == ["exception"]
    r = check_answer([span], "Yes. The Contractor never has to pay more than the fees paid, except under Paragraph 9.",
                     backed, span=span)
    assert r["verdict"] == "pass"


def test_a_decline_in_the_models_own_words_counts_as_one():
    from jargonaut.answer import declined
    assert declined("NOT_IN_EXTRACTS") and declined("")
    assert declined("The contract extracts do not say who owns the ideas or inventions shared.")
    assert not declined("No. The Contractor cannot assign the Agreement without the Company's written consent.")
    assert not declined("No. The Agreement does not include a non-compete, so the Contractor may work for competitors.")
