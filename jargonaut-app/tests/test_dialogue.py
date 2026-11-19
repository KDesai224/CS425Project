"""The conversation layer (help, clarification, follow-ups, which question reaches the
answer step) with the models replaced by stubs."""
from jargonaut.config import ANSWER_MAX_CLAUSES
from jargonaut.extractor import Extraction, Span
from jargonaut.pipeline import Answer, Conversation
from jargonaut.router import Route


class StubSystem:
    def __init__(self, routes):
        self.routes, self.asked, self.questions, self.explained = routes, [], [], []

    def route(self, question):
        return self.routes.get(question, Route(None, "out_of_scope"))

    def answer_category(self, contract, category, route=None, question=None):
        self.asked.append(category)
        self.questions.append(question)
        spans = [Span(9.0 - i, name, 10 * i, 10 * i + 4, f"c_{i:04d}", i + 1)
                 for i, name in enumerate(["best", "second", "third", "fourth"])]
        return (Answer("answer", "an answer", category=category, question=question),
                Extraction(spans[0], True, 6.25, 0.9, spans[1:]))

    def answer_spans(self, contract, question, spans, extraction, base, timings=None):
        self.explained.append((question, [s.text for s in spans]))
        return Answer("answer", "an answer", category=base["category"], question=question)

    def found_topics(self, contract):
        return [{"category": "Governing Law", "topic": "Governing law", "question": "Which law applies?", "pages": [2]}]


def test_out_of_scope_suggests_only_topics_the_contract_has():
    c = Conversation(StubSystem({}), contract=None)
    a = c.reply("What counts as confidential information?")
    assert a.kind == "out_of_scope" and [s["category"] for s in a.suggestions] == ["Governing Law"]
    assert "governing law" in a.message


def test_help_only_for_whole_messages():
    system = StubSystem({"help me understand the insurance clause": Route("Insurance", "gemma")})
    c = Conversation(system, contract=None)
    assert c.reply("hi").kind == "help" and c.reply("Help?").kind == "help"
    assert c.reply("help me understand the insurance clause").category == "Insurance"


def test_anything_else_pages_through_clauses_the_answer_did_not_use():
    system = StubSystem({"Which law applies?": Route("Governing Law", "gemma"),
                         "more about insurance": Route("Insurance", "gemma")})
    c = Conversation(system, contract=None)
    assert c.reply("anything else?").kind == "out_of_scope"     # nothing active yet: routed like any question
    c.reply("Which law applies?")
    # the answer used the best clause and the next ANSWER_MAX_CLAUSES - 1; "anything else?" gets the rest,
    # answered with the same question
    assert ANSWER_MAX_CLAUSES == 3
    assert c.reply("Anything else?").kind == "answer" and system.explained == [("Which law applies?", ["fourth"])]
    assert c.reply("more").kind == "no_evidence"                 # no further clauses
    assert c.reply("more about insurance").category == "Insurance" and system.asked[-1] == "Insurance"


def test_the_users_own_words_reach_the_answer_step():
    system = StubSystem({"can I get out of this deal early?": Route("Termination For Convenience", "gemma")})
    c = Conversation(system, contract=None)
    c.reply("can I get out of this deal early?")
    assert system.questions[-1] == "can I get out of this deal early?"
    c.reply_category("Insurance", "What insurance is required?")     # a suggestion button sends its wording
    assert system.questions[-1] == "What insurance is required?"


def test_clarification_then_choice_answers_the_original_question():
    torn = Route(None, "clarify", options=["Non-Compete", "Exclusivity"])
    system = StubSystem({"Can I sell other brands?": torn})
    c = Conversation(system, contract=None)
    a = c.reply("Can I sell other brands?")
    assert a.kind == "clarify" and [o["category"] for o in a.options] == ["Non-Compete", "Exclusivity"]
    assert c.reply("2").category == "Exclusivity" and system.questions[-1] == "Can I sell other brands?"
    c.reply("Can I sell other brands?")
    assert c.reply("exclusive dealing").category == "Exclusivity"   # answering with the topic's name
    c.reply("Can I sell other brands?")
    assert c.reply_category("Non-Compete").category == "Non-Compete"  # or with the button
    assert system.questions[-1] == "Can I sell other brands?"
