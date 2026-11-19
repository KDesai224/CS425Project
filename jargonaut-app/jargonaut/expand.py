"""Step 5: grow the extracted span to its whole clause (40 to about 300 words).

expand_to_clause is copied unchanged from Grpproj/scripts/02_build_pipeline_set.py.
The same function built the CUAD and ContractNLI sources of Gemma's synthetic
training pairs (Grpproj step 7), so the simplifier sees passages shaped like the
ones it was trained on. clause_span is the same logic, also returning where the
passage sits in the text, for page and section lookup; tests/test_components.py
checks that the two always give the same passage.

The app itself uses section_clause_span (below), which keeps the passage inside the
span's section; see the note above it.
"""
import re

from .config import CLAUSE_MAX_WORDS as MAX_WORDS
from .config import CLAUSE_MIN_WORDS as MIN_WORDS


def expand_to_clause(text, start, end):
    """Grow [start, end) to whole paragraphs until the passage has MIN_WORDS words,
    then cut it back to MAX_WORDS around the span if it is too long."""
    blocks = [(m.start(), m.end()) for m in re.finditer(r"[^\n]+", text)]
    inside = [i for i, (s, e) in enumerate(blocks) if s < end and e > start]
    if not inside:
        return None
    lo, hi = inside[0], inside[-1]
    words = lambda: len(text[blocks[lo][0] : blocks[hi][1]].split())
    while words() < MIN_WORDS and (lo > 0 or hi < len(blocks) - 1):
        if hi < len(blocks) - 1:
            hi += 1
        if words() < MIN_WORDS and lo > 0:
            lo -= 1
    passage_start, passage_end = blocks[lo][0], blocks[hi][1]
    if len(text[passage_start:passage_end].split()) > MAX_WORDS:
        # Keep the span and add context on both sides up to the limit, starting
        # and ending on a sentence boundary where there is one.
        budget = max(0, MAX_WORDS - len(text[start:end].split())) // 2
        before = " ".join(text[passage_start:start].split(" ")[-budget:]) if budget else ""
        after = " ".join(text[end:passage_end].split(" ")[:budget]) if budget else ""
        before = re.sub(r"^.*?[.;:]\s+(?=[A-Z(\"])", "", before, count=1, flags=re.S)
        last_stop = after.rfind(". ")
        if not after.rstrip().endswith(".") and last_stop >= 0:
            after = after[: last_stop + 1]
        return (before + text[start:end] + after).strip()
    return re.sub(r"\s*\n\s*", "\n", text[passage_start:passage_end]).strip()


def clause_span(text, start, end):
    """(passage, passage_start, passage_end): expand_to_clause's passage and its offsets in text.

    The passage is text[passage_start:passage_end] with surrounding whitespace removed,
    and, when whole paragraphs are kept, the whitespace around line breaks collapsed.
    """
    blocks = [(m.start(), m.end()) for m in re.finditer(r"[^\n]+", text)]
    inside = [i for i, (s, e) in enumerate(blocks) if s < end and e > start]
    if not inside:
        return None
    lo, hi = inside[0], inside[-1]
    words = lambda: len(text[blocks[lo][0] : blocks[hi][1]].split())
    while words() < MIN_WORDS and (lo > 0 or hi < len(blocks) - 1):
        if hi < len(blocks) - 1:
            hi += 1
        if words() < MIN_WORDS and lo > 0:
            lo -= 1
    passage_start, passage_end = blocks[lo][0], blocks[hi][1]
    if len(text[passage_start:passage_end].split()) > MAX_WORDS:
        budget = max(0, MAX_WORDS - len(text[start:end].split())) // 2
        # Both pieces are exact substrings: the tail of text[passage_start:start] and the
        # head of text[end:passage_end] (splitting on " " and re-joining loses nothing).
        before = " ".join(text[passage_start:start].split(" ")[-budget:]) if budget else ""
        after = " ".join(text[end:passage_end].split(" ")[:budget]) if budget else ""
        before = re.sub(r"^.*?[.;:]\s+(?=[A-Z(\"])", "", before, count=1, flags=re.S)
        last_stop = after.rfind(". ")
        if not after.rstrip().endswith(".") and last_stop >= 0:
            after = after[: last_stop + 1]
        s, e = start - len(before), end + len(after)
        passage = text[s:e]
    else:
        s, e = passage_start, passage_end
        passage = re.sub(r"\s*\n\s*", "\n", text[s:e])
    # strip() removes all leading/trailing whitespace from the passage, so the offsets
    # move to the first and last non-space characters of the raw slice.
    raw = text[s:e]
    s += len(raw) - len(raw.lstrip())
    e -= len(raw) - len(raw.rstrip())
    return passage.strip(), s, e


# --- The app's passage (2026-11-09) ----------------------------------------------------
# expand_to_clause and clause_span above stay as Grpproj wrote them, for the parity checks.
# On real contracts their 40-word minimum pulled in the next section ("8. Governing Law.
# ... 9. Entire Agreement. ..."): the rewrite then explained an unrelated clause, and the
# NLI check counted the heading and the extra clause against it. section_clause_span
# uses the same growth rule, but only inside the span's own section, and drops heading
# text (the answer shows the section separately).

def section_bounds(headings, start, end, length):
    """(lo, hi): from the last heading at or before start (else the text's start) to the
    first heading at or after end (else the text's end). Headings are in text order."""
    lo, hi = 0, length
    for h in headings:
        if h.start <= start:
            lo = h.start
        elif h.start >= end:
            hi = h.start
            break
    return lo, hi


def _without_headings(passage, heads):
    """Drop heading lines, and run-in titles at the start of a paragraph
    ("8. Governing Law. This Agreement ..." -> "This Agreement ...")."""
    patterns = [re.compile(r"\s*" + r"\s+".join(map(re.escape, h.text.split())) + r"\s*[.:]?\s*") for h in heads]
    titles = [" ".join(h.text.split()) for h in heads]
    lines = []
    for line in passage.split("\n"):
        flat = " ".join(line.split()).rstrip(".:")
        if len(flat) >= 3 and any(flat in t for t in titles):     # one line of a two-line title ("ARTICLE 9" / "TERM")
            continue
        for p in patterns:
            m = p.match(line)
            if m:
                line = line[m.end():]
                break
        if line.strip():
            lines.append(line.strip())
    return "\n".join(lines)


# Clause headings a PDF left inside a paragraph, where the heading reader cannot see them:
# a numbered upper-case title run in after a sentence (". 11. SEVERABILITY; GOVERNING LAW. In the
# event ..."), and the next clause's title stuck to the end of a paragraph ("... in part. 13 Cumulative rights").
_INLINE_HEADING = re.compile(r"(?<=[.;:])\s+(?=\d{1,2}(?:\.\d{1,2})*\.?\s+[A-Z][A-Z0-9 ;,&'/()-]{2,60}[.:](?:\s|$))")
_LEADING_TITLE = re.compile(r"^\d{1,2}(?:\.\d{1,2})*\.?\s+[A-Z][A-Z0-9 ;,&'/()-]{2,60}[.:]\s+")
_TRAILING_TITLE = re.compile(r"(?<=[.;:])\s+\d{1,2}(?:\.\d{1,2})*\.?\s+[A-Z][a-z]+(?:\s+[a-z]+){0,5}\s*$")


_INLINE_TITLE = re.compile(r"(\d{1,2}(?:\.\d{1,2})*)\.?\s+([A-Z][A-Z0-9 ;,&'/()-]{2,60}?)\s*[.:](?:\s|$)")


def inline_heading(text, start, headings=()):
    """(level, title) of the heading left inside a paragraph that the clause at start falls
    under ("11. SEVERABILITY; GOVERNING LAW"), or None. The heading reader only sees headings
    that start a paragraph, so without this the clause would be cited under the one before."""
    lo_b, _ = section_bounds(headings, start, start, len(text))
    last = None
    for m in _INLINE_HEADING.finditer(text, lo_b, min(len(text), start + 100)):
        if m.end() <= start:
            last = m.end()
    t = _INLINE_TITLE.match(text, last) if last is not None else None
    if not t:
        return None
    return t.group(1).count(".") + 1, f"{t.group(1)}. {t.group(2).strip()}"


def section_clause_span(text, start, end, headings=()):
    """(passage, passage_start, passage_end) like clause_span, but the passage never
    crosses a section heading, including one left inside a paragraph, and leaves heading
    text out. A short section gives a short passage. Falls back to the span's own text
    if nothing else is left."""
    lo_b, hi_b = section_bounds(headings, start, end, len(text))
    for m in _INLINE_HEADING.finditer(text, lo_b, hi_b):
        if m.end() <= start:
            lo_b = m.end()
        elif m.start() >= end:
            hi_b = m.start()
            break
    # lines, cut to the bounds where a bound falls inside one
    blocks = [(max(m.start(), lo_b), min(m.end(), hi_b)) for m in re.finditer(r"[^\n]+", text)
              if m.end() > lo_b and m.start() < hi_b]
    inside = [i for i, (s, e) in enumerate(blocks) if s < end and e > start]
    if not inside:
        return None
    lo, hi = inside[0], inside[-1]
    words = lambda: len(text[blocks[lo][0] : blocks[hi][1]].split())
    while words() < MIN_WORDS and (lo > 0 or hi < len(blocks) - 1):
        if hi < len(blocks) - 1:
            hi += 1
        if words() < MIN_WORDS and lo > 0:
            lo -= 1
    s, e = blocks[lo][0], blocks[hi][1]
    if len(text[s:e].split()) > MAX_WORDS:
        budget = max(0, MAX_WORDS - len(text[start:end].split())) // 2
        before = " ".join(text[s:start].split(" ")[-budget:]) if budget else ""
        after = " ".join(text[end:e].split(" ")[:budget]) if budget else ""
        before = re.sub(r"^.*?[.;:]\s+(?=[A-Z(\"])", "", before, count=1, flags=re.S)
        last_stop = after.rfind(". ")
        if not after.rstrip().endswith(".") and last_stop >= 0:
            after = after[: last_stop + 1]
        s, e = start - len(before), end + len(after)
    passage = re.sub(r"\s*\n\s*", "\n", text[s:e]).strip()
    heads = [h for h in headings if lo_b <= h.start < hi_b]
    cleaned = _TRAILING_TITLE.sub("", _LEADING_TITLE.sub("", _without_headings(passage, heads)))
    passage = cleaned or passage or text[start:end].strip()
    raw = text[s:e]
    s += len(raw) - len(raw.lstrip())
    e -= len(raw) - len(raw.rstrip())
    return passage, s, e
