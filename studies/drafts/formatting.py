"""A single non-substantive repair of layout errors.

Move an explicit verdict to the end or restore its missing
newline. A delimiter between an opening verdict and its reason may be
removed. Never infer a verdict from free prose or change any words.
"""

import re

from prompts import VERDICT, parse

MARKER = re.compile(r"(?i)\bVERDICT\b")
OPENING = re.compile(
    r"(?is)(?P<line>(?:\*\*)?VERDICT(?:[ \t]*:[ \t]*|[ \t]+)(?:YES|NO)(?:\*\*)?)"
    r"[ \t]*[:.,!–—-][ \t\n]+(?P<reason>.+)"
)
PAREN = re.compile(
    r"(?is)(?P<line>(?:\*\*)?VERDICT(?:[ \t]*:[ \t]*|[ \t]+)(?:YES|NO)[.!]?(?:\*\*)?)"
    r"[ \t]+(?P<reason>\(.*\)[.!]?)"
)
BRACKET_END = re.compile(
    r"(?is)(?P<reason>.+?)\s+\([ \t]*(?P<line>(?:\*\*)?VERDICT[^\n()]+?)[ \t]*\)[.!]?"
)
END = re.compile(
    r"(?i)(?P<prefix>.*[.!?,:;–—])(?P<sep>[ \t]+)(?P<line>(?:\*\*)?VERDICT[^\n]*)\Z", re.DOTALL
)


def restore_layout(text, writer):
    """Return null for any ambiguous case or if no repair is needed."""
    s = text.strip()
    if parse(s, writer) is not None or len(MARKER.findall(s)) != 1:
        return None
    parts = s.splitlines()
    if not parts:
        return None
    standalone = [
        i for i, p in enumerate(parts) if VERDICT.fullmatch(p.strip().replace("**", "").strip())
    ]
    if len(parts) > 1 and len(standalone) == 1:
        index = standalone[0]
        line = parts[index].strip()
        reason = "\n".join(parts[:index] + parts[index + 1 :]).strip()
        method = "opening_line" if index == 0 else "standalone"
    elif match := PAREN.fullmatch(s):
        line = match["line"]
        reason = match["reason"]
        method = "parenthetical"
    elif match := OPENING.fullmatch(s):
        reason = match["reason"].strip()
        line = match["line"]
        method = "opening_punctuation"
    elif match := BRACKET_END.fullmatch(s):
        reason = match["reason"]
        line = match["line"]
        method = "parenthesis_at_end"
    elif match := END.fullmatch(s):
        reason = match["prefix"]
        line = match["line"]
        method = "newline"
    else:
        return None
    if re.search(r"(?im)^\s*(?:\*\*)?(?:YES|NO)\b[.!]?(?:\*\*)?\s*$", reason):
        return None
    if not any(v.isalpha() for v in reason):
        return None
    candidate = reason + "\n" + line
    if parse(candidate, writer) is None:
        return None
    return {"method": method, "text": candidate}


def delivery(attempts, writer):
    """An initial format fix and a retry are mutually exclusive."""
    first = attempts[0]
    repair = restore_layout(first["text"], writer)
    if len(attempts) == 2 and (repair or first["answer"] is not None):
        raise ValueError("Unnecessary retry")
    canonical = repair["text"] if repair else attempts[-1]["text"].strip()
    vote = parse(canonical, writer)
    return {
        "vote": vote,
        "layout": repair["method"] if repair else None,
        "delivered": canonical if vote is not None else None,
    }
