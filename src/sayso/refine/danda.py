"""The end mark of a Roman-script sentence in the Smart model's reply: a full stop, not a danda.

Only that mark changes: never a word, and never a question mark. Whether a sentence is a question
is for the speech model and the clean-up model to say, not for a list of words here.
"""
from __future__ import annotations

import re

# The whitespace that follows a sentence mark; the capture group keeps it for the join.
_SPLIT = re.compile(r"(?<=[.?!।॥])(\s+)")
_DEVANAGARI_LETTER = re.compile("[\u0900-\u0963\u0966-\u097f]")


def latin_danda_to_period(text: str) -> str:
    """A sentence that ends in a danda (। or ॥) but has no Devanagari letter in it is a Roman-script
    sentence ("karna chahiye।"): its mark becomes ".". A sentence with any Devanagari letter, mixed
    lines included, is left alone, and so is one that is only a number ("500।"), which
    `textnorm.fix_sentence_enders` settles by its neighbours. Never touches a word."""
    parts = _SPLIT.split(text)
    out = []
    for i, p in enumerate(parts):
        if i % 2 == 0:
            core = p.rstrip()
            if (core and core[-1] in "।॥" and any(map(str.isalpha, core))
                    and not _DEVANAGARI_LETTER.search(core)):
                p = core[:-1] + "." + p[len(core):]
        out.append(p)
    return "".join(out)
