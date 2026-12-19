"""Deterministic question-mark post-check for Hindi, English and Hinglish dictation.

The Smart model's gate (v3 + qmark) runs this on the model's reply before the guards.
`fix_question_marks(text)`: per sentence, if it is a CLEAR question, make its terminal mark `?`
(replacing a danda or full stop, or adding one). It never touches a word, so the word guards are
unaffected, and the whitespace between sentences is kept as it was. Conservative on purpose:
indirect questions ("मुझे पता नहीं क्या हुआ", "I know what happened") and mid-sentence English
wh-words are left alone.
"""
from __future__ import annotations

import re

EDGE = ".,?!।॥;:\"'“”‘’()"
WH_HI = {"क्या", "कौन", "कब", "कहाँ", "कहां", "क्यों", "क्यूँ", "कैसे", "कैसा", "कैसी", "कितना",
         "कितने", "कितनी", "किसने", "किसको", "किसे", "किसका", "किसकी", "किससे", "किधर", "कौनसा",
         "कौनसी", "किसमें"}
WH_HI_ANY_POS = WH_HI - {"क्या"}
CONNECT = {"और", "तो", "अच्छा", "अरे", "हाँ", "हां", "जी", "फिर", "अब", "वैसे", "ok", "okay", "so",
           "well", "also", "and", "but", "accha", "acha", "यार", "सुनो", "देखो", "बताओ", "please",
           "hey", "hi"}
WH_EN = {"what", "when", "where", "why", "who", "whom", "whose", "which", "how", "is", "are", "am",
         "was", "were", "do", "does", "did", "can", "could", "will", "would", "shall", "should",
         "have", "has", "had", "may", "might"}
INDIRECT = {"पता", "मालूम", "बता", "बताइए", "बताओ", "बताता", "बताती", "देखो", "सोच", "समझ", "जानता",
            "जानती", "जानते", "पूछ", "पूछा", "जब", "tell", "know", "wonder", "ask", "asked", "sure"}
TAG_END = [("है", "ना"), ("हैं", "ना"), ("हो", "ना"), ("थे", "ना"), ("था", "ना"), ("न",), ("ना",),
           ("right",), ("isn't", "it"), ("doesn't", "it"), ("don't", "you"), ("won't", "you")]
# The whitespace that follows a sentence mark; the capture group keeps it for the join.
_SPLIT = re.compile(r"(?<=[.?!।॥])(\s+)")


def _toks(s: str) -> list[str]:
    return [t.strip(EDGE).casefold() for t in s.split() if t.strip(EDGE)]


def is_question(sentence: str) -> bool:
    t = _toks(sentence)
    if len(t) < 2:
        return False
    if any(w in INDIRECT for w in t) and not (t[0] in WH_EN or t[0] in WH_HI):
        # indirect speech ("मुझे पता नहीं क्या हुआ", "I know what happened")
        if not (t[0] in CONNECT and len(t) > 1 and (t[1] in WH_EN or t[1] in WH_HI)):
            return False
    i = 0
    while i < len(t) - 1 and t[i] in CONNECT:
        i += 1
    head = t[i]
    if head in WH_HI:
        return True
    if head in WH_EN:
        # "do not ...", "will not" are commands or statements
        nxt = t[i + 1] if i + 1 < len(t) else ""
        return nxt not in {"not", "n't"} and not nxt.endswith("n't")
    if any(w in WH_HI_ANY_POS for w in t):
        return True
    if "क्या" in t[:4]:
        return True
    for tag in TAG_END:
        if len(t) > len(tag) and tuple(t[-len(tag):]) == tag:
            return True
    return False


def fix_question_marks(text: str) -> str:
    parts = _SPLIT.split(text.strip())
    out = []
    for i, p in enumerate(parts):
        if i % 2:          # a separator: keep it as it was
            out.append(p)
            continue
        core = p.rstrip()
        if core and is_question(core):
            if core[-1] in ".।॥":
                core = core[:-1] + "?"
            elif core[-1] not in "?!":
                core = core + "?"
        out.append(core)
    return "".join(out)


_DEVANAGARI_LETTER = re.compile("[\u0900-\u0963\u0966-\u097f]")


def latin_danda_to_period(text: str) -> str:
    """A sentence that ends in a danda (। or ॥) but has no Devanagari letter in it is a Roman-script
    sentence ("karna chahiye।"): its mark becomes ".". A sentence with any Devanagari letter, mixed
    lines included, is left alone. Never touches a word."""
    parts = _SPLIT.split(text)
    out = []
    for i, p in enumerate(parts):
        if i % 2 == 0:
            core = p.rstrip()
            if core and core[-1] in "।॥" and not _DEVANAGARI_LETTER.search(core):
                p = core[:-1] + "." + p[len(core):]
        out.append(p)
    return "".join(out)
