"""Hindi words in Roman script: what `refine.hindi_script = "roman"` does to a dictation.

`to_roman` (convert.py) changes the script of the Devanagari words and nothing else, with its own
guard; `rules.py` spells a Hindi word by rule, `words.py` holds the Hindi words whose chat
spelling is settled, and `english.py` the English words Whisper writes in Devanagari.

`to_english` is for a dictation that stays in Devanagari: a "hello" on its own (हलो) is written in
English.
"""
from .convert import (REASON_ERROR, REASON_GUARD, REASON_UNKNOWN, Romanized, to_english,
                      to_roman)

__all__ = ["REASON_ERROR", "REASON_GUARD", "REASON_UNKNOWN", "Romanized", "to_english",
           "to_roman"]
