"""Pure text post-processing applied after the refiner (or after STT when refine=none)."""
import re
import unicodedata

_EM_DASH = "—"  # em-dash U+2014; en-dash U+2013 is deliberately left alone
_WRAPPING = [('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’")]
_QUOTE_CHARS = set("\"'“”‘’")
# Opening quotes and brackets a sentence's first word may carry (shared with refine/basic.py and
# roman/convert.py).
OPENERS = "\"'“‘([{"
# A full stop that starts a number (.5) or a name (.env, .MD, ../src) is part of it, not the end
# of the sentence before it. Before a capitalised word (" .Then") it does end a sentence.
# The recording bar goes by a wider rule of its own: `_words` in original.py.
_OWN_POINT = r"\.(?=\d|[a-z]|[A-Z]{2}|\.?/)"
# A number, such a name or a path starts right here: 5, .5, -5, ₹.50, .env, /usr/bin.
_NUMBER_OR_NAME = re.compile(rf"/|[-+₹$€£]?(?:\d|{_OWN_POINT})")
# A comma right before a digit keeps its space too: "5 ,600" is not 5,600. So does a colon (:30),
# but not after a digit: "5 :30" is one time.
_SPACE_BEFORE_PUNCT = re.compile(rf"[ \t]+(?!{_OWN_POINT}|,\d|(?<!\d[ \t]):\d)([।,.!?;:])")
# Spaces are tried from the first one of a run only. That is for the speed on a long run of them.
_EM_DASH_WITH_SPACES = re.compile(rf"(?:(?<![ \t])[ \t]+)?{_EM_DASH}[ \t]*")
# What stands on each side of a long dash between two numbers: a digit, and a unit written on it
# (5pm, 50%, 5kg), on the right with the sign or the point that starts the number.
_UNIT = r"([A-Za-z\u0900-\u0963\u0971-\u097f%]{0,6})"
_NUMBER_BEFORE = re.compile(rf"\d{_UNIT}\Z")
_NUMBER_AFTER = re.compile(rf"[₹$€£]?\.?\d[\d.,:/]*{_UNIT}")
# What makes a dash right after it the start of something: nothing, a space, or an opening bracket or
# quote. A straight quote opens there only, else it closes ("no", the boys').
_OPEN = re.compile("(?:\\A|[\\s(\\[{“‘])[\"']*\\Z")
_HSPACE = re.compile(r"[ \t]+")

# Characters a "?"/"!" may be followed by before a stray danda: more "?"/"!", closing quotes
# and closing brackets, as in `He said "ok?"।` or `(ok?)।`.
_DANDA_LOOKAHEAD_SKIP = set("?!") | _QUOTE_CHARS | set(")]}")

_ASCII_LETTER = re.compile(r"[A-Za-z]")
_DEVANAGARI_LETTER = re.compile(r"[ऀ-ॿ]")

# A trailing "." on one of these does not end a sentence, so it never triggers the
# sentence-ender swap in the middle of an abbreviation.
_ABBREVIATIONS = {
    "e.g.", "i.e.", "etc.", "mr.", "mrs.", "ms.", "dr.", "vs.",
    "no.", "approx.", "fig.", "vol.", "jr.", "sr.", "st.",
}
# The same in Hindi. An ordinary word must never be on these lists: a sentence can end in न, जी or
# प्रो ("pro"), and then it has to get its danda. Titles are a list of their own for
# refine/basic.py. The second one there is डॉ. typed with two vowel signs.
_HINDI_TITLES = {"डॉ.", "ड\u093e\u0945.", "डा.", "पं.", "मि.", "मो.", "स्व.", "कु.", "इंजी."}
_HINDI_ABBREVIATIONS = {
    "रु.", "रू.", "नं.", "क्र.", "सं.", "पृ.", "प्रा.", "लि.", "प्रा.लि.", "उ.प्र.", "म.प्र.",
    "कि.मी.", "से.मी.", "सें.मी.", "मि.मी.", "कि.ग्रा.", "मि.ग्रा.", "मि.ली.", "वि.सं.", "ई.पू.",
}
# The start of a word up to its last full stop.
_UP_TO_LAST_STOP = re.compile(r"[^\s।]*\.")
# What may be the number of a list item: "2. ", at the start or after a space or a danda. The second
# group is such a number right after it. Two digits at most, since int() raises on a very long one.
_LIST_NUMBER = re.compile(r"(?<![^\s।])(\d{1,2})\.(?=\s+(?:(\d{1,2})\.\s)?)")
# Such numbers right after one another. The limit keeps a row of thousands of them fast.
_NUMBER_ROW = re.compile(r"(?:\d{1,2}\.\s+){1,20}")


def _number_dash(match: re.Match) -> str:
    """The hyphen or minus sign that this long dash stands for, or the dash as it is."""
    text, start, dash = match.string, match.start(), match[0]
    after = _NUMBER_AFTER.match(text, match.end())
    if not after:
        return dash
    space_before, space_after = dash[0] != _EM_DASH, dash[-1] != _EM_DASH
    before = _NUMBER_BEFORE.search(text[max(0, start - 8):start])
    # "at 5pm" and then "6 people" are not a range: a unit on the first number needs one on both.
    if before and space_before == space_after and (after[1] or not before[1]):
        return " - " if space_before else "-"
    # "10", a space, and the dash right on "12": whether it is a range or a minus, nobody can tell.
    starts = space_before or _OPEN.search(text, max(0, start - 8), start)
    if starts and not before and not space_after:
        return " -" if space_before else "-"
    return dash


def number_dashes(text: str) -> str:
    """`text` with a long dash that belongs to a number written as a hyphen: between two numbers it
    is a range or a code (5-6), and right before a number, after a word and a space, a minus sign
    (-5). Any other long dash stays: `normalize` makes it a comma."""
    return _EM_DASH_WITH_SPACES.sub(_number_dash, text) if _EM_DASH in text else text


def _strip_wrapping_quotes(text: str) -> str:
    if len(text) < 2:
        return text
    for left, right in _WRAPPING:
        if text.startswith(left) and text.endswith(right):
            inner = text[1:-1]
            if _QUOTE_CHARS & set(inner):
                return text  # a quote inside means the wrapping pair is part of the content
            return inner.strip()
    return text


def is_hindi_abbreviation(word: str) -> bool:
    """Whether `word`, in NFC and with its full stop, is in `_HINDI_ABBREVIATIONS`, alone or right
    after a number ("500रु.")."""
    return re.split(r"\d", word)[-1] in _HINDI_ABBREVIATIONS


def _is_abbreviation_dot(text: str, index: int) -> bool:
    """True when the "." at `index` closes an abbreviation like "e.g." or "डॉ." rather than a
    sentence."""
    start = index
    while start > 0 and not (text[start - 1].isspace() or text[start - 1] in "।?!"):
        start -= 1
    word = unicodedata.normalize("NFC", text[start:index + 1].lstrip(OPENERS)).lower()
    return word in _ABBREVIATIONS or word in _HINDI_TITLES or is_hindi_abbreviation(word)


def _abbreviation_starts(text: str, start: int) -> bool:
    """Whether the word at `start` is an abbreviation with its full stop."""
    word = _UP_TO_LAST_STOP.match(text, start)
    return bool(word) and _is_abbreviation_dot(text, word.end() - 1)


def _counts_up(numbers: list[int]) -> bool:
    return numbers == [*range(1, len(numbers) + 1)]


def _answers_start(text: str, start: int) -> bool:
    """Whether the number at `start` is the first one of a list of answers, as in "1. 1. 2. 4.". In
    "कमरा 1. 1. 2. 2. 4." it ends a sentence, and the list comes after it. If the numbers can be
    read in both ways, what follows them (a word, or the last number) is the last answer."""
    numbers = [int(n) for n in re.findall(r"\d+", _NUMBER_ROW.match(text, start)[0])]
    return _counts_up(numbers[::2]) and (len(numbers) % 2 == 1 or not _counts_up(numbers[1::2]))


def _list_number_dots(text: str) -> set[int]:
    """Where the full stops of the numbered lists in `text` are. A list counts up from 1 and has at
    least two numbers: a lone "5." or "1." ends a sentence."""
    dots: set[int] = set()
    run: list[int] = []
    for match in _LIST_NUMBER.finditer(text):
        number = int(match[1])
        # In "1. दूध 2. 2. ब्रेड" the first 2 says how much, because the next number of the list (or
        # the first of a new one) comes right after it.
        if (int(match[2] or 0) in (len(run) + 1, 1)
                and (run or not _answers_start(text, match.start()))):
            continue
        if number == 1:
            run = []
        if number == len(run) + 1:
            run.append(match.end() - 1)
            if number > 1:
                dots.update(run)
    return dots


def _ends_sentence(text: str, index: int, list_dots: set[int]) -> bool:
    """Whether the danda, "?", "!" or "." at `index` ends a sentence. A "." does so at the end or
    before a space, but not in an abbreviation or after the number of a list item."""
    if text[index] != ".":
        return True
    return ((index + 1 == len(text) or text[index + 1].isspace())
            and index not in list_dots and not _is_abbreviation_dot(text, index))


def _last_letter_token_scripts(sentence_text: str) -> tuple[bool, bool]:
    """(has_latin, has_devanagari) for the last whitespace token of `sentence_text` that
    contains a letter in either script, ignoring trailing punctuation and quotes. Tokens
    with no letter at all (pure punctuation, numbers) are skipped when scanning backward.
    Returns (False, False) when no token in the sentence contains a letter.
    """
    for token in reversed(sentence_text.split()):
        has_latin = bool(_ASCII_LETTER.search(token))
        has_devanagari = bool(_DEVANAGARI_LETTER.search(token))
        if has_latin or has_devanagari:
            return has_latin, has_devanagari
    return False, False


def _word_scripts(sentence_text: str) -> tuple[bool, bool] | None:
    """The same as `_last_letter_token_scripts`, but None when the sentence has no letter in any
    script: it is only a number, or only marks."""
    scripts = _last_letter_token_scripts(sentence_text)
    return scripts if any(scripts) or any(map(str.isalpha, sentence_text)) else None


def _needs_space(text: str, index: int) -> bool:
    """Whether a full stop right before `index` would run into what is there: a word, a number, a
    name such as .env, a path, or an opening bracket or quote. Not a closing one, and not a straight
    quote, which may be closing, unless an abbreviation comes after it: a second pass would not know
    'this."डॉ.' again."""
    return (text[index:index + 1].isalnum() or text[index:index + 1] in tuple("([{“‘@#")
            or _NUMBER_OR_NAME.match(text, index) is not None or _abbreviation_starts(text, index))


def fix_sentence_enders(text: str, roman: bool = False) -> str:
    """Make a sentence's closing "।" or "." follow the script of that sentence's last word.

    A sentence whose last word is Latin-script should end in ".", and one whose last word is
    Devanagari should end in "।". The refiner is asked to do this but does not always obey,
    so it is enforced here as a deterministic pass. "?" and "!" end a sentence too but are
    script-neutral and never rewritten; a "." inside a number (`3.5`), in an abbreviation (`e.g.`,
    `डॉ.`) or after the number of a list item (`2. `) is not a sentence end at all. A last word that
    mixes both scripts, and a sentence with no letters in either script, are left unchanged. One
    exception: the danda of a sentence that is only a number goes by the last sentence before it
    that has a word, or at the start of the text by the first one after it. So "Theek hai. 500।"
    ends in a full stop too. In a text with no word at all it is a full stop if `roman`, which says
    that this dictation's Hindi words are written in Roman script.

    A danda needs no space after it, but a full stop does (`_needs_space`): "this।5" becomes
    "this. 5", since "this.5" reads as .5, and "hai।kal" becomes "hai. kal".

    A stray Devanagari danda that follows a Latin "?" or "!" (possibly with spaces before the
    punctuation) is dropped: the Latin punctuation already closes the sentence and the danda was
    never appropriate for a Latin-ending sentence. This only applies when the last letter token
    of the sentence is Latin-script; a Devanagari-ending sentence keeps its danda.
    """
    chars = list(text)
    n = len(text)
    list_dots = _list_number_dots(text)
    ends = [i for i, char in enumerate(text)
            if char in "।?!." and _ends_sentence(text, i, list_dots)]
    starts = [0, *(i + 1 for i in ends)]
    # The scripts of each sentence's last word, and of the last word after the last end mark.
    words = [_word_scripts(text[start:end]) for start, end in zip(starts, [*ends, n])]
    nearest = next(filter(None, words), (True, False) if roman else None)
    for start, i, scripts in zip(starts, ends, words):
        char = text[i]
        if scripts:
            nearest = scripts
        elif char != "." and any(map(str.isnumeric, text[start:i])):   # only a number
            scripts = nearest
        has_latin, has_devanagari = scripts or (False, False)
        if char in "।?!":
            if char == "।":
                if has_latin and not has_devanagari:
                    # "Dr.।" is one full stop, but "wait..।" is an ellipsis.
                    chars[i] = stop = "" if re.search(r"(?<!\.)\.\Z", text[max(0, i - 2):i]) else "."
                    # "done।।" is one sentence end: the rest of the run goes in the same pass.
                    j = i + 1
                    while j < n and text[j] == "।":
                        chars[j] = ""
                        j += 1
                    if _needs_space(text, j):
                        chars[i] = stop + " "
            if char in "?!":
                # Drop every trailing danda when the sentence's last word is Latin-script.
                if has_latin and not has_devanagari:
                    # Look ahead over "?"/"!" repetitions and closing quotes or brackets.
                    j = i + 1
                    while j < n and text[j] in _DANDA_LOOKAHEAD_SKIP:
                        j += 1
                    dropped = j
                    while j < n and text[j] == "।":
                        chars[j] = ""
                        j += 1
                    if j > dropped and _abbreviation_starts(text, j):   # as in `_needs_space`
                        chars[dropped] = " "
        # A dot that is part of a ".." run is an ellipsis, never a full stop to swap: the swap
        # would leave "मैं..।". It still closes the sentence for the next one's start.
        elif has_devanagari and not has_latin and text[i - 1] != ".":
            chars[i] = "।"
    return "".join(chars)


def normalize(text: str, roman: bool = False) -> str:
    """The last tidy-up before the paste. `roman`: see `fix_sentence_enders`."""
    out = _strip_wrapping_quotes(text.strip())
    out = _EM_DASH_WITH_SPACES.sub(", ", number_dashes(out))
    out = "\n".join(_HSPACE.sub(" ", line).strip() for line in out.split("\n"))
    out = _SPACE_BEFORE_PUNCT.sub(r"\1", out)
    out = fix_sentence_enders(out, roman)
    # Dropping a trailing danda can leave the whole text wrapped in quotes ('"ok?"' + danda);
    # strip them again here so one pass is final and normalize stays idempotent.
    return _strip_wrapping_quotes(out.strip()).strip()
