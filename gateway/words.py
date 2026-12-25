"""Compares texts that the model made from different amounts of audio."""
import re
from difflib import SequenceMatcher

# One token = one Chinese/Japanese character, or one word in other languages,
# together with the punctuation and spaces that follow it.
_CJK = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_TOKEN = re.compile(rf"\A[^\w]+|[{_CJK}][^\w]*|[^\W{_CJK}]+(?:['’\-.][^\W{_CJK}]+)*[^\w]*")
# Written as codes, because the full-width forms look like , ! ? ; : in many fonts.
COMMAS = ",\uff0c\u3001"
STOPS = ".!?;:\u3002\uff01\uff1f\uff1b\uff1a\u2026"
_SENTENCE_END = re.compile(r"[.!?\u3002\uff01\uff1f]")
_END = " \t\n" + COMMAS + STOPS
_AFTER_WORD = re.compile(r"[^\w]*\Z")
# Brackets and quotes that open belong to the word that follows
_OPENING = re.compile(r"\s*(?=[(\[{\uff08\u3010\u300a\u300c\u300e\u201c\u2018])|\Z")

# What stands between two parts of a text
SENTENCE_END, COMMA, NOTHING, UNKNOWN = 3, 2, 1, 0


def tokens(text):
    return _TOKEN.findall(text)


def key(token):
    """The token without punctuation and capitals, for comparing."""
    return re.sub(r"[^\w]", "", token).lower()


def without_end(text):
    """The model closes every text with a full stop, even in mid-sentence."""
    return text.rstrip(_END)


def _place(whole, beginning):
    """The number of tokens of `whole` that `beginning` covers, or None if that is unclear."""
    a, b = [key(t) for t in beginning], [key(t) for t in whole[:len(beginning) + 10]]
    blocks = [m for m in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks() if m.size]
    if not blocks:
        return None
    last = blocks[-1]
    place = last.b + last.size
    clear = last.a + last.size == len(a) and last.size >= min(3, len(a)) and place < len(whole)
    return place if clear else None


def between(whole, beginning):
    """What `whole` has where `beginning` ends.

    `whole` was made from more audio, so there the model knew how the speech went on.
    """
    all_tokens = tokens(whole)
    place = _place(all_tokens, tokens(beginning))
    if place is None:
        return UNKNOWN
    end = _AFTER_WORD.search(all_tokens[place - 1])[0]
    return SENTENCE_END if _SENTENCE_END.search(end) else COMMA if end.strip(_END) != end.strip() else NOTHING


def divide(whole, beginning):
    """Splits a text in two, so that both parts together still read as one.

    Returns `beginning` with the punctuation that `whole` has there, and the rest of `whole`.
    """
    all_tokens, part = tokens(whole), tokens(beginning)
    place = _place(all_tokens, part)
    if place is None:
        return beginning, "".join(all_tokens[len(part):])
    end = _AFTER_WORD.search(all_tokens[place - 1])[0]
    middle = _OPENING.search(end)
    return (_AFTER_WORD.sub("", beginning, count=1) + end[:middle.start()].rstrip(),
            end[middle.end():] + "".join(all_tokens[place:]))


def before(whole, following):
    """The part of `whole` before the text `following`, which begins inside `whole`."""
    all_tokens = tokens(whole)
    a, b = [key(t) for t in all_tokens], [key(t) for t in tokens(following)]
    match = SequenceMatcher(None, a, b, autojunk=False).find_longest_match()
    return "".join(all_tokens[:max(0, match.a - match.b)]) if match.size >= 3 else whole


def go_on(text, example):
    """`text` continues a sentence, so it gets no capital letter where `example` has none."""
    first, wanted = tokens(text)[:1], tokens(example)[:1]
    if first and wanted and key(first[0]) == key(wanted[0]) and first[0][1:].islower() and wanted[0][0].islower():
        return text[0].lower() + text[1:]
    return text
