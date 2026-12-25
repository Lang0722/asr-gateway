"""Shows live text that can correct itself.

Each refresh re-reads the whole sentence, so the newest result is the best one
and is always shown as it is. The beginning on which the last results agree is
marked as stable. It rarely changes, but it can.
"""
import re

# One token = one Chinese/Japanese character, or one word in other languages,
# together with the punctuation and spaces that follow it.
_CJK = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_TOKEN = re.compile(rf"\A[^\w]+|[{_CJK}][^\w]*|[^\W{_CJK}]+(?:['’\-.][^\W{_CJK}]+)*[^\w]*")
# Written as codes, because the full-width forms look like , ! ? ; : in many fonts.
COMMAS = ",\uff0c\u3001"
STOPS = ".!?;:\u3002\uff01\uff1f\uff1b\uff1a\u2026"
_END_PUNCT = " \t\n" + COMMAS + STOPS


def tokens(text):
    return _TOKEN.findall(text)


def key(token):
    """The token without punctuation and capitals, for comparing."""
    return re.sub(r"[^\w]", "", token).lower()


def end_of_sentence(text, beginning):
    """Checks whether `beginning` is where a sentence ends inside `text`.

    `text` was made from more audio, so the model knew how the speech went on. If it
    still ends a sentence there, that is real. Returns both halves of `text`, or None.
    """
    whole, part = tokens(text), [k for k in map(key, tokens(beginning)) if k][-4:]
    keys = [key(t) for t in whole]
    expected = len(tokens(beginning))
    places = [i for i in range(len(part), len(whole)) if keys[i - len(part):i] == part]
    if not part or not places:
        return None
    place = min(places, key=lambda i: abs(i - expected))
    if abs(place - expected) > 3 or not re.search(r"[.!?\u3002\uff01\uff1f]", whole[place - 1]):
        return None
    return "".join(whole[:place]), "".join(whole[place:])


class LiveText:
    AGREE = 3      # This many results in a row must agree

    def __init__(self):
        self.recent = []

    def update(self, text):
        """Takes the newest result. Returns (stable, draft); together they are the text."""
        # The model closes every result with a full stop, even mid-sentence.
        new = tokens(text.rstrip(_END_PUNCT))
        self.recent = [*self.recent, new][-self.AGREE:]
        stable = 0
        if len(self.recent) == self.AGREE:
            for words in zip(*self.recent):
                if len({key(w) for w in words}) > 1:
                    break
                stable += 1
        # The newest word may still be half-spoken, so it is never stable.
        stable = max(0, min(stable, len(new) - 1))
        return "".join(new[:stable]), "".join(new[stable:])
