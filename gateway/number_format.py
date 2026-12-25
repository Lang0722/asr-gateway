"""Writes spoken numbers as digits (needs the wetext package, zh and en only)."""
import re

from .live_text import COMMAS, STOPS

_cache = {}


def _normalizer(lang):
    if lang not in _cache:
        from wetext import Normalizer
        _cache[lang] = Normalizer(lang=lang, operator="itn")
    return _cache[lang]


def format_numbers(text, language):
    if language == "auto":
        language = "zh" if re.search(r"[\u4e00-\u9fff]", text) else "en"
    if language not in ("zh", "en") or re.search(r"[\u3040-\u30ff]", text):
        return text
    out = _normalizer(language).normalize(text)
    if language == "zh":
        # Use natural Chinese forms instead of 2026/12/25 and 3:30p.m.
        out = re.sub(r"(\d{4})/(\d{1,2})/(\d{1,2})(?!\d)",
                     lambda m: f"{m[1]}年{int(m[2])}月{int(m[3])}日" if "年" in text else m[0], out)
        out = re.sub(r"(\d{1,2}:\d{2})p\.m\.", lambda m: ("晚上" if "晚上" in text else "下午") + m[1], out)
        out = re.sub(r"(\d{1,2}:\d{2})a\.m\.", lambda m: ("早上" if "早上" in text else "上午") + m[1], out)
    out = re.sub(r"(?<=\d) %", "%", out)
    return re.sub(r"\s+([,.!?;:])(?=\s|$)", r"\1", out).strip()


_WIDE = "".join(c for c in COMMAS + STOPS if ord(c) > 127) + (
    "\u201c\u201d\u2018\uff08\uff09\u300a\u300b\u300c\u300d")        # Quotes and brackets


def strip_punctuation(text):
    """Removes sentence punctuation but keeps 3.5, 10:30, it's and e-mail."""
    text = re.sub(rf"[{_WIDE}]+", " ", text)
    text = re.sub(r"(?<!\w)[^\w\s$€£¥%#+@-]+|[,.!?;:\"()]+(?=\s|$)", "", text)
    return re.sub(r"\s+", " ", text).strip()


def warm_up():
    """Loads the rules at startup, so the first user does not wait for them."""
    try:
        format_numbers("一", "zh")
        format_numbers("one", "en")
    except ImportError:
        pass
