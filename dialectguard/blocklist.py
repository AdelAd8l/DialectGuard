"""Severe insults that are always flagged, whatever the model says.   Owner: Abdallah

A model is a matter of probabilities; for the worst insults in a children's chat
we do not want any. This list is a safety net on top of the model in the app. It
is NOT used in the reported model scores.

Keep it short and unambiguous: a word with an innocent meaning does not belong
here (leave it to the model). Patterns run on cleaned Arabic text, plus a few
on Latin letters for spellings that were not converted.
"""
import re

from .preprocess import normalize

# Arabic spellings. \s? allows a space; (...)? is an optional ending.
_ARABIC_PATTERNS = [
    r"كس\s?[وا]?م(ك|كم|ه|و)?",        # including "كس امك"
    r"كوس\s?[وا]?م(ك|كم)",
    r"(يا\s?)?شرموط(ه)?", r"شراميط",
    r"خول(ات)?",
    r"متناك(ه|ين)?", r"منيوك(ه)?",
    r"عرص(ه|ين)?",
    r"(ابن|بن|يابن)\s?(ال)?(متناكه|شرموطه|وسخه|قحبه|كلب)",
    r"قحبه", r"احا", r"طيزك", r"زبي", r"نيك(ك|ني|مك)",
]
# The same insults typed in Latin letters.
_LATIN_PATTERNS = [
    r"[ck]+o*s+\s?o*m+[aeo]*k", r"kosom", r"ksmk",
    r"sh?armo+t+a", r"(5|kh)awal", r"met?na+k", r"3a?rs", r"a7a",
]


def _bounded(patterns):
    # Whole words only, so that innocent words containing these letters pass.
    return re.compile(r"(?<!\w)(?:و|ف)?(?:" + "|".join(patterns) + r")(?!\w)")


_ARABIC = _bounded(_ARABIC_PATTERNS)
_LATIN = _bounded(_LATIN_PATTERNS)


# The typed snort (شخرة): four or more of خ, 5 or kh. Rude in Egyptian chat; in
# some Gulf chat "خخخخ" is just laughter, so remove this if your users are Gulf.
# Checked on the raw message, because cleaning shortens repeated letters.
_SNORT = re.compile(r"(?<![\w.,])(?:[5٥خ]{4,}|(?:kh){3,}h*)(?![\w]|[.,]\d)", re.IGNORECASE)


# Looks at the cleaned text, at it without doubled letters, and at the raw text.
def blocked_words(text: str) -> list[str]:
    """The listed insults found in a message (empty if none)."""
    squeeze = lambda t: re.sub(r"([^\W\d_])\1+", r"\1", t)  # "كسسسمك" -> "كسمك"
    cleaned = normalize(text)
    found = [m.group(0) for m in _ARABIC.finditer(cleaned)]
    found += [m.group(0) for m in _ARABIC.finditer(squeeze(cleaned)) if m.group(0) not in found]
    found += [m.group(0) for m in _LATIN.finditer(squeeze(str(text).lower()))]
    found += [m.group(0) for m in _SNORT.finditer(str(text))]
    return found
