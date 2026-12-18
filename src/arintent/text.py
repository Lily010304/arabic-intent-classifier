"""Arabic text normalisation shared by every model."""

from __future__ import annotations

import re

_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_TATWEEL = "\u0640"
_SPACES = re.compile(r"\s+")
_ALEF = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا"})
_LETTERS = str.maketrans({"ى": "ي", "ة": "ه"})
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def normalize(text: str, aggressive: bool = False) -> str:
    """Remove diacritics and tatweel and unify digits and spacing.

    ``aggressive`` also merges letter variants (alef forms, alef maksura, ta marbuta). That
    suits character n-gram models, which see raw spelling. Pretrained transformers keep the
    original letters.
    """
    text = _DIACRITICS.sub("", str(text)).replace(_TATWEEL, "").translate(_DIGITS)
    if aggressive:
        text = text.translate(_ALEF).translate(_LETTERS)
    return _SPACES.sub(" ", text).strip()
