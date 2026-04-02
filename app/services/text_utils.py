import re

PUNCT_RE = re.compile(r"[^\w\s]+", flags=re.UNICODE)
MULTISPACE_RE = re.compile(r"\s+")
CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
LATIN_RE = re.compile(r"[A-Za-z]")


def normalize_text(text: str) -> str:
    cleaned = PUNCT_RE.sub(" ", text.lower().strip())
    return MULTISPACE_RE.sub(" ", cleaned).strip()


def detect_token_language(text: str) -> str:
    has_cyrillic = bool(CYRILLIC_RE.search(text))
    has_latin = bool(LATIN_RE.search(text))

    if has_cyrillic and not has_latin:
        return "ru"
    if has_latin and not has_cyrillic:
        return "en"
    if has_latin and has_cyrillic:
        return "mixed"
    return "other"
