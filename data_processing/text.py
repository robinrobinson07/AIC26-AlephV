from __future__ import annotations

import re
import unicodedata


def normalize_text(text: str) -> str:
    text = str(text or "").strip().casefold()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.replace("đ", "d")
    text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


ZERO_WIDTH = {"\u200b", "\u200c", "\u200d", "\ufeff", "\u2060"}

# Conservative Cyrillic -> Latin homoglyphs. Applied only to tokens that also contain Latin.
CYR_CONFUSABLE = {
    "А":"A","В":"B","С":"C","Е":"E","Н":"H","К":"K","М":"M","О":"O","Р":"P","Т":"T","Х":"X",
    "а":"a","с":"c","е":"e","о":"o","р":"p","х":"x","у":"y","і":"i","ј":"j","к":"k","м":"m","т":"t","в":"b","н":"h",
}
TOKEN_RE = re.compile(r"\S+")


def has_latin(s: str) -> bool:
    for ch in s:
        try:
            if "LATIN" in unicodedata.name(ch):
                return True
        except ValueError:
            pass
    return False


def repair_mixed_token(tok: str) -> str:
    if not has_latin(tok):
        return tok
    return "".join(CYR_CONFUSABLE.get(ch, ch) for ch in tok)


def search_normalize(text: str) -> str:
    s = unicodedata.normalize("NFKC", str(text))
    s = "".join(ch for ch in s if ch not in ZERO_WIDTH)
    s = " ".join(repair_mixed_token(tok) for tok in TOKEN_RE.findall(s))
    return " ".join(s.lower().split())


def accentless(text: str) -> str:
    s = unicodedata.normalize("NFD", search_normalize(text))
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = s.replace("đ", "d")
    return unicodedata.normalize("NFC", s)
