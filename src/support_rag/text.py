"""Small text utilities: language detection, sentence splitting, tokenizing.

The knowledge base is mostly English with some Armenian and Russian
articles, so everything here works on Unicode and treats each script a bit
differently.
"""

from __future__ import annotations

import re
import unicodedata

ARMENIAN = re.compile(r"[\u0531-\u058F]")
CYRILLIC = re.compile(r"[\u0400-\u04FF]")
ARMENIAN_MARKS = re.compile(r"[\u055B\u055C\u055E]")
TOKEN = re.compile(r"\w+", re.UNICODE)
# Armenian full stop (U+0589) and question/exclamation marks end sentences too.
SENTENCE_END = re.compile(r"(?<=[.!?\u0589])\s+")


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


STOPWORDS: dict[str, frozenset[str]] = {
    "en": _words(
        """a an the and or but if of to in on at for from by with as is are was were be been
        it its this that these those i you we they he she my your our their me us them do
        does did can could should would will shall may might how what when where which who
        why there here so not no yes than then into about after before up down out over
        under again all any each more most other some such only own same too very just
        have has had get got am i'm im"""
    ),
    "ru": _words(
        """и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по
        только ее мне было вот от меня еще нет о из ему теперь когда даже ну ли если уже
        или ни быть был него до вас нибудь опять уж вам ведь там потом себя ничего ей
        может они тут где есть надо ней для мы тебя их чем была сам чтоб без будто чего
        раз тоже себе под будет ж тогда кто этот того потому этого какой совсем ним здесь
        этом один почти мой тем чтобы нее сейчас были куда зачем всех никогда можно при
        наконец два об другой хоть после над больше тот через эти нас про всего них какая
        много разве три эту моя впрочем хорошо свою этой перед иногда лучше чуть том нельзя
        такой им более всегда конечно всю между сколько"""
    ),
    "hy": _words(
        """և ու է են եմ ես ենք եք էր էին ի որ այդ այս այն իր ին նա նրանք մենք դուք թե
        կամ բայց համար հետ մեջ վրա մոտ չի չեն ոչ այո ինչ ինչպես որտեղ երբ ով քանի
        ինչու կարող եթե ապա նաև դա դրա դրանք մի"""
    ),
}


def normalize(text: str) -> str:
    """Unicode NFC, lowercase, Russian yo folded into ye, Armenian marks removed.

    Armenian puts the question, exclamation and emphasis marks inside the
    word (for example the question mark in "how" sits on the stressed vowel),
    which would split the word in two.
    """
    text = unicodedata.normalize("NFC", text).lower().replace("ё", "е")
    return ARMENIAN_MARKS.sub("", text)


def detect_language(text: str) -> str:
    """Return 'hy', 'ru' or 'en' by counting Armenian and Cyrillic letters."""
    hy = len(ARMENIAN.findall(text))
    ru = len(CYRILLIC.findall(text))
    if hy == 0 and ru == 0:
        return "en"
    return "hy" if hy >= ru else "ru"


def split_sentences(text: str) -> list[str]:
    """Split on sentence-ending punctuation, keeping it attached."""
    parts = []
    for para in text.split("\n"):
        para = para.strip()
        if para:
            parts.extend(s.strip() for s in SENTENCE_END.split(para) if s.strip())
    return parts


def _stem(token: str) -> str:
    """Very light stemming.

    English: strip a few common suffixes. Russian and Armenian are heavily
    inflected, so I simply keep the first five letters, which merges most
    case forms of the same word (a crude but well known trick).
    """
    if CYRILLIC.search(token) or ARMENIAN.search(token):
        return token[:5]
    for suf in ("ing", "ies", "ed", "es", "s"):
        if token.endswith(suf) and len(token) - len(suf) >= 3:
            token = token[: -len(suf)] + ("y" if suf == "ies" else "")
            break
    if token.endswith("e") and len(token) > 3:
        token = token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Lowercased, stopword-filtered, lightly stemmed word tokens."""
    out = []
    for tok in TOKEN.findall(normalize(text)):
        if len(tok) == 1 and not tok.isdigit():
            continue
        lang = "hy" if ARMENIAN.search(tok) else "ru" if CYRILLIC.search(tok) else "en"
        if tok in STOPWORDS[lang]:
            continue
        out.append(_stem(tok))
    return out
