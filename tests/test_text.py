from support_rag.text import detect_language, normalize, split_sentences, tokenize


def test_detect_language():
    assert detect_language("How do I reset my password?") == "en"
    assert detect_language("Как сбросить пароль?") == "ru"
    assert detect_language("Ինչպե՞ս վերականգնել գաղտնաբառը") == "hy"
    # Product names in Latin letters inside a Russian sentence do not change the language.
    assert detect_language("Нажмите Request refund в Settings") == "ru"


def test_armenian_question_mark_does_not_split_words():
    assert normalize("Ինչպե՞ս") == "ինչպես"
    assert tokenize("Ինչպե՞ս վերականգնել գաղտնաբառը") == ["վերակ", "գաղտն"]


def test_stemming_merges_word_forms():
    assert tokenize("domains") == tokenize("domain")
    assert tokenize("expired") == tokenize("expire")
    assert tokenize("пароля") == tokenize("пароль")


def test_sentence_split_handles_armenian_full_stop():
    assert split_sentences("Առաջին նախադասություն։ Երկրորդը։") == [
        "Առաջին նախադասություն։",
        "Երկրորդը։",
    ]
