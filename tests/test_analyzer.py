import pytest

from text_analysis import get_analyzer

TEXT = "Старый профессор медленно шёл по тихой улице. Его седая борода развевалась на холодном ветру."


@pytest.fixture(scope="module")
def result():
    return get_analyzer().analyze(TEXT)


def test_sentences_and_tokens(result):
    assert result.stats.sentences == 2
    assert [t.text for t in result.tokens[:4]] == ["Старый", "профессор", "медленно", "шёл"]
    assert result.tokens[0].sent_id == 1 and result.tokens[-1].sent_id == 2


def test_pos_and_lemma(result):
    by_text = {t.text: t for t in result.tokens}
    assert by_text["Старый"].pos == "ADJ" and by_text["Старый"].lemma == "старый"
    assert by_text["шёл"].pos == "VERB" and by_text["шёл"].lemma == "идти"
    assert by_text["улице"].pos == "NOUN" and by_text["улице"].lemma == "улица"
    assert by_text["."].pos == "PUNCT"


def test_syntax_links_adjectives_to_nouns(result):
    """Groundwork for stage 2: adjectives point at the noun they modify."""
    by_id = {t.id: t for t in result.tokens}
    pairs = {(t.text, by_id[t.head_id].text) for t in result.tokens if t.pos == "ADJ" and t.rel == "amod"}
    assert {("Старый", "профессор"), ("тихой", "улице"), ("седая", "борода"), ("холодном", "ветру")} <= pairs


def test_stats(result):
    s = result.stats
    counts = {p["pos"]: p["count"] for p in s.pos_counts}
    assert counts["ADJ"] == 4 and counts["NOUN"] == 4 and counts["PUNCT"] == 2
    assert s.total_tokens == len(result.tokens)
    assert s.word_tokens == s.total_tokens - counts["PUNCT"]
    assert s.pos_counts == sorted(s.pos_counts, key=lambda p: -p["count"])


def test_offsets_cover_original_text(result):
    for t in result.tokens:
        assert TEXT[t.start:t.stop] == t.text


def test_top_words():
    text = ("Кот спал. Кот ел. Кот, улыбаясь, ушёл, а собака, улыбаясь, осталась. "
            "Старый кот и старая собака быстро бежали. Читавший книгу мальчик спал.")
    stats = get_analyzer().analyze(text).stats
    top = {g["key"]: g for g in stats.top_words}
    assert list(top) == ["noun", "verb", "adjective", "adverb", "participle", "gerund"]
    assert top["participle"]["words"] == [{"word": "читавший", "count": 1}]
    assert top["noun"]["words"][0] == {"word": "кот", "count": 4}
    assert top["verb"]["words"][0] == {"word": "спать", "count": 2}
    assert top["adjective"]["words"][0] == {"word": "старый", "count": 2}
    assert top["adverb"]["words"] == [{"word": "быстро", "count": 1}]
    assert top["gerund"]["words"] == [{"word": "улыбаясь", "count": 2}]
    # gerunds are not counted among verbs, participles neither
    assert "улыбаться" not in {w["word"] for w in top["verb"]["words"]}
    assert "читать" not in {w["word"] for w in top["verb"]["words"]}
    assert top["noun"]["total"] == sum(w["count"] for w in top["noun"]["words"])


def test_top_words_proper_nouns_and_auxiliaries():
    stats = get_analyzer().analyze("Петров был строгим. Петров был добрым.").stats
    top = {g["key"]: g for g in stats.top_words}
    assert top["noun"]["words"] == [{"word": "Петров", "count": 2}]
    assert top["verb"]["words"] == [{"word": "быть", "count": 2}]


def test_top_words_limit():
    text = " ".join(f"слово{i}" for i in range(15)) + "."
    from text_analysis.analyzer import RussianAnalyzer, Token
    tokens = [Token(id=f"1_{i}", sent_id=1, text=f"дом{i}", start=0, stop=0, pos="NOUN", lemma=f"дом{i}")
              for i in range(15)]
    (nouns,) = [g for g in get_analyzer()._top_words(tokens) if g["key"] == "noun"]
    assert len(nouns["words"]) == 10 and nouns["total"] == 15


def test_participles_and_gerunds_get_their_own_tags():
    text = ("Улыбаясь, он вошёл. Читавший книгу мальчик уснул. "
            "Книга, лежавшая на столе, была прочитана. Он держал потрёпанную книгу.")
    result = get_analyzer().analyze(text)
    by_text = {t.text: t for t in result.tokens}
    assert (by_text["Улыбаясь"].pos, by_text["Улыбаясь"].ud_pos) == ("CONV", "VERB")
    assert (by_text["Читавший"].pos, by_text["Читавший"].ud_pos) == ("PRT", "ADJ")
    assert (by_text["лежавшая"].pos, by_text["лежавшая"].ud_pos) == ("PRT", "VERB")
    assert (by_text["прочитана"].pos, by_text["прочитана"].ud_pos) == ("PRT", "VERB")
    assert (by_text["потрёпанную"].pos, by_text["потрёпанную"].lemma) == ("PRT", "потрёпанный")
    assert by_text["лежавшая"].lemma == "лежавший"
    assert by_text["вошёл"].pos == "VERB" and by_text["книгу"].pos == "NOUN"
    counts = {p["pos"]: p["count"] for p in result.stats.pos_counts}
    assert counts["PRT"] == 4 and counts["CONV"] == 1 and counts["VERB"] == 3 and counts["AUX"] == 1
    labels = {p["pos"]: p["label"] for p in result.stats.pos_counts}
    assert labels["PRT"] == "причастие" and labels["CONV"] == "деепричастие"


def test_blank_line_ends_a_sentence():
    """A heading without a period must not be merged into the next sentence."""
    text = "Глава 2\n\nВера сидела у окна.\n\nОн ушёл."
    result = get_analyzer().analyze(text)
    assert [(s.id, s.start, s.stop) for s in result.sentences] == [(1, 0, 7), (2, 9, 28), (3, 30, 38)]
    assert all(s.text == text[s.start:s.stop] for s in result.sentences)
    assert [t.id for t in result.tokens if t.id.endswith("_1")] == ["1_1", "2_1", "3_1"]
    # CRLF, leading and trailing blank lines: no empty sentences
    result = get_analyzer().analyze("\r\n\r\nГлава 2\r\n\r\nВера сидела.\n\n")
    assert [s.text for s in result.sentences] == ["Глава 2", "Вера сидела."]


def test_single_line_breaks_do_not_split_sentences():
    from tests.test_adjectives import VERSE
    result = get_analyzer().analyze(VERSE)
    assert [(s.start, s.stop) for s in result.sentences] == [(0, 88), (89, 166), (167, 194)]


def test_sentence_lengths():
    text = "Кот спал. Старый профессор медленно шёл по тихой улице, думая о книге. Да!"
    result = get_analyzer().analyze(text)
    assert [s.words for s in result.sentences] == [2, 10, 1]
    d = result.stats.sentence_lengths
    assert (d["count"], d["min"], d["max"], d["mean"], d["median"]) == (3, 1, 10, 4.3, 2)
    assert d["lengths"] == [{"words": 1, "count": 1}, {"words": 2, "count": 1}, {"words": 10, "count": 1}]
    assert [(h["label"], h["count"]) for h in d["histogram"]] == [("1–5", 2), ("6–10", 1)]
    assert sum(h["share"] for h in d["histogram"]) == 100.0
    # a punctuation-only sentence has no words and is left out of the distribution
    result = get_analyzer().analyze("Пришла зима.\n\n…")
    assert [s.words for s in result.sentences] == [2, 0] and result.stats.sentence_lengths["count"] == 1


def test_digits_are_numerals():
    """The tagger reads "1902" in "в 1902 году" as an ordinal adjective."""
    result = get_analyzer().analyze("В 1902 году он уехал. Было 30 матросов и 3.14 метра.")
    digits = {t.text: t.pos for t in result.tokens if t.text[0].isdigit()}
    assert digits == {"1902": "NUM", "30": "NUM", "3.14": "NUM"}
    top = {g["key"]: [w["word"] for w in g["words"]] for g in result.stats.top_words}
    assert "1902" not in top["adjective"]


def test_pronominal_adjectives_not_in_top_list():
    result = get_analyzer().analyze("Он сам пришёл. Такой тёмный вечер. Весь день сам он молчал.")
    top = {g["key"]: [w["word"] for w in g["words"]] for g in result.stats.top_words}
    assert top["adjective"] in (["тёмный"], ["темный"])
    # the tag itself is left alone: "сам" still counts as an adjective in the POS statistics
    assert {t.pos for t in result.tokens if t.text == "сам"} == {"ADJ"}


# --- verse lines and the verse/prose detector ---------------------------------

VERSE_TEXT = (
    "Ночь, улица, фонарь, аптека,\n"
    "Бессмысленный и тусклый свет.\n"
    "\n"
    "Живи ещё хоть четверть века —\n"
    "Всё будет так. Исхода нет."
)


def test_detect_form():
    from text_analysis import detect_form
    from tests.test_adjectives import TEXT as PROSE, VERSE
    assert detect_form(VERSE) == "verse"
    assert detect_form(PROSE) == "prose"
    # hard-wrapped prose keeps long lines that mostly do not end a sentence: still prose
    import textwrap
    assert detect_form("\n".join(textwrap.wrap(PROSE.replace("\n", " "), 70))) == "prose"
    assert detect_form("Ночь, улица,\nфонарь, аптека") == "prose"   # too short to tell
    assert detect_form("— Да.\n— Нет.\n— Почему?\n— Не знаю.") == "prose"   # short lines, but punctuated


def test_verse_lines_and_stanzas():
    result = get_analyzer().analyze(VERSE_TEXT)
    assert result.form == "verse"
    assert [(l.id, l.stanza, l.text) for l in result.lines] == [
        (1, 1, "Ночь, улица, фонарь, аптека,"), (2, 1, "Бессмысленный и тусклый свет."),
        (3, 2, "Живи ещё хоть четверть века —"), (4, 2, "Всё будет так. Исхода нет."),
    ]
    assert all(VERSE_TEXT[l.start:l.stop] == l.text for l in result.lines)
    assert [l.words for l in result.lines] == [4, 4, 5, 5]
    assert (result.stats.lines, result.stats.stanzas) == (4, 2)
    # every token belongs to the line that contains its offsets; a sentence may span lines
    lines = {l.id: l for l in result.lines}
    assert all(t.line_id and lines[t.line_id].start <= t.start < lines[t.line_id].stop for t in result.tokens)
    assert {t.sent_id for t in result.tokens if t.line_id == 1} == {t.sent_id for t in result.tokens if t.line_id == 2}


def test_verse_lines_with_crlf():
    result = get_analyzer().analyze(VERSE_TEXT.replace("\n", "\r\n"))
    assert [l.text for l in result.lines] == [l.text for l in get_analyzer().analyze(VERSE_TEXT).lines]
    assert all(not l.text.endswith("\r") for l in result.lines)
    assert all(t.line_id for t in result.tokens)


def test_form_can_be_forced():
    prose = get_analyzer().analyze(TEXT)
    assert prose.form == "prose" and prose.lines == [] and prose.stats.lines == 0
    assert all(t.line_id is None for t in prose.tokens)
    forced = get_analyzer().analyze(TEXT, form="verse")
    assert forced.form == "verse" and len(forced.lines) == 1 and forced.lines[0].words == prose.stats.word_tokens
    assert get_analyzer().analyze(VERSE_TEXT, form="prose").lines == []
    with pytest.raises(ValueError):
        get_analyzer().analyze(TEXT, form="poem")
