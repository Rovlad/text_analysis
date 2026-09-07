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
